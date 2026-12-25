//! Training-data capture harness.
//!
//! Records, *simultaneously*, the two halves of a supervised transcription
//! training pair:
//!
//!   * **`audio.wav`** — raw mono microphone audio at the device's native sample
//!     rate (float32). This is the model *input*.
//!   * **`midi.jsonl`** — every MIDI event from the connected digital piano
//!     (note on/off *with velocity*, and control changes *including CC64 sustain
//!     pedal*), each stamped with a time in seconds on a clock shared with the
//!     audio. These are the ground-truth *labels*.
//!   * **`meta.json`** — sample rate, channel count, the audio stream's start
//!     offset on the shared clock, device name, event counts, and the session's
//!     wall-clock start. Everything the offline alignment script needs.
//!
//! ## The shared clock
//!
//! Alignment is the make-or-break detail. Both the audio capture thread and the
//! MIDI callback thread stamp events with `Instant::now()`, which is a single
//! process-wide monotonic clock — so MIDI events and audio buffers are directly
//! comparable. The session's `t0` (also an `Instant`) is the zero point; every
//! logged time is `instant - t0` in seconds.
//!
//! There is still an unknown *fixed* latency offset between the two streams
//! (USB-MIDI latency, audio input buffering, OS scheduling). That residual is
//! measured **offline**, once, by recording a sharp staccato note and lining the
//! audio onset up against its MIDI timestamp — the harness's job is only to put
//! both streams on the same monotonic clock with the audio's per-sample timing
//! intact, which it does.
//!
//! ## The app's own sound
//!
//! The synth hands over a copy of everything it plays while a session records.
//! If it made any sound, a background thread takes that sound back out of
//! `audio.wav` after the session ends (see [`crate::app_sound`]) and keeps the
//! original as `audio_unfiltered.wav`. `app_sound` in `meta.json` says what
//! happened: `none`, `not_heard`, `filtered`, or `not_filtered` (it is in there).
//!
//! ## Threading
//!
//! [`Recorder`] is a cheap-to-clone handle (all shared state is `Arc`/atomic and
//! the event channel `Sender` is `Clone`). It is held by the UI (to arm/disarm
//! and read status), the input supervisor (to drive the session lifecycle), the
//! capture-only mic thread (to push audio), and the MIDI callback (to push
//! events). All disk I/O happens on a dedicated **writer thread**, so neither the
//! realtime audio callback nor the MIDI callback ever blocks on the filesystem.

use std::fs::{self, File};
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::app_sound::{self, AppTrack, Clock, Outcome};

/// Directory (inside [`crate::bundle::user_files_dir`]) under which each session
/// gets its own `session_<unix-seconds>` subfolder.
const RECORDINGS_DIR: &str = "recordings";

/// Flush the WAV header, the MIDI log, and rewrite meta.json at least this often
/// while recording, so a crash/kill leaves an *aligned, playable* session
/// (valid WAV header + a MIDI tail + a meta.json with `audio_start_s`) rather
/// than a WAV with a truncated midi.jsonl and no meta.json at all (F5).
const MAINTENANCE_INTERVAL: Duration = Duration::from_secs(1);

/// Refine the audio-start anchor over this many initial buffers, taking the
/// *minimum* origin estimate. OS scheduling only ever delays a callback, so the
/// least-delayed estimate is closest to the true stream start — this sheds the
/// per-session scheduler jitter a single callback wakeup would bake into the
/// alignment anchor (F18).
const ANCHOR_WINDOW_BUFFERS: u32 = 50;

/// Stop writing the WAV before hound's unchecked `u32` data-byte counter can
/// wrap at 4 GiB (mono f32 = 4 bytes/sample). Past this the header is corrupted
/// mid-recording (release) or the writer panics (debug); instead we stop audio
/// (MIDI keeps recording) and surface an error (F17). ~5.8 h @ 48 kHz.
#[cfg(not(test))]
const MAX_WAV_SAMPLES: u64 = 1_000_000_000;
/// Small enough for a unit test to actually reach the cap.
#[cfg(test)]
const MAX_WAV_SAMPLES: u64 = 100_000;

/// Cap on audio bytes buffered toward the writer thread. A stalled disk (hung
/// SMB share, sleeping USB drive) otherwise lets the realtime callback queue
/// buffers without bound; past this we drop audio and surface a backpressure
/// error instead of growing memory forever (F26).
const MAX_QUEUED_AUDIO_BYTES: usize = 64 * 1024 * 1024;

/// Minimum shared-clock gap (seconds) that a resumed/post-drop buffer must
/// exceed before the writer fills it with silence (R5/R2). Routine callback
/// scheduling jitter is at most a few buffers (tens of ms) and — crucially —
/// smooth clock drift (R6) is a continuous slope with no discontinuity, so a
/// threshold well above jitter fills only genuine drops/resumes and never
/// masks the drift signal `effective_sample_rate` is meant to expose.
const GAP_FILL_THRESHOLD_S: f64 = 0.25;

/// Messages from the hot paths (audio callback, MIDI callback, supervisor) to the
/// writer thread. Carrying the capture `Instant` lets the writer compute each
/// event's time against the session `t0` off the hot path.
enum RecEvent {
    /// Open a new session: create its directory and the MIDI log.
    Begin { t0: Instant, dir: PathBuf, wall_unix: u64 },
    /// Audio format is known (device opened) — open the WAV. The audio stream's
    /// start offset on the shared clock is taken from the first `Audio` buffer,
    /// not this event, which is enqueued before `play()` (see H9 / `writer_loop`).
    AudioFormat { sample_rate: u32, channels: u16, device: String },
    /// A buffer of mono samples captured at `at`.
    Audio { samples: Vec<f32>, at: Instant },
    /// A buffer the app's synth rendered, starting to play at `at`.
    AppSound { samples: Vec<f32>, sample_rate: u32, at: Instant },
    /// A raw MIDI message captured at `at`.
    Midi { bytes: Vec<u8>, at: Instant },
    /// Finalize the current session (flush + fix WAV header + write meta.json).
    End,
    /// Finalize any open session and stop the writer thread — the orderly
    /// app-shutdown signal, so the WAV header and `meta.json` are always
    /// written even when the process is about to exit (C1). Unlike `End` (which
    /// only closes the current session and keeps the thread idling), this
    /// breaks the writer loop so it can be joined.
    Shutdown,
}

/// Cheap-to-clone handle to the capture harness. See module docs.
#[derive(Clone)]
pub struct Recorder {
    /// User intent: the Record toggle in the UI. The supervisor reconciles this
    /// into actual session start/stop.
    armed: Arc<AtomicBool>,
    /// Count of *real* arm/disarm edges (a `set_armed` that changed the level).
    /// The supervisor polls a level ~once/second, so a quick Stop→Record (or
    /// Record→Stop) completed within one poll is invisible to a level check and
    /// merges two takes into one session dir (R10). A monotonic edge counter lets
    /// the reconciler notice an in-between full cycle and cut the session.
    arm_edges: Arc<AtomicU64>,
    /// True between `begin()` and `end()` — i.e. a session is actively writing.
    recording: Arc<AtomicBool>,
    tx: Sender<RecEvent>,
    // --- live counters for the UI status line (updated by the writer) ---
    midi_events: Arc<AtomicU64>,
    audio_samples: Arc<AtomicU64>,
    sample_rate: Arc<AtomicU32>,
    /// Path of the current (or most recent) session directory, for the UI.
    session_dir: Arc<Mutex<String>>,
    /// Last write/setup error for the current session, surfaced in the UI so a
    /// failed session isn't silently presented as a healthy "Recording" (L18).
    /// Empty = no error.
    error: Arc<Mutex<String>>,
    /// Finished sessions still having the app's sound removed.
    filtering: Arc<AtomicUsize>,
    /// Bytes of audio currently queued toward the writer thread but not yet
    /// consumed. Bounds memory when the disk stalls (F26).
    queued_bytes: Arc<AtomicUsize>,
    /// Set when [`push_audio`] had to drop a buffer because the queue was full;
    /// the writer converts it into a surfaced error.
    overflowed: Arc<AtomicBool>,
    /// Writer thread handle, taken and joined by [`Recorder::shutdown`] so the
    /// files are always finalized before the process exits (C1).
    writer_join: Arc<Mutex<Option<thread::JoinHandle<()>>>>,
    /// Orders [`end`](Self::end) against [`push_midi`](Self::push_midi): the
    /// MIDI callback thread runs continuously and is never paused/joined on
    /// disarm (unlike the audio capture handle, which the supervisor stops
    /// before calling `end()`), so without this, `end()`'s flip-then-send race
    /// against a concurrent `push_midi`'s check-then-send could let the final
    /// MIDI event's `RecEvent::Midi` land in the channel *after*
    /// `RecEvent::End`, silently dropping it. Held around each side's whole
    /// check-then-send so the two operations can never interleave.
    midi_end_lock: Arc<Mutex<()>>,
}

impl Recorder {
    /// Spawn the writer thread and return a handle. The thread lives for the
    /// process; it idles between sessions and exits only when every `Recorder`
    /// clone (hence every `Sender`) is dropped.
    pub fn new() -> Recorder {
        let (tx, rx) = mpsc::channel::<RecEvent>();
        let midi_events = Arc::new(AtomicU64::new(0));
        let audio_samples = Arc::new(AtomicU64::new(0));
        let sample_rate = Arc::new(AtomicU32::new(0));
        let session_dir = Arc::new(Mutex::new(String::new()));
        let error = Arc::new(Mutex::new(String::new()));
        let queued_bytes = Arc::new(AtomicUsize::new(0));
        let overflowed = Arc::new(AtomicBool::new(false));
        let filtering = Arc::new(AtomicUsize::new(0));

        let join = {
            let midi_events = Arc::clone(&midi_events);
            let audio_samples = Arc::clone(&audio_samples);
            let sample_rate = Arc::clone(&sample_rate);
            let error = Arc::clone(&error);
            let queued_bytes = Arc::clone(&queued_bytes);
            let overflowed = Arc::clone(&overflowed);
            let filtering = Arc::clone(&filtering);
            thread::Builder::new()
                .name("recorder-writer".into())
                .spawn(move || {
                    writer_loop(
                        rx,
                        midi_events,
                        audio_samples,
                        sample_rate,
                        error,
                        queued_bytes,
                        overflowed,
                        filtering,
                    )
                })
                .expect("failed to spawn recorder writer thread")
        };

        Recorder {
            armed: Arc::new(AtomicBool::new(false)),
            arm_edges: Arc::new(AtomicU64::new(0)),
            recording: Arc::new(AtomicBool::new(false)),
            tx,
            midi_events,
            audio_samples,
            sample_rate,
            session_dir,
            error,
            filtering,
            queued_bytes,
            overflowed,
            writer_join: Arc::new(Mutex::new(Some(join))),
            midi_end_lock: Arc::new(Mutex::new(())),
        }
    }

    /// Finalize any open session and join the writer thread. Called once on app
    /// shutdown (see `input::supervise`'s tail) so the WAV header and
    /// `meta.json` are always written even though the writer runs detached (C1).
    pub fn shutdown(&self) {
        self.recording.store(false, Ordering::Relaxed);
        let _ = self.tx.send(RecEvent::Shutdown);
        if let Some(j) = self.writer_join.lock().ok().and_then(|mut g| g.take()) {
            let _ = j.join();
        }
    }

    // ---- UI-facing state ----

    pub fn is_armed(&self) -> bool {
        self.armed.load(Ordering::Relaxed)
    }

    pub fn set_armed(&self, armed: bool) {
        // Count only genuine toggles so the supervisor can detect a full off→on
        // (or on→off) cycle that landed between two polls (R10).
        if self.armed.swap(armed, Ordering::Relaxed) != armed {
            self.arm_edges.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Monotonic count of arm/disarm edges — see [`arm_edges`](Self::arm_edges).
    pub fn arm_edges(&self) -> u64 {
        self.arm_edges.load(Ordering::Relaxed)
    }

    pub fn is_recording(&self) -> bool {
        self.recording.load(Ordering::Relaxed)
    }

    /// Whether a finished session is still having the app's sound removed.
    pub fn is_filtering(&self) -> bool {
        self.filtering.load(Ordering::Relaxed) > 0
    }

    pub fn midi_event_count(&self) -> u64 {
        self.midi_events.load(Ordering::Relaxed)
    }

    /// Seconds of audio captured so far in the current session (0 if unknown).
    pub fn audio_seconds(&self) -> f32 {
        let sr = self.sample_rate.load(Ordering::Relaxed);
        if sr == 0 {
            return 0.0;
        }
        self.audio_samples.load(Ordering::Relaxed) as f32 / sr as f32
    }

    pub fn session_dir(&self) -> String {
        self.session_dir.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// The current session's setup/write error, or empty when healthy. The UI
    /// shows this so a failed session isn't presented as a live recording (L18).
    pub fn error(&self) -> String {
        self.error.lock().map(|s| s.clone()).unwrap_or_default()
    }

    /// Record an externally-detected session error (e.g. the supervisor seeing
    /// the record-capture stream fail to start). Idempotent for repeated calls
    /// with the same message.
    pub fn report_error(&self, msg: &str) {
        if let Ok(mut e) = self.error.lock() {
            if *e != msg {
                *e = msg.to_string();
            }
        }
    }

    // ---- session lifecycle (driven by the input supervisor) ----

    /// Begin a new session. Resets counters, picks a session directory, and tells
    /// the writer to open it. Audio/MIDI pushed after this point is recorded.
    pub fn begin(&self) {
        let t0 = Instant::now();
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let wall_unix = now.as_secs();
        // Millisecond suffix, not bare seconds: a quick off→on Record re-toggle
        // can land in the same wall second (the supervisor poll is >=100 ms
        // apart), and a same-named dir would truncate the just-finished
        // session's audio.wav / midi.jsonl (H8).
        let dir = crate::bundle::user_files_dir()
            .join(RECORDINGS_DIR)
            .join(format!("session_{wall_unix}_{:03}", now.subsec_millis()));

        if let Ok(mut s) = self.session_dir.lock() {
            *s = dir.display().to_string();
        }
        if let Ok(mut e) = self.error.lock() {
            e.clear();
        }
        self.midi_events.store(0, Ordering::Relaxed);
        self.audio_samples.store(0, Ordering::Relaxed);
        self.sample_rate.store(0, Ordering::Relaxed);
        // Do NOT reset `queued_bytes` here: `Audio` events from the just-ended
        // session may still be in flight toward the writer, and each carries a
        // reservation the writer will `fetch_sub` when it drains them. Zeroing
        // now would make those subs underflow the counter to ~usize::MAX — after
        // which every new-session buffer is dropped and a debug build panics in
        // the realtime callback (R4). The add/sub pairing is already balanced, so
        // the counter self-returns to ~0 across the session boundary.
        self.overflowed.store(false, Ordering::Relaxed);

        // Queue `Begin` *before* publishing `recording = true`, mirroring the
        // ordering `end()` uses. A MIDI/audio callback on another thread that
        // observes `recording == true` then enqueues its event strictly after
        // `Begin` in the channel FIFO — so the writer always opens the session
        // before the first event, instead of dropping a hot-path event that
        // raced ahead of the session open (R30).
        let _ = self.tx.send(RecEvent::Begin { t0, dir, wall_unix });
        self.recording.store(true, Ordering::Relaxed);
    }

    /// End the current session: stop accepting data and finalize the files.
    pub fn end(&self) {
        // Serialize against `push_midi`'s check-then-send (see
        // `midi_end_lock`'s doc) so the MIDI callback thread can never send a
        // trailing `RecEvent::Midi` after this `RecEvent::End`.
        let _guard = self.midi_end_lock.lock();
        // Stop the hot paths from enqueuing more first, then flush.
        self.recording.store(false, Ordering::Relaxed);
        let _ = self.tx.send(RecEvent::End);
    }

    // ---- hot-path pushes (no-ops unless recording) ----

    /// Announce the captured audio format. Call once per session, before audio.
    pub fn audio_format(&self, sample_rate: u32, channels: u16, device: String) {
        if !self.is_recording() {
            return;
        }
        let _ = self.tx.send(RecEvent::AudioFormat {
            sample_rate,
            channels,
            device,
        });
    }

    /// Push a buffer of mono samples (called from the capture-only mic callback).
    /// Drops the buffer (rather than growing memory without bound) if the writer
    /// has fallen too far behind on a stalled disk; the writer surfaces the
    /// resulting `overflowed` flag as an error (F26).
    pub fn push_audio(&self, samples: Vec<f32>) {
        self.push_audio_at(samples, Instant::now());
    }

    fn push_audio_at(&self, samples: Vec<f32>, at: Instant) {
        if !self.is_recording() {
            return;
        }
        let bytes = samples.len() * std::mem::size_of::<f32>();
        if self.queued_bytes.load(Ordering::Relaxed) + bytes > MAX_QUEUED_AUDIO_BYTES {
            self.overflowed.store(true, Ordering::Relaxed);
            return;
        }
        self.queued_bytes.fetch_add(bytes, Ordering::Relaxed);
        let _ = self.tx.send(RecEvent::Audio { samples, at });
    }

    /// Push a buffer the synth rendered, whose first sample plays at `at` (called
    /// from the output callback). Under backpressure it is dropped like microphone
    /// audio; its timestamps let the filter cope with the hole.
    pub fn push_app_sound(&self, samples: Vec<f32>, sample_rate: u32, at: Instant) {
        if !self.is_recording() {
            return;
        }
        let bytes = samples.len() * std::mem::size_of::<f32>();
        if self.queued_bytes.load(Ordering::Relaxed) + bytes > MAX_QUEUED_AUDIO_BYTES {
            return;
        }
        self.queued_bytes.fetch_add(bytes, Ordering::Relaxed);
        let _ = self.tx.send(RecEvent::AppSound { samples, sample_rate, at });
    }

    /// Push a raw MIDI message (called from the MIDI input callback). Velocity
    /// and CC bytes are preserved verbatim; the writer parses them.
    pub fn push_midi(&self, bytes: &[u8]) {
        // See `midi_end_lock`'s doc: held for the whole check-then-send so a
        // concurrent `end()` can't slip its `RecEvent::End` in between the
        // `is_recording()` check and this `send()`.
        let _guard = self.midi_end_lock.lock();
        if !self.is_recording() {
            return;
        }
        let _ = self.tx.send(RecEvent::Midi {
            bytes: bytes.to_vec(),
            at: Instant::now(),
        });
    }
}

impl Default for Recorder {
    fn default() -> Self {
        Recorder::new()
    }
}

/// Per-session writer state, held only on the writer thread.
struct Session {
    t0: Instant,
    wall_unix: u64,
    dir: PathBuf,
    midi_log: BufWriter<File>,
    wav: Option<hound::WavWriter<BufWriter<File>>>,
    /// The WAV was closed for good before the session ended (size cap reached, or
    /// a write failed). A capture that reconnects afterwards must not open it
    /// again: `WavWriter::create` truncates, which would erase the whole take.
    wav_closed: bool,
    /// The reconnected microphone runs at a different sample rate than the open
    /// WAV, so its buffers are dropped. Cleared if a matching device comes back.
    audio_rejected: bool,
    // Captured from `AudioFormat` so `meta.json` can be written at `End`.
    sample_rate: u32,
    channels: u16,
    device: String,
    /// Audio stream start, in seconds since `t0`. Refined over the first
    /// `ANCHOR_WINDOW_BUFFERS` buffers as the minimum origin estimate (F18).
    audio_start_s: Option<f64>,
    /// How many buffers have contributed to the `audio_start_s` estimate.
    anchor_buffers: u32,
    /// Set when audio was dropped (backpressure, R5) or when capture resumed into
    /// an already-open WAV after a mid-session failure (R2). The next written
    /// buffer fills the elapsed gap with silence so the sample-index → time
    /// contract stays true instead of splicing later audio earlier.
    gap_pending: bool,
    /// Silence samples inserted to fill drop/resume gaps (R5), surfaced in
    /// `meta.json` so the offline pipeline can excise them.
    gap_samples: u64,
    /// Arrival time (seconds since `t0`) of the most recent audio buffer, used to
    /// derive an `effective_sample_rate` that captures mic-clock drift (R6).
    last_arrival_s: f64,
    /// Timelines of the audio in the WAV, each with the sample index it ends at.
    /// A new one starts after every filled gap.
    mic_clocks: Vec<(Clock, u64)>,
    /// What the app played; `None` until it makes a sound.
    app_track: Option<AppTrack>,
    /// `app_sound` in `meta.json` (see the module docs).
    app_sound: &'static str,
    midi_count: u64,
    sample_count: u64,
    /// Last time the session was flushed to disk (WAV header + MIDI log +
    /// meta.json). Drives the ~1 s crash-safety cadence (F5).
    last_maintenance: Instant,
}

/// Seconds from `t0` to `at` on the shared monotonic clock (never negative).
fn secs_since(t0: Instant, at: Instant) -> f64 {
    at.saturating_duration_since(t0).as_secs_f64()
}

/// Record a session error into the shared cell the UI reads, and log it. Used by
/// the free finalize/meta paths so a disk-full/permission failure there is
/// surfaced instead of only hitting a stderr that doesn't exist in release
/// builds (`windows_subsystem = "windows"`) (R8).
fn report_error(error: &Arc<Mutex<String>>, msg: String) {
    crate::diag::log(crate::diag::Area::Record, msg.clone());
    if let Ok(mut e) = error.lock() {
        *e = msg;
    }
}

/// The writer thread. Owns all files; processes one [`RecEvent`] at a time.
#[allow(clippy::too_many_arguments)]
fn writer_loop(
    rx: mpsc::Receiver<RecEvent>,
    midi_events: Arc<AtomicU64>,
    audio_samples: Arc<AtomicU64>,
    sample_rate: Arc<AtomicU32>,
    error: Arc<Mutex<String>>,
    queued_bytes: Arc<AtomicUsize>,
    overflowed: Arc<AtomicBool>,
    filtering: Arc<AtomicUsize>,
) {
    let release = |samples: &[f32]| {
        // Release the queue reservation a buffer made, whether or not it ends up
        // written (F26). Saturating, never wrapping: a stray unbalanced drain must
        // clamp at 0, not underflow to ~usize::MAX and wedge all future
        // backpressure checks (R4).
        let bytes = std::mem::size_of_val(samples);
        let _ = queued_bytes.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |q| {
            Some(q.saturating_sub(bytes))
        });
    };
    // Sessions being filtered. Waited for at the end, so quitting right after a
    // recording doesn't leave the app's sound in it.
    let mut filters: Vec<thread::JoinHandle<()>> = Vec::new();
    let mut close = |s: Session| {
        filters.retain(|f| !f.is_finished());
        filters.extend(finalize(s, &error, &filtering));
    };
    let set_error = |msg: String| {
        crate::diag::log(crate::diag::Area::Record, msg.clone());
        if let Ok(mut e) = error.lock() {
            *e = msg;
        }
    };
    let mut session: Option<Session> = None;

    while let Ok(ev) = rx.recv() {
        match ev {
            RecEvent::Begin { t0, dir, wall_unix } => {
                // A new Begin while one is open shouldn't happen (the supervisor
                // ends first), but be defensive: finalize the old one.
                if let Some(s) = session.take() {
                    close(s);
                }
                match open_session(t0, dir, wall_unix, &error) {
                    Ok(s) => session = Some(s),
                    // Surface it: a failed dir/log create otherwise leaves the
                    // UI showing a live recording while nothing is written (L18).
                    Err(e) => set_error(format!("failed to open session: {e}")),
                }
            }

            RecEvent::AudioFormat { sample_rate: sr, channels, device } => {
                if let Some(s) = session.as_mut() {
                    if s.wav_closed {
                        continue; // see `Session::wav_closed`
                    }
                    if s.wav.is_some() {
                        // A WAV is already open: this is a *resume* after a
                        // mid-session capture failure (input.rs keeps the session
                        // open and retries). `hound::WavWriter::create` truncates
                        // unconditionally, so recreating here would destroy every
                        // prior sample and finalize a corrupt header through the
                        // stale handle (R2). Keep the open writer; the resumed
                        // audio appends. If the retried device came up at a
                        // different sample rate we can't append to this WAV: its
                        // samples would play back at the wrong speed. Drop them and
                        // say so. (Channel count doesn't matter, everything is
                        // down-mixed to mono before it gets here.)
                        s.audio_rejected = sr != s.sample_rate;
                        if s.audio_rejected {
                            set_error(format!(
                                "the microphone came back at a different sample rate \
                                 ({sr} Hz instead of {} Hz), so its audio is not being \
                                 recorded. Stop and start recording to use it",
                                s.sample_rate
                            ));
                        } else {
                            // Fill the downtime with silence so the sample-index →
                            // time contract holds across the gap (R2 + R5).
                            s.gap_pending = true;
                        }
                        continue;
                    }
                    s.sample_rate = sr;
                    s.channels = channels;
                    s.device = device;
                    // NOTE: do *not* stamp `audio_start_s` here. This event is
                    // enqueued at device-config time — before `play()` and the
                    // first real sample — so its `Instant` overstates the origin
                    // by the (per-session-variable) stream-build + driver
                    // latency. The first `Audio` buffer sets it instead (H9).
                    sample_rate.store(sr, Ordering::Relaxed);
                    let wav_path = s.dir.join("audio.wav");
                    let spec = hound::WavSpec {
                        channels: 1, // we always down-mix to mono before recording
                        sample_rate: sr,
                        bits_per_sample: 32,
                        sample_format: hound::SampleFormat::Float,
                    };
                    match hound::WavWriter::create(&wav_path, spec) {
                        Ok(w) => s.wav = Some(w),
                        Err(e) => set_error(format!("failed to create {}: {e}", wav_path.display())),
                    }
                }
            }

            RecEvent::Audio { samples, at } => {
                release(&samples);
                let just_overflowed = overflowed.swap(false, Ordering::Relaxed);
                if just_overflowed {
                    set_error("disk too slow — dropping audio; recording may have gaps".into());
                }
                if let Some(s) = session.as_mut() {
                    // Nothing to write to, or audio that doesn't fit the open WAV.
                    // Skip the bookkeeping too: advancing `last_arrival_s` without
                    // adding samples would skew `effective_sample_rate`.
                    if s.wav.is_none() || s.audio_rejected {
                        maintain(s, &error);
                        continue;
                    }
                    let arrival = secs_since(s.t0, at);
                    // A backpressure drop just happened: the samples that were
                    // discarded on the push side left a hole. Fill it with silence
                    // (below) so subsequent audio isn't spliced earlier than its
                    // true capture time (R5).
                    if just_overflowed {
                        s.gap_pending = true;
                    }
                    // Fill a pending drop/resume gap with silence, sized from the
                    // shared clock, before writing this buffer. Only a gap well
                    // above routine callback jitter is filled (R2/R5).
                    if s.gap_pending {
                        s.gap_pending = false;
                        if let (Some(start), true) = (s.audio_start_s, s.sample_rate > 0) {
                            let sr = s.sample_rate as f64;
                            // Expected index of this buffer's *first* sample on the
                            // shared clock (the buffer's samples end ~now).
                            let expected_start =
                                ((arrival - start) * sr - samples.len() as f64).max(0.0);
                            let gap = expected_start - s.sample_count as f64;
                            if gap > GAP_FILL_THRESHOLD_S * sr {
                                // Never let padding push past the WAV size cap.
                                let room = MAX_WAV_SAMPLES.saturating_sub(s.sample_count);
                                let pad = (gap as u64).min(room);
                                if let Some(w) = s.wav.as_mut() {
                                    let mut ok = true;
                                    for _ in 0..pad {
                                        if w.write_sample(0.0f32).is_err() {
                                            ok = false;
                                            break;
                                        }
                                    }
                                    if ok {
                                        s.sample_count += pad;
                                        s.gap_samples += pad;
                                        s.mic_clocks.push((
                                            Clock::new(s.sample_count, s.sample_rate),
                                            s.sample_count,
                                        ));
                                        audio_samples.store(s.sample_count, Ordering::Relaxed);
                                    }
                                }
                            }
                        }
                    }
                    // Stop before hound's u32 data-byte counter wraps at 4 GiB
                    // (F17): finalize the WAV so its header stays valid; MIDI
                    // keeps recording.
                    if s.wav.is_some() && s.sample_count >= MAX_WAV_SAMPLES {
                        set_error(
                            "recording reached the 4 GiB WAV limit — audio stopped (MIDI still recording)".into(),
                        );
                        if let Some(w) = s.wav.take() {
                            if let Err(e) = w.finalize() {
                                report_error(&error, format!("WAV finalize failed: {e}"));
                            }
                        }
                        s.wav_closed = true;
                        maintain(s, &error);
                        continue;
                    }
                    if let Some(w) = s.wav.as_mut() {
                        let mut wrote = true;
                        for &sample in &samples {
                            if w.write_sample(sample).is_err() {
                                wrote = false;
                                break;
                            }
                        }
                        if wrote {
                            // Count only what actually reached the writer, so
                            // `meta.json` never describes audio that isn't there.
                            s.last_arrival_s = arrival;
                            s.sample_count += samples.len() as u64;
                            if s.mic_clocks.is_empty() {
                                s.mic_clocks.push((Clock::new(0, s.sample_rate), 0));
                            }
                            if let Some((clock, end)) = s.mic_clocks.last_mut() {
                                clock.observe(s.sample_count, arrival);
                                *end = s.sample_count;
                            }
                            audio_samples.store(s.sample_count, Ordering::Relaxed);
                        } else {
                            set_error("audio write failed (disk full?); stopping capture".into());
                            s.wav = None; // stop trying; counters stop climbing
                            s.wav_closed = true;
                        }
                    }
                    // Refine the audio-start anchor over the first few buffers by
                    // taking the minimum origin estimate (F18).
                    if s.sample_rate > 0 && s.anchor_buffers < ANCHOR_WINDOW_BUFFERS {
                        let est = (arrival - s.sample_count as f64 / s.sample_rate as f64).max(0.0);
                        s.audio_start_s = Some(match s.audio_start_s {
                            Some(cur) => cur.min(est),
                            None => est,
                        });
                        s.anchor_buffers += 1;
                    }
                    // Crash-safety flush cadence (F5).
                    maintain(s, &error);
                }
            }

            RecEvent::AppSound { samples, sample_rate, at } => {
                release(&samples);
                if let Some(s) = session.as_mut() {
                    if s.app_track.is_none() && samples.iter().any(|&v| v != 0.0) {
                        s.app_sound = "not_filtered"; // until it has been
                        match AppTrack::create(&s.dir) {
                            Ok(track) => s.app_track = Some(track),
                            Err(e) => set_error(format!("can't keep track of the app's sound: {e}")),
                        }
                    }
                    if let Some(track) = s.app_track.as_mut() {
                        track.push(&samples, sample_rate, secs_since(s.t0, at));
                    }
                }
            }

            RecEvent::Midi { bytes, at } => {
                if let Some(s) = session.as_mut() {
                    let t = secs_since(s.t0, at);
                    if let Some(line) = midi_json_line(t, &bytes) {
                        let _ = writeln!(s.midi_log, "{line}");
                        s.midi_count += 1;
                        midi_events.store(s.midi_count, Ordering::Relaxed);
                    }
                    // Flush the MIDI log + meta.json on the crash-safety cadence
                    // even when no audio is arriving (MIDI-only recording) (F5).
                    maintain(s, &error);
                }
            }

            RecEvent::End => {
                if let Some(s) = session.take() {
                    close(s);
                }
            }

            RecEvent::Shutdown => {
                if let Some(s) = session.take() {
                    close(s);
                }
                break; // orderly app exit: let the writer thread be joined
            }
        }
    }

    // Channel closed (all handles dropped): finalize anything still open.
    if let Some(s) = session.take() {
        close(s);
    }
    for filter in filters {
        let _ = filter.join();
    }
}

/// Create the session directory and open the MIDI log.
fn open_session(
    t0: Instant,
    dir: PathBuf,
    wall_unix: u64,
    error: &Arc<Mutex<String>>,
) -> std::io::Result<Session> {
    fs::create_dir_all(&dir)?;
    let midi_log = BufWriter::new(File::create(dir.join("midi.jsonl"))?);
    let session = Session {
        t0,
        wall_unix,
        dir,
        midi_log,
        wav: None,
        wav_closed: false,
        audio_rejected: false,
        sample_rate: 0,
        channels: 0,
        device: String::new(),
        audio_start_s: None,
        anchor_buffers: 0,
        gap_pending: false,
        gap_samples: 0,
        last_arrival_s: 0.0,
        mic_clocks: Vec::new(),
        app_track: None,
        app_sound: "none",
        midi_count: 0,
        sample_count: 0,
        last_maintenance: Instant::now(),
    };
    // Write meta.json up front (with zero counts) so a crash before the first
    // maintenance tick still leaves *some* alignment anchor on disk; it is
    // rewritten with live counts on the maintenance cadence and at finalize (F5).
    write_meta(&session, error);
    Ok(session)
}

/// Write (or rewrite) meta.json from the session's current counts. Called at
/// session open, on the maintenance cadence, and at finalize so a killed
/// process always leaves an alignment anchor (F5).
fn write_meta(s: &Session, error: &Arc<Mutex<String>>) {
    let audio_start = s.audio_start_s.unwrap_or(0.0);
    let duration = if s.sample_rate > 0 {
        s.sample_count as f64 / s.sample_rate as f64
    } else {
        0.0
    };
    // Effective sample rate measured against the shared monotonic clock over the
    // whole captured span (R6). Consumer mic crystals drift 10–100 ppm from the
    // nominal rate — a *slope* error the fixed offline-measured offset can't
    // correct — so the offline aligner should prefer this over `sample_rate` when
    // it differs meaningfully. Falls back to nominal until enough span accrues.
    let effective_rate = {
        let span = s.last_arrival_s - audio_start;
        if s.sample_count > 0 && span > 1.0 {
            s.sample_count as f64 / span
        } else {
            s.sample_rate as f64
        }
    };
    // Hand-written JSON keeps the dependency surface tiny; the fields are simple
    // scalars/strings so there's nothing to escape beyond the device name.
    let meta = format!(
        "{{\n  \"sample_rate\": {sr},\n  \"effective_sample_rate\": {eff},\n  \"channels\": {ch},\n  \"audio_start_s\": {astart},\n  \"audio_duration_s\": {dur},\n  \"gap_samples\": {gap},\n  \"app_sound\": \"{app}\",\n  \"midi_events\": {midi},\n  \"audio_samples\": {samp},\n  \"wall_clock_unix\": {wall},\n  \"device\": \"{dev}\",\n  \"clock\": \"audio.wav sample i is at time audio_start_s + i/sample_rate on the same clock as midi.jsonl 't'; prefer effective_sample_rate for drift; gap_samples of that total are inserted silence filling capture drops\"\n}}\n",
        sr = s.sample_rate,
        eff = effective_rate,
        ch = s.channels,
        astart = audio_start,
        dur = duration,
        gap = s.gap_samples,
        app = s.app_sound,
        midi = s.midi_count,
        samp = s.sample_count,
        wall = s.wall_unix,
        dev = json_escape(&s.device),
    );
    if let Err(e) = fs::write(s.dir.join("meta.json"), meta) {
        report_error(error, format!("meta.json write failed: {e}"));
    }
}

/// Flush everything to disk (WAV header + MIDI log + meta.json) if the
/// maintenance interval has elapsed, so a crash leaves an aligned, playable
/// session (F5). Cheap and idempotent; called from the audio and MIDI handlers.
fn maintain(s: &mut Session, error: &Arc<Mutex<String>>) {
    if s.last_maintenance.elapsed() < MAINTENANCE_INTERVAL {
        return;
    }
    if let Some(w) = s.wav.as_mut() {
        let _ = w.flush();
    }
    let _ = s.midi_log.flush();
    write_meta(s, error);
    s.last_maintenance = Instant::now();
}

/// Flush + close everything and write the final `meta.json`. If the app made any
/// sound, also start taking it out of the audio, and return that thread.
fn finalize(
    mut s: Session,
    error: &Arc<Mutex<String>>,
    filtering: &Arc<AtomicUsize>,
) -> Option<thread::JoinHandle<()>> {
    let _ = s.midi_log.flush();
    if let Some(w) = s.wav.take() {
        if let Err(e) = w.finalize() {
            report_error(error, format!("WAV finalize failed: {e}"));
        }
    }
    // Rewrite meta.json with the final counts (it was written up front and on
    // the maintenance cadence for crash-safety) (F5).
    write_meta(&s, error);
    let duration = if s.sample_rate > 0 {
        s.sample_count as f64 / s.sample_rate as f64
    } else {
        0.0
    };
    crate::diag::log(
        crate::diag::Area::Record,
        format!("session saved: {} ({} MIDI events, {:.1}s audio)", s.dir.display(), s.midi_count, duration),
    );

    let track = s.app_track.take()?;
    if s.sample_count == 0 {
        return None;
    }
    let error = Arc::clone(error);
    let busy = Arc::clone(filtering);
    busy.fetch_add(1, Ordering::Relaxed);
    let spawned = thread::Builder::new().name("app-sound-filter".into()).spawn(move || {
        let started = Instant::now();
        match app_sound::remove(&s.dir, &s.mic_clocks, track) {
            Ok(outcome) => {
                s.app_sound = match outcome {
                    Outcome::NotHeard => "not_heard",
                    Outcome::Filtered => "filtered",
                };
                write_meta(&s, &error);
                crate::diag::log(
                    crate::diag::Area::Record,
                    format!("app sound {} ({:.1}s)", s.app_sound, started.elapsed().as_secs_f32()),
                );
            }
            Err(e) => {
                crate::diag::problem(crate::diag::Area::Record, format!("app sound filter failed: {e}"));
                report_error(
                    &error,
                    format!("couldn't remove the app's own sound from the last recording: {e}"),
                );
            }
        }
        busy.fetch_sub(1, Ordering::Relaxed);
    });
    match spawned {
        Ok(filter) => Some(filter),
        Err(_) => {
            filtering.fetch_sub(1, Ordering::Relaxed);
            None
        }
    }
}

/// Format one raw MIDI message as a JSON object line, or `None` for messages we
/// don't log (anything that isn't a note on/off or control change). Velocity and
/// controller value are preserved so the offline pipeline has full ground truth,
/// including CC64 sustain pedal.
fn midi_json_line(t: f64, bytes: &[u8]) -> Option<String> {
    if bytes.len() < 3 {
        return None;
    }
    let status = bytes[0] & 0xF0;
    let channel = bytes[0] & 0x0F;
    let d1 = bytes[1];
    let d2 = bytes[2];
    match status {
        0x90 if d2 > 0 => Some(format!(
            "{{\"t\":{t:.6},\"type\":\"note_on\",\"note\":{d1},\"vel\":{d2},\"ch\":{channel}}}"
        )),
        // Note on with velocity 0 is, by convention, a note off.
        0x90 | 0x80 => Some(format!(
            "{{\"t\":{t:.6},\"type\":\"note_off\",\"note\":{d1},\"vel\":{d2},\"ch\":{channel}}}"
        )),
        // Control change — covers CC64 sustain, CC66 sostenuto, CC67 soft, etc.
        0xB0 => Some(format!(
            "{{\"t\":{t:.6},\"type\":\"cc\",\"ctrl\":{d1},\"val\":{d2},\"ch\":{channel}}}"
        )),
        _ => None,
    }
}

/// Minimal JSON string escaping for the one free-form field (device name).
fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Record with `feed`, close the session, and return (samples, error shown
    /// just before the session ended). Cleans up after itself.
    fn take(feed: impl Fn(&Recorder)) -> (Vec<f32>, String) {
        // One at a time: sessions are named by the millisecond they start in.
        static ONE_AT_A_TIME: Mutex<()> = Mutex::new(());
        let _guard = ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
        let r = Recorder::new();
        r.begin();
        feed(&r);
        let dir = PathBuf::from(r.session_dir());
        r.end();
        r.shutdown();
        let samples = wav_samples(&dir.join("audio.wav"));
        let _ = fs::remove_dir_all(&dir);
        (samples, r.error())
    }

    fn wav_samples(path: &std::path::Path) -> Vec<f32> {
        let wav = hound::WavReader::open(path).unwrap();
        wav.into_samples::<f32>().map(Result::unwrap).collect()
    }

    #[test]
    fn a_session_with_app_sound_is_filtered_before_shutdown_returns() {
        const RATE: u32 = 8_000;
        let notes: Vec<_> = (0..16).map(|k| (k as f64 * 0.5, 0.4, 50 + k * 2)).collect();
        let played = crate::synth::render(RATE as f32, 9.0, &notes, crate::synth::Channel::Peer);
        let heard: Vec<f32> = played.iter().map(|s| s * 0.5).collect();
        let r = Recorder::new();
        r.begin();
        let start = Instant::now();
        r.audio_format(RATE, 1, "A".into());
        r.push_app_sound(played, RATE, start);
        r.push_audio_at(heard.clone(), start + Duration::from_secs(9));
        let dir = PathBuf::from(r.session_dir());
        r.end();
        r.shutdown();
        assert!(!r.is_filtering());
        assert_eq!(r.error(), "");
        assert_eq!(wav_samples(&dir.join("audio_unfiltered.wav")), heard);
        let left = wav_samples(&dir.join("audio.wav"));
        let power = |v: &[f32]| v.iter().map(|s| s * s).sum::<f32>();
        assert!(power(&left) < power(&heard) / 50.0, "{} {}", power(&left), power(&heard));
        assert!(fs::read_to_string(dir.join("meta.json")).unwrap().contains(r#""app_sound": "filtered""#));
        assert!(!dir.join("app_sound.tmp").exists());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn audio_at_another_sample_rate_is_not_spliced_in() {
        let (samples, error) = take(|r| {
            r.audio_format(48_000, 1, "A".into());
            r.push_audio(vec![0.25; 4_800]);
            r.audio_format(16_000, 1, "B".into());
            r.push_audio(vec![0.5; 1_600]);
            // The first device returns (in stereo, which is down-mixed anyway).
            r.audio_format(48_000, 2, "A".into());
            r.push_audio(vec![0.75; 480]);
        });
        assert_eq!(samples.iter().filter(|&&s| s == 0.25).count(), 4_800);
        assert_eq!(samples.iter().filter(|&&s| s == 0.5).count(), 0);
        assert_eq!(samples.iter().filter(|&&s| s == 0.75).count(), 480);
        assert!(error.contains("16000 Hz"), "{error}");
    }

    #[test]
    fn a_reconnect_after_the_size_cap_keeps_the_recording() {
        let (samples, _) = take(|r| {
            r.audio_format(48_000, 1, "A".into());
            for _ in 0..11 {
                r.push_audio(vec![0.25; 10_000]);
            }
            r.audio_format(48_000, 1, "A".into());
            r.push_audio(vec![0.5; 10]);
        });
        assert_eq!(samples.len(), 100_000);
        assert!(samples.iter().all(|&s| s == 0.25));
    }
}
