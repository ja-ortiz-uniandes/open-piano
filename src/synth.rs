//! A tiny built-in polyphonic synth so the **on-screen keyboard makes sound**.
//!
//! open-piano is otherwise a pure *visualizer* — notes come from a real MIDI
//! piano or the microphone, both of which already produce their own sound. The
//! only notes with no acoustic source are the ones you click on screen and the
//! ones the peer plays, so those are what we synthesize here (see `main.rs`).
//!
//! Design mirrors the capture side (`audio.rs`): cpal owns a realtime callback
//! that must stay cheap and lock-free, so the GUI thread only *sends commands*
//! (note on/off) down an mpsc channel and the audio callback drains them and
//! renders. The cpal `Stream` is `!Send` on WASAPI, so it lives for the whole
//! program on its own thread, which just parks until `stop` is set.
//!
//! The voice is a small additive tone — four harmonics under a fast-attack,
//! exponentially-decaying envelope — which reads as a plucky, piano-ish keyboard
//! without any sample assets to bundle.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use cpal::traits::{DeviceTrait, HostTrait, StreamTrait};
use cpal::SampleFormat;

use crate::audio::SharedF32;
use crate::record::Recorder;

/// Maximum simultaneous notes. A two-hand chord plus the peer is well under this;
/// extra note-ons steal the quietest voice.
const MAX_VOICES: usize = 24;

/// Master output gain. Low enough that a fistful of voices won't clip after the
/// per-frame soft limiter.
const MASTER_GAIN: f32 = 0.22;

/// Relative amplitudes of harmonics 1..4. Falling off quickly keeps the tone
/// warm rather than buzzy.
const HARMONICS: [f32; 4] = [1.0, 0.45, 0.22, 0.12];

/// Which source a synthesized note belongs to. Notes carry their channel so
/// the audio callback can scale (or silence) each source independently — the
/// keys *you* click on screen, the ones the *peer* plays, and the notes a
/// loaded MIDI file plays back (see playback.rs).
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Channel {
    /// Notes from this player's on-screen (mouse) keyboard.
    Local = 0,
    /// Notes received from the remote peer.
    Peer = 1,
    /// Notes auto-played from a loaded MIDI file. The playback engine drives
    /// `Synth::note_on/off` directly; main.rs keeps the mic from hearing them as
    /// playing by following what the engine sounds (`track_playback_echo`).
    Playback = 2,
    /// The metronome click (see `Synth::tick`). A player mutes their own click
    /// by setting this channel's gain to 0 — purely local, so it never affects
    /// the peer's click.
    Metronome = 3,
}

/// Number of distinct channels; sizes the per-channel gain table (and main.rs's
/// `echo_held`, so it can never be indexed out of range by a `Channel`).
pub const CHANNELS: usize = 4;

/// Each channel's output gain (0.0 = silent, 1.0 = full), indexed by
/// `Channel as usize`. Shared state rather than a command, because it has to
/// outlive the output stream: a stream rebuilt after a device change starts from
/// these, where a one-off command would be lost with the old stream and leave
/// every channel unmuted at full volume.
type Gains = [SharedF32; CHANNELS];

/// A command from the GUI thread to the audio callback.
enum Cmd {
    On(u8, Channel),
    Off(u8, Channel),
    /// Fire a one-shot metronome click at `freq_hz` (the per-beat pitch table
    /// lookup lives in `main.rs`); `accent` (the downbeat) is louder regardless
    /// of pitch, and `volume` (0..1) is the per-beat level from the same table.
    /// Routed through `Channel::Metronome`.
    Tick(f32, bool, f32),
}

/// Where a voice is in its amplitude envelope.
#[derive(Clone, Copy, PartialEq)]
enum Stage {
    Attack,  // ramping up to full
    Decay,   // ringing down while held (piano-like)
    Release, // faster fade after note-off
    Idle,    // free slot
}

/// One synthesizer voice: a single note's phase and envelope state.
#[derive(Clone, Copy)]
struct Voice {
    midi: u8,
    channel: Channel, // which source plays this note (for per-channel gain)
    phase: f32,       // fundamental phase, 0..1
    inc: f32,         // phase advance per sample = freq / sample_rate
    env: f32,         // current envelope amplitude, 0..1
    stage: Stage,
    /// Monotonic trigger order, so voice-stealing can break envelope ties by
    /// age and prefer sacrificing the *oldest* over the newest (R40).
    age: u64,
}

impl Voice {
    const IDLE: Voice = Voice {
        midi: 0,
        channel: Channel::Local,
        phase: 0.0,
        inc: 0.0,
        env: 0.0,
        stage: Stage::Idle,
        age: 0,
    };
}

impl Stage {
    /// How willing we are to steal a voice in this stage for a new note-on —
    /// lower steals first. A `Release` voice is already fading toward silence
    /// (least missed); a `Decay` voice is ringing down while held; an `Attack`
    /// voice was just struck, so stealing it drops the newest note — the R40
    /// bug when every fresh voice sits at env 0.0 and reads as "quietest".
    fn steal_priority(self) -> u8 {
        match self {
            Stage::Idle => 0,
            Stage::Release => 1,
            Stage::Decay => 2,
            Stage::Attack => 3,
        }
    }
}

/// Per-sample envelope coefficients, precomputed from the device sample rate.
struct EnvParams {
    attack_inc: f32,   // added per sample during attack
    decay_mult: f32,   // multiplied per sample while held (slow ring-down)
    release_mult: f32, // multiplied per sample after note-off (fast fade)
}

impl EnvParams {
    fn new(sample_rate: f32) -> Self {
        // Time constants in seconds → per-sample multipliers via exp(-1/(τ·sr)).
        EnvParams {
            attack_inc: 1.0 / (0.004 * sample_rate),
            decay_mult: (-1.0 / (2.0 * sample_rate)).exp(),
            release_mult: (-1.0 / (0.18 * sample_rate)).exp(),
        }
    }
}

/// The full set of voices, owned by the audio callback.
struct SynthState {
    voices: [Voice; MAX_VOICES],
    sample_rate: f32,
    /// Per-channel output gain (indexed by `Channel as usize`), ramped toward
    /// `gain_target` per sample so a mute/unmute fades instead of popping.
    gain: [f32; CHANNELS],
    /// Where each channel's gain is heading; refreshed from the shared [`Gains`]
    /// every block, the per-sample slew in `next_sample` chases it.
    gain_target: [f32; CHANNELS],
    /// Per-sample gain-slew coefficient (~5 ms), precomputed from the rate.
    gain_slew: f32,
    /// Metronome click: a short percussive sine blip, separate from the
    /// harmonic voices. Only one sounds at a time (a new tick retriggers it).
    click_env: f32,   // current amplitude, 0..1 (0 = silent)
    click_phase: f32, // 0..1
    click_inc: f32,   // phase advance per sample = click freq / sample_rate
    click_decay: f32, // per-sample env multiplier (fast, ~30 ms tail)
    click_amp: f32,   // peak amplitude of the current click (accent = louder)
    /// Monotonic counter stamped onto each triggered voice for age-based steal
    /// tie-breaking (R40).
    next_age: u64,
}

impl SynthState {
    fn new(sample_rate: f32, gains: &Gains) -> Self {
        let gain = gains.each_ref().map(SharedF32::get);
        SynthState {
            voices: [Voice::IDLE; MAX_VOICES],
            sample_rate,
            gain,
            gain_target: gain,
            // ~5 ms ramp: fast enough to feel instant, slow enough to erase the
            // step discontinuity (click) an instant gain change would make.
            gain_slew: 1.0 - (-1.0 / (0.005 * sample_rate)).exp(),
            click_env: 0.0,
            click_phase: 0.0,
            click_inc: 0.0,
            // ~12 ms time constant → the blip decays to near-silence in ~30 ms,
            // a tight percussive tick rather than a lingering beep.
            click_decay: (-1.0 / (0.012 * sample_rate)).exp(),
            click_amp: 0.0,
            next_age: 0,
        }
    }

    /// Fire a one-shot metronome click at `freq_hz` (the per-beat pitch table is
    /// `main.rs`'s job — this just renders whatever pitch it's given). Accent
    /// (the downbeat) is louder regardless of pitch, so the bar's first beat
    /// stands out even if its configured pitch happens to match another beat's.
    /// `volume` (0..1, the per-beat level table) scales on top of that.
    fn trigger_click(&mut self, freq_hz: f32, accent: bool, volume: f32) {
        self.click_inc = freq_hz / self.sample_rate;
        self.click_phase = 0.0;
        self.click_env = 1.0;
        self.click_amp = (if accent { 1.1 } else { 0.75 }) * volume.clamp(0.0, 1.0);
    }

    /// Start (or retrigger) the given note on a channel: reuse a voice already on
    /// this note+channel, else take a free slot, else steal the quietest voice.
    fn note_on(&mut self, midi: u8, channel: Channel) {
        let freq = 440.0 * 2f32.powf((midi as f32 - 69.0) / 12.0);
        let inc = freq / self.sample_rate;
        self.next_age += 1;
        let age = self.next_age;

        // Retrigger of a voice already on this note+channel: re-enter Attack but
        // *keep* its phase and current envelope. Resetting them to 0 (as a fresh
        // start does) mid-ring is an amplitude+phase discontinuity — an audible
        // click on fast repeats.
        if let Some(slot) = self
            .voices
            .iter()
            .position(|v| v.stage != Stage::Idle && v.midi == midi && v.channel == channel)
        {
            self.voices[slot].inc = inc;
            self.voices[slot].stage = Stage::Attack;
            self.voices[slot].age = age; // freshly played → not a steal candidate
            return;
        }

        // Else a free slot, else steal a voice — preferring one already fading
        // (Release), then ringing down (Decay), and only an Attack voice last;
        // within a stage, the quietest, breaking envelope ties by oldest age.
        // The old "lowest env wins" rule stole a just-struck voice (env 0.0), so
        // a big chord arriving in one drain cannibalized itself (R40).
        let slot = self
            .voices
            .iter()
            .position(|v| v.stage == Stage::Idle)
            .unwrap_or_else(|| {
                let mut best = 0;
                for i in 1..self.voices.len() {
                    let v = &self.voices[i];
                    let b = &self.voices[best];
                    let key_v = (v.stage.steal_priority(), v.env, v.age);
                    let key_b = (b.stage.steal_priority(), b.env, b.age);
                    // Compare (priority asc, env asc, age asc): steal the
                    // easiest-to-lose, quietest, oldest voice.
                    if key_v.0 < key_b.0
                        || (key_v.0 == key_b.0
                            && (key_v.1 < key_b.1
                                || (key_v.1 == key_b.1 && key_v.2 < key_b.2)))
                    {
                        best = i;
                    }
                }
                best
            });

        self.voices[slot] = Voice {
            midi,
            channel,
            phase: 0.0,
            inc,
            env: 0.0,
            stage: Stage::Attack,
            age,
        };
    }

    /// Release every still-sounding voice on the given note+channel. Scoping by
    /// channel means a note-off from one player doesn't cut the other player's
    /// voice when both happen to be holding the same key.
    fn note_off(&mut self, midi: u8, channel: Channel) {
        for v in self.voices.iter_mut() {
            if v.midi == midi
                && v.channel == channel
                && matches!(v.stage, Stage::Attack | Stage::Decay)
            {
                v.stage = Stage::Release;
            }
        }
    }

    /// Advance all voices one sample and return the mixed mono output.
    fn next_sample(&mut self, env: &EnvParams) -> f32 {
        // Chase each channel's gain target (mute/unmute fades, no click).
        for c in 0..CHANNELS {
            self.gain[c] += (self.gain_target[c] - self.gain[c]) * self.gain_slew;
        }

        let amp_sum: f32 = HARMONICS.iter().sum();
        let mut mix = 0.0;
        for v in self.voices.iter_mut() {
            match v.stage {
                Stage::Idle => continue,
                Stage::Attack => {
                    v.env += env.attack_inc;
                    if v.env >= 1.0 {
                        v.env = 1.0;
                        v.stage = Stage::Decay;
                    }
                }
                // Ring down while held — but floor to Idle once inaudible, so a
                // long-held (or off-dropped) voice can't sit forever doing
                // denormal multiplies + 4 sin() calls per sample for nothing.
                Stage::Decay => {
                    v.env *= env.decay_mult;
                    if v.env < 0.0008 {
                        v.stage = Stage::Idle;
                        continue;
                    }
                }
                Stage::Release => {
                    v.env *= env.release_mult;
                    if v.env < 0.0008 {
                        v.stage = Stage::Idle;
                        continue;
                    }
                }
            }

            // Additive waveform: sum the harmonics, normalized to unit peak-ish,
            // then scaled by this channel's gain (mute = 0).
            let mut s = 0.0;
            for (k, a) in HARMONICS.iter().enumerate() {
                let h = (k + 1) as f32;
                s += a * (std::f32::consts::TAU * v.phase * h).sin();
            }
            mix += (s / amp_sum) * v.env * self.gain[v.channel as usize];

            v.phase += v.inc;
            if v.phase >= 1.0 {
                v.phase -= 1.0;
            }
        }

        // Metronome click: one percussive sine blip, scaled by its own channel
        // gain (0 = this player muted their click locally).
        if self.click_env > 0.0008 {
            let s = (std::f32::consts::TAU * self.click_phase).sin();
            mix += s * self.click_env * self.click_amp * self.gain[Channel::Metronome as usize];
            self.click_phase += self.click_inc;
            if self.click_phase >= 1.0 {
                self.click_phase -= 1.0;
            }
            self.click_env *= self.click_decay;
        } else {
            self.click_env = 0.0;
        }

        // Soft-knee limiter: tanh rounds off dense-mix peaks instead of the old
        // hard `.clamp`, which flat-topped (audibly distorted) anything over
        // full-scale. Near-linear for the quiet majority of the signal.
        (mix * MASTER_GAIN).tanh()
    }
}

/// A running synth. Drop or `stop()` to tear down the output stream. Cloning the
/// command sender is cheap, so triggering from the GUI thread never blocks.
pub struct Synth {
    cmd_tx: Sender<Cmd>,
    gains: Gains,
    stop: Arc<AtomicBool>,
    join: Option<thread::JoinHandle<()>>,
}

impl Synth {
    /// Open the default output device and start the audio thread. On failure
    /// (no output device, unsupported format) it logs and returns a handle whose
    /// `note_on`/`note_off` are silently no-ops — the app still runs, just mute.
    /// While `recorder` is recording, it gets a copy of everything played.
    pub fn start(recorder: Recorder) -> Synth {
        let (cmd_tx, cmd_rx) = mpsc::channel::<Cmd>();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_for_thread = Arc::clone(&stop);
        let gains = full_gains();
        let gains_for_thread = gains.clone();

        let join = thread::Builder::new()
            .name("synth-output".into())
            .spawn(move || {
                if let Err(e) = output_loop(cmd_rx, gains_for_thread, recorder, stop_for_thread) {
                    crate::diag::log(crate::diag::Area::Audio, format!("synth disabled: {e}"));
                }
            })
            .expect("failed to spawn synth thread");

        Synth {
            cmd_tx,
            gains,
            stop,
            join: Some(join),
        }
    }

    /// A synth whose commands go nowhere — for unit tests that need a
    /// `&Synth` without opening a real audio device.
    #[cfg(test)]
    pub fn disconnected() -> Synth {
        let (cmd_tx, _) = mpsc::channel::<Cmd>();
        Synth { cmd_tx, gains: full_gains(), stop: Arc::new(AtomicBool::new(false)), join: None }
    }

    /// Begin sounding `midi` (MIDI note number) on `channel`.
    pub fn note_on(&self, midi: u8, channel: Channel) {
        let _ = self.cmd_tx.send(Cmd::On(midi, channel));
    }

    /// Stop sounding `midi` on `channel`.
    pub fn note_off(&self, midi: u8, channel: Channel) {
        let _ = self.cmd_tx.send(Cmd::Off(midi, channel));
    }

    /// Set a channel's output gain (0.0 = silent, 1.0 = full). Takes effect on
    /// the next audio block, fading notes already sounding on that channel.
    pub fn set_gain(&self, channel: Channel, gain: f32) {
        self.gains[channel as usize].set(gain);
    }

    /// Fire a one-shot metronome click at `freq_hz` on [`Channel::Metronome`].
    /// `accent` marks the downbeat (louder, regardless of pitch); `volume`
    /// (0..1) is that beat's level. Cheap and lock-free like the rest; the
    /// per-beat pitch/volume tables live in `main.rs`.
    pub fn tick(&self, freq_hz: f32, accent: bool, volume: f32) {
        let _ = self.cmd_tx.send(Cmd::Tick(freq_hz, accent, volume));
    }

    /// Stop the audio thread and wait for it to wind down. Redundant with
    /// [`Drop`] (dropping the handle tears the stream down the same way), kept
    /// for an explicit, eager shutdown before process exit.
    #[allow(dead_code)]
    pub fn stop(self) {
        // `self` drops here → `Drop` signals + joins the thread.
    }
}

impl Drop for Synth {
    /// Tear down the output stream/thread when the handle goes away, so a
    /// dropped `Synth` never leaks its cpal stream and output thread.
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(j) = self.join.take() {
            let _ = j.join();
        }
    }
}

fn full_gains() -> Gains {
    std::array::from_fn(|_| SharedF32::new(1.0))
}

/// Supervise the output stream: build it, run it, and — mirroring the capture
/// side (`audio.rs`) — rebuild it if the device dies (headphones unplugged,
/// Bluetooth drop, default-device switch) instead of parking a corpse until
/// process exit and leaving the app permanently silent (R16). Returns only when
/// `stop` is set or the format is unsupported (no point retrying that).
///
/// The command `Receiver` is shared through an `Arc<Mutex<…>>` so it survives a
/// rebuild while the [`Synth`] handle's `Sender` stays valid. The audio callback
/// only ever `try_lock`s it — uncontended in steady state (the supervisor never
/// holds it while a stream runs), so the realtime path stays effectively
/// lock-free; a failed try-lock (only possible mid-rebuild, when no stream is
/// running anyway) simply skips draining that block.
fn output_loop(
    cmd_rx: Receiver<Cmd>,
    gains: Gains,
    recorder: Recorder,
    stop: Arc<AtomicBool>,
) -> Result<(), Box<dyn std::error::Error>> {
    let cmd_rx = Arc::new(Mutex::new(cmd_rx));
    loop {
        if stop.load(Ordering::Relaxed) {
            return Ok(());
        }
        match run_output_stream(&cmd_rx, &gains, &recorder, &stop) {
            // Clean stop.
            Ok(()) => return Ok(()),
            // Unsupported format never gets better on retry — give up (mute).
            Err(OutputError::Fatal(e)) => return Err(e),
            // Device/build/transient failure: back off briefly, then rebuild.
            Err(OutputError::Rebuildable(e)) => {
                crate::diag::log(crate::diag::Area::Audio, format!("output stream failed: {e}; rebuilding"));
                for _ in 0..10 {
                    if stop.load(Ordering::Relaxed) {
                        return Ok(());
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            }
        }
    }
}

/// Outcome of one output-stream attempt.
enum OutputError {
    /// Retrying could help (device gone, build failed, stream errored).
    Rebuildable(Box<dyn std::error::Error>),
    /// Retrying can't help (unsupported sample format) — stay mute.
    Fatal(Box<dyn std::error::Error>),
}

/// Build and run one output stream until `stop` is set (→ `Ok`) or the device
/// errors (→ `Err(Rebuildable)`, so [`output_loop`] rebuilds). A fresh
/// `SynthState` per attempt means a device switch silences any in-flight voices
/// cleanly; the next note-on re-triggers them.
fn run_output_stream(
    cmd_rx: &Arc<Mutex<Receiver<Cmd>>>,
    gains: &Gains,
    recorder: &Recorder,
    stop: &Arc<AtomicBool>,
) -> Result<(), OutputError> {
    // WASAPI on Windows; default host elsewhere (keeps it compiling on dev macs).
    #[cfg(target_os = "windows")]
    let host = cpal::host_from_id(cpal::HostId::Wasapi)
        .map_err(|e| OutputError::Rebuildable(e.into()))?;
    #[cfg(not(target_os = "windows"))]
    let host = cpal::default_host();

    let device = host
        .default_output_device()
        .ok_or_else(|| OutputError::Rebuildable("no default output device (speakers) found".into()))?;
    let config = device
        .default_output_config()
        .map_err(|e| OutputError::Rebuildable(e.into()))?;
    let sample_rate = config.sample_rate().0 as f32;
    let channels = config.channels() as usize;
    let sample_format = config.sample_format();
    let cfg = config.config();

    let mut state = SynthState::new(sample_rate, gains);
    let gains = gains.clone();
    let recorder = recorder.clone();
    let env = EnvParams::new(sample_rate);
    // Failure flag set by the cpal error callback and observed by the park loop
    // below, so a mid-session device error triggers a rebuild (R16).
    let failed = Arc::new(AtomicBool::new(false));
    let err_failed = Arc::clone(&failed);
    // cpal's stream-error callback: fires once when the device dies, not per
    // buffer — the documented exception to the realtime-logging rule.
    let err_fn = move |e| {
        crate::diag::log_from_realtime_callback(crate::diag::Area::Audio, format!("output stream error: {e}"));
        err_failed.store(true, Ordering::Relaxed);
    };

    // Drain queued note on/off commands, then render the block. Shared by every
    // sample format; the closures below only differ in how they write a sample.
    // `rx` is cloned per match arm (only one arm ever runs, so the repeated move
    // is fine) and `try_lock`ed to stay off the realtime lock (see `output_loop`).
    let rx = Arc::clone(cmd_rx);
    macro_rules! fill {
        ($data:expr, $info:expr, $channels:expr, $write:expr) => {{
            let called = Instant::now();
            if let Ok(rxg) = rx.try_lock() {
                while let Ok(cmd) = rxg.try_recv() {
                    match cmd {
                        Cmd::On(m, ch) => state.note_on(m, ch),
                        Cmd::Off(m, ch) => state.note_off(m, ch),
                        Cmd::Tick(freq_hz, accent, volume) => {
                            state.trigger_click(freq_hz, accent, volume)
                        }
                    }
                }
            }
            state.gain_target = gains.each_ref().map(SharedF32::get);
            let recording = recorder.is_recording();
            let mut copy = Vec::with_capacity(if recording { $data.len() / $channels } else { 0 });
            for frame in $data.chunks_mut($channels) {
                let s = state.next_sample(&env);
                if recording {
                    copy.push(s);
                }
                for slot in frame.iter_mut() {
                    *slot = $write(s);
                }
            }
            if recording {
                let stamp = $info.timestamp();
                let ahead = stamp.playback.duration_since(&stamp.callback).unwrap_or_default();
                recorder.push_app_sound(copy, sample_rate as u32, called + ahead);
            }
        }};
    }

    let build = match sample_format {
        SampleFormat::F32 => device.build_output_stream(
            &cfg,
            move |data: &mut [f32], info: &cpal::OutputCallbackInfo| fill!(data, info, channels, |s: f32| s),
            err_fn,
            None,
        ),
        SampleFormat::I16 => device.build_output_stream(
            &cfg,
            move |data: &mut [i16], info: &cpal::OutputCallbackInfo| fill!(data, info, channels, |s: f32| (s * i16::MAX as f32) as i16),
            err_fn,
            None,
        ),
        SampleFormat::U16 => device.build_output_stream(
            &cfg,
            move |data: &mut [u16], info: &cpal::OutputCallbackInfo| {
                fill!(data, info, channels, |s: f32| {
                    ((s * 0.5 + 0.5) * u16::MAX as f32) as u16
                })
            },
            err_fn,
            None,
        ),
        other => {
            return Err(OutputError::Fatal(
                format!("unsupported output sample format: {other:?}").into(),
            ))
        }
    };
    let stream = build.map_err(|e| OutputError::Rebuildable(e.into()))?;

    stream.play().map_err(|e| OutputError::Rebuildable(e.into()))?;
    while !stop.load(Ordering::Relaxed) {
        if failed.load(Ordering::Relaxed) {
            return Err(OutputError::Rebuildable("output device error".into()));
        }
        thread::sleep(Duration::from_millis(100));
    }
    Ok(())
}

/// What the synth plays for `notes` (start, length, note), for tests.
#[cfg(test)]
pub fn render(sample_rate: f32, secs: f64, notes: &[(f64, f64, u8)], channel: Channel) -> Vec<f32> {
    let mut state = SynthState::new(sample_rate, &full_gains());
    let env = EnvParams::new(sample_rate);
    let at = |t: f64| (t * sample_rate as f64) as usize;
    let mut events: Vec<(usize, bool, u8)> = notes
        .iter()
        .flat_map(|&(start, length, note)| [(at(start), true, note), (at(start + length), false, note)])
        .collect();
    events.sort_unstable();
    let mut events = events.into_iter().peekable();
    (0..at(secs))
        .map(|i| {
            while let Some((_, on, note)) = events.next_if(|e| e.0 <= i) {
                if on {
                    state.note_on(note, channel);
                } else {
                    state.note_off(note, channel);
                }
            }
            state.next_sample(&env)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_rebuilt_stream_keeps_mutes_and_volumes() {
        let synth = Synth::disconnected();
        synth.set_gain(Channel::Peer, 0.0);
        synth.set_gain(Channel::Playback, 0.4);
        // What every new output stream starts from.
        let state = SynthState::new(48_000.0, &synth.gains);
        assert_eq!(state.gain, [1.0, 0.0, 0.4, 1.0]);
        assert_eq!(state.gain_target, state.gain);
    }
}
