//! USB / class-compliant MIDI input (midir, WinMM on Windows).
//!
//! This is the *preferred* input source: a connected digital piano emits exact
//! Note On / Note Off events, so there is no transcription, no model, and no
//! microphone bleed. The [`crate::input`] supervisor polls [`port_names`] to
//! discover devices (including hot-plugged ones) and calls [`connect_to`] to
//! attach to one, translating raw MIDI into the same [`NoteMsg`] values the
//! rest of the app speaks — routed into the *same* mpsc channel the audio
//! fallback uses, so the UI never knows the difference.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex, Once};

use midir::{Ignore, MidiInput, MidiInputConnection};

use crate::audio::EngineStatus;
use crate::note::NoteMsg;
use crate::record::Recorder;

/// Touch the MIDI system once from the main thread, before anything else does.
///
/// CoreMIDI delivers "a device was plugged in" to the run loop of whichever
/// thread used it first, and its device list only updates when that run loop
/// spins. The supervisor thread has no run loop, so with it going first a piano
/// plugged in after launch never showed up (and an unplugged one never went
/// away). The main thread's run loop is driven by the GUI. No-op elsewhere.
pub fn init_on_main_thread() {
    #[cfg(target_os = "macos")]
    let _ = port_names();
}

/// Whether a port is ALSA's built-in "Midi Through" loopback rather than an
/// instrument. It exists on practically every Linux machine and is listed
/// first, so without this it was always the port picked: a real piano was never
/// connected and the microphone fallback never started.
fn is_loopback(port_name: &str) -> bool {
    port_name.starts_with("Midi Through")
}

/// List the names of all currently-available MIDI input ports. Returns an empty
/// vec if the MIDI subsystem can't be initialised or no devices are present.
/// Cheap enough to call on a poll loop (it enumerates, it doesn't open a port).
pub fn port_names() -> Vec<String> {
    let midi_in = match MidiInput::new("open-piano-scan") {
        Ok(m) => m,
        Err(_) => return Vec::new(),
    };
    midi_in
        .ports()
        .iter()
        .filter_map(|p| midi_in.port_name(p).ok())
        .filter(|name| !is_loopback(name))
        .collect()
}

/// Connect to the MIDI input port whose name is `want_name` and start
/// forwarding note events into `note_tx` and sustain-pedal (CC64) levels into
/// `pedal_tx`. Only this backend ever gets a `pedal_tx` — the mic path has no
/// pedal signal, which is what makes the pedal feature structurally MIDI-only
/// (see `input::start`).
///
/// On success returns the live connection — the caller **must keep it alive**
/// (dropping it closes the port, exactly like dropping a cpal stream). Fails if
/// the named port has gone away in the race between scanning and connecting, or
/// the MIDI stack errors.
///
/// Bumps `epoch` (the "backend switched, release every held key" signal, see
/// `input::InputEngine::switch_epoch`) exactly once if the connection comes up,
/// and always before the first event from it is delivered. A bump that came
/// later would wipe a note struck in between, and one made up front would
/// release the active backend's real notes when the attempt then fails.
pub fn connect_to(
    note_tx: Sender<NoteMsg>,
    status: &Arc<Mutex<EngineStatus>>,
    want_name: &str,
    recorder: Recorder,
    pedal_tx: Sender<u8>,
    epoch: &Arc<AtomicU64>,
) -> Result<MidiInputConnection<()>, Box<dyn std::error::Error>> {
    let mut midi_in = MidiInput::new("open-piano")?;
    // Ignore sysex/timing/active-sensing chatter. Note on/off *and* control
    // changes (incl. CC64 sustain pedal) still come through — `Ignore` never
    // filters those — which the recorder needs for full ground-truth labels.
    midi_in.ignore(Ignore::All);

    // Find the port matching the requested name (the device may have been
    // unplugged between the scan and now).
    let port = midi_in
        .ports()
        .into_iter()
        .find(|p| midi_in.port_name(p).ok().as_deref() == Some(want_name))
        .ok_or("MIDI port disappeared before connect")?;

    // Whoever gets there first (the first event, or this thread once `connect`
    // returns) does the bump, and the other waits for it to be done.
    let announced = Arc::new(Once::new());
    let announce = {
        let (announced, epoch) = (Arc::clone(&announced), Arc::clone(epoch));
        move || announced.call_once(|| _ = epoch.fetch_add(1, Ordering::Release))
    };
    let announce_from_callback = announce.clone();

    let conn = midi_in
        .connect(
            &port,
            "open-piano-in",
            move |_timestamp, message, _| {
                announce_from_callback();
                // Tee every message to the capture harness first (a no-op unless
                // a recording session is active). It logs velocity + CC64 pedal
                // straight from the raw bytes, independent of the UI path below.
                recorder.push_midi(message);
                if let Some(msg) = parse_midi(message) {
                    // UI gone -> ignore; nothing else to do from the MIDI callback.
                    let _ = note_tx.send(msg);
                    crate::wake::gui();
                }
                if let Some(level) = parse_pedal(message) {
                    let _ = pedal_tx.send(level);
                    crate::wake::gui();
                }
            },
            (),
        )
        // ConnectError isn't guaranteed to be a boxable std::error::Error
        // (it carries the MidiInput back), so render it via Display.
        .map_err(|e| format!("MIDI connect failed: {e}"))?;
    announce();

    if let Ok(mut s) = status.lock() {
        s.device = format!("MIDI: {want_name}");
        s.model = "Model: not used (direct MIDI input)".to_string();
    }

    Ok(conn)
}

/// Translate a raw MIDI channel-voice message into a [`NoteMsg`].
///
/// Handles the standard convention that a Note On with velocity 0 is really a
/// Note Off. Returns `None` for anything that isn't a note on/off (control
/// changes, pitch bend, running status fragments, etc.).
fn parse_midi(message: &[u8]) -> Option<NoteMsg> {
    if message.len() < 3 {
        return None;
    }
    let status = message[0] & 0xF0; // strip the channel nibble
    let note = message[1];
    let velocity = message[2];
    match status {
        0x90 if velocity > 0 => Some(NoteMsg::On(note, velocity)),
        0x90 => Some(NoteMsg::Off(note)), // note-on, velocity 0 == note-off
        0x80 => Some(NoteMsg::Off(note)),
        _ => None,
    }
}

/// The sustain-pedal (CC64) level from a raw MIDI message, if that's what the
/// message is. Deliberately a sibling of [`parse_midi`] that can never produce
/// a [`NoteMsg`]: pedal events travel their own channel end to end so they are
/// structurally unable to reach the roll's note path (and its idle-timer
/// reset — see `roll::Roll::pedal`).
fn parse_pedal(message: &[u8]) -> Option<u8> {
    if message.len() < 3 {
        return None;
    }
    // 0xB0 = control change (any channel); controller 64 = sustain pedal.
    (message[0] & 0xF0 == 0xB0 && message[1] == 64).then(|| message[2])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_the_alsa_loopback_is_skipped() {
        assert!(is_loopback("Midi Through:Midi Through Port-0 14:0"));
        assert!(!is_loopback("Digital Piano:Digital Piano MIDI 1 20:0"));
    }
}
