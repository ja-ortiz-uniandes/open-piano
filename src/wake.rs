//! Lets background threads wake the GUI.
//!
//! When nothing on screen moves, the GUI only redraws a few times a second (see
//! the end of `PianoApp::update`). A note can't wait for that: it is drawn, sent to
//! the peer and scored by the GUI thread, so whoever puts one in a channel for the
//! GUI calls [`gui`] right after.

use std::sync::OnceLock;

use eframe::egui;

static GUI: OnceLock<egui::Context> = OnceLock::new();

/// Name the GUI to wake. Called once at startup.
pub fn install(ctx: &egui::Context) {
    let _ = GUI.set(ctx.clone());
}

/// Have the GUI run a frame now. Cheap, and does nothing before [`install`].
pub fn gui() {
    if let Some(ctx) = GUI.get() {
        // Not `request_repaint`, which always runs a second frame after this one.
        ctx.request_repaint_after(std::time::Duration::from_nanos(1));
    }
}
