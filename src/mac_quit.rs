//! macOS "Quit" (Cmd+Q, the app menu, the Dock menu) with unsaved work.
//!
//! Quit doesn't go through the window: AppKit asks the application delegate
//! whether to terminate and then ends the process, so the window's close request,
//! which is where `main.rs` asks about an unsaved roll, never happens. winit's
//! delegate doesn't answer that question (which means "yes, go ahead"), so this
//! module adds the missing method to it: refuse while something would be lost,
//! and let the GUI run its normal close path instead.
//!
//! With nothing at stake the answer stays "go ahead", so the app never holds up a
//! logout or shutdown for no reason.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;

use eframe::egui;
use objc2::encode::{Encode, Encoding};
use objc2::rc::Retained;
use objc2::runtime::{AnyClass, AnyObject, Bool, Sel};
use objc2::{class, msg_send, msg_send_id, sel};

/// `NSApplicationTerminateReply`.
const TERMINATE_CANCEL: usize = 0;
const TERMINATE_NOW: usize = 1;

/// Whether quitting right now would lose something. Kept current by [`hold`].
static HOLD: AtomicBool = AtomicBool::new(false);
/// A quit was refused and the GUI hasn't picked it up yet.
static REQUESTED: AtomicBool = AtomicBool::new(false);
/// For waking the GUI when a quit is refused.
static GUI: OnceLock<egui::Context> = OnceLock::new();

/// Refuse to quit from now on (or stop refusing). Call every frame.
pub fn hold(hold: bool) {
    HOLD.store(hold, Ordering::Relaxed);
}

/// Whether a quit was refused since the last call: time to run the close path.
pub fn take_request() -> bool {
    REQUESTED.swap(false, Ordering::Relaxed)
}

extern "C" fn should_terminate(_this: &AnyObject, _cmd: Sel, app: &AnyObject) -> usize {
    if !HOLD.load(Ordering::Relaxed) {
        return TERMINATE_NOW;
    }
    REQUESTED.store(true, Ordering::Relaxed);
    // The question has to be seen: a Dock quit can come while the window is
    // minimized or behind another app, and a minimized window draws no frames.
    // SAFETY: standard NSApplication/NSWindow messages, on the main thread.
    unsafe {
        let windows: Retained<AnyObject> = msg_send_id![app, windows];
        let count: usize = msg_send![&windows, count];
        for i in 0..count {
            let window: Retained<AnyObject> = msg_send_id![&windows, objectAtIndex: i];
            let minimized: Bool = msg_send![&window, isMiniaturized];
            if minimized.as_bool() {
                let () = msg_send![&window, deminiaturize: app];
            }
        }
        let () = msg_send![app, activateIgnoringOtherApps: Bool::YES];
    }
    if let Some(gui) = GUI.get() {
        gui.request_repaint();
    }
    TERMINATE_CANCEL
}

/// Hook into the running application. Call once on the main thread, after the
/// event loop has set its delegate (any time from app creation on).
pub fn install(gui: &egui::Context) {
    if GUI.set(gui.clone()).is_err() {
        return;
    }
    // SAFETY: runs on the main thread; `should_terminate` has the signature the
    // type encoding below declares, as `applicationShouldTerminate:` requires.
    let added = unsafe {
        let app: Retained<AnyObject> = msg_send_id![class!(NSApplication), sharedApplication];
        let delegate: Option<Retained<AnyObject>> = msg_send_id![&app, delegate];
        delegate.is_some_and(|delegate| {
            let class: *const AnyClass = delegate.class();
            let types = std::ffi::CString::new(format!(
                "{}{}{}{}",
                usize::ENCODING,
                Encoding::Object,
                Encoding::Sel,
                Encoding::Object
            ))
            .expect("type encodings contain no NUL");
            type Method = extern "C" fn(&AnyObject, Sel, &AnyObject) -> usize;
            let added = objc2::ffi::class_addMethod(
                class.cast_mut().cast(),
                sel!(applicationShouldTerminate:).as_ptr(),
                Some(std::mem::transmute::<Method, unsafe extern "C" fn()>(should_terminate)),
                types.as_ptr(),
            );
            // AppKit notes which methods a delegate has when it is set, so set it
            // again now that there is one more.
            let () = msg_send![&app, setDelegate: &*delegate];
            Bool::from_raw(added).as_bool()
        })
    };
    if !added {
        crate::diag::log(
            crate::diag::Area::Ui,
            "couldn't hook the macOS Quit command; it won't ask about unsaved rolls",
        );
    }
}
