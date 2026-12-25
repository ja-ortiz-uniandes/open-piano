//! Help ▸ Send feedback: the player tells us in their own words what is wrong.
//!
//! Unlike the automatic problem reports (`report.rs`) nothing here depends on the
//! notice about those: pressing Send is the permission. Every part is optional, and
//! the window shows what goes along, above all the screenshot, which can have names,
//! song titles or an invite code in it. It is of this window only, never the screen.
//!
//! A message is one line of JSON followed by the screenshot as a PNG. It is written to
//! a file first and deleted once delivered, so nothing is lost without a connection:
//! [`send_waiting`] tries again at the next launch. It carries an id, by which the
//! service (`report-server/`) recognises one it already has.

use std::fs;
use std::hash::{BuildHasher, Hasher};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use eframe::egui;
use serde::Serialize;

use crate::diag::{self, Area};
use crate::report;

/// Messages that may wait for a connection.
const MAX_WAITING: usize = 20;
/// Longest side of a screenshot, in pixels. Enough to read everything on it.
const MAX_SIDE: usize = 2560;
/// Largest screenshot the service takes, with some room to spare.
const MAX_PNG_BYTES: usize = 1_400_000;
/// Lets a menu or tooltip disappear before the screenshot.
const BEFORE_CAPTURE: Duration = Duration::from_millis(150);
/// The window opens without a screenshot if there is none by then.
const CAPTURE_TIMEOUT: Duration = Duration::from_secs(1);

/// What is sent. Parts the player left out are missing.
#[derive(Serialize, Default)]
struct Message {
    id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    description: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    contact: Option<String>,
    #[serde(flatten)]
    system: Option<System>,
    #[serde(skip_serializing_if = "Option::is_none")]
    connection: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    log: Option<String>,
}

/// What the rest of the app knows that can go along.
pub struct About {
    /// Performance level and input, in words.
    pub setup: String,
    /// The connection to the other player (see `link.rs`), if there was one.
    pub connection: Option<String>,
}

#[derive(Serialize)]
struct System {
    version: &'static str,
    system: String,
    /// Performance level and input, in words.
    setup: String,
}

impl Message {
    fn is_empty(&self) -> bool {
        self.description.is_none()
            && self.contact.is_none()
            && self.system.is_none()
            && self.connection.is_none()
            && self.log.is_none()
    }

    fn pack(&self, screenshot: Option<&egui::ColorImage>) -> Vec<u8> {
        let mut body = serde_json::to_vec(self).unwrap_or_default();
        body.push(b'\n');
        body.extend(screenshot.and_then(png).unwrap_or_default());
        body
    }
}

#[derive(Clone, PartialEq, Debug)]
enum Status {
    Writing,
    Sending,
    Sent,
    /// No connection: goes out at the next launch.
    Waiting,
    Failed(String),
}

enum Stage {
    Closed,
    /// The player asked for the window.
    Asked(Instant),
    Capturing(Instant),
    Open,
}

struct Screenshot {
    image: Arc<egui::ColorImage>,
    texture: egui::TextureHandle,
}

pub struct Feedback {
    stage: Stage,
    description: String,
    contact: String,
    with_system: bool,
    with_connection: bool,
    with_log: bool,
    with_screenshot: bool,
    screenshot: Option<Screenshot>,
    enlarged: bool,
    status: Arc<Mutex<Status>>,
}

impl Feedback {
    pub fn new() -> Feedback {
        Feedback {
            stage: Stage::Closed,
            description: String::new(),
            contact: String::new(),
            with_system: true,
            with_connection: true,
            with_log: true,
            with_screenshot: false,
            screenshot: None,
            enlarged: false,
            status: Arc::new(Mutex::new(Status::Writing)),
        }
    }

    /// Open the window, once there is a screenshot of the app without it.
    pub fn open(&mut self) {
        if !matches!(self.stage, Stage::Closed) {
            return;
        }
        self.stage = Stage::Asked(Instant::now());
        // A new picture has to be agreed to again.
        self.with_screenshot = false;
        self.screenshot = None;
        self.enlarged = false;
        if self.status() != Status::Sending {
            self.set_status(Status::Writing);
        }
    }

    fn status(&self) -> Status {
        self.status.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }

    fn set_status(&self, status: Status) {
        *self.status.lock().unwrap_or_else(|e| e.into_inner()) = status;
    }

    fn capture(&mut self, ctx: &egui::Context) {
        match self.stage {
            Stage::Closed | Stage::Open => return,
            Stage::Asked(since) if since.elapsed() >= BEFORE_CAPTURE => {
                ctx.send_viewport_cmd(egui::ViewportCommand::Screenshot);
                self.stage = Stage::Capturing(Instant::now());
            }
            Stage::Asked(_) => {}
            Stage::Capturing(since) => {
                let image = ctx.input(|i| {
                    i.events.iter().find_map(|e| match e {
                        egui::Event::Screenshot { image, .. } => Some(shrink(image, MAX_SIDE)),
                        _ => None,
                    })
                });
                if let Some(image) = image {
                    let image = Arc::new(image);
                    let texture =
                        ctx.load_texture("feedback_screenshot", image.clone(), egui::TextureOptions::LINEAR);
                    self.screenshot = Some(Screenshot { image, texture });
                    self.stage = Stage::Open;
                } else if since.elapsed() > CAPTURE_TIMEOUT {
                    self.stage = Stage::Open;
                }
            }
        }
        ctx.request_repaint();
    }

    /// Call every frame.
    pub fn show(&mut self, ctx: &egui::Context, about: &About) {
        self.capture(ctx);
        if !matches!(self.stage, Stage::Open) {
            return;
        }
        let mut open = true;
        egui::Window::new("Send feedback")
            .open(&mut open)
            .collapsible(false)
            .resizable(false)
            .default_pos(ctx.screen_rect().center() - egui::vec2(230.0, 220.0))
            .show(ctx, |ui| {
                ui.set_width(440.0);
                match self.status() {
                    Status::Sent => {
                        ui.label("Sent. Thank you!");
                    }
                    Status::Waiting => {
                        ui.label("There is no connection right now. It will be sent the next time you open the app.");
                    }
                    status => {
                        let max_h = (ctx.screen_rect().height() - 170.0).max(60.0);
                        egui::ScrollArea::vertical().max_height(max_h).show(ui, |ui| self.form(ui, about));
                        ui.separator();
                        self.send_row(ui, about, &status);
                        return;
                    }
                }
                ui.add_space(6.0);
                if ui.button("Close").clicked() {
                    self.stage = Stage::Closed;
                }
            });
        if !open {
            self.stage = Stage::Closed;
        }
        self.enlarged_window(ctx);
    }

    fn form(&mut self, ui: &mut egui::Ui, about: &About) {
        ui.label("Tell us what is wrong or what could be better. Every part is optional.");
        ui.add_space(4.0);
        ui.add(
            egui::TextEdit::multiline(&mut self.description)
                .hint_text("What happened? What did you expect?")
                .desired_rows(5)
                .desired_width(f32::INFINITY)
                .char_limit(5_000),
        );
        ui.add_space(6.0);
        ui.label("How can we reach you?");
        ui.add(
            egui::TextEdit::singleline(&mut self.contact)
                .hint_text("For example your email address, if you want an answer")
                .desired_width(f32::INFINITY)
                .char_limit(200),
        );
        ui.add_space(6.0);
        ui.checkbox(&mut self.with_system, "Include system info");
        ui.indent("system", |ui| {
            ui.weak(format!("open-piano {}, {}, {}", env!("CARGO_PKG_VERSION"), report::system(), about.setup));
        });
        if let Some(connection) = &about.connection {
            ui.checkbox(&mut self.with_connection, "Include connection details")
                .on_hover_text("If both players send feedback, the session's code shows that it is about the same session.");
            ui.indent("connection", |ui| ui.weak(connection));
        }
        ui.checkbox(&mut self.with_log, "Include the technical log");
        ui.indent("log", |ui| {
            ui.weak("What the app did since you opened it, without your name, songs or invite codes.");
        });
        match &self.screenshot {
            Some(shot) => {
                ui.checkbox(&mut self.with_screenshot, "Include a screenshot of the app");
                if self.with_screenshot {
                    ui.weak("This picture will be sent. Check it for names, song titles or an invite code.");
                    let image = egui::Image::new(&shot.texture)
                        .max_width(ui.available_width())
                        .sense(egui::Sense::click());
                    if ui.add(image).on_hover_text("Click to enlarge").clicked() {
                        self.enlarged = true;
                    }
                }
            }
            None => {
                ui.add_enabled(false, egui::Checkbox::new(&mut false, "Include a screenshot (not available)"));
            }
        }
    }

    fn send_row(&mut self, ui: &mut egui::Ui, about: &About, status: &Status) {
        ui.horizontal(|ui| {
            let sending = *status == Status::Sending;
            let message = self.message(about);
            let ready = !sending && (!message.is_empty() || self.with_screenshot);
            if ui.add_enabled(ready, egui::Button::new("Send")).clicked() {
                self.send(ui.ctx(), message);
            }
            match status {
                Status::Sending => {
                    ui.spinner();
                    ui.weak("Sending…");
                }
                Status::Failed(why) => {
                    ui.colored_label(egui::Color32::from_rgb(220, 80, 80), format!("It couldn't be sent: {why}"));
                }
                _ => {
                    ui.weak("Only the developer can see it.");
                }
            }
        });
    }

    fn enlarged_window(&mut self, ctx: &egui::Context) {
        let Some(shot) = self.screenshot.as_ref().filter(|_| self.with_screenshot) else { return };
        let room = ctx.screen_rect().size() - egui::vec2(60.0, 90.0);
        egui::Window::new("Screenshot")
            .open(&mut self.enlarged)
            .collapsible(false)
            .resizable(false)
            .anchor(egui::Align2::CENTER_CENTER, egui::Vec2::ZERO)
            .show(ctx, |ui| {
                ui.add(egui::Image::new(&shot.texture).max_size(room.max(egui::vec2(100.0, 60.0))));
            });
    }

    /// Everything the player chose to send, except the screenshot. Without the log's
    /// text and an id, which only [`Self::send`] adds.
    fn message(&self, about: &About) -> Message {
        let text = |s: &str| Some(s.trim().to_string()).filter(|s| !s.is_empty());
        Message {
            id: String::new(),
            description: text(&self.description),
            contact: text(&self.contact),
            system: self.with_system.then(|| System {
                version: env!("CARGO_PKG_VERSION"),
                system: report::system(),
                setup: about.setup.clone(),
            }),
            connection: about.connection.clone().filter(|_| self.with_connection),
            log: self.with_log.then(String::new),
        }
    }

    fn send(&mut self, ctx: &egui::Context, mut message: Message) {
        message.id = new_id();
        // An empty text would be refused.
        message.log = message.log.map(|_| report::log_to_send(&diag::this_session())).filter(|l| !l.is_empty());
        let screenshot = self.screenshot.as_ref().filter(|_| self.with_screenshot).map(|s| s.image.clone());
        self.set_status(Status::Sending);
        let (status, ctx) = (self.status.clone(), ctx.clone());
        let spawned = std::thread::Builder::new().name("feedback".into()).spawn(move || {
            let result = deliver(&waiting_dir(), &message.pack(screenshot.as_deref()));
            *status.lock().unwrap_or_else(|e| e.into_inner()) = result;
            ctx.request_repaint();
        });
        if let Err(e) = spawned {
            self.set_status(Status::Failed(e.to_string()));
        }
    }

    /// Forget what was written, once it is on its way.
    pub fn tidy(&mut self) {
        if matches!(self.status(), Status::Sent | Status::Waiting) {
            self.description.clear();
        }
    }
}

/// A different one for every message.
fn new_id() -> String {
    // Each `RandomState` is seeded from the system's random numbers.
    let half = || std::collections::hash_map::RandomState::new().build_hasher().finish();
    format!("{:016x}{:016x}", half(), half())
}

/// `image` with its longest side at most `max_side`, by averaging blocks of pixels.
fn shrink(image: &egui::ColorImage, max_side: usize) -> egui::ColorImage {
    let [w, h] = image.size;
    let block = w.max(h).div_ceil(max_side).max(1);
    if block == 1 {
        return image.clone();
    }
    let size = [(w / block).max(1), (h / block).max(1)];
    let mut pixels = Vec::with_capacity(size[0] * size[1]);
    for y in 0..size[1] {
        for x in 0..size[0] {
            let (mut sum, mut n) = ([0u32; 3], 0);
            for row in (y * block..h.min((y + 1) * block)).map(|y| y * w) {
                for p in &image.pixels[row + x * block..row + w.min((x + 1) * block)] {
                    sum = [sum[0] + p.r() as u32, sum[1] + p.g() as u32, sum[2] + p.b() as u32];
                    n += 1;
                }
            }
            let [r, g, b] = sum.map(|s| (s / n) as u8);
            pixels.push(egui::Color32::from_rgb(r, g, b));
        }
    }
    egui::ColorImage { size, pixels }
}

/// `image` as a PNG that the service accepts.
fn png(image: &egui::ColorImage) -> Option<Vec<u8>> {
    let encode = |image: &egui::ColorImage| {
        let mut out = Vec::new();
        let mut encoder = png::Encoder::new(&mut out, image.size[0] as u32, image.size[1] as u32);
        encoder.set_color(png::ColorType::Rgb);
        encoder.set_depth(png::BitDepth::Eight);
        let rgb: Vec<u8> = image.pixels.iter().flat_map(|p| [p.r(), p.g(), p.b()]).collect();
        let mut writer = encoder.write_header().ok()?;
        writer.write_image_data(&rgb).ok()?;
        writer.finish().ok()?;
        Some(out)
    };
    let mut bytes = encode(image)?;
    let mut side = image.size[0].max(image.size[1]);
    while bytes.len() > MAX_PNG_BYTES && side > 1 {
        side = side.div_ceil(2);
        bytes = encode(&shrink(image, side))?;
    }
    Some(bytes)
}

fn waiting_dir() -> PathBuf {
    crate::bundle::app_dir().join("feedback")
}

fn waiting(dir: &Path) -> Vec<PathBuf> {
    let files = fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path());
    let mut files: Vec<_> = files.filter(|p| p.extension().is_some_and(|e| e == "feedback")).collect();
    files.sort();
    files
}

/// Keep `body` in a file until it is delivered.
fn keep(dir: &Path, body: &[u8]) -> Option<PathBuf> {
    if waiting(dir).len() >= MAX_WAITING {
        return None;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
    let path = dir.join(format!("{now}.feedback"));
    fs::create_dir_all(dir).and_then(|()| fs::write(&path, body)).ok()?;
    Some(path)
}

/// One sender at a time, or a message could go out twice.
static SENDING: Mutex<()> = Mutex::new(());

fn deliver(dir: &Path, body: &[u8]) -> Status {
    if !report::can_send() {
        return Status::Failed("this is a development build".to_string());
    }
    let _guard = SENDING.lock().unwrap_or_else(|e| e.into_inner());
    let file = keep(dir, body);
    let done = || file.as_ref().map(fs::remove_file);
    match report::post("/feedback", "application/octet-stream", body.to_vec()) {
        Ok(()) => {
            diag::log(Area::Report, "sent feedback");
            done();
            Status::Sent
        }
        Err(e) => {
            diag::log(Area::Report, format!("couldn't send feedback: {e}"));
            if report::is_refused(&e) {
                done();
                Status::Failed("the service didn't accept it".to_string())
            } else if file.is_some() {
                Status::Waiting
            } else {
                Status::Failed("there is no connection".to_string())
            }
        }
    }
}

/// Send what a former launch couldn't, in the background.
pub fn send_waiting() {
    let dir = waiting_dir();
    if !report::can_send() || waiting(&dir).is_empty() {
        return;
    }
    let spawned = std::thread::Builder::new().name("feedback".into()).spawn(move || {
        let _guard = SENDING.lock().unwrap_or_else(|e| e.into_inner());
        for path in waiting(&dir) {
            let Ok(body) = fs::read(&path) else { continue };
            match report::post("/feedback", "application/octet-stream", body) {
                Ok(()) => diag::log(Area::Report, "sent feedback that was waiting"),
                Err(e) => {
                    diag::log(Area::Report, format!("couldn't send feedback: {e}"));
                    if !report::is_refused(&e) {
                        break; // offline or busy: next launch
                    }
                }
            }
            let _ = fs::remove_file(&path);
        }
    });
    if let Err(e) = spawned {
        diag::log(Area::Report, format!("couldn't start sending feedback: {e}"));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn picture(w: usize, h: usize, pixel: impl Fn(usize) -> egui::Color32) -> egui::ColorImage {
        egui::ColorImage { size: [w, h], pixels: (0..w * h).map(pixel).collect() }
    }

    #[test]
    fn only_what_was_chosen_is_in_the_message() {
        let mut f = Feedback::new();
        let about = About {
            setup: "Balanced (automatic), microphone".into(),
            connection: Some("Session AAAA-0000".into()),
        };
        let message = f.message(&about);
        assert!(!message.is_empty() && message.system.is_some() && message.log.is_some());
        assert_eq!(message.connection, about.connection);
        (f.with_system, f.with_connection, f.with_log) = (false, false, false);
        f.description = "  \n".into();
        assert!(f.message(&about).is_empty());
        f.description = " Stuck key \n".into();
        let mut message = f.message(&about);
        message.id = "1".into();
        assert_eq!(message.pack(None), b"{\"id\":\"1\",\"description\":\"Stuck key\"}\n");
    }

    #[test]
    fn a_message_is_a_line_of_json_and_a_png() {
        let image = picture(3, 2, |i| egui::Color32::from_rgb(i as u8, 0, 9));
        let message = Message { id: new_id(), description: Some("a\nb".into()), ..Default::default() };
        let body = message.pack(Some(&image));
        let end = body.iter().position(|&b| b == b'\n').unwrap();
        let json: serde_json::Value = serde_json::from_slice(&body[..end]).unwrap();
        assert_eq!(json["description"], "a\nb");
        assert_eq!(json["id"].as_str().unwrap().len(), 32);
        let mut reader = png::Decoder::new(std::io::Cursor::new(&body[end + 1..])).read_info().unwrap();
        let mut rgb = vec![0; reader.output_buffer_size().unwrap()];
        reader.next_frame(&mut rgb).unwrap();
        assert_eq!(rgb, (0..6).flat_map(|i| [i, 0, 9]).collect::<Vec<u8>>());
    }

    #[test]
    fn large_screenshots_are_made_smaller() {
        let small = shrink(&picture(5, 4, |i| egui::Color32::from_gray((i % 5) as u8 * 10)), 3);
        assert_eq!(small.size, [2, 2]);
        assert_eq!(small.pixels[..2], [egui::Color32::from_gray(5), egui::Color32::from_gray(25)]);
        // Noise doesn't compress, so this one starts far too large.
        let seed = std::cell::Cell::new(1u32);
        let noise = picture(1200, 900, |_| {
            seed.set(seed.get().wrapping_mul(1_664_525).wrapping_add(1_013_904_223));
            let [_, r, g, b] = seed.get().to_be_bytes();
            egui::Color32::from_rgb(r, g, b)
        });
        assert!(png(&noise).unwrap().len() <= MAX_PNG_BYTES);
    }

    #[test]
    fn messages_wait_in_order_up_to_a_limit() {
        let dir = std::env::temp_dir().join(format!("open-piano-feedback-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let first = keep(&dir, b"first").unwrap();
        for i in 1..MAX_WAITING {
            fs::write(dir.join(format!("9999999999999{i:02}.feedback")), b"x").unwrap();
        }
        assert_eq!(waiting(&dir)[0], first);
        assert_eq!(fs::read(first).unwrap(), b"first");
        assert_eq!(keep(&dir, b"one too many"), None);
        fs::remove_dir_all(&dir).unwrap();
    }
}
