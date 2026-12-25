//! Automatic problem reports.
//!
//! When the app crashed, or something broke while it kept running, the log of that
//! session is sent to a small service (`report-server/`), so problems get known
//! without anybody having to file them. On by default, but nothing is ever sent
//! before the player has seen the one-time notice about it (see `main.rs`), and it
//! can be turned off there and in the Preferences.
//!
//! A report first goes into a file ([`queue`]) and is deleted once delivered
//! ([`send_queued`]), so one from a computer that is offline, or whose player
//! hasn't answered the notice yet, waits for a later launch.
//!
//! What is sent: the app's version, the operating system, and the session's log,
//! which holds technical steps and no recordings, songs, names or invite codes.
//! What could still identify someone in it (home folder, song file names, network
//! ids and addresses) is taken out by [`redact`] before it is even written to disk.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};

use crate::diag::{self, Area};

/// The service that receives reports, and feedback (see `feedback.rs`).
const SERVICE: &str = "https://open-piano-reports.metric-glance.workers.dev";
/// Reports waiting to be sent. More than this and something is wrong in a way the
/// first ones already show.
const MAX_QUEUED: usize = 5;
/// How much of a session's log is sent: its header and its end.
const HEAD_BYTES: usize = 1_000;
const TAIL_BYTES: usize = 40_000;

#[derive(Serialize, Deserialize, Clone, PartialEq, Debug)]
pub struct Report {
    /// `panic`, `crash`, `unexpected exit` or `error`.
    kind: String,
    version: String,
    system: String,
    /// Same for every occurrence of the same problem.
    signature: String,
    log: String,
}

impl Report {
    /// Report the session whose log is `log`, which ended without saying goodbye.
    pub fn of_unclean_exit(version: &str, log: &str) -> Report {
        let (kind, signature) = cause(log);
        Report::new(kind, version, &signature, log)
    }

    /// Report something that went wrong in this session, which goes on.
    pub fn of_problem(problem: &diag::Problem) -> Report {
        let log = diag::this_session();
        match problem {
            diag::Problem::Panic => {
                let (kind, signature) = cause(&log);
                Report::new(kind, env!("CARGO_PKG_VERSION"), &signature, &log)
            }
            diag::Problem::Error(what) => Report::new("error", env!("CARGO_PKG_VERSION"), what, &log),
        }
    }

    fn new(kind: &str, version: &str, signature: &str, log: &str) -> Report {
        let user = Personal::of_this_user();
        let signature = redact(signature, &user);
        Report {
            kind: kind.to_string(),
            version: version.to_string(),
            system: system(),
            signature: signature.replace(['\r', '\n'], " ").chars().take(150).collect(),
            log: redact(&shorten(log), &user),
        }
    }
}

/// The type of system, for example `macos aarch64`.
pub fn system() -> String {
    format!("{} {}", std::env::consts::OS, std::env::consts::ARCH)
}

/// `log` as it may leave this computer: not too long, and without personal details.
pub fn log_to_send(log: &str) -> String {
    redact(&shorten(log), &Personal::of_this_user())
}

/// `text` without anything that could tell who or where the player is.
pub fn without_personal_details(text: &str) -> String {
    redact(text, &Personal::of_this_user())
}

/// What ended the session with this log: kind and signature.
fn cause(log: &str) -> (&'static str, String) {
    let field = |text: &str, name: &str| {
        let line = text.lines().find_map(|l| l.trim().strip_prefix(name));
        line.unwrap_or("?").trim().to_string()
    };
    let panic = log.rfind("==== PANIC ====");
    let native = log.rfind("==== NATIVE CRASH");
    match (panic, native) {
        // A panic that can't unwind ends in an abort signal: the panic is the cause.
        (Some(at), _) => {
            let location = field(&log[at..], "location:");
            // Without the column, and with the same separators on every system.
            let location = location.rsplit_once(':').map_or(location.as_str(), |(l, _)| l);
            ("panic", location.replace('\\', "/"))
        }
        (None, Some(at)) => {
            // "code=0xc0000005 address=..." or "signal=11 ...". The address differs
            // between runs, so it can't be part of the signature.
            let line = log[at..].lines().nth(1).unwrap_or("?");
            ("crash", line.split_whitespace().next().unwrap_or("?").to_string())
        }
        (None, None) => ("unexpected exit", "no crash record (hung, killed or lost power)".to_string()),
    }
}

/// The start and the end of a long log.
fn shorten(log: &str) -> String {
    if log.len() <= HEAD_BYTES + TAIL_BYTES {
        return log.to_string();
    }
    let boundary = |mut at: usize| {
        while !log.is_char_boundary(at) {
            at += 1;
        }
        at
    };
    let (head, tail) = (boundary(HEAD_BYTES), boundary(log.len() - TAIL_BYTES));
    format!("{}\n[...]\n{}", &log[..head], &log[tail..])
}

/// What to look for when taking personal details out.
struct Personal {
    home: Option<String>,
    user: Option<String>,
}

impl Personal {
    fn of_this_user() -> Personal {
        let var = |names: [&str; 2]| names.iter().find_map(|n| std::env::var(n).ok());
        Personal { home: var(["HOME", "USERPROFILE"]), user: var(["USER", "USERNAME"]) }
    }
}

/// Take out what could tell who or where the player is.
fn redact(text: &str, personal: &Personal) -> String {
    let mut text = text.to_string();
    if let Some(home) = personal.home.as_deref().filter(|h| h.len() > 3) {
        text = text.replace(home, "~").replace(&home.replace('\\', "/"), "~");
    }
    // Paths can also spell the folder differently (`C:\Users\NAME~1`, a second
    // drive). Very short names would hit parts of ordinary words.
    if let Some(user) = personal.user.as_deref().filter(|u| u.len() > 3) {
        text = text.replace(user, "<user>");
    }
    let mut lines: Vec<String> = text.lines().map(redact_line).collect();
    if text.ends_with('\n') {
        lines.push(String::new());
    }
    lines.join("\n")
}

fn redact_line(line: &str) -> String {
    // The app's own location may be named after anything; the file name is enough.
    if let Some(path) = line.strip_prefix("exe:") {
        let name = path.trim().rsplit(['/', '\\']).next().unwrap_or("");
        return format!("exe:     {name}");
    }
    // Names of songs.
    if let Some(at) = line.find("load_score_path(") {
        return format!("{}load_score_path(<file>)", &line[..at]);
    }
    // Devices get named after their owners.
    if let Some((before, name)) = line.split_once("MIDI device '") {
        let after = name.rsplit_once('\'').map_or("", |(_, after)| after);
        return format!("{before}MIDI device '<name>'{after}");
    }
    let is_part = |c: char| c.is_ascii_alphanumeric() || matches!(c, '.' | ':');
    let mut out = String::with_capacity(line.len());
    let mut rest = line;
    while !rest.is_empty() {
        let word_end = rest.find(|c| !is_part(c)).unwrap_or(rest.len());
        let (word, after) = rest.split_at(word_end);
        out.push_str(if is_network_detail(word) { "<id>" } else { word });
        let next_word = after.find(is_part).unwrap_or(after.len());
        out.push_str(&after[..next_word]);
        rest = &after[next_word..];
    }
    out
}

/// Peer ids, invite codes and network addresses. Leaves alone times, versions,
/// Rust paths (`a::b`) and the `0x...` addresses of a crash.
fn is_network_detail(word: &str) -> bool {
    let word = word.trim_end_matches(['.', ':']);
    let has_digit = word.contains(|c: char| c.is_ascii_digit());
    let hex = |s: &str| s.chars().all(|c| c.is_ascii_hexdigit());
    let long_id = word.len() >= 10 && hex(word) && has_digit
        || word.len() >= 50 && word.chars().all(|c| c.is_ascii_alphanumeric());
    let address = word.split(':').next().unwrap_or("");
    let ipv4 = address.parse::<std::net::Ipv4Addr>().is_ok();
    let ipv6 = word.matches(':').count() >= 2
        && has_digit
        && word.parse::<std::net::Ipv6Addr>().is_ok();
    long_id || ipv4 || ipv6
}

fn queue_dir() -> PathBuf {
    crate::bundle::app_dir().join("reports")
}

fn queued(dir: &Path) -> Vec<PathBuf> {
    let files = fs::read_dir(dir).into_iter().flatten().flatten().map(|f| f.path());
    let mut files: Vec<_> = files.filter(|p| p.extension().is_some_and(|e| e == "json")).collect();
    files.sort();
    files
}

/// Whether this build sends anything. A development build crashes for its developer,
/// who is right there, so it only does with a service of its own.
pub fn can_send() -> bool {
    !cfg!(debug_assertions) || std::env::var_os("OPEN_PIANO_REPORT_URL").is_some()
}

/// Keep `report` until it can be sent. Skips one that is already waiting.
pub fn queue(report: &Report) {
    if !can_send() {
        return;
    }
    queue_in(&queue_dir(), report);
}

fn queue_in(dir: &Path, report: &Report) {
    let waiting = queued(dir);
    let same = |path: &PathBuf| read(path).is_some_and(|r| r.signature == report.signature);
    if waiting.len() >= MAX_QUEUED || waiting.iter().any(same) {
        return;
    }
    let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_millis();
    if let (Ok(()), Ok(json)) = (fs::create_dir_all(dir), serde_json::to_string(report)) {
        let _ = fs::write(dir.join(format!("{now}.json")), json);
    }
}

fn read(path: &Path) -> Option<Report> {
    serde_json::from_str(&fs::read_to_string(path).ok()?).ok()
}

/// Forget everything that is waiting (the player doesn't want reports sent).
pub fn discard_queued() {
    for path in queued(&queue_dir()) {
        let _ = fs::remove_file(path);
    }
}

/// Send what is waiting, in the background. Only call with the player's consent.
pub fn send_queued() {
    let dir = queue_dir();
    if queued(&dir).is_empty() {
        return;
    }
    let spawned = std::thread::Builder::new().name("problem-report".into()).spawn(move || {
        // One sender at a time, or a report could go out twice.
        static SENDING: Mutex<()> = Mutex::new(());
        let _guard = SENDING.lock().unwrap_or_else(|e| e.into_inner());
        for path in queued(&dir) {
            let Some(report) = read(&path) else {
                let _ = fs::remove_file(&path);
                continue;
            };
            match send(&report) {
                Ok(()) => {
                    diag::log(Area::Report, format!("sent a problem report: {}", report.signature));
                    let _ = fs::remove_file(&path);
                }
                Err(e) => {
                    diag::log(Area::Report, format!("couldn't send a problem report: {e}"));
                    if is_refused(&e) {
                        let _ = fs::remove_file(&path);
                        continue;
                    }
                    break; // offline or busy: next launch
                }
            }
        }
    });
    if let Err(e) = spawned {
        diag::log(Area::Report, format!("couldn't start sending problem reports: {e}"));
    }
}

fn send(report: &Report) -> reqwest::Result<()> {
    post("/report", "application/json", serde_json::to_vec(report).unwrap_or_default())
}

/// Send `body` to the service. Blocks.
pub fn post(path: &str, content_type: &str, body: Vec<u8>) -> reqwest::Result<()> {
    // Lets a development build talk to a local copy of the service.
    #[cfg(debug_assertions)]
    let service = std::env::var("OPEN_PIANO_REPORT_URL").unwrap_or_else(|_| SERVICE.to_string());
    #[cfg(not(debug_assertions))]
    let service = SERVICE;
    reqwest::blocking::Client::builder()
        .user_agent(concat!("open-piano/", env!("CARGO_PKG_VERSION")))
        .connect_timeout(Duration::from_secs(10))
        .timeout(Duration::from_secs(30))
        .build()?
        .post(format!("{service}{path}"))
        .header(http::header::CONTENT_TYPE, content_type)
        .body(body)
        .send()?
        .error_for_status()?;
    Ok(())
}

/// Whether the service refused what was sent as it is, so trying again won't help.
/// "Too many reports" is only for now.
pub fn is_refused(e: &reqwest::Error) -> bool {
    e.status().is_some_and(|s| s.is_client_error() && s.as_u16() != 429)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn someone() -> Personal {
        Personal { home: Some("/Users/maria".into()), user: Some("maria".into()) }
    }

    #[test]
    fn personal_details_are_taken_out() {
        let log = "exe:     /Volumes/Maria Stuff/open-piano\n\
            2026-12-25T10:00:00Z [main] [bundle] ORT_DYLIB_PATH = /Users/maria/Library/x.dylib\n\
            2026-12-25T10:00:01Z [main] [ui] load_score_path(/Users/maria/My secret song.mid)\n\
            2026-12-25T10:00:02Z [net] [net] connected to peer ff4bcd247e\n\
            2026-12-25T10:00:03Z [net] [net] lost 192.168.1.20:4433, [2001:db8::1]:443\n\
            2026-12-25T10:00:04Z [input-supervisor] [input] MIDI device 'Maria's piano' gone\n\
            D:\\maria\\file\n";
        assert_eq!(
            redact(log, &someone()),
            "exe:     open-piano\n\
            2026-12-25T10:00:00Z [main] [bundle] ORT_DYLIB_PATH = ~/Library/x.dylib\n\
            2026-12-25T10:00:01Z [main] [ui] load_score_path(<file>)\n\
            2026-12-25T10:00:02Z [net] [net] connected to peer <id>\n\
            2026-12-25T10:00:03Z [net] [net] lost <id>, [<id>]:443\n\
            2026-12-25T10:00:04Z [input-supervisor] [input] MIDI device '<name>' gone\n\
            D:\\<user>\\file\n"
        );
    }

    #[test]
    fn what_finds_the_bug_is_kept() {
        let log = "  12: core::panicking::panic_fmt\n             at src/net.rs:12:5\n\
            code=0xc0000005 address=0x7ff612345678 thread=0x1a2b\nversion: 0.10.0 café";
        assert_eq!(redact(log, &someone()), log);
    }

    #[test]
    fn the_same_problem_has_the_same_signature() {
        let panic = |col: u32| format!("a\n==== PANIC ====\nthread:   main\nlocation: src\\net.rs:12:{col}\nmessage:  x\n");
        assert_eq!(cause(&panic(5)), ("panic", "src/net.rs:12".into()));
        assert_eq!(cause(&panic(5)), cause(&panic(9)));
        let crash = "a\r\n==== NATIVE CRASH (SEH) ====\r\ncode=0xc0000005 address=0x7ff6 thread=0x1\r\n";
        assert_eq!(cause(crash), ("crash", "code=0xc0000005".into()));
        assert_eq!(cause(&(panic(5) + crash)).0, "panic");
        assert_eq!(cause("just a log").0, "unexpected exit");
    }

    #[test]
    fn long_logs_keep_their_start_and_end() {
        let short = shorten(&format!("START{}END", "é".repeat(60_000)));
        assert!(short.starts_with("START") && short.ends_with("END"));
        assert!(short.len() < HEAD_BYTES + TAIL_BYTES + 20);
    }

    #[test]
    fn a_waiting_problem_is_queued_once() {
        let dir = std::env::temp_dir().join(format!("open-piano-reports-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let report = Report::of_unclean_exit("0.11.0", "log");
        queue_in(&dir, &report);
        queue_in(&dir, &report);
        let files = queued(&dir);
        assert_eq!(files.len(), 1);
        assert_eq!(read(&files[0]), Some(report));
        fs::remove_dir_all(&dir).unwrap();
    }
}
