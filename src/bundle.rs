//! Assets compiled into the executable, so the shipped program is a **single
//! self-contained exe**.
//!
//! Two things used to travel beside the exe in the portable zip:
//!
//! * `model.onnx` — embedded here and handed to ort straight from memory
//!   (`commit_from_memory` in `inference.rs`). Never touches disk.
//! * the ONNX Runtime shared library — also embedded, but a shared library can
//!   only be loaded from a *file*, so [`prepare_ort_dylib`] extracts it to a
//!   per-user cache dir on startup and points `ORT_DYLIB_PATH` at it. Exactly
//!   one variant is compiled in per build, picked by `cfg(target_os)`:
//!   `onnxruntime.dll` (Windows), `libonnxruntime.dylib` (macOS),
//!   `libonnxruntime.so` (Linux). The extracted file is named by a content
//!   hash: a new app version carrying a new runtime writes a new file (never
//!   overwriting one an older running instance has mapped), and an unchanged
//!   runtime is reused across versions without rewriting.
//!
//! This is also what makes the auto-updater complete: it swaps only the exe
//! (`update.rs`), and since the exe now *contains* the model and runtime,
//! every update atomically carries its matching pair — they can never go
//! stale or mismatch the code.
//!
//! Build-time requirement: both files must exist in the project root when
//! compiling (`python download_model.py`); `include_bytes!` fails otherwise.

use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Duration, SystemTime};

/// A cached runtime untouched for at least this long is fair game for the
/// startup housekeeping sweep. Anything younger might be another instance's
/// in-flight temp mid-write, or a runtime it extracted but hasn't loaded yet
/// (ORT loads lazily, possibly minutes after extraction).
const RUNTIME_REAP_AGE: Duration = Duration::from_secs(24 * 60 * 60);

/// Basic Pitch transcription model, loaded by the inference thread.
pub const MODEL: &[u8] = include_bytes!("../model.onnx");

/// ONNX Runtime shared library, one variant per target OS (see
/// `download_model.py` / `MODEL.md` for where each comes from) — plus the file
/// extension the extracted cache copy should carry.
#[cfg(target_os = "windows")]
const RUNTIME_LIB: &[u8] = include_bytes!("../onnxruntime.dll");
#[cfg(target_os = "windows")]
const RUNTIME_EXT: &str = "dll";

#[cfg(target_os = "macos")]
const RUNTIME_LIB: &[u8] = include_bytes!("../libonnxruntime.dylib");
#[cfg(target_os = "macos")]
const RUNTIME_EXT: &str = "dylib";

#[cfg(target_os = "linux")]
const RUNTIME_LIB: &[u8] = include_bytes!("../libonnxruntime.so");
#[cfg(target_os = "linux")]
const RUNTIME_EXT: &str = "so";

/// Window/taskbar icon (the `.exe` file icon is embedded separately via
/// `build.rs` + `assets/icon.ico`). Unlike the model/runtime this is small
/// and committed to the repo — no download step involved.
pub const ICON_PNG: &[u8] = include_bytes!("../assets/icon.png");

/// The per-user directory this app writes everything into: the extracted ONNX
/// Runtime (below), `preferences.json` (`prefs.rs`), and the crash log +
/// session markers (`diag.rs`). Pure env read + path join, no I/O — safe to
/// call as the very first thing in `main`. Falls back to the system temp dir
/// if the platform-conventional env var is unset. Every other module reaches
/// storage through this one function, so it's the single choke point for
/// per-OS path convention:
///
/// * Windows — `%LOCALAPPDATA%\open-piano`
/// * macOS — `~/Library/Application Support/open-piano`
/// * Linux — `$XDG_DATA_HOME/open-piano`, or `~/.local/share/open-piano`
#[cfg(target_os = "windows")]
pub fn app_dir() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("open-piano")
}

#[cfg(target_os = "macos")]
pub fn app_dir() -> PathBuf {
    let base = std::env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir);
    base.join("Library").join("Application Support").join("open-piano")
}

#[cfg(target_os = "linux")]
pub fn app_dir() -> PathBuf {
    let base = std::env::var_os("XDG_DATA_HOME")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local").join("share")))
        .unwrap_or_else(std::env::temp_dir);
    base.join("open-piano")
}

/// Where the user's own files (`recordings/`, `rolls/`) go.
///
/// The working directory, whenever it is usable: that's the project root under
/// `cargo run` and the unzipped folder when the exe is double-clicked on Windows.
/// Returned as an empty path so the joined paths stay short on screen. An app
/// opened from Finder (or some launchers) starts in `/` or another folder it
/// can't write to, where every save would fail, so those fall back to
/// `<home>/Music/open-piano`. Not `Documents`, which macOS guards with a
/// permission prompt, and not [`app_dir`], which users never look inside.
///
/// Decided once per run: files must not move between folders mid-session.
pub fn user_files_dir() -> PathBuf {
    static DIR: OnceLock<PathBuf> = OnceLock::new();
    DIR.get_or_init(|| {
        let cwd = std::env::current_dir().ok();
        if cwd.is_some_and(|d| usable_for_user_files(&d)) {
            return PathBuf::new();
        }
        let home = if cfg!(windows) { "USERPROFILE" } else { "HOME" };
        match std::env::var_os(home) {
            Some(home) => PathBuf::from(home).join("Music").join("open-piano"),
            None => app_dir(),
        }
    })
    .clone()
}

/// Whether `dir` accepts new files. Tries it for real, because permission bits
/// don't tell the whole story (read-only volumes, Windows ACLs). The filesystem
/// root never counts, even when writable: nobody means to save there.
fn usable_for_user_files(dir: &Path) -> bool {
    if dir.parent().is_none() {
        return false;
    }
    let probe = dir.join(format!(".open-piano-write-test-{}", std::process::id()));
    let ok = fs::File::create(&probe).is_ok();
    let _ = fs::remove_file(&probe);
    ok
}

/// Make the embedded ONNX Runtime loadable and set `ORT_DYLIB_PATH` to it.
///
/// Called once from `main()` **before** the inference thread starts. This is
/// plain file I/O — it never loads the shared library, so it's safe on the
/// main thread (loading is deferred to the inference thread; see the
/// loader-lock note in `main.rs`).
///
/// A pre-set `ORT_DYLIB_PATH` wins, so a developer can still test against a
/// different runtime without rebuilding. Extraction failures only disable the
/// microphone path: we leave the env var unset and the inference thread
/// reports the load error in the status bar, same as a missing runtime used to.
pub fn prepare_ort_dylib() {
    if std::env::var_os("ORT_DYLIB_PATH").is_some() {
        return;
    }
    match extract_runtime() {
        Ok(path) => std::env::set_var("ORT_DYLIB_PATH", &path),
        Err(e) => crate::diag::log(crate::diag::Area::Bundle, format!("could not extract ONNX Runtime: {e}")),
    }
}

/// Refresh the mtime of the extracted ONNX Runtime (pointed at by
/// `ORT_DYLIB_PATH`) so a concurrently-launched newer instance's reaper treats
/// it as live. `prepare_ort_dylib` only stamps the mtime at startup, so a
/// long-running (>[`RUNTIME_REAP_AGE`]) MIDI-only instance — which loads ORT
/// lazily, maybe never — would otherwise see its still-needed DLL reaped and
/// then fail a later mic fallback (R35). Call periodically from a long-lived
/// thread (the input supervisor). Best-effort and cheap; a mapped file can't be
/// opened for write on Windows, but a mapped file can't be reaped either.
pub fn touch_runtime() {
    let Some(path) = std::env::var_os("ORT_DYLIB_PATH") else {
        return;
    };
    if let Ok(f) = fs::OpenOptions::new().write(true).open(path) {
        let _ = f.set_modified(SystemTime::now());
    }
}

/// Write the embedded runtime to `<cache>/open-piano/onnxruntime-<hash>.<ext>`
/// (extension per OS — see [`RUNTIME_EXT`]) if it isn't there yet, and return
/// its path.
fn extract_runtime() -> std::io::Result<PathBuf> {
    let dir = app_dir();
    fs::create_dir_all(&dir)?;

    let expected_hash = fnv1a(RUNTIME_LIB);
    let name = format!("onnxruntime-{expected_hash:016x}.{RUNTIME_EXT}");
    let path = dir.join(&name);
    // Reuse the cached copy only if its *contents* match, not just its size. A
    // power loss can leave the rename (metadata) committed while the data blocks
    // never reached disk, and any same-size corruption (a flipped byte) would
    // otherwise be trusted forever by a size-only check — failing the ORT load
    // on every launch with no self-healing (R34). Hashing ~10–20 MB is a few ms,
    // paid once at startup; on mismatch we fall through and re-extract.
    let cached_ok = fs::metadata(&path).is_ok_and(|m| m.len() == RUNTIME_LIB.len() as u64)
        && fs::read(&path).is_ok_and(|b| fnv1a(&b) == expected_hash);
    if cached_ok {
        // Refresh the mtime so the 24 h reaper (below, and in any concurrent
        // instance) treats this still-needed runtime as live. ORT loads lazily —
        // possibly never this session (a MIDI-only run) — so without this a
        // side-by-side newer instance could reap a week-old DLL that this
        // instance still depends on when it later falls back to the mic (F20).
        // Best-effort: if the file is already mapped by another process the
        // open fails, but a mapped file can't be reaped on Windows anyway.
        if let Ok(f) = fs::OpenOptions::new().write(true).open(&path) {
            let _ = f.set_modified(SystemTime::now());
        }
        return Ok(path);
    }

    // Two instances may start at once (e.g. the run-the-app-twice local
    // test), so write to a unique temp name and rename into place; the loser
    // of that race just discards its copy.
    let tmp = dir.join(format!("{name}.tmp-{}", std::process::id()));
    {
        let mut f = fs::File::create(&tmp)?;
        f.write_all(RUNTIME_LIB)?;
        // Flush data to disk before the rename so a crash can't leave a
        // renamed-but-truncated runtime (see the size check above).
        f.sync_all()?;
    }
    if fs::rename(&tmp, &path).is_err() {
        let _ = fs::remove_file(&tmp);
        if !path.exists() {
            return Err(std::io::Error::other("rename failed and target missing"));
        }
    }

    // Housekeeping: drop runtimes older app versions extracted. A file still
    // mapped by a running instance won't delete on Windows — fine, skip it.
    //
    // Only reap files untouched for `RUNTIME_REAP_AGE`: deleting a *recent*
    // `onnxruntime-*` (or `*.tmp-<pid>`) would sabotage another live instance —
    // its in-flight write's rename fails, or a runtime it extracted but hasn't
    // lazily loaded yet vanishes before the load. The exact old+new-concurrent
    // scenario this cache is designed to support.
    if let Ok(entries) = fs::read_dir(&dir) {
        let now = SystemTime::now();
        for entry in entries.flatten() {
            let fname = entry.file_name();
            let fname = fname.to_string_lossy();
            if !fname.starts_with("onnxruntime-") || fname == name.as_str() {
                continue;
            }
            let old_enough = entry
                .metadata()
                .and_then(|m| m.modified())
                .ok()
                .and_then(|mtime| now.duration_since(mtime).ok())
                .is_some_and(|age| age >= RUNTIME_REAP_AGE);
            if old_enough {
                let _ = fs::remove_file(entry.path());
            }
        }
    }

    Ok(path)
}

/// FNV-1a over the embedded bytes: stable, dependency-free content id for the
/// cache filename (not security — just change detection).
fn fnv1a(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn user_files_never_go_to_the_root_or_a_missing_folder() {
        let tmp = std::env::temp_dir();
        assert!(usable_for_user_files(&tmp));
        assert!(!usable_for_user_files(tmp.ancestors().last().unwrap()));
        assert!(!usable_for_user_files(&tmp.join("open-piano-no-such-folder")));
    }
}
