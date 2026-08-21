//! In-app auto-update against GitHub Releases.
//!
//! On launch a background thread asks the GitHub Releases API whether a newer
//! release exists (see [`pick_update`] for the stable-vs-preview policy). If so
//! it downloads that release's portable archive and atomically swaps the
//! running executable in
//! place (via `self_update` → `self_replace`: rename the live exe, drop the new
//! one beside it). The swap takes effect on the next launch, so the UI surfaces
//! "update ready" with a one-click **Restart now** ([`restart`]) — or the user
//! can just reopen the app later. This is the hands-off path so the professor's
//! copy updates itself instead of needing a manual zip-replacement (which still
//! works — see the README).
//!
//! Only the **executable** is replaced — which since v0.2.2 is the whole
//! program: the ONNX model and ONNX Runtime are embedded in the exe (see
//! `bundle.rs`), so an exe swap atomically updates the code *and* its matching
//! model/runtime. Nothing beside the exe can go stale.
//!
//! Everything here runs **off the GUI thread** — the GitHub API call, the
//! download, and the file swap are all blocking I/O that would freeze the window
//! (and the check shouldn't gate startup either way). It never loads ONNX
//! Runtime, so it's unaffected by the Windows loader-lock constraint that
//! governs the rest of `main` (see `main.rs`). A failed check (offline,
//! rate-limited, read-only folder) is non-fatal: the app runs normally and the
//! status just reads "update check failed".

use std::sync::{Arc, Mutex};
use std::thread;

use crate::diag::{self, Area};

/// GitHub repo the releases are published to (see `.github/workflows/release.yml`).
const REPO_OWNER: &str = "ja-ortiz-uniandes";
const REPO_NAME: &str = "open-piano";

/// Substring that identifies our release asset for this OS
/// (`open-piano-vX.Y.Z-<target>.zip`/`.tar.gz`, see the release workflow). We
/// match the asset on this rather than `self_update`'s default (the build
/// target triple, e.g. `x86_64-pc-windows-msvc`), which never appears in the
/// asset name.
#[cfg(target_os = "windows")]
const ASSET_TARGET: &str = "win-x64";
#[cfg(target_os = "macos")]
const ASSET_TARGET: &str = "mac-arm64";
#[cfg(target_os = "linux")]
const ASSET_TARGET: &str = "linux-x64";

/// Archive format for this OS's release asset (see release.yml): Windows and
/// macOS ship a `.zip` (macOS's wraps a `.app` bundle), Linux ships a flat
/// `.tar.gz`. `self_update::Extract` picks its unpacker from this same
/// filename suffix, so this one constant drives both the asset search below
/// and extraction.
#[cfg(target_os = "linux")]
const ASSET_EXT: &str = ".tar.gz";
#[cfg(not(target_os = "linux"))]
const ASSET_EXT: &str = ".zip";

/// Where the (single, one-shot) update attempt currently stands. Polled
/// read-only by the UI each frame to render a status line.
#[derive(Clone, Debug, Default)]
pub enum UpdateState {
    /// The check is in flight (or hasn't finished its first run yet).
    #[default]
    Checking,
    /// The running build is already the newest release.
    UpToDate,
    /// A newer release exists but is **not** installed. We deliberately do not
    /// download or swap the exe automatically: `self_update` verifies nothing
    /// about the payload beyond TLS (no checksum, no signature), so a silent
    /// launch-time self-install would let anyone able to publish a release ship
    /// arbitrary code to every installed copy with no interaction (R7). The
    /// swap now happens only on an explicit user click ([`Updater::install`]).
    Available { version: String },
    /// The user consented; the download + exe swap is in flight.
    Installing { version: String },
    /// A newer build was downloaded and staged; relaunch to run it.
    Ready { version: String },
    /// The check or download failed (offline, rate-limited, read-only folder,
    /// …). Non-fatal — the app keeps running on the current build.
    Failed { reason: String },
}

/// UI-side handle to the auto-updater. The work happens on a detached background
/// thread; this just exposes the latest [`UpdateState`].
pub struct Updater {
    state: Arc<Mutex<UpdateState>>,
}

impl Updater {
    /// A snapshot of the current update state for rendering. Never panics on a
    /// poisoned lock (an updater-thread panic must not take down the GUI) (R17).
    pub fn state(&self) -> UpdateState {
        self.state
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clone()
    }

    /// Begin downloading and installing `version` — called only from the UI when
    /// the user explicitly consents (R7). Idempotent: a click while already
    /// installing/ready is ignored. Runs off the GUI thread.
    pub fn install(&self, version: String) {
        {
            let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if !matches!(&*s, UpdateState::Available { version: v } if *v == version) {
                return; // stale click / already progressing
            }
            *s = UpdateState::Installing { version: version.clone() };
        }
        let state = Arc::clone(&self.state);
        let spawned = thread::Builder::new()
            .name("auto-update-install".into())
            .spawn(move || {
                diag::log(Area::Update, format!("installing v{version}…"));
                let next = match install_version(&version) {
                    Ok(()) => {
                        diag::log(Area::Update, "install succeeded; ready to restart");
                        UpdateState::Ready { version }
                    }
                    Err(e) => {
                        diag::log(Area::Update, format!("install failed: {e}"));
                        UpdateState::Failed { reason: e.to_string() }
                    }
                };
                if let Ok(mut s) = state.lock() {
                    *s = next;
                }
            });
        // A transient OS resource failure spawning this thread must not crash
        // the whole app (same treatment as `net.rs`'s spawn site) — surface it
        // through the same `UpdateState` the UI already polls instead.
        if let Err(e) = spawned {
            diag::log(Area::Update, format!("failed to spawn install thread: {e}"));
            if let Ok(mut s) = self.state.lock() {
                *s = UpdateState::Failed { reason: e.to_string() };
            }
        }
    }
}

/// Spawn the (check-only) update probe on a background thread and return
/// immediately. The thread is detached (one-shot work). It never downloads or
/// swaps anything — a newer release surfaces as [`UpdateState::Available`] and
/// waits for the user to click Install (R7).
pub fn start() -> Updater {
    let state = Arc::new(Mutex::new(UpdateState::Checking));
    {
        let thread_state = Arc::clone(&state);
        let spawned = thread::Builder::new()
            .name("auto-update".into())
            .spawn(move || {
                let next = match check_update() {
                    Ok(Some(version)) => {
                        diag::log(Area::Update, format!("update available: v{version}"));
                        UpdateState::Available { version }
                    }
                    Ok(None) => {
                        diag::log(Area::Update, "already up to date");
                        UpdateState::UpToDate
                    }
                    Err(e) => {
                        diag::log(Area::Update, format!("check failed: {e}"));
                        UpdateState::Failed { reason: e.to_string() }
                    }
                };
                if let Ok(mut s) = thread_state.lock() {
                    *s = next;
                }
            });
        // See `install`'s matching comment: don't crash the app over a
        // transient spawn failure, just surface it the same way a failed
        // check already does.
        if let Err(e) = spawned {
            diag::log(Area::Update, format!("failed to spawn update-check thread: {e}"));
            if let Ok(mut s) = state.lock() {
                *s = UpdateState::Failed { reason: e.to_string() };
            }
        }
    }
    Updater { state }
}

/// Check GitHub for a newer release **without downloading or installing
/// anything**. Returns `Ok(Some(version))` when a strictly-newer release exists,
/// `Ok(None)` when already current, and `Err` on any network failure (offline,
/// rate-limited, …). The actual download + exe swap is deferred to
/// [`install_version`], gated on explicit user consent (R7).
///
/// We don't let `self_update`'s `.update()` pick the release: its built-in logic
/// just takes the newest release by date among higher versions, which can't
/// express the stable-vs-preview policy we want. Instead we list every release,
/// choose one ourselves ([`pick_update`]), and pin that exact tag.
fn check_update() -> Result<Option<String>, Box<dyn std::error::Error>> {
    let current = self_update::cargo_crate_version!();

    // List *all* published releases — the GitHub `/releases` endpoint, which
    // includes pre-releases — keeping only those carrying our Windows asset
    // (matched on the `win-x64` substring, since the build target triple never
    // appears in the asset name).
    let releases = self_update::backends::github::ReleaseList::configure()
        .repo_owner(REPO_OWNER)
        .repo_name(REPO_NAME)
        .with_target(ASSET_TARGET)
        .build()?
        .fetch()?;

    pick_update(current, &releases)
}

/// GitHub Releases page — offered as a manual fallback wherever the in-app
/// updater fails, so a user isn't left guessing which of many possible
/// download links is the real program.
pub const RELEASES_URL: &str = "https://github.com/ja-ortiz-uniandes/open-piano/releases";

/// Below this size a "downloaded exe" is almost certainly a truncated download,
/// an HTML error page saved with a `.exe` name, or an AV-substituted stub — not
/// the real, model-and-runtime-embedded binary (tens of MB; see bundle.rs).
const MIN_PLAUSIBLE_EXE_BYTES: u64 = 1_000_000;

/// Download the chosen release's portable zip, verify the extracted exe looks
/// real, and only then swap the running exe. Only ever called after the user
/// explicitly clicks Install (R7).
///
/// We used to hand this whole sequence to `self_update`'s all-in-one
/// `Update::update()`. That gave us no seam to sanity-check the download before
/// touching anything live, and no recovery copy of our own beyond
/// `self_replace`'s internal bookkeeping — which turned out to matter: on a real
/// 0.9.0→0.9.1 update, something (most likely Windows Defender flagging the
/// freshly-downloaded, unsigned exe — see "Next steps: Code signing" in
/// CLAUDE.md) deleted the newly-extracted exe out from under `self_replace`
/// *after* it had already renamed the running exe away, leaving two installs
/// with no exe at all — recoverable only by hand-hunting hidden
/// `.__relocated__.exe` files in `%TEMP%`. This version downloads, extracts, and
/// verifies fully in a scratch temp dir — nothing beside the live exe is touched
/// until that all succeeds — and always leaves an obviously-named backup next to
/// the live exe before the one step (`self_replace::self_replace`) we still
/// can't make atomic ourselves.
///
/// SECURITY NOTE: nothing here verifies the payload beyond the HTTPS connection
/// and the sanity checks above. The user-consent gate removes the *silent,
/// automatic* blast radius, but a full fix should embed a signing public key
/// here and verify a signature asset published alongside the zip before the
/// swap. That requires provisioning a keypair in the release workflow (a CI
/// secret), so it is left as the follow-up — do not restore silent auto-install.
fn install_version(target: &str) -> Result<(), Box<dyn std::error::Error>> {
    // Releases carry the version sans `v`; the tag is `vX.Y.Z`.
    let tag = format!("v{target}");

    let releases = self_update::backends::github::ReleaseList::configure()
        .repo_owner(REPO_OWNER)
        .repo_name(REPO_NAME)
        .with_target(ASSET_TARGET)
        .build()?
        .fetch()?;
    let release = releases
        .into_iter()
        .find(|r| r.version == target)
        .ok_or_else(|| format!("release {tag} disappeared from the release list"))?;
    // Match this OS's archive specifically — the Windows release also ships a
    // same-target `.pdb` (debug symbols) whose name also contains the target
    // substring (see release.yml), and asset order isn't a contract worth
    // relying on.
    let asset = release
        .assets
        .iter()
        .find(|a| a.name.contains(ASSET_TARGET) && a.name.ends_with(ASSET_EXT))
        .cloned()
        .ok_or_else(|| format!("no {ASSET_TARGET} {ASSET_EXT} asset in release {tag}"))?;

    diag::log(Area::Update, format!("downloading {}…", asset.name));
    let tmp_dir = self_update::TempDir::new()?;
    let archive_path = tmp_dir.path().join(&asset.name);
    {
        let mut archive_file = std::fs::File::create(&archive_path)?;
        // The `url` field here is GitHub's asset *API* endpoint (not the
        // redirect-to-CDN browser_download_url), which serves JSON metadata
        // instead of bytes unless asked for the raw payload explicitly.
        self_update::Download::from_url(&asset.download_url)
            .set_header(http::header::ACCEPT, "application/octet-stream".parse()?)
            .show_progress(false)
            .download_to(&mut archive_file)?;
    }

    diag::log(Area::Update, "extracting…");
    // The release workflow wraps everything in a folder named after the tag
    // (`$name = "open-piano-<ref_name>-<ASSET_TARGET>"`; release.yml).
    // `EXE_SUFFIX` is `.exe` on Windows and empty on macOS/Linux. On macOS that
    // folder holds a full `.app` bundle rather than a flat binary — the
    // running exe there is `OpenPiano.app/Contents/MacOS/open-piano`, and
    // `self_replace` only needs to swap that one file in place; the
    // surrounding bundle (Info.plist, icon) never changes between versions.
    let exe_name = format!("open-piano{}", std::env::consts::EXE_SUFFIX);
    #[cfg(target_os = "macos")]
    let bin_path_in_archive = format!("open-piano-{tag}-{ASSET_TARGET}/OpenPiano.app/Contents/MacOS/{exe_name}");
    #[cfg(not(target_os = "macos"))]
    let bin_path_in_archive = format!("open-piano-{tag}-{ASSET_TARGET}/{exe_name}");
    self_update::Extract::from_source(&archive_path).extract_file(tmp_dir.path(), &bin_path_in_archive)?;
    let new_exe = tmp_dir.path().join(&bin_path_in_archive);
    verify_downloaded_exe(&new_exe)?;

    // Our own, obviously-named recovery copy — independent of `self_replace`'s
    // internal (hidden, %TEMP%-scattered) relocate-and-schedule-delete
    // bookkeeping — made *before* the one step below that isn't ours to make
    // atomic.
    let current_exe = std::env::current_exe()?;
    let backup_exe = current_exe.with_file_name(format!("open-piano-backup{}", std::env::consts::EXE_SUFFIX));
    std::fs::copy(&current_exe, &backup_exe)?;
    diag::log(Area::Update, format!("backed up current exe to {}", backup_exe.display()));

    match self_update::self_replace::self_replace(&new_exe) {
        Ok(()) => {
            let _ = std::fs::remove_file(&backup_exe); // success: no longer needed
            Ok(())
        }
        Err(e) => Err(format!(
            "{e} — your previous version was saved as {} next to the app; rename it back to {exe_name} to recover",
            backup_exe.display()
        )
        .into()),
    }
}

/// Reject anything that isn't plausibly a real executable for this OS before
/// it goes anywhere near `self_replace` (see [`install_version`] for why that
/// matters).
fn verify_downloaded_exe(path: &std::path::Path) -> Result<(), Box<dyn std::error::Error>> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    if len < MIN_PLAUSIBLE_EXE_BYTES {
        return Err(format!("downloaded exe is only {len} bytes — refusing to install").into());
    }
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic)?;
    check_magic(&magic)
}

/// OS-specific executable-header check. Windows checks the 2-byte `MZ` (DOS/PE)
/// header; macOS accepts a thin or fat (universal) Mach-O header, checked in
/// both byte orders since the on-disk endianness convention differs between
/// the two Mach-O magic families; Linux checks the 4-byte ELF header.
#[cfg(target_os = "windows")]
fn check_magic(magic: &[u8; 4]) -> Result<(), Box<dyn std::error::Error>> {
    if &magic[..2] != b"MZ" {
        return Err("downloaded file is not a valid Windows executable (missing MZ header)".into());
    }
    Ok(())
}

#[cfg(target_os = "macos")]
fn check_magic(magic: &[u8; 4]) -> Result<(), Box<dyn std::error::Error>> {
    const MACHO_MAGICS: [u32; 3] = [0xFEEDFACE, 0xFEEDFACF, 0xCAFEBABE];
    let be = u32::from_be_bytes(*magic);
    let le = u32::from_le_bytes(*magic);
    if !MACHO_MAGICS.contains(&be) && !MACHO_MAGICS.contains(&le) {
        return Err("downloaded file is not a valid Mach-O executable (missing Mach-O/fat header)".into());
    }
    Ok(())
}

#[cfg(target_os = "linux")]
fn check_magic(magic: &[u8; 4]) -> Result<(), Box<dyn std::error::Error>> {
    if magic != b"\x7fELF" {
        return Err("downloaded file is not a valid ELF executable (missing ELF header)".into());
    }
    Ok(())
}

/// Choose which release (if any) to update `current` to, under our pre-1.0
/// policy:
///
/// * A **pre-release** is any `0.x.y` tag — the same `v0.*` rule the release
///   workflow uses to set GitHub's pre-release flag. `1.0.0`+ tags are stable.
///   `self_update`'s `Release` doesn't expose GitHub's `prerelease` boolean, so
///   we classify by the version number; because the workflow keys off the same
///   number, the two can't disagree.
/// * Prefer the highest **stable** release newer than `current`. A stable
///   install only ever moves to a higher stable release.
/// * Only when there is no higher stable release *and* `current` is itself a
///   pre-release do we fall back to the highest **pre-release** newer than
///   `current`. So preview users roll forward across previews, but a stable
///   install is never pulled back onto a preview.
///
/// Returns the chosen version string (no leading `v`), or `None` when there's
/// nothing newer to move to.
fn pick_update(
    current: &str,
    releases: &[self_update::update::Release],
) -> Result<Option<String>, Box<dyn std::error::Error>> {
    use self_update::version::bump_is_greater;

    // Highest release strictly newer than `current` among those `keep` accepts.
    // Compares by version number (not publish date), so an out-of-order release
    // list can't trick us into picking a lower version.
    let newest = |keep: &dyn Fn(&str) -> bool| -> Result<Option<String>, Box<dyn std::error::Error>> {
        let mut best: Option<String> = None;
        for r in releases {
            // A single malformed tag (e.g. `nightly-2026-07-01`, `v0.8`) must
            // not fail the whole check — that would brick auto-update for every
            // installed copy, *including* against the later well-formed release
            // that would fix it. Skip unparseable / not-newer releases instead.
            if !keep(&r.version) || !matches!(bump_is_greater(current, &r.version), Ok(true)) {
                continue;
            }
            let is_better = match &best {
                None => true,
                Some(b) => matches!(bump_is_greater(b, &r.version), Ok(true)),
            };
            if is_better {
                best = Some(r.version.clone());
            }
        }
        Ok(best)
    };

    // Pre-release = any `0.x.y` tag (the workflow's own `v0.*` rule) *or* any
    // tag carrying a semver pre-release suffix (`1.0.0-rc.1`). Classifying the
    // latter as stable would pull stable installs onto release candidates.
    let is_pre = |v: &str| v.starts_with("0.") || v.contains('-');
    let is_stable = |v: &str| !is_pre(v);

    // 1. A higher stable release always wins (for stable and preview users alike).
    if let Some(stable) = newest(&is_stable)? {
        return Ok(Some(stable));
    }
    // 2. Otherwise a preview install may roll forward to a higher preview.
    if is_pre(current) {
        if let Some(pre) = newest(&is_pre)? {
            return Ok(Some(pre));
        }
    }
    Ok(None)
}

/// Relaunch the (already-swapped) executable and exit, so the user lands on the
/// new build without manually reopening. Call from the GUI thread once the state
/// is [`UpdateState::Ready`].
///
/// `self_replace` left the new exe at the original `current_exe()` path, so
/// spawning it starts the updated binary; we then exit to release the old one. If
/// the relaunch can't be set up we still exit — reopening by hand runs the new
/// build all the same.
pub fn restart() -> ! {
    match std::env::current_exe() {
        Ok(exe) => match std::process::Command::new(&exe).spawn() {
            Ok(_) => diag::log(Area::Update, "relaunched updated exe; exiting"),
            Err(e) => diag::log(Area::Update, format!("relaunch spawn failed ({e}); exiting anyway")),
        },
        Err(e) => diag::log(Area::Update, format!("could not resolve current_exe ({e}); exiting anyway")),
    }
    std::process::exit(0);
}
