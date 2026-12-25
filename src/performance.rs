//! How much of the computer the app uses.
//!
//! Two things decide nearly all of it: how often the picture is redrawn while
//! something moves, and how often the microphone is analysed. A [`Level`] sets both.
//! The player picks one in Edit ▸ Preferences ▸ Performance, or leaves it on
//! [`Mode::Auto`], where it follows the device: a tablet or a laptop on its battery
//! should last, a desktop or a powerful plugged-in laptop can spend more.
//!
//! Neither changes what is shown or when a key lights up on MIDI input: a note wakes
//! the GUI right away at every level (see `wake.rs`).

use std::sync::atomic::{AtomicU8, Ordering};
use std::time::{Duration, Instant};

/// What the player chose. Saved in the preferences.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Auto,
    SaveBattery,
    Balanced,
    Smoothest,
}

impl Mode {
    pub const ALL: [Mode; 4] = [Mode::Auto, Mode::SaveBattery, Mode::Balanced, Mode::Smoothest];

    pub fn label(self) -> &'static str {
        match self {
            Mode::Auto => "Automatic (recommended)",
            Mode::SaveBattery => Level::SaveBattery.label(),
            Mode::Balanced => Level::Balanced.label(),
            Mode::Smoothest => Level::Smoothest.label(),
        }
    }

    pub fn description(self) -> &'static str {
        match self {
            Mode::Auto => "Chooses for this device, and changes when you plug it in or unplug it.",
            Mode::SaveBattery => "Up to 30 pictures a second. The battery lasts longest.",
            Mode::Balanced => "Up to 60 pictures a second.",
            Mode::Smoothest => {
                "Up to 120 pictures a second if your screen can show them, and notes heard \
                 through a microphone appear slightly sooner. Uses the most power."
            }
        }
    }

    pub fn level(self, device: Device) -> Level {
        match self {
            Mode::Auto => device.level().0,
            Mode::SaveBattery => Level::SaveBattery,
            Mode::Balanced => Level::Balanced,
            Mode::Smoothest => Level::Smoothest,
        }
    }
}

/// What the app actually runs at.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Level {
    SaveBattery,
    Balanced,
    Smoothest,
}

impl Level {
    pub fn label(self) -> &'static str {
        match self {
            Level::SaveBattery => "Save battery",
            Level::Balanced => "Balanced",
            Level::Smoothest => "Smoothest",
        }
    }

    /// Shortest time between two redraws while something moves. The display's own
    /// rate limits it too, so a 60 Hz screen never gets more than 60.
    pub fn frame_interval(self) -> Duration {
        Duration::from_secs(1)
            / match self {
                Level::SaveBattery => 30,
                Level::Balanced => 60,
                Level::Smoothest => 120,
            }
    }

    /// Whether the microphone is always analysed at the short interval, instead of
    /// only while a note is being confirmed (see `HOP_TARGET` in `inference.rs`).
    pub fn eager_listening(self) -> bool {
        self == Level::Smoothest
    }
}

/// What [`Mode::Auto`] looks at.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Device {
    /// Running on its battery right now.
    pub on_battery: bool,
    /// The player turned on the system's own battery saver.
    pub system_saver: bool,
    /// A tablet, or a laptop that turns into one.
    pub tablet: bool,
    /// Logical processor cores.
    pub cores: u8,
}

/// From this many logical cores on, a processor counts as powerful.
const POWERFUL_CORES: u8 = 8;
/// Up to this many, as weak.
const WEAK_CORES: u8 = 2;

impl Device {
    /// The level that suits this device, and why, in words for the player.
    pub fn level(self) -> (Level, &'static str) {
        if self.system_saver {
            (Level::SaveBattery, "your system is saving energy")
        } else if self.on_battery {
            (Level::SaveBattery, "this device is running on its battery")
        } else if self.cores <= WEAK_CORES {
            (Level::SaveBattery, "this device has a small processor")
        } else if self.tablet {
            (Level::Balanced, "this is a tablet that is plugged in")
        } else if self.cores >= POWERFUL_CORES {
            (Level::Smoothest, "this device is powerful and plugged in")
        } else {
            (Level::Balanced, "this device is plugged in")
        }
    }

    fn detect() -> Device {
        let (on_battery, system_saver) = system::power();
        Device {
            on_battery,
            system_saver,
            tablet: system::is_tablet(),
            // Unknown counts as average.
            cores: std::thread::available_parallelism()
                .map_or(4, |n| u8::try_from(n.get()).unwrap_or(u8::MAX)),
        }
    }
}

/// How often to look whether the device was plugged in or unplugged.
const POLL: Duration = Duration::from_secs(5);

/// The parts of a [`Device`] that change while the app runs, kept current by a small
/// thread: on Linux reading them can take long enough to miss a frame.
pub struct Monitor {
    initial: Device,
}

static POWER: AtomicU8 = AtomicU8::new(0);
const ON_BATTERY: u8 = 1;
const SYSTEM_SAVER: u8 = 2;

fn store_power((on_battery, system_saver): (bool, bool)) -> bool {
    let bits = if on_battery { ON_BATTERY } else { 0 } | if system_saver { SYSTEM_SAVER } else { 0 };
    POWER.swap(bits, Ordering::Relaxed) != bits
}

impl Monitor {
    pub fn start() -> Monitor {
        let initial = Device::detect();
        store_power((initial.on_battery, initial.system_saver));
        // Without the thread the first answer simply stays.
        let _ = std::thread::Builder::new().name("power".into()).spawn(|| loop {
            std::thread::sleep(POLL);
            if store_power(system::power()) {
                crate::wake::gui();
            }
        });
        Monitor { initial }
    }

    pub fn device(&self) -> Device {
        let bits = POWER.load(Ordering::Relaxed);
        Device {
            on_battery: bits & ON_BATTERY != 0,
            system_saver: bits & SYSTEM_SAVER != 0,
            ..self.initial
        }
    }
}

/// Spaces out redraws. Keeps a schedule instead of waiting a fixed time after each
/// frame, so small delays don't add up and skip a display refresh now and then.
pub struct Pacer {
    due: Instant,
}

impl Pacer {
    pub fn new(now: Instant) -> Pacer {
        Pacer { due: now }
    }

    /// At the end of a frame that began at `started`: how long from `now` until the
    /// next one. A frame that ran early, for a note say, doesn't move the schedule.
    pub fn until_next(&mut self, started: Instant, now: Instant, interval: Duration) -> Duration {
        // Timers can fire slightly early.
        const EARLY: Duration = Duration::from_millis(1);
        // After a switch from a longer interval, or with a fresh schedule.
        self.due = self.due.min(started + interval);
        if started + EARLY >= self.due {
            self.due += interval;
            if self.due <= started {
                // Far behind (the display is slower, or nothing moved for a while).
                self.due = started + interval;
            }
        }
        self.due.saturating_duration_since(now)
    }
}

#[cfg(target_os = "macos")]
mod system {
    use objc2::rc::Retained;
    use objc2::runtime::{AnyObject, Bool};
    use objc2::{class, msg_send, msg_send_id, sel};

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOPSGetTimeRemainingEstimate() -> f64;
    }
    /// `kIOPSTimeRemainingUnlimited`: plugged in, or no battery at all. On a battery
    /// it is the seconds left, or -1 while the system is still working that out.
    const UNLIMITED: f64 = -2.0;

    /// (on battery, Low Power Mode is on)
    pub fn power() -> (bool, bool) {
        // SAFETY: a plain call without arguments, and documented NSProcessInfo
        // messages, which any thread may send. The property only exists from macOS 12
        // on, so ask first.
        unsafe {
            let on_battery = IOPSGetTimeRemainingEstimate() != UNLIMITED;
            let info: Retained<AnyObject> = msg_send_id![class!(NSProcessInfo), processInfo];
            let getter = sel!(isLowPowerModeEnabled);
            let known: Bool = msg_send![&info, respondsToSelector: getter];
            let saver = known.as_bool() && {
                let on: Bool = msg_send![&info, isLowPowerModeEnabled];
                on.as_bool()
            };
            (on_battery, saver)
        }
    }

    pub fn is_tablet() -> bool {
        false
    }
}

#[cfg(windows)]
mod system {
    /// `SYSTEM_POWER_STATUS`
    #[repr(C)]
    #[derive(Default)]
    struct PowerStatus {
        ac_line: u8,
        battery_flag: u8,
        battery_percent: u8,
        saver: u8,
        battery_life_s: u32,
        battery_full_life_s: u32,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GetSystemPowerStatus(status: *mut PowerStatus) -> i32;
    }
    #[link(name = "powrprof")]
    extern "system" {
        fn PowerDeterminePlatformRoleEx(version: u32) -> i32;
    }
    /// `POWER_PLATFORM_ROLE_V2`, the version that knows about tablets.
    const ROLE_VERSION: u32 = 2;
    /// `PlatformRoleSlate`
    const ROLE_SLATE: i32 = 8;

    /// (on battery, Battery Saver is on)
    pub fn power() -> (bool, bool) {
        let mut status = PowerStatus::default();
        // SAFETY: the struct has the documented layout and outlives the call.
        if unsafe { GetSystemPowerStatus(&mut status) } == 0 {
            return (false, false);
        }
        // 0 = unplugged, 1 = plugged in, 255 = unknown.
        (status.ac_line == 0, status.saver == 1)
    }

    pub fn is_tablet() -> bool {
        // SAFETY: a plain call that returns a number.
        unsafe { PowerDeterminePlatformRoleEx(ROLE_VERSION) == ROLE_SLATE }
    }
}

#[cfg(not(any(windows, target_os = "macos")))]
mod system {
    use std::path::Path;

    /// (on battery, the power-saving profile is on)
    pub fn power() -> (bool, bool) {
        (
            on_battery(Path::new("/sys/class/power_supply")),
            read(Path::new("/sys/firmware/acpi/platform_profile")) == "low-power",
        )
    }

    /// 30 = tablet, 31 = convertible, 32 = detachable (SMBIOS chassis types).
    pub fn is_tablet() -> bool {
        matches!(read(Path::new("/sys/class/dmi/id/chassis_type")).as_str(), "30" | "31" | "32")
    }

    fn read(path: &Path) -> String {
        std::fs::read_to_string(path).map(|s| s.trim().to_string()).unwrap_or_default()
    }

    /// Whether a battery of the computer itself is being used up. Wireless mice and
    /// the like are listed too, marked with the scope "Device".
    pub(super) fn on_battery(supplies: &Path) -> bool {
        std::fs::read_dir(supplies).into_iter().flatten().flatten().any(|supply| {
            let dir = supply.path();
            read(&dir.join("type")) == "Battery"
                && read(&dir.join("scope")) != "Device"
                && read(&dir.join("status")) == "Discharging"
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DESKTOP: Device = Device { on_battery: false, system_saver: false, tablet: false, cores: 16 };

    #[test]
    fn automatic_follows_the_device() {
        let level = |d: Device| Mode::Auto.level(d);
        assert_eq!(level(DESKTOP), Level::Smoothest);
        assert_eq!(level(Device { cores: 4, ..DESKTOP }), Level::Balanced);
        assert_eq!(level(Device { cores: 2, ..DESKTOP }), Level::SaveBattery);
        assert_eq!(level(Device { on_battery: true, ..DESKTOP }), Level::SaveBattery);
        assert_eq!(level(Device { system_saver: true, ..DESKTOP }), Level::SaveBattery);
        assert_eq!(level(Device { tablet: true, ..DESKTOP }), Level::Balanced);
        assert_eq!(level(Device { tablet: true, on_battery: true, ..DESKTOP }), Level::SaveBattery);
    }

    #[test]
    fn a_choice_overrides_the_device() {
        let unplugged = Device { on_battery: true, ..DESKTOP };
        assert_eq!(Mode::Smoothest.level(unplugged), Level::Smoothest);
        assert_eq!(Mode::SaveBattery.level(DESKTOP), Level::SaveBattery);
    }

    #[test]
    fn the_device_can_be_read() {
        assert!(Device::detect().cores > 0);
    }

    /// Frames drawn in one second on a display with this refresh rate. A frame starts
    /// when it is due or when the display took the previous one, whichever is later.
    fn frames_in_a_second(level: Level, refresh_hz: f64) -> usize {
        let start = Instant::now();
        let refresh = 1.0 / refresh_hz;
        let mut pacer = Pacer::new(start);
        let (mut at, mut frames) = (0.0, 0);
        while at < 1.0 {
            frames += 1;
            let begun = start + Duration::from_secs_f64(at);
            let done = begun + Duration::from_millis(2);
            let wait = pacer.until_next(begun, done, level.frame_interval()).as_secs_f64();
            let shown = ((at + 0.002) / refresh).floor() * refresh + refresh;
            // Timers are late by a bit.
            at = shown.max(at + 0.002 + wait + 0.0003);
        }
        frames
    }

    #[test]
    fn redraws_keep_to_the_limit_without_skipping() {
        for (level, refresh_hz, expected) in [
            (Level::SaveBattery, 60.0, 30),
            (Level::SaveBattery, 120.0, 30),
            (Level::Balanced, 60.0, 60),
            (Level::Balanced, 59.94, 60),
            (Level::Balanced, 120.0, 60),
            (Level::Balanced, 144.0, 60),
            (Level::Smoothest, 60.0, 60),
            (Level::Smoothest, 240.0, 120),
        ] {
            let frames = frames_in_a_second(level, refresh_hz);
            assert!(
                frames.abs_diff(expected) <= 2,
                "{level:?} at {refresh_hz} Hz drew {frames}, expected {expected}"
            );
        }
    }

    #[test]
    fn an_early_frame_does_not_move_the_schedule() {
        let t = |ms: u64| Duration::from_millis(ms);
        let start = Instant::now();
        let mut pacer = Pacer::new(start);
        let every = t(30);
        assert_eq!(pacer.until_next(start, start, every), t(30));
        // A note at 10 ms: the scheduled frame still comes at 30 ms.
        assert_eq!(pacer.until_next(start + t(10), start + t(12), every), t(18));
        // Long idle: no burst of missed frames, the next is one interval away.
        assert_eq!(pacer.until_next(start + t(900), start + t(900), every), t(30));
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn only_the_computers_own_battery_counts() {
        let root = std::env::temp_dir().join(format!("open-piano-power-{}", std::process::id()));
        let supply = |name: &str, files: &[(&str, &str)]| {
            let dir = root.join(name);
            std::fs::create_dir_all(&dir).unwrap();
            for (file, text) in files {
                std::fs::write(dir.join(file), format!("{text}\n")).unwrap();
            }
        };
        supply("AC", &[("type", "Mains"), ("online", "0")]);
        supply("mouse", &[("type", "Battery"), ("scope", "Device"), ("status", "Discharging")]);
        supply("BAT0", &[("type", "Battery"), ("status", "Charging")]);
        assert!(!system::on_battery(&root));
        supply("BAT0", &[("status", "Discharging")]);
        assert!(system::on_battery(&root));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
