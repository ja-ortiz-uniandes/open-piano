//! What is known about the connection to the other player, for Help ▸ Send feedback.
//!
//! A session is often bad for reasons outside the app, and half of those are at the
//! other end. So this keeps what the net thread measures and what went wrong, also
//! after the connection is gone, together with the last summary of itself that the
//! other app sent ([`crate::note::Packet::About`]).
//!
//! No names, invite codes or internet addresses: the two players' messages are matched
//! by a [`session_code`], and errors go through the same filter as the technical log.

use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::report;

/// Measured on the net thread every [`crate::net::MEASURE_INTERVAL`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Figures {
    /// Through a relay server instead of straight to the other player.
    pub relayed: bool,
    /// There and back.
    pub delay: Duration,
    /// Of what this side sent since it connected, 0..=1.
    pub lost: f32,
}

impl Figures {
    fn delay_and_loss(&self) -> String {
        format!("delay {} ms, {:.1}% lost", self.delay.as_millis(), self.lost * 100.0)
    }
}

/// The same short code on both sides, worked out from the host's id. The invite code
/// can't be worked out back from it: only 32 bits are left of its 256.
pub fn session_code(host_id: &[u8; 32]) -> String {
    let hash = Sha256::new().chain_update(b"open-piano session").chain_update(host_id).finalize();
    format!("{:02X}{:02X}-{:02X}{:02X}", hash[0], hash[1], hash[2], hash[3])
}

/// Everything since the player last hosted or joined with a different code.
#[derive(Default)]
pub struct Link {
    code: Option<String>,
    hosting: bool,
    started: bool,
    connected: bool,
    connections: u32,
    drops: u32,
    figures: Option<Figures>,
    longest_delay: Duration,
    problem: Option<(String, Instant)>,
    /// What the other app last said about itself.
    other: Option<(String, Instant)>,
}

impl Link {
    /// The player pressed Host or Join.
    pub fn start(&mut self, hosting: bool) {
        if hosting != self.hosting {
            *self = Link::default();
        }
        self.hosting = hosting;
        self.started = true;
        self.connected = false;
    }

    /// Trying the same code again keeps what is known: that is what players do when
    /// the connection is bad, right before they write to us.
    pub fn set_code(&mut self, code: String) {
        if self.code.as_ref().is_some_and(|c| *c != code) {
            *self = Link { hosting: self.hosting, started: true, ..Link::default() };
        }
        self.code = Some(code);
    }

    pub fn connected(&mut self) {
        self.connected = true;
        self.connections += 1;
        self.figures = None;
    }

    pub fn disconnected(&mut self) {
        self.connected = false;
    }

    pub fn measured(&mut self, figures: Figures) {
        self.longest_delay = self.longest_delay.max(figures.delay);
        self.figures = Some(figures);
    }

    /// Something went wrong. `dropped`: it ended a connection.
    pub fn problem(&mut self, what: &str, dropped: bool) {
        self.drops += dropped as u32;
        let what: String = report::without_personal_details(what).chars().take(300).collect();
        self.problem = Some((what.replace(['\r', '\n'], " "), Instant::now()));
    }

    pub fn heard_about(&mut self, other: String) {
        self.other = Some((other, Instant::now()));
    }

    /// What this app tells the other one about itself. Only characters that
    /// [`crate::note::Packet::About`] lets through.
    pub fn about_this_side(&self, input: &str) -> String {
        let mut about = format!("open-piano {}, {}, {input}", env!("CARGO_PKG_VERSION"), report::system());
        if let Some(figures) = self.figures.filter(|_| self.connected) {
            about = format!("{about}, {}", figures.delay_and_loss());
        }
        about
    }

    /// For the feedback window and message. `None` if there was never a session.
    pub fn describe(&self) -> Option<String> {
        if !self.started {
            return None;
        }
        let mut lines = vec![format!(
            "Session {}, {}, {}",
            self.code.as_deref().unwrap_or("without a code"),
            if self.hosting { "hosting" } else { "joining" },
            if self.connected { "connected" } else { "not connected" },
        )];
        if let Some(figures) = &self.figures {
            lines.push(format!(
                "{}: {}, {}, longest delay {} ms",
                if self.connected { "Now" } else { "Before it ended" },
                if figures.relayed { "through a relay" } else { "direct" },
                figures.delay_and_loss(),
                self.longest_delay.as_millis(),
            ));
        }
        lines.push(format!("So far: {}, {}", times("connected", self.connections), times("dropped", self.drops)));
        if let Some((what, when)) = &self.problem {
            lines.push(format!("Last problem, {}: {what}", ago(when.elapsed())));
        }
        lines.push(match &self.other {
            Some((about, when)) => format!("Other player, {}: {about}", ago(when.elapsed())),
            None if self.connections > 0 => {
                "Other player: nothing received (maybe an older version)".to_string()
            }
            None => "Other player: nothing received".to_string(),
        });
        Some(lines.join("\n"))
    }
}

fn times(what: &str, n: u32) -> String {
    match n {
        0 => format!("never {what}"),
        1 => format!("{what} once"),
        n => format!("{what} {n} times"),
    }
}

fn ago(t: Duration) -> String {
    match t.as_secs() {
        0..=9 => "just now".to_string(),
        s @ 10..=119 => format!("{s} s ago"),
        s => format!("{} min ago", s / 60),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::note::Packet;

    const FIGURES: Figures = Figures { relayed: true, delay: Duration::from_millis(80), lost: 0.0125 };

    #[test]
    fn the_code_is_short_and_never_changes() {
        // Two versions of the app have to agree on it.
        assert_eq!(session_code(&[7; 32]), "3179-E7BE");
        assert_ne!(session_code(&[7; 32]), session_code(&[8; 32]));
    }

    #[test]
    fn what_happened_is_kept_after_the_connection_ends() {
        let mut link = Link::default();
        assert_eq!(link.describe(), None);
        link.start(false);
        link.set_code("AAAA-0000".into());
        link.connected();
        link.measured(Figures { delay: Duration::from_millis(300), ..FIGURES });
        link.measured(FIGURES);
        link.heard_about("open-piano 0.14.0, windows x86_64, microphone".into());
        link.problem("lost 192.168.1.20:4433\ntimed out", true);
        link.disconnected();
        let expected = "Session AAAA-0000, joining, not connected\n\
            Before it ended: through a relay, delay 80 ms, 1.2% lost, longest delay 300 ms\n\
            So far: connected once, dropped once\n\
            Last problem, just now: lost <id> timed out\n\
            Other player, just now: open-piano 0.14.0, windows x86_64, microphone";
        assert_eq!(link.describe().unwrap(), expected);

        // Pressing Join again with the same code, then with another one.
        link.start(false);
        link.set_code("AAAA-0000".into());
        assert_eq!(link.describe().unwrap(), expected);
        link.set_code("BBBB-1111".into());
        assert_eq!(
            link.describe().unwrap(),
            "Session BBBB-1111, joining, not connected\nSo far: never connected, never dropped\nOther player: nothing received"
        );
    }

    #[test]
    fn the_summary_for_the_other_side_arrives_whole() {
        let mut link = Link::default();
        link.start(true);
        link.connected();
        link.measured(FIGURES);
        let about = link.about_this_side("MIDI piano");
        assert!(about.ends_with("MIDI piano, delay 80 ms, 1.2% lost"), "{about}");
        let packet = Packet::About(about);
        assert_eq!(Packet::decode(&packet.encode()), Some(packet));
    }
}
