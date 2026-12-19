// SPDX-License-Identifier: AGPL-3.0-only
//! The Share page's state machine: Off, Starting, On, Error. The time is always passed in so the
//! countdown and the expiry are pure and testable. The tunnel and the server run on one worker
//! thread behind `crate::serve::share`; stopping sets its flag, and the tunnel closes on drop.

use crate::serve::http::{self, HttpConfig};
use crate::serve::{share, Engine};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;

/// The port the share server uses, apart from the Server page's own port.
pub const SHARE_PORT: u16 = 8090;
/// Expiry choices in minutes; the second is the default.
pub const EXPIRY_MINUTES: [u64; 4] = [15, 60, 240, 1440];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareMode {
    Tailscale,
    Funnel,
    Cloudflare,
}

impl ShareMode {
    pub const ALL: [ShareMode; 3] = [Self::Tailscale, Self::Funnel, Self::Cloudflare];

    pub fn label(self) -> &'static str {
        match self {
            Self::Tailscale => "Own devices on Tailscale",
            Self::Funnel => "Public link via Tailscale Funnel",
            Self::Cloudflare => "Public link via Cloudflare",
        }
    }

    /// Public links are chat only and need the memory off.
    pub fn public(self) -> bool {
        self != Self::Tailscale
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ShareState {
    Off,
    Starting,
    On {
        url: String,
        key: String,
        expires_at: u64,
    },
    Error(String),
}

enum Event {
    Started { url: String, key: String },
    Ended(Option<String>),
}

pub struct ShareCtl {
    pub state: ShareState,
    pub mode: ShareMode,
    /// Index into [`EXPIRY_MINUTES`].
    pub expiry: usize,
    minutes_left: u64,
    stop: Option<Arc<AtomicBool>>,
    rx: Option<Receiver<Event>>,
}

impl Default for ShareCtl {
    fn default() -> Self {
        Self {
            state: ShareState::Off,
            mode: ShareMode::Tailscale,
            expiry: 1,
            minutes_left: 0,
            stop: None,
            rx: None,
        }
    }
}

pub fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
}

pub fn expires_at(now: u64, minutes: u64) -> u64 {
    now.saturating_add(minutes.saturating_mul(60))
}

pub fn remaining(expires_at: u64, now: u64) -> u64 {
    expires_at.saturating_sub(now)
}

/// `59:59`, `1:02:03`, or `expired`.
pub fn countdown_text(secs: u64) -> String {
    match secs {
        0 => "expired".to_string(),
        s if s >= 3600 => format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60),
        s => format!("{:02}:{:02}", s / 60, s % 60),
    }
}

impl ShareCtl {
    pub fn minutes(&self) -> u64 {
        EXPIRY_MINUTES.get(self.expiry).copied().unwrap_or(60)
    }

    /// True while a worker still holds the port, so a new start must wait.
    pub fn busy(&self) -> bool {
        self.rx.is_some()
    }

    pub fn active(&self) -> bool {
        matches!(self.state, ShareState::Starting | ShareState::On { .. })
    }

    /// Starts sharing `engine`. Needs a deliberate call: nothing here runs from saved settings.
    pub fn start(&mut self, engine: Engine, ctx: &eframe::egui::Context) {
        if self.active() || self.busy() {
            return;
        }
        if self.mode.public() && engine.memory().is_some() {
            self.state = ShareState::Error(
                "A public link needs the memory off. Tick \"Load with memory off\" in Options and \
                 load the model again."
                    .to_string(),
            );
            return;
        }
        self.state = ShareState::Starting;
        self.minutes_left = self.minutes();
        let (mode, ctx, minutes) = (self.mode, ctx.clone(), self.minutes_left);
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let (tx, rx) = channel();
        std::thread::spawn(move || {
            let err = run(mode, &engine, minutes, &flag, &tx, &ctx).err();
            let _ = tx.send(Event::Ended(err));
            ctx.request_repaint();
        });
        self.stop = Some(stop);
        self.rx = Some(rx);
    }

    /// Stops the server and drops the tunnel (the worker does that when the flag is seen).
    pub fn stop(&mut self) {
        if let Some(flag) = self.stop.take() {
            flag.store(true, Ordering::SeqCst);
        }
        if self.active() {
            self.state = ShareState::Off;
        }
    }

    pub fn on_started(&mut self, url: String, key: String, now: u64) {
        if self.state == ShareState::Starting {
            let expires_at = expires_at(now, self.minutes_left);
            self.state = ShareState::On {
                url,
                key,
                expires_at,
            };
        }
    }

    /// The worker ended; `err` is why when it failed. Frees the port for a new start.
    pub fn on_ended(&mut self, err: Option<String>) {
        self.stop = None;
        self.rx = None;
        if self.active() {
            self.state = err.map_or(ShareState::Off, ShareState::Error);
        }
    }

    /// Stops when the expiry has passed; returns true when it did.
    pub fn tick(&mut self, now: u64) -> bool {
        let expired = matches!(&self.state, ShareState::On { expires_at, .. } if remaining(*expires_at, now) == 0);
        if expired {
            self.stop();
        }
        expired
    }

    /// Drains the worker's events; call once per frame.
    pub fn poll(&mut self, now: u64) {
        let mut events = Vec::new();
        if let Some(rx) = &self.rx {
            while let Ok(e) = rx.try_recv() {
                events.push(e);
            }
        }
        for e in events {
            match e {
                Event::Started { url, key } => self.on_started(url, key, now),
                Event::Ended(err) => self.on_ended(err),
            }
        }
        self.tick(now);
    }
}

fn run(
    mode: ShareMode,
    engine: &Engine,
    minutes: u64,
    flag: &Arc<AtomicBool>,
    tx: &std::sync::mpsc::Sender<Event>,
    ctx: &eframe::egui::Context,
) -> Result<(), String> {
    let key = share::new_key();
    if key.is_empty() {
        return Err("cannot make an API key (no system randomness)".to_string());
    }
    let listen = if mode == ShareMode::Tailscale {
        format!("{}:{SHARE_PORT}", share::tailnet_ip()?)
    } else {
        format!("127.0.0.1:{SHARE_PORT}")
    };
    let cfg = HttpConfig {
        listen,
        api_key: Some(key.clone()),
        chat_only: mode.public(),
        expires_at: Some(http::expires_at(http::now_secs(), minutes)),
        ..HttpConfig::default()
    };
    let server = http::bind(&cfg).map_err(|e| format!("{e:#}"))?;
    // held until serving ends: dropping it closes the public link
    let tunnel = match mode {
        ShareMode::Tailscale => None,
        ShareMode::Funnel => Some(share::open_funnel(SHARE_PORT)?),
        ShareMode::Cloudflare => Some(share::open_cloudflare(SHARE_PORT)?),
    };
    let url = match &tunnel {
        Some(t) => format!("{}/v1", t.url.trim_end_matches('/')),
        None => format!("http://{}/v1", cfg.listen),
    };
    let _ = tx.send(Event::Started { url, key });
    ctx.request_repaint();
    // the flag may have been set while the tunnel opened
    let result = if flag.load(Ordering::SeqCst) {
        Ok(())
    } else {
        http::serve(&server, engine, &cfg, flag, &|_| {}).map_err(|e| format!("{e:#}"))
    };
    drop(tunnel);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn countdown_formats() {
        assert_eq!(countdown_text(0), "expired");
        assert_eq!(countdown_text(59), "00:59");
        assert_eq!(countdown_text(3599), "59:59");
        assert_eq!(countdown_text(3723), "1:02:03");
    }

    #[test]
    fn expiry_and_remaining_saturate() {
        assert_eq!(expires_at(100, 15), 1000);
        assert_eq!(remaining(1000, 400), 600);
        assert_eq!(remaining(1000, 2000), 0);
        assert_eq!(expires_at(u64::MAX, 15), u64::MAX);
    }

    #[test]
    fn state_machine_runs_off_starting_on_and_expires() {
        let mut c = ShareCtl::default();
        assert_eq!(c.state, ShareState::Off);
        c.state = ShareState::Starting;
        c.minutes_left = 15;
        c.on_started("u".into(), "k".into(), 100);
        assert!(matches!(&c.state, ShareState::On { expires_at, .. } if *expires_at == 1000));
        assert!(!c.tick(999));
        assert!(c.tick(1000));
        assert_eq!(c.state, ShareState::Off);
    }

    #[test]
    fn failure_shows_error_and_stop_returns_to_off() {
        let mut c = ShareCtl {
            state: ShareState::Starting,
            ..ShareCtl::default()
        };
        c.on_ended(Some("no tailscale".into()));
        assert_eq!(c.state, ShareState::Error("no tailscale".into()));
        c.state = ShareState::On {
            url: "u".into(),
            key: "k".into(),
            expires_at: 5,
        };
        c.stop();
        assert_eq!(c.state, ShareState::Off);
    }

    #[test]
    fn default_expiry_is_sixty_minutes() {
        assert_eq!(ShareCtl::default().minutes(), 60);
    }
}
