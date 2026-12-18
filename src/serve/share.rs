// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sharing a served model: with the owner's own devices over Tailscale, or with a friend
//! through a public HTTPS link that closes itself.
//!
//! Tailscale mode: the server listens on the machine's Tailscale address only, so nothing on the
//! local network or the internet can reach it. THME starts nothing in Tailscale and changes none
//! of its settings: it only asks for the address (`tailscale ip -4`).
//!
//! Link modes (`funnel`, `cloudflare`): the server stays on 127.0.0.1 and a tunnel program
//! publishes it. Every request still needs the API key, and the tunnel is closed when the
//! expiry passes or THME stops.

use std::io::{BufRead, BufReader};
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::channel;
use std::time::Duration;

/// The Tailscale command: `THME_TAILSCALE`, the standard Windows install, or `tailscale` on PATH.
fn exe() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("THME_TAILSCALE") {
        return p.into();
    }
    let standard = std::path::PathBuf::from(r"C:\Program Files\Tailscale\tailscale.exe");
    if cfg!(windows) && standard.is_file() {
        return standard;
    }
    "tailscale".into()
}

/// A Tailscale IPv4 address from command output: the first line, inside 100.64.0.0/10.
pub fn parse_tailnet_ip(output: &str) -> Option<String> {
    let line = output.lines().next()?.trim();
    let ip: std::net::Ipv4Addr = line.parse().ok()?;
    let [a, b, ..] = ip.octets();
    (a == 100 && (64..=127).contains(&b)).then(|| line.to_string())
}

/// This machine's Tailscale address, or a plain-words reason why there is none.
pub fn tailnet_ip() -> Result<String, String> {
    // `ip` still prints the saved address while Tailscale is stopped, so ask `status` first
    // (it exits non-zero unless Tailscale is running)
    let up = super::procs::quiet(Command::new(exe()))
        .arg("status")
        .output()
        .map_err(|_| "Tailscale is not installed (or set THME_TAILSCALE to its path)".to_string())?
        .status
        .success();
    if !up {
        return Err(
            "Tailscale is stopped or signed out: start it and sign in, then try again".into(),
        );
    }
    let out = super::procs::quiet(Command::new(exe()))
        .args(["ip", "-4"])
        .output()
        .map_err(|_| {
            "Tailscale is not installed (or set THME_TAILSCALE to its path)".to_string()
        })?;
    parse_tailnet_ip(&String::from_utf8_lossy(&out.stdout)).ok_or_else(|| {
        "Tailscale is stopped or signed out: start it and sign in, then try again".into()
    })
}

/// The first `https://` address in `text` whose host ends with `suffix`.
pub fn find_https_url(text: &str, suffix: &str) -> Option<String> {
    text.split_whitespace()
        .filter_map(|w| w.strip_prefix("https://").map(|_| w))
        .map(|w| w.trim_matches(|c: char| !(c.is_ascii_alphanumeric() || "-.:/_".contains(c))))
        .find(|w| {
            let host = w.trim_start_matches("https://");
            let host = host.split(['/', ':']).next().unwrap_or("");
            host.ends_with(suffix) && host.len() > suffix.len()
        })
        .map(str::to_string)
}

/// A public link to the local server. The link closes when this is dropped.
pub struct Tunnel {
    pub url: String,
    child: Option<Child>,
    funnel: bool,
}

impl Drop for Tunnel {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
        }
        if self.funnel {
            let _ = super::procs::quiet(Command::new(exe()))
                .args(["funnel", "--https=443", "off"])
                .output();
        }
    }
}

/// Tailscale Funnel: publish `port` on this PC's `*.ts.net` name. Funnel must be turned on once
/// in the Tailscale admin console; Tailscale says so in its own words if it is not.
pub fn open_funnel(port: u16) -> Result<Tunnel, String> {
    tailnet_ip()?;
    let out = super::procs::quiet(Command::new(exe()))
        .args(["funnel", "--bg", &port.to_string()])
        .output()
        .map_err(|e| format!("could not run tailscale: {e}"))?;
    let text = format!(
        "{}\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    match find_https_url(&text, ".ts.net") {
        Some(url) if out.status.success() => Ok(Tunnel {
            url,
            child: None,
            funnel: true,
        }),
        _ => Err(format!(
            "Tailscale Funnel did not start: {}",
            text.trim().lines().take(4).collect::<Vec<_>>().join(" ")
        )),
    }
}

/// Where cloudflared is: `THME_CLOUDFLARED`, next to THME, the standard Windows folder, or PATH.
fn cloudflared() -> std::path::PathBuf {
    if let Ok(p) = std::env::var("THME_CLOUDFLARED") {
        return p.into();
    }
    let name = if cfg!(windows) {
        "cloudflared.exe"
    } else {
        "cloudflared"
    };
    let beside = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(name)));
    let standard = std::path::PathBuf::from(r"C:\Program Files (x86)\cloudflared\cloudflared.exe");
    [beside, cfg!(windows).then_some(standard)]
        .into_iter()
        .flatten()
        .find(|p| p.is_file())
        .unwrap_or_else(|| name.into())
}

/// Cloudflare quick tunnel (no account): publish `port` on a random `*.trycloudflare.com` name.
pub fn open_cloudflare(port: u16) -> Result<Tunnel, String> {
    let mut child = super::procs::quiet(Command::new(cloudflared()))
        .args([
            "tunnel",
            "--no-autoupdate",
            "--url",
            &format!("http://127.0.0.1:{port}"),
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|_| {
            "cloudflared was not found: install it, put it next to thme, or set THME_CLOUDFLARED"
                .to_string()
        })?;
    super::procs::adopt(&child);
    let Some(stderr) = child.stderr.take() else {
        let _ = child.kill();
        return Err("cloudflared gave no output".into());
    };
    let (tx, rx) = channel();
    std::thread::spawn(move || {
        // keep reading after the link appears so the program never blocks on a full pipe
        for line in BufReader::new(stderr).lines().map_while(Result::ok) {
            if let Some(u) = find_https_url(&line, ".trycloudflare.com") {
                let _ = tx.send(u);
            }
        }
    });
    match rx.recv_timeout(Duration::from_secs(45)) {
        Ok(url) => Ok(Tunnel {
            url,
            child: Some(child),
            funnel: false,
        }),
        Err(_) => {
            let _ = child.kill();
            Err("cloudflared did not give a link within 45 seconds (is the network up?)".into())
        }
    }
}

/// A fresh random API key (24 bytes as hex).
pub fn new_key() -> String {
    let mut bytes = [0u8; 24];
    if getrandom::fill(&mut bytes).is_err() {
        // no system randomness: refuse to share with a guessable key
        return String::new();
    }
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_tailnet_addresses_are_accepted() {
        assert_eq!(
            parse_tailnet_ip("100.101.102.103\n"),
            Some("100.101.102.103".into())
        );
        assert_eq!(parse_tailnet_ip("100.64.0.1"), Some("100.64.0.1".into()));
        assert_eq!(parse_tailnet_ip("100.128.0.1"), None);
        assert_eq!(parse_tailnet_ip("192.168.1.5"), None);
        assert_eq!(parse_tailnet_ip("Tailscale is stopped."), None);
        assert_eq!(parse_tailnet_ip(""), None);
    }

    #[test]
    fn links_are_found_in_tool_output_and_lookalikes_are_not() {
        let cf = "INF |  https://quiet-river-1234.trycloudflare.com  |";
        assert_eq!(
            find_https_url(cf, ".trycloudflare.com").as_deref(),
            Some("https://quiet-river-1234.trycloudflare.com")
        );
        let ts = "Available on the internet:\n\nhttps://pc-name.tail1234.ts.net/\n|-- / proxy http://127.0.0.1:8080";
        assert_eq!(
            find_https_url(ts, ".ts.net").as_deref(),
            Some("https://pc-name.tail1234.ts.net/")
        );
        assert_eq!(
            find_https_url("https://evil.example.com/.ts.net", ".ts.net"),
            None
        );
        assert_eq!(
            find_https_url("see https://trycloudflare.com now", ".trycloudflare.com"),
            None
        );
        assert_eq!(find_https_url("no link here", ".ts.net"), None);
    }

    #[test]
    fn keys_are_long_hex_and_differ() {
        let (a, b) = (new_key(), new_key());
        assert_eq!(a.len(), 48);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }
}
