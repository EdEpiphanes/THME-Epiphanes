// SPDX-License-Identifier: MIT OR Apache-2.0
//! Sharing a served model with the owner's own devices over Tailscale.
//!
//! The server listens on the machine's Tailscale address only, so nothing on the local network
//! or the internet can reach it, and every request needs a key. THME starts nothing in
//! Tailscale and changes none of its settings: it only asks for the address (`tailscale ip -4`).

use std::process::Command;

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
    fn keys_are_long_hex_and_differ() {
        let (a, b) = (new_key(), new_key());
        assert_eq!(a.len(), 48);
        assert!(a.chars().all(|c| c.is_ascii_hexdigit()));
        assert_ne!(a, b);
    }
}
