// SPDX-License-Identifier: AGPL-3.0-only
//! A helper server (vision model, ComfyUI) that starts on its first use and stops after a quiet
//! spell, so it holds no VRAM or RAM between calls. It dies with THME (see `procs`).
//!
//! Ports never clash: the preferred port is used when free, another free port otherwise, and a
//! server the owner already runs on the preferred port (their own ComfyUI) is reused and never
//! stopped. An argument `{port}` is replaced by the port chosen.

use std::ffi::OsString;
use std::net::TcpListener;
use std::path::PathBuf;
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU16, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

pub struct LazyServer {
    name: &'static str,
    exe: PathBuf,
    args: Vec<OsString>,
    cwd: Option<PathBuf>,
    /// Port tried first.
    preferred: u16,
    /// Port in use now.
    port: AtomicU16,
    /// Someone else already served the preferred port: used as it is, never stopped.
    external: AtomicBool,
    /// HTTP path that answers once the server is ready.
    health: &'static str,
    idle: Duration,
    boot: Duration,
    child: Arc<Mutex<Option<Child>>>,
    last_used: Arc<Mutex<Instant>>,
}

impl LazyServer {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &'static str,
        exe: PathBuf,
        args: Vec<OsString>,
        cwd: Option<PathBuf>,
        preferred: u16,
        health: &'static str,
        idle: Duration,
        boot: Duration,
    ) -> Self {
        Self {
            name,
            exe,
            args,
            cwd,
            preferred,
            port: AtomicU16::new(preferred),
            external: AtomicBool::new(false),
            health,
            idle,
            boot,
            child: Arc::new(Mutex::new(None)),
            last_used: Arc::new(Mutex::new(Instant::now())),
        }
    }

    pub fn url(&self, path: &str) -> String {
        format!(
            "http://127.0.0.1:{}{path}",
            self.port.load(Ordering::Relaxed)
        )
    }

    /// Marks the server as in use now, so the idle clock restarts.
    pub fn touch(&self) {
        *self.last_used.lock().unwrap_or_else(|p| p.into_inner()) = Instant::now();
    }

    pub fn running(&self) -> bool {
        let mut c = self.child.lock().unwrap_or_else(|p| p.into_inner());
        c.as_mut().is_some_and(|c| matches!(c.try_wait(), Ok(None)))
    }

    /// `name port 8188 running`, for the service list.
    pub fn status(&self) -> String {
        let state = if self.external.load(Ordering::Relaxed) {
            "external"
        } else if self.running() {
            "running"
        } else {
            "stopped"
        };
        format!(
            "{} port {} {state}",
            self.name,
            self.port.load(Ordering::Relaxed)
        )
    }

    /// Starts the server when it is not running and waits until it answers.
    pub fn ensure(&self) -> Result<(), String> {
        self.touch();
        if self.running() {
            return Ok(());
        }
        // short timeouts: a port held by something that never answers HTTP must not hang the call
        let agent: ureq::Agent = ureq::Agent::config_builder()
            .timeout_global(Some(Duration::from_secs(3)))
            .build()
            .into();
        let probe = format!("http://127.0.0.1:{}{}", self.preferred, self.health);
        if agent.get(&probe).call().is_ok() {
            self.port.store(self.preferred, Ordering::Relaxed);
            self.external.store(true, Ordering::Relaxed);
            return Ok(());
        }
        self.external.store(false, Ordering::Relaxed);
        let port = if TcpListener::bind(("127.0.0.1", self.preferred)).is_ok() {
            self.preferred
        } else {
            TcpListener::bind(("127.0.0.1", 0))
                .and_then(|l| l.local_addr())
                .map_err(|e| format!("no free port: {e}"))?
                .port()
        };
        self.port.store(port, Ordering::Relaxed);
        let mut cmd = super::procs::quiet(Command::new(&self.exe));
        cmd.args(self.args.iter().map(|a| {
            if a == "{port}" {
                port.to_string().into()
            } else {
                a.clone()
            }
        }))
        .stdout(Stdio::null())
        .stderr(Stdio::null());
        if let Some(d) = &self.cwd {
            cmd.current_dir(d);
        }
        let child = cmd
            .spawn()
            .map_err(|e| format!("cannot start {}: {e}", self.exe.display()))?;
        super::procs::adopt(&child);
        *self.child.lock().unwrap_or_else(|p| p.into_inner()) = Some(child);
        let (srv, last, idle) = (
            Arc::clone(&self.child),
            Arc::clone(&self.last_used),
            self.idle,
        );
        std::thread::spawn(move || loop {
            std::thread::sleep(Duration::from_secs(10));
            let quiet = last.lock().unwrap_or_else(|p| p.into_inner()).elapsed() > idle;
            let mut s = srv.lock().unwrap_or_else(|p| p.into_inner());
            let Some(c) = s.as_mut() else { break };
            if quiet || !matches!(c.try_wait(), Ok(None)) {
                let _ = c.kill();
                let _ = c.wait();
                *s = None;
                break;
            }
        });
        let start = Instant::now();
        while start.elapsed() < self.boot {
            if agent.get(&self.url(self.health)).call().is_ok() {
                return Ok(());
            }
            if !self.running() {
                return Err(format!("{} exited early", self.exe.display()));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        Err(format!(
            "{} was not ready in {} s",
            self.exe.display(),
            self.boot.as_secs()
        ))
    }

    /// Stops the server THME started. A server it only reused is left alone.
    pub fn stop(&self) {
        if let Some(c) = self
            .child
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .as_mut()
        {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for LazyServer {
    fn drop(&mut self) {
        self.stop();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_taken_preferred_port_gets_another_free_port() {
        let held = TcpListener::bind(("127.0.0.1", 0)).unwrap();
        let taken = held.local_addr().unwrap().port();
        // a program that cannot start: ensure() must still have chosen a different port first
        let s = LazyServer::new(
            "t",
            "no-such-program".into(),
            vec!["{port}".into()],
            None,
            taken,
            "/",
            Duration::from_secs(1),
            Duration::from_secs(1),
        );
        assert!(s.ensure().is_err());
        assert_ne!(s.port.load(Ordering::Relaxed), taken);
        assert!(s.status().starts_with("t port"));
    }
}
