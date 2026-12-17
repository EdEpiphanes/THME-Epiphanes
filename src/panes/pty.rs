// SPDX-License-Identifier: AGPL-3.0-only
//! A command running in a pseudo-terminal, emulated by `vt100`, readable as a screen snapshot.

use std::io::{Read, Write};
use std::num::NonZeroU16;
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Instant;

use anyhow::{anyhow, Result};
use portable_pty::{native_pty_system, Child, CommandBuilder, MasterPty, PtySize};

/// One screen cell with the attributes the painter needs.
#[derive(Clone, Debug, PartialEq)]
pub struct SnapshotCell {
    pub text: String,
    pub fg: vt100::Color,
    pub bg: vt100::Color,
    pub bold: bool,
    pub italic: bool,
    pub underline: bool,
    pub inverse: bool,
}

/// A copy of the visible screen, row-major.
#[derive(Clone, Debug)]
pub struct Snapshot {
    pub rows: u16,
    pub cols: u16,
    pub cells: Vec<SnapshotCell>,
    /// (row, col)
    pub cursor: (u16, u16),
    pub cursor_visible: bool,
    pub text: String,
    /// The program asked for bracketed paste (DECSET 2004), so pastes must be wrapped.
    pub bracketed_paste: bool,
}

/// The shell a new pane runs: `cmd.exe` on Windows, otherwise `$SHELL` (or `sh` when unset).
pub fn default_shell() -> String {
    default_shell_from(std::env::var("SHELL").ok().as_deref(), cfg!(windows))
}

fn default_shell_from(env_shell: Option<&str>, windows: bool) -> String {
    if windows {
        return "cmd.exe".to_string();
    }
    env_shell
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or("sh")
        .to_string()
}

struct Shared {
    parser: vt100::Parser,
    last_output: Instant,
}

/// Lock, tolerating a poisoned mutex (the reader thread holds no invariant across a panic).
fn lock(m: &Mutex<Shared>) -> MutexGuard<'_, Shared> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

fn nz(n: u16) -> NonZeroU16 {
    NonZeroU16::new(n.max(1)).unwrap_or(NonZeroU16::MIN)
}

pub struct Pty {
    shared: Arc<Mutex<Shared>>,
    master: Box<dyn MasterPty + Send>,
    writer: Arc<Mutex<Box<dyn Write + Send>>>,
    child: Box<dyn Child + Send + Sync>,
}

impl Pty {
    /// Spawn `program args` in a `rows` x `cols` terminal, optionally in `cwd`.
    pub fn spawn(
        program: &str,
        args: &[&str],
        cwd: Option<&str>,
        rows: u16,
        cols: u16,
    ) -> Result<Self> {
        let (rows, cols) = (rows.max(1), cols.max(1));
        let pair = native_pty_system()
            .openpty(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| anyhow!("open pty: {e}"))?;
        let mut cmd = CommandBuilder::new(program);
        cmd.args(args);
        cmd.env("TERM", "xterm-256color");
        if let Some(dir) = cwd {
            cmd.cwd(dir);
        }
        let child = pair
            .slave
            .spawn_command(cmd)
            .map_err(|e| anyhow!("spawn `{program}`: {e}"))?;
        // Close our copy of the slave so the reader sees EOF when the child exits.
        drop(pair.slave);
        let mut reader = pair
            .master
            .try_clone_reader()
            .map_err(|e| anyhow!("pty reader: {e}"))?;
        let writer = pair
            .master
            .take_writer()
            .map_err(|e| anyhow!("pty writer: {e}"))?;
        let writer = Arc::new(Mutex::new(writer));
        let reply = Arc::clone(&writer);
        let shared = Arc::new(Mutex::new(Shared {
            parser: vt100::Parser::new(nz(rows), nz(cols), 0),
            last_output: Instant::now(),
        }));
        let feed = Arc::clone(&shared);
        std::thread::spawn(move || {
            let mut buf = [0u8; 8192];
            while let Ok(n) = reader.read(&mut buf) {
                if n == 0 {
                    break;
                }
                // ConPTY stalls until the terminal answers its cursor-position query.
                if buf[..n].windows(4).any(|w| w == b"\x1b[6n") {
                    if let Ok(mut w) = reply.lock() {
                        let _ = w.write_all(b"\x1b[1;1R").and_then(|()| w.flush());
                    }
                }
                let mut g = lock(&feed);
                g.parser.process(&buf[..n]);
                g.last_output = Instant::now();
            }
        });
        Ok(Self {
            shared,
            master: pair.master,
            writer,
            child,
        })
    }

    pub fn write_input(&mut self, bytes: &[u8]) -> Result<()> {
        let mut w = self
            .writer
            .lock()
            .map_err(|_| anyhow!("pty writer lock poisoned"))?;
        w.write_all(bytes)?;
        w.flush()?;
        Ok(())
    }

    pub fn resize(&mut self, rows: u16, cols: u16) -> Result<()> {
        let (rows, cols) = (rows.max(1), cols.max(1));
        if lock(&self.shared).parser.screen().size() == (nz(rows), nz(cols)) {
            return Ok(());
        }
        self.master
            .resize(PtySize {
                rows,
                cols,
                pixel_width: 0,
                pixel_height: 0,
            })
            .map_err(|e| anyhow!("resize pty: {e}"))?;
        lock(&self.shared).parser.set_size(nz(rows), nz(cols));
        Ok(())
    }

    pub fn secs_since_output(&self) -> f32 {
        lock(&self.shared).last_output.elapsed().as_secs_f32()
    }

    /// True while the child process has not exited.
    pub fn is_alive(&mut self) -> bool {
        matches!(self.child.try_wait(), Ok(None))
    }

    /// The visible text only, cheap enough to call every frame for the state chip and badge.
    pub fn screen_text(&self) -> String {
        lock(&self.shared).parser.screen().contents()
    }

    pub fn snapshot(&self) -> Snapshot {
        let g = lock(&self.shared);
        let screen = g.parser.screen();
        let (rows, cols) = screen.size();
        let (rows, cols) = (rows.get(), cols.get());
        let mut cells = Vec::with_capacity(rows as usize * cols as usize);
        for r in 0..rows {
            for c in 0..cols {
                cells.push(match screen.cell(r, c) {
                    Some(cell) => SnapshotCell {
                        text: cell.contents().to_string(),
                        fg: cell.fgcolor(),
                        bg: cell.bgcolor(),
                        bold: cell.bold(),
                        italic: cell.italic(),
                        underline: cell.underline(),
                        inverse: cell.inverse(),
                    },
                    None => SnapshotCell {
                        text: String::new(),
                        fg: vt100::Color::Default,
                        bg: vt100::Color::Default,
                        bold: false,
                        italic: false,
                        underline: false,
                        inverse: false,
                    },
                });
            }
        }
        Snapshot {
            rows,
            cols,
            cells,
            cursor: screen.cursor_position(),
            cursor_visible: !screen.hide_cursor(),
            text: screen.contents(),
            bracketed_paste: screen.bracketed_paste(),
        }
    }
}

impl Drop for Pty {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn wait_for(p: &Pty, needle: &str) -> bool {
        for _ in 0..100 {
            if p.snapshot().text.contains(needle) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(100));
        }
        false
    }

    #[test]
    fn runs_command_and_snapshots_output() {
        let (prog, args): (&str, &[&str]) = if cfg!(windows) {
            ("cmd.exe", &["/C", "echo thme-pane-ok"])
        } else {
            ("sh", &["-c", "echo thme-pane-ok"])
        };
        let p = Pty::spawn(prog, args, None, 24, 80).expect("spawn");
        assert!(
            wait_for(&p, "thme-pane-ok"),
            "screen: {:?}",
            p.snapshot().text
        );
        let s = p.snapshot();
        assert_eq!((s.rows, s.cols), (24, 80));
        assert_eq!(s.cells.len(), 24 * 80);
    }

    #[test]
    fn default_shell_is_cmd_on_windows_and_env_shell_elsewhere() {
        assert_eq!(default_shell_from(Some("bin/zsh"), true), "cmd.exe");
        assert_eq!(default_shell_from(Some("bin/zsh"), false), "bin/zsh");
        assert_eq!(default_shell_from(None, false), "sh");
        assert_eq!(default_shell_from(Some("  "), false), "sh");
    }

    #[test]
    fn resize_changes_snapshot_size() {
        let (prog, args): (&str, &[&str]) = if cfg!(windows) {
            ("cmd.exe", &[])
        } else {
            ("sh", &[])
        };
        let mut p = Pty::spawn(prog, args, None, 24, 80).expect("spawn");
        p.resize(10, 40).expect("resize");
        let s = p.snapshot();
        assert_eq!((s.rows, s.cols), (10, 40));
    }
}
