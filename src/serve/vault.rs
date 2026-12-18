// SPDX-License-Identifier: AGPL-3.0-only
//! A markdown vault for `thme serve`, in the Obsidian layout: a folder of `.md` files (nested
//! folders, `[[wikilinks]]`, front matter all allowed), so the Obsidian app can open the same
//! folder. The engine reads it in three ways:
//!
//! * every note is searched by the memory retrieval (split at headings, source `vault:<path>`);
//! * `AGENTS.md` (or `SYSTEM.md`) at the root is added to the system prompt of every request;
//! * `rooms/<room>.md` holds the standing instructions for one shared room.
//!
//! Clients can list, read and write notes over HTTP, so an agent can save what it learns as
//! plain markdown. Hidden folders (`.obsidian`, `.git`) and names listed in `.thmeignore` are
//! never read, and a path can never leave the vault folder.

use super::memory::{split_chunks, Chunk};
use anyhow::{bail, Result};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

const MAX_FILES: usize = 5000;
const MAX_NOTE_BYTES: u64 = 256 * 1024;
/// Longest instruction file added to a system prompt.
const MAX_INSTRUCTION_CHARS: usize = 8000;

#[derive(Debug)]
struct Note {
    mtime: u64,
    len: u64,
    text: String,
}

#[derive(Debug)]
pub struct Vault {
    dir: PathBuf,
    notes: HashMap<String, Note>,
}

fn mtime_secs(meta: &std::fs::Metadata) -> u64 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_nanos() as u64)
}

/// A note path inside the vault: relative, forward slashes, `.md`, no `..` and no hidden parts.
fn safe_rel(rel: &str) -> Result<String> {
    let rel = rel.replace('\\', "/");
    let ok = rel.to_lowercase().ends_with(".md")
        && !rel.starts_with('/')
        && !rel.contains(':')
        && rel
            .split('/')
            .all(|p| !p.is_empty() && p != ".." && !p.starts_with('.'));
    if !ok {
        bail!("note path must be relative, end in .md and contain no '..' or hidden parts");
    }
    Ok(rel)
}

impl Vault {
    /// A vault over `dir`; nothing is read until [`Self::refresh`].
    pub fn open(dir: PathBuf) -> Self {
        Self {
            dir,
            notes: HashMap::new(),
        }
    }

    fn walk(&self, dir: &Path, ignore: &[String], out: &mut Vec<(String, PathBuf)>) {
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        for e in rd.filter_map(Result::ok) {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || ignore.contains(&name) || out.len() >= MAX_FILES {
                continue;
            }
            let p = e.path();
            if p.is_dir() {
                self.walk(&p, ignore, out);
            } else if name.to_lowercase().ends_with(".md") {
                if let Ok(rel) = p.strip_prefix(&self.dir) {
                    out.push((rel.to_string_lossy().replace('\\', "/"), p));
                }
            }
        }
    }

    /// Rescans the folder; only new or changed files are read. True when anything changed.
    pub fn refresh(&mut self) -> bool {
        let ignore: Vec<String> = std::fs::read_to_string(self.dir.join(".thmeignore"))
            .map(|t| t.lines().map(|l| l.trim().to_string()).collect())
            .unwrap_or_default();
        let mut found = Vec::new();
        self.walk(&self.dir.clone(), &ignore, &mut found);
        let mut changed = found.len() != self.notes.len();
        let mut next = HashMap::new();
        for (rel, path) in found {
            let Ok(meta) = std::fs::metadata(&path) else {
                continue;
            };
            if meta.len() > MAX_NOTE_BYTES {
                continue;
            }
            let (m, l) = (mtime_secs(&meta), meta.len());
            match self.notes.remove(&rel) {
                Some(n) if n.mtime == m && n.len == l => {
                    next.insert(rel, n);
                }
                _ => {
                    if let Ok(text) = std::fs::read_to_string(&path) {
                        changed = true;
                        next.insert(
                            rel,
                            Note {
                                mtime: m,
                                len: l,
                                text,
                            },
                        );
                    }
                }
            }
        }
        self.notes = next;
        changed
    }

    pub fn list(&self) -> Vec<String> {
        let mut v: Vec<String> = self.notes.keys().cloned().collect();
        v.sort();
        v
    }

    pub fn read(&self, rel: &str) -> Result<String> {
        let rel = safe_rel(rel)?;
        match self.notes.get(&rel) {
            Some(n) => Ok(n.text.clone()),
            None => bail!("no note '{rel}'"),
        }
    }

    /// Writes (or appends to) a note and reads it back into the index.
    pub fn write(&mut self, rel: &str, text: &str, append: bool) -> Result<()> {
        let rel = safe_rel(rel)?;
        if text.len() as u64 > MAX_NOTE_BYTES {
            bail!("note is larger than {MAX_NOTE_BYTES} bytes");
        }
        let path = self.dir.join(&rel);
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        if append && path.is_file() {
            let old = std::fs::read_to_string(&path)?;
            std::fs::write(&path, format!("{}\n{text}", old.trim_end()))?;
        } else {
            std::fs::write(&path, text)?;
        }
        self.refresh();
        Ok(())
    }

    /// Every note cut at headings into pieces of at most about 800 characters.
    pub fn chunks(&self) -> Vec<Chunk> {
        let mut out = Vec::new();
        for (rel, note) in &self.notes {
            let title = rel.trim_end_matches(".md");
            let mut section = String::new();
            let mut flush = |s: &mut String| {
                for piece in split_chunks(s) {
                    out.push(Chunk {
                        source: format!("vault:{rel}"),
                        text: format!("{title}: {piece}"),
                    });
                }
                s.clear();
            };
            for line in note.text.lines() {
                if line.starts_with('#') {
                    flush(&mut section);
                }
                section.push_str(line);
                section.push('\n');
            }
            flush(&mut section);
        }
        out
    }

    /// The standing instructions: `AGENTS.md` or `SYSTEM.md` at the root, plus, for a room,
    /// `rooms/<room>.md`. Empty when there are none.
    pub fn instructions(&self, room: Option<&str>) -> String {
        let mut out = String::new();
        let mut add = |label: &str, rel: &str| {
            if let Some(n) = self.notes.get(rel) {
                let t: String = n.text.trim().chars().take(MAX_INSTRUCTION_CHARS).collect();
                if !t.is_empty() {
                    out.push_str(&format!("{label}\n{t}\n\n"));
                }
            }
        };
        if self.notes.contains_key("AGENTS.md") {
            add("Standing instructions (vault AGENTS.md):", "AGENTS.md");
        } else {
            add("Standing instructions (vault SYSTEM.md):", "SYSTEM.md");
        }
        // pinned notes go into every prompt, so the model never has to look them up
        add("Tools and paths (vault tools.md):", "tools.md");
        add("Current status (vault status.md):", "status.md");
        if let Some(id) = room {
            add(
                &format!("Instructions for room {id}:"),
                &format!("rooms/{id}.md"),
            );
        }
        out.trim().to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("thme-vault-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn reads_nested_notes_skips_hidden_and_ignored() {
        let d = temp("scan");
        std::fs::create_dir_all(d.join("games/levels")).unwrap();
        std::fs::create_dir_all(d.join(".obsidian")).unwrap();
        std::fs::create_dir_all(d.join("private")).unwrap();
        std::fs::write(
            d.join("games/levels/forest.md"),
            "# Forest\nTrees and a [[river]].",
        )
        .unwrap();
        std::fs::write(d.join(".obsidian/app.md"), "secret config").unwrap();
        std::fs::write(d.join("private/pw.md"), "do not read").unwrap();
        std::fs::write(d.join(".thmeignore"), "private\n").unwrap();
        let mut v = Vault::open(d.clone());
        assert!(v.refresh());
        assert_eq!(v.list(), vec!["games/levels/forest.md".to_string()]);
        assert!(!v.refresh(), "nothing changed on the second scan");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn paths_cannot_leave_the_vault() {
        let d = temp("paths");
        let mut v = Vault::open(d.clone());
        for bad in [
            "../x.md",
            "/etc/x.md",
            "C:/x.md",
            "a/../../x.md",
            ".hidden/x.md",
            "x.txt",
            "a//b.md",
        ] {
            assert!(v.write(bad, "x", false).is_err(), "{bad} must be refused");
        }
        v.write("notes/ok.md", "# Ok\nfine", false).unwrap();
        v.write("notes/ok.md", "more", true).unwrap();
        assert!(v.read("notes/ok.md").unwrap().contains("more"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn instructions_combine_root_and_room_notes() {
        let d = temp("instr");
        let mut v = Vault::open(d.clone());
        v.write("AGENTS.md", "Always answer in one line.", false)
            .unwrap();
        v.write(
            "rooms/alpha.md",
            "This room builds the forest level.",
            false,
        )
        .unwrap();
        let t = v.instructions(Some("alpha"));
        assert!(t.contains("one line") && t.contains("forest level"));
        assert!(!v.instructions(None).contains("forest level"));
        v.write("tools.md", "Godot lives at /opt/godot.", false)
            .unwrap();
        v.write("status.md", "Branch dev, bug 1 open.", false)
            .unwrap();
        let t = v.instructions(None);
        assert!(t.contains("/opt/godot") && t.contains("bug 1 open"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn chunks_follow_headings_and_name_the_note() {
        let d = temp("chunks");
        let mut v = Vault::open(d.clone());
        v.write(
            "design.md",
            "# Combat\nSwords are fast.\n# Magic\nSpells cost mana.",
            false,
        )
        .unwrap();
        let c = v.chunks();
        assert_eq!(c.len(), 2);
        assert!(c
            .iter()
            .any(|c| c.text.contains("Spells cost mana") && c.source == "vault:design.md"));
        let _ = std::fs::remove_dir_all(d);
    }
}
