// SPDX-License-Identifier: MIT OR Apache-2.0
//! The Review page: what changed in a project folder, file by file, with the diff in colour.
//!
//! It only runs read-only `git` commands, except the per-file "Revert" button, which asks twice.

use super::{page_heading, panel, style, ShellApp};
use crate::serve::procs;
use eframe::egui::{self, RichText, ScrollArea};
use std::path::Path;
use std::process::Command;

/// Largest diff or file shown, so one huge file cannot freeze the window.
const MAX_BYTES: usize = 300_000;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Change {
    pub path: String,
    /// `M` modified, `A` added, `D` deleted, `R` renamed, `?` untracked, `U` conflict.
    pub kind: char,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineKind {
    Header,
    Hunk,
    Add,
    Del,
    Context,
}

/// Changed files from `git status --porcelain=v1 -z` output.
pub fn parse_status(out: &str) -> Vec<Change> {
    let mut changes = Vec::new();
    let mut parts = out.split('\0').filter(|p| !p.is_empty());
    while let Some(entry) = parts.next() {
        let mut chars = entry.chars();
        let (x, y) = (chars.next().unwrap_or(' '), chars.next().unwrap_or(' '));
        let path = entry.get(3..).unwrap_or("").to_string();
        if x == 'R' || x == 'C' || y == 'R' || y == 'C' {
            parts.next(); // the old name follows the new one
        }
        let kind = match (x, y) {
            ('?', '?') => '?',
            ('U', _) | (_, 'U') | ('A', 'A') | ('D', 'D') => 'U',
            ('R', _) | (_, 'R') => 'R',
            ('A', _) => 'A',
            ('D', _) | (_, 'D') => 'D',
            _ => 'M',
        };
        if !path.is_empty() {
            changes.push(Change { path, kind });
        }
    }
    changes.sort_by(|a, b| a.path.cmp(&b.path));
    changes
}

pub fn classify(line: &str) -> LineKind {
    if line.starts_with("@@") {
        LineKind::Hunk
    } else if [
        "diff ",
        "index ",
        "+++",
        "---",
        "new file",
        "deleted file",
        "similarity",
        "rename ",
    ]
    .iter()
    .any(|p| line.starts_with(p))
    {
        LineKind::Header
    } else if line.starts_with('+') {
        LineKind::Add
    } else if line.starts_with('-') {
        LineKind::Del
    } else {
        LineKind::Context
    }
}

fn git(dir: &Path, args: &[&str]) -> Result<String, String> {
    let out = procs::quiet(Command::new("git"))
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .map_err(|_| "git is not installed or not on PATH".to_string())?;
    if !out.status.success() {
        let err = String::from_utf8_lossy(&out.stderr);
        return Err(err.lines().next().unwrap_or("git failed").to_string());
    }
    let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
    if text.len() > MAX_BYTES {
        let cut = (0..=MAX_BYTES)
            .rev()
            .find(|i| text.is_char_boundary(*i))
            .unwrap_or(0);
        text.truncate(cut);
        text.push_str("\n... (cut: the diff is larger than 300 KB)\n");
    }
    Ok(text)
}

/// The diff of one file against the last commit (staged and unstaged together). An untracked
/// file is shown as all added.
pub fn file_diff(dir: &Path, change: &Change) -> Result<String, String> {
    if change.kind == '?' {
        let bytes = std::fs::read(dir.join(&change.path)).map_err(|e| e.to_string())?;
        let head = &bytes[..bytes.len().min(MAX_BYTES)];
        if head.contains(&0) {
            return Ok("(binary file)".into());
        }
        let body = String::from_utf8_lossy(head);
        return Ok(format!(
            "new file {}\n@@ -0,0 +1,{} @@\n{}",
            change.path,
            body.lines().count(),
            body.lines().map(|l| format!("+{l}\n")).collect::<String>()
        ));
    }
    git(dir, &["diff", "HEAD", "--", &change.path])
}

#[derive(Default)]
pub struct ReviewState {
    pub folder: String,
    pub changes: Vec<Change>,
    pub selected: Option<usize>,
    pub diff: Vec<(LineKind, String)>,
    pub message: String,
    /// The file the first "Revert" click was on; the second click on the same one does it.
    armed: Option<String>,
}

impl ReviewState {
    fn dir(&self) -> std::path::PathBuf {
        let f = self.folder.trim();
        if f.is_empty() {
            ".".into()
        } else {
            f.into()
        }
    }

    pub fn refresh(&mut self) {
        self.armed = None;
        match git(&self.dir(), &["status", "--porcelain=v1", "-z"]) {
            Ok(out) => {
                self.changes = parse_status(&out);
                self.message = if self.changes.is_empty() {
                    "Nothing changed since the last commit.".into()
                } else {
                    format!("{} changed file(s)", self.changes.len())
                };
                let keep = self.selected.filter(|i| *i < self.changes.len());
                self.select(keep);
            }
            Err(e) => {
                self.changes.clear();
                self.diff.clear();
                self.message = format!("Cannot read this folder: {e}");
            }
        }
    }

    fn select(&mut self, index: Option<usize>) {
        self.selected = index;
        self.armed = None;
        self.diff = match index.and_then(|i| self.changes.get(i)) {
            Some(c) => match file_diff(&self.dir(), c) {
                Ok(d) => d.lines().map(|l| (classify(l), l.to_string())).collect(),
                Err(e) => vec![(LineKind::Context, format!("cannot show this file: {e}"))],
            },
            None => Vec::new(),
        };
    }

    /// Throw away the changes to one tracked file. Returns a note for the user.
    fn revert(&mut self, i: usize) {
        let Some(c) = self.changes.get(i).cloned() else {
            return;
        };
        self.message = if c.kind == '?' {
            "Untracked files are not reverted here (nothing to go back to).".into()
        } else {
            match git(&self.dir(), &["checkout", "HEAD", "--", &c.path]) {
                Ok(_) => format!("Reverted {}", c.path),
                Err(e) => format!("Could not revert {}: {e}", c.path),
            }
        };
        let note = std::mem::take(&mut self.message);
        self.refresh();
        self.message = note;
    }
}

fn kind_color(k: char) -> egui::Color32 {
    match k {
        'A' | '?' => style::OK,
        'D' | 'U' => style::ACCENT,
        _ => style::PAPER,
    }
}

impl ShellApp {
    pub(super) fn review_page(&mut self, ui: &mut egui::Ui) {
        page_heading(
            ui,
            "Review",
            "See what changed in a project folder and check it before you keep it.",
        );
        let r = &mut self.review;
        panel().show(ui, |ui| {
            ui.horizontal(|ui| {
                ui.label("Project folder");
                let width = (ui.available_width() - 190.0).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut r.folder)
                        .desired_width(width)
                        .hint_text("a git folder (empty means the folder THME started in)"),
                );
                if ui.button("Browse...").clicked() {
                    if let Some(p) = rfd::FileDialog::new().pick_folder() {
                        r.folder = p.to_string_lossy().into_owned();
                        r.refresh();
                    }
                }
                if ui.button("Refresh").clicked() {
                    r.refresh();
                }
            });
            if !r.message.is_empty() {
                ui.label(RichText::new(&r.message).color(style::MUTED));
            }
        });
        ui.add_space(8.0);
        ui.columns(2, |cols| {
            let mut pick = None;
            cols[0].label(RichText::new("Changed files").strong().color(style::PAPER));
            ScrollArea::vertical()
                .id_salt("review-files")
                .show(&mut cols[0], |ui| {
                    for (i, c) in r.changes.iter().enumerate() {
                        let text = RichText::new(format!("{}  {}", c.kind, c.path))
                            .monospace()
                            .color(kind_color(c.kind));
                        if ui.selectable_label(r.selected == Some(i), text).clicked() {
                            pick = Some(i);
                        }
                    }
                });
            if let Some(i) = pick {
                r.select(Some(i));
            }
            cols[1].horizontal(|ui| {
                ui.label(RichText::new("Diff").strong().color(style::PAPER));
                if let Some(i) = r.selected {
                    let path = r.changes.get(i).map(|c| c.path.clone()).unwrap_or_default();
                    let armed = r.armed.as_deref() == Some(path.as_str());
                    let label = if armed {
                        "Click again to revert"
                    } else {
                        "Revert this file"
                    };
                    if ui.button(label).clicked() {
                        if armed {
                            r.revert(i);
                        } else {
                            r.armed = Some(path);
                        }
                    }
                    if ui.button("Copy diff").clicked() {
                        let text = r
                            .diff
                            .iter()
                            .map(|(_, l)| l.as_str())
                            .collect::<Vec<_>>()
                            .join("\n");
                        ui.ctx().copy_text(text);
                    }
                }
            });
            let row_h = cols[1].text_style_height(&egui::TextStyle::Monospace) + 2.0;
            ScrollArea::both().id_salt("review-diff").show_rows(
                &mut cols[1],
                row_h,
                r.diff.len(),
                |ui, range| {
                    for (kind, line) in &r.diff[range] {
                        let color = match kind {
                            LineKind::Add => style::OK,
                            LineKind::Del => style::ACCENT,
                            LineKind::Hunk => egui::Color32::from_rgb(120, 170, 255),
                            LineKind::Header => style::MUTED,
                            LineKind::Context => style::PAPER,
                        };
                        ui.add(
                            egui::Label::new(RichText::new(line).monospace().color(color))
                                .wrap_mode(egui::TextWrapMode::Extend),
                        );
                    }
                },
            );
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn status_parsing_handles_kinds_renames_and_spaces() {
        let out = " M src/a.rs\0A  new file.txt\0?? notes.md\0 D gone.rs\0R  moved.rs\0was.rs\0UU clash.rs\0";
        let c = parse_status(out);
        let get = |p: &str| c.iter().find(|x| x.path == p).map(|x| x.kind);
        assert_eq!(get("src/a.rs"), Some('M'));
        assert_eq!(get("new file.txt"), Some('A'));
        assert_eq!(get("notes.md"), Some('?'));
        assert_eq!(get("gone.rs"), Some('D'));
        assert_eq!(get("moved.rs"), Some('R'));
        assert_eq!(get("clash.rs"), Some('U'));
        assert_eq!(get("was.rs"), None);
        assert_eq!(c.len(), 6);
    }

    #[test]
    fn diff_lines_are_classified() {
        assert_eq!(classify("@@ -1,2 +1,3 @@"), LineKind::Hunk);
        assert_eq!(classify("+++ b/x"), LineKind::Header);
        assert_eq!(classify("--- a/x"), LineKind::Header);
        assert_eq!(classify("+let a = 1;"), LineKind::Add);
        assert_eq!(classify("-let a = 0;"), LineKind::Del);
        assert_eq!(classify(" unchanged"), LineKind::Context);
    }

    #[test]
    fn a_real_repo_shows_modified_untracked_and_reverts() {
        let dir = std::env::temp_dir().join(format!("thme-review-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = |a: &[&str]| git(&dir, a).unwrap();
        run(&["init", "-q"]);
        run(&["config", "user.email", "t@example.com"]);
        run(&["config", "user.name", "t"]);
        std::fs::write(dir.join("a.txt"), "one\n").unwrap();
        run(&["add", "a.txt"]);
        run(&["commit", "-q", "-m", "first"]);
        std::fs::write(dir.join("a.txt"), "two\n").unwrap();
        std::fs::write(dir.join("b.txt"), "fresh\n").unwrap();
        let mut s = ReviewState {
            folder: dir.to_string_lossy().into_owned(),
            ..Default::default()
        };
        s.refresh();
        assert_eq!(s.changes.len(), 2);
        s.select(Some(0));
        assert!(s
            .diff
            .iter()
            .any(|(k, l)| *k == LineKind::Add && l == "+two"));
        assert!(s
            .diff
            .iter()
            .any(|(k, l)| *k == LineKind::Del && l == "-one"));
        s.select(Some(1));
        assert!(s
            .diff
            .iter()
            .any(|(k, l)| *k == LineKind::Add && l == "+fresh"));
        s.revert(0);
        assert_eq!(
            std::fs::read_to_string(dir.join("a.txt"))
                .unwrap()
                .replace("\r\n", "\n"),
            "one\n"
        );
        assert_eq!(s.changes.len(), 1);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
