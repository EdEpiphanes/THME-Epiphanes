// SPDX-License-Identifier: AGPL-3.0-only
//! egui widget that shows a `PaneSet` of PTY terminals and forwards keyboard input to the focused one.

use std::collections::HashMap;

use eframe::egui::{self, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};

use super::shell::style;
use crate::panes::{
    default_shell, detect_state, needs_input, AgentState, Dir, PaneId, PaneSet, Pty, Snapshot,
};

const FONT_SIZE: f32 = 13.0;
const CHIP_H: f32 = 18.0;
const GAP: f32 = 3.0;
/// Titles are cut to this many characters so they stay clear of the state chip.
const TITLE_CHARS: usize = 24;

/// Colours the pane widget paints with. The shell passes its ink palette, so panes match it.
#[derive(Clone, Copy, Debug)]
pub struct PaneColors {
    /// Screen background.
    pub ink: Color32,
    /// Chip background for idle and exited panes.
    pub panel: Color32,
    pub text: Color32,
    pub muted: Color32,
    /// Focus border, and the chip of a pane that needs input.
    pub accent: Color32,
}

impl PaneColors {
    pub fn shell() -> Self {
        Self {
            ink: style::INK,
            panel: style::INK_PANEL,
            text: style::PAPER,
            muted: style::MUTED,
            accent: style::ACCENT,
        }
    }
}

/// An app action on the terminals page, bound to a Ctrl+Shift chord.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PaneAction {
    SplitRight,
    SplitDown,
    Close,
    NextPane,
}

/// Ctrl+Shift+R split right, Ctrl+Shift+D split down, Ctrl+Shift+W close, Ctrl+Shift+N next pane.
/// Every other key, Esc included, goes to the program in the focused pane.
pub fn shortcut(key: egui::Key, m: egui::Modifiers) -> Option<PaneAction> {
    if !(m.ctrl && m.shift && !m.alt) {
        return None;
    }
    match key {
        egui::Key::R => Some(PaneAction::SplitRight),
        egui::Key::D => Some(PaneAction::SplitDown),
        egui::Key::W => Some(PaneAction::Close),
        egui::Key::N => Some(PaneAction::NextPane),
        _ => None,
    }
}

/// Owns the layout and one PTY per pane.
#[derive(Default)]
pub struct PaneView {
    panes: PaneSet,
    ptys: HashMap<PaneId, Pty>,
    titles: HashMap<PaneId, String>,
    error: Option<String>,
}

impl PaneView {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn panes_mut(&mut self) -> &mut PaneSet {
        &mut self.panes
    }

    /// The last failure to start a pane, shown on the page until the next attempt.
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }

    pub fn has_panes(&self) -> bool {
        !self.ptys.is_empty()
    }

    /// Split the focused pane and run `program` in the new one.
    pub fn spawn(
        &mut self,
        dir: Dir,
        program: &str,
        args: &[&str],
        cwd: Option<&str>,
    ) -> anyhow::Result<PaneId> {
        let pty = Pty::spawn(program, args, cwd, 24, 80)?;
        let id = self.panes.add(dir);
        self.titles.insert(id, title_for(program, args));
        self.ptys.insert(id, pty);
        Ok(id)
    }

    /// Like `spawn`, but a failure is kept for the page to show instead of returned.
    pub fn launch(&mut self, dir: Dir, program: &str, args: &[&str]) {
        self.error = self
            .spawn(dir, program, args, None)
            .err()
            .map(|e| format!("{e:#}"));
    }

    /// Split with the user's default shell; with no panes yet, this starts the first one.
    pub fn split(&mut self, dir: Dir) {
        self.launch(dir, &default_shell(), &[]);
    }

    pub fn close(&mut self, id: PaneId) {
        self.panes.close(id);
        self.ptys.remove(&id);
        self.titles.remove(&id);
    }

    pub fn close_focused(&mut self) {
        if let Some(id) = self.panes.focused() {
            self.close(id);
        }
    }

    pub fn next_pane(&mut self) {
        self.panes.focus_next();
    }

    /// Runs the Ctrl+Shift shortcuts from this frame's input and removes them from the input, so
    /// the page's widgets and the focused program never see them. Call before drawing the page.
    pub fn handle_shortcuts(&mut self, ctx: &egui::Context) {
        let actions = ctx.input_mut(|i| {
            let mut found = Vec::new();
            i.events.retain(|ev| match ev {
                egui::Event::Key {
                    key,
                    pressed: true,
                    modifiers,
                    ..
                } => match shortcut(*key, *modifiers) {
                    Some(action) => {
                        found.push(action);
                        false
                    }
                    None => true,
                },
                _ => true,
            });
            found
        });
        for action in actions {
            match action {
                PaneAction::SplitRight => self.split(Dir::Horizontal),
                PaneAction::SplitDown => self.split(Dir::Vertical),
                PaneAction::Close => self.close_focused(),
                PaneAction::NextPane => self.next_pane(),
            }
        }
    }

    /// Panes whose program waits for the user. Works without the page on screen.
    pub fn needs_input_count(&mut self) -> usize {
        self.ptys
            .values_mut()
            .map(|p| {
                let (alive, state) = pane_state(p);
                usize::from(needs_input(alive, state))
            })
            .sum()
    }

    /// True while any live pane is printing output.
    pub fn any_working(&mut self) -> bool {
        self.ptys
            .values_mut()
            .any(|p| pane_state(p) == (true, AgentState::Working))
    }

    /// Paint every pane inside the available space and handle input for the focused one.
    pub fn ui(&mut self, ui: &mut egui::Ui, colors: &PaneColors) {
        let area = ui.available_rect_before_wrap();
        ui.allocate_rect(area, Sense::hover());
        let unit = crate::panes::Rect {
            x: area.min.x,
            y: area.min.y,
            w: area.width(),
            h: area.height(),
        };
        let focused = self.panes.focused();
        let (cw, ch) = cell_size(ui);
        let mut clicked = None;
        for (id, r) in self.panes.rects(unit) {
            let rect = Rect::from_min_size(Pos2::new(r.x, r.y), Vec2::new(r.w, r.h)).shrink(GAP);
            let Some(pty) = self.ptys.get_mut(&id) else {
                continue;
            };
            let body = Rect::from_min_max(
                rect.min + Vec2::new(4.0, CHIP_H + 2.0),
                rect.max - Vec2::splat(4.0),
            );
            let (rows, cols) = ((body.height() / ch) as u16, (body.width() / cw) as u16);
            if let Err(e) = pty.resize(rows, cols) {
                log_once(&e);
            }
            // One snapshot per frame serves the state, the paint and the paste mode.
            let snap = pty.snapshot();
            let widget = ui.interact(rect, ui.scope_id().with(("pane", id)), Sense::click());
            if widget.clicked() {
                clicked = Some(id);
            }
            let is_focus = focused == Some(id);
            // The focused pane takes the keyboard on a click or when nothing else holds it, so
            // the command field above the panes can be typed into.
            let other_holds_keys = ui.memory(|m| m.focused().is_some_and(|f| f != widget.id));
            if widget.clicked() {
                widget.request_focus();
            }
            if is_focus && !other_holds_keys {
                widget.request_focus();
                lock_keys(ui.ctx(), widget.id);
            }
            let has_keys = ui.memory(|m| m.has_focus(widget.id));
            let alive = pty.is_alive();
            let state = detect_state(&snap.text, pty.secs_since_output());
            let painter = ui.painter_at(rect);
            let border = if is_focus {
                colors.accent
            } else {
                colors.muted
            };
            painter.rect(
                rect,
                4.0,
                colors.ink,
                Stroke::new(1.0, border),
                egui::StrokeKind::Inside,
            );
            let title = self.titles.get(&id).map_or("", String::as_str);
            paint_chip(&painter, rect, title, alive, state, colors);
            paint_screen(&painter, body, &snap, (cw, ch), colors, is_focus);
            if is_focus && has_keys && alive {
                let bytes = ui
                    .ctx()
                    .input(|i| keys_to_bytes(&i.events, i.modifiers, snap.bracketed_paste));
                if !bytes.is_empty() {
                    if let Err(e) = pty.write_input(&bytes) {
                        log_once(&e);
                    }
                }
            }
        }
        if let Some(id) = clicked {
            self.panes.focus(id);
        }
    }
}

/// Liveness and the agent state of one pane, read from its screen.
fn pane_state(pty: &mut Pty) -> (bool, AgentState) {
    let alive = pty.is_alive();
    (
        alive,
        detect_state(&pty.screen_text(), pty.secs_since_output()),
    )
}

/// Pane title: the program's file name followed by its arguments.
fn title_for(program: &str, args: &[&str]) -> String {
    let name = std::path::Path::new(program)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(program);
    std::iter::once(name)
        .chain(args.iter().copied())
        .collect::<Vec<_>>()
        .join(" ")
}

fn log_once(e: &anyhow::Error) {
    eprintln!("panes: {e:#}");
}

fn lock_keys(ctx: &egui::Context, id: egui::Id) {
    let filter = egui::EventFilter {
        tab: true,
        horizontal_arrows: true,
        vertical_arrows: true,
        escape: true,
    };
    ctx.memory_mut(|m| m.set_focus_lock_filter(id, filter));
}

fn cell_size(ui: &egui::Ui) -> (f32, f32) {
    let g = ui
        .painter()
        .layout_no_wrap("M".into(), FontId::monospace(FONT_SIZE), Color32::WHITE);
    (g.size().x.max(1.0), g.size().y.max(1.0))
}

fn paint_chip(
    p: &egui::Painter,
    rect: Rect,
    title: &str,
    alive: bool,
    state: AgentState,
    c: &PaneColors,
) {
    // Ink on paper or accent, and muted on panel, so every chip label passes WCAG AA.
    let (label, fill, text) = match (alive, state) {
        (false, _) => ("exited", c.panel, c.muted),
        (true, AgentState::Idle) => (state.label(), c.panel, c.muted),
        (true, AgentState::Working) => (state.label(), c.text, c.ink),
        (true, AgentState::NeedsInput) => (state.label(), c.accent, c.ink),
    };
    let font = FontId::proportional(11.0);
    let title: String = title.chars().take(TITLE_CHARS).collect();
    p.text(
        rect.min + Vec2::new(6.0, 2.0),
        egui::Align2::LEFT_TOP,
        title,
        font.clone(),
        c.text,
    );
    let chip = Rect::from_min_size(
        Pos2::new(rect.max.x - 86.0, rect.min.y + 2.0),
        Vec2::new(80.0, CHIP_H - 4.0),
    );
    p.rect_filled(chip, 8.0, fill);
    p.text(
        chip.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font,
        text,
    );
}

fn paint_screen(
    p: &egui::Painter,
    body: Rect,
    snap: &Snapshot,
    (cw, ch): (f32, f32),
    c: &PaneColors,
    focus: bool,
) {
    let font = FontId::monospace(FONT_SIZE);
    for r in 0..snap.rows {
        for col in 0..snap.cols {
            let Some(cell) = snap
                .cells
                .get(r as usize * snap.cols as usize + col as usize)
            else {
                continue;
            };
            let (mut fg, mut bg) = (
                to_color(cell.fg, c.text, cell.bold),
                to_color(cell.bg, Color32::TRANSPARENT, false),
            );
            if cell.inverse {
                (fg, bg) = (
                    if bg == Color32::TRANSPARENT {
                        c.ink
                    } else {
                        bg
                    },
                    fg,
                );
            }
            let pos = body.min + Vec2::new(col as f32 * cw, r as f32 * ch);
            if bg != Color32::TRANSPARENT {
                p.rect_filled(Rect::from_min_size(pos, Vec2::new(cw, ch)), 0.0, bg);
            }
            if !cell.text.is_empty() && cell.text != " " {
                p.text(pos, egui::Align2::LEFT_TOP, &cell.text, font.clone(), fg);
                if cell.underline {
                    let y = pos.y + ch - 1.0;
                    p.line_segment(
                        [Pos2::new(pos.x, y), Pos2::new(pos.x + cw, y)],
                        Stroke::new(1.0, fg),
                    );
                }
            }
        }
    }
    if focus && snap.cursor_visible {
        let (r, col) = snap.cursor;
        let pos = body.min + Vec2::new(col as f32 * cw, r as f32 * ch);
        p.rect_filled(
            Rect::from_min_size(pos, Vec2::new(cw, ch)),
            0.0,
            c.text.gamma_multiply(0.6),
        );
    }
}

/// Standard xterm 256-colour table.
fn to_color(c: vt100::Color, default: Color32, bold: bool) -> Color32 {
    match c {
        vt100::Color::Default => default,
        vt100::Color::Rgb(r, g, b) => Color32::from_rgb(r, g, b),
        vt100::Color::Idx(i) => indexed(if bold && i < 8 { i + 8 } else { i }),
    }
}

fn indexed(i: u8) -> Color32 {
    const BASE: [(u8, u8, u8); 16] = [
        (0, 0, 0),
        (205, 49, 49),
        (13, 188, 121),
        (229, 229, 16),
        (36, 114, 200),
        (188, 63, 188),
        (17, 168, 205),
        (229, 229, 229),
        (102, 102, 102),
        (241, 76, 76),
        (35, 209, 139),
        (245, 245, 67),
        (59, 142, 234),
        (214, 112, 214),
        (41, 184, 219),
        (255, 255, 255),
    ];
    match i {
        0..=15 => {
            let (r, g, b) = BASE[i as usize];
            Color32::from_rgb(r, g, b)
        }
        16..=231 => {
            let n = i - 16;
            let lvl = |v: u8| if v == 0 { 0 } else { 55 + v * 40 };
            Color32::from_rgb(lvl(n / 36), lvl(n / 6 % 6), lvl(n % 6))
        }
        _ => {
            let v = 8 + (i - 232) * 10;
            Color32::from_rgb(v, v, v)
        }
    }
}

/// Translate egui input events into the bytes a terminal expects. `m` is the frame's modifiers
/// and `bracketed` says whether the program asked for bracketed paste.
fn keys_to_bytes(events: &[egui::Event], m: egui::Modifiers, bracketed: bool) -> Vec<u8> {
    let mut out = Vec::new();
    for ev in events {
        match ev {
            // Ctrl or Alt alone is a chord: its letter arrives as a key, so the text is dropped.
            // Ctrl+Alt is AltGr on many layouts and does type characters.
            egui::Event::Text(t) if m.ctrl == m.alt => out.extend_from_slice(t.as_bytes()),
            egui::Event::Paste(t) if bracketed => {
                out.extend_from_slice(b"\x1b[200~");
                // A pasted end marker would close the bracket early, so it is removed.
                out.extend_from_slice(t.replace("\x1b[201~", "").as_bytes());
                out.extend_from_slice(b"\x1b[201~");
            }
            egui::Event::Paste(t) => out.extend_from_slice(t.as_bytes()),
            egui::Event::Copy => out.push(0x03),
            egui::Event::Cut => out.push(0x18),
            egui::Event::Key {
                key,
                pressed: true,
                modifiers,
                ..
            } => out.extend(key_bytes(*key, *modifiers)),
            _ => {}
        }
    }
    out
}

fn key_bytes(key: egui::Key, m: egui::Modifiers) -> Vec<u8> {
    use egui::Key::*;
    let seq: &[u8] = match key {
        Enter => b"\r",
        Backspace => &[0x7f],
        Tab if m.shift => b"\x1b[Z",
        Tab => b"\t",
        Escape => &[0x1b],
        ArrowUp => b"\x1b[A",
        ArrowDown => b"\x1b[B",
        ArrowRight => b"\x1b[C",
        ArrowLeft => b"\x1b[D",
        Home => b"\x1b[H",
        End => b"\x1b[F",
        Insert => b"\x1b[2~",
        Delete => b"\x1b[3~",
        PageUp => b"\x1b[5~",
        PageDown => b"\x1b[6~",
        F1 => b"\x1bOP",
        F2 => b"\x1bOQ",
        F3 => b"\x1bOR",
        F4 => b"\x1bOS",
        F5 => b"\x1b[15~",
        F6 => b"\x1b[17~",
        F7 => b"\x1b[18~",
        F8 => b"\x1b[19~",
        F9 => b"\x1b[20~",
        F10 => b"\x1b[21~",
        F11 => b"\x1b[23~",
        F12 => b"\x1b[24~",
        _ => return char_bytes(key, m),
    };
    // Alt sends ESC before the key, as xterm does.
    if m.alt && !m.ctrl {
        let mut v = vec![0x1b];
        v.extend_from_slice(seq);
        v
    } else {
        seq.to_vec()
    }
}

/// Ctrl+letter gives the control byte; Alt+letter or digit gives ESC and the character.
/// Ctrl+C, X and V arrive as Copy, Cut and Paste events, so they are left out here.
fn char_bytes(key: egui::Key, m: egui::Modifiers) -> Vec<u8> {
    let [c] = key.name().as_bytes() else {
        return Vec::new();
    };
    let c = *c;
    if m.ctrl && c.is_ascii_uppercase() && !matches!(c, b'C' | b'X' | b'V') {
        vec![c - b'A' + 1]
    } else if m.alt && !m.ctrl && c.is_ascii_alphanumeric() {
        vec![0x1b, c.to_ascii_lowercase()]
    } else {
        Vec::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use egui::{Event, Key, Modifiers};

    fn m(ctrl: bool, shift: bool, alt: bool) -> Modifiers {
        Modifiers {
            ctrl,
            shift,
            alt,
            ..Default::default()
        }
    }

    const NONE: Modifiers = Modifiers {
        alt: false,
        ctrl: false,
        shift: false,
        mac_cmd: false,
        command: false,
    };

    #[test]
    fn app_shortcuts_need_ctrl_and_shift() {
        let chord = m(true, true, false);
        assert_eq!(shortcut(Key::R, chord), Some(PaneAction::SplitRight));
        assert_eq!(shortcut(Key::D, chord), Some(PaneAction::SplitDown));
        assert_eq!(shortcut(Key::W, chord), Some(PaneAction::Close));
        assert_eq!(shortcut(Key::N, chord), Some(PaneAction::NextPane));
        // Ctrl+R and Esc belong to the program in the pane
        assert_eq!(shortcut(Key::R, m(true, false, false)), None);
        assert_eq!(shortcut(Key::R, m(true, true, true)), None);
        assert_eq!(shortcut(Key::Escape, chord), None);
    }

    #[test]
    fn ctrl_letters_and_arrows() {
        assert_eq!(key_bytes(Key::D, m(true, false, false)), vec![4]);
        assert_eq!(key_bytes(Key::D, NONE), Vec::<u8>::new());
        assert_eq!(key_bytes(Key::ArrowUp, NONE), b"\x1b[A".to_vec());
    }

    #[test]
    fn alt_prefixes_with_escape() {
        let alt = m(false, false, true);
        assert_eq!(key_bytes(Key::B, alt), b"\x1bb".to_vec());
        assert_eq!(key_bytes(Key::Num1, alt), b"\x1b1".to_vec());
        assert_eq!(key_bytes(Key::ArrowLeft, alt), b"\x1b\x1b[D".to_vec());
    }

    #[test]
    fn function_keys_use_xterm_sequences() {
        assert_eq!(key_bytes(Key::F1, NONE), b"\x1bOP".to_vec());
        assert_eq!(key_bytes(Key::F5, NONE), b"\x1b[15~".to_vec());
        assert_eq!(key_bytes(Key::F12, NONE), b"\x1b[24~".to_vec());
    }

    #[test]
    fn events_become_bytes_with_paste_and_text_rules() {
        let text = |s: &str| Event::Text(s.to_string());
        assert_eq!(keys_to_bytes(&[text("ls")], NONE, false), b"ls".to_vec());
        // a Ctrl chord arrives as a key; its letter must not also be typed
        assert!(keys_to_bytes(&[text("R")], m(true, true, false), false).is_empty());
        // AltGr is Ctrl+Alt and types a character
        assert_eq!(
            keys_to_bytes(&[text("@")], m(true, false, true), false),
            b"@".to_vec()
        );
        assert_eq!(
            keys_to_bytes(&[Event::Paste("hi".into())], NONE, false),
            b"hi".to_vec()
        );
        assert_eq!(
            keys_to_bytes(&[Event::Paste("hi".into())], NONE, true),
            b"\x1b[200~hi\x1b[201~".to_vec()
        );
        // a pasted end marker must not close the bracket early
        assert_eq!(
            keys_to_bytes(&[Event::Paste("a\x1b[201~b".into())], NONE, true),
            b"\x1b[200~ab\x1b[201~".to_vec()
        );
        assert_eq!(keys_to_bytes(&[Event::Copy], NONE, false), vec![3]);
    }

    #[test]
    fn pane_title_is_program_name_and_args() {
        assert_eq!(title_for("bin/zsh", &[]), "zsh");
        assert_eq!(
            title_for("opencode", &["--model", "x"]),
            "opencode --model x"
        );
    }

    #[test]
    fn pane_colours_come_from_the_shell_palette() {
        let c = PaneColors::shell();
        assert!(style::contrast(c.text, c.ink) >= 4.5);
        assert!(style::contrast(c.muted, c.panel) >= 4.5);
    }

    #[test]
    fn colour_table() {
        assert_eq!(indexed(1), Color32::from_rgb(205, 49, 49));
        assert_eq!(indexed(16), Color32::from_rgb(0, 0, 0));
        assert_eq!(indexed(231), Color32::from_rgb(255, 255, 255));
        assert_eq!(indexed(232), Color32::from_rgb(8, 8, 8));
    }
}
