// SPDX-License-Identifier: AGPL-3.0-only
//! egui widget that shows a `PaneSet` of PTY terminals and forwards keyboard input to the focused one.

use std::collections::HashMap;

use eframe::egui::{self, Color32, FontId, Pos2, Rect, Sense, Stroke, Vec2};

use super::theme::ThemePalette;
use crate::panes::{detect_state, AgentState, Dir, PaneId, PaneSet, Pty, Snapshot};

const FONT_SIZE: f32 = 13.0;
const CHIP_H: f32 = 18.0;
const GAP: f32 = 3.0;

/// Owns the layout and one PTY per pane.
#[derive(Default)]
pub struct PaneView {
    panes: PaneSet,
    ptys: HashMap<PaneId, Pty>,
}

impl PaneView {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn panes_mut(&mut self) -> &mut PaneSet {
        &mut self.panes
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
        self.ptys.insert(id, pty);
        Ok(id)
    }

    pub fn close(&mut self, id: PaneId) {
        self.panes.close(id);
        self.ptys.remove(&id);
    }

    /// Paint every pane inside the available space and handle input.
    pub fn ui(&mut self, ui: &mut egui::Ui, pal: &ThemePalette) {
        let area = ui.available_rect_before_wrap();
        ui.allocate_rect(area, Sense::hover());
        // Terminals change without egui events, so keep repainting.
        ui.ctx()
            .request_repaint_after(std::time::Duration::from_millis(50));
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
            let widget = ui.interact(rect, ui.scope_id().with(("pane", id)), Sense::click());
            if widget.clicked() {
                clicked = Some(id);
            }
            let is_focus = focused == Some(id);
            if is_focus {
                widget.request_focus();
                lock_keys(ui.ctx(), widget.id);
            }
            let alive = pty.is_alive();
            let state = detect_state(&pty.snapshot().text, pty.secs_since_output());
            let painter = ui.painter_at(rect);
            let border = if is_focus { pal.primary } else { pal.border };
            painter.rect(
                rect,
                4.0,
                pal.bg_dark,
                Stroke::new(1.0, border),
                egui::StrokeKind::Inside,
            );
            paint_chip(&painter, rect, id, alive, state, pal);
            paint_screen(&painter, body, &pty.snapshot(), (cw, ch), pal, is_focus);
            if is_focus && alive {
                let bytes = ui.ctx().input(|i| keys_to_bytes(&i.events));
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
    id: PaneId,
    alive: bool,
    state: AgentState,
    pal: &ThemePalette,
) {
    let (label, color) = if !alive {
        ("exited", pal.danger)
    } else {
        match state {
            AgentState::Idle => (state.label(), pal.text_muted),
            AgentState::Working => (state.label(), pal.success),
            AgentState::NeedsInput => (state.label(), pal.warning),
        }
    };
    let font = FontId::proportional(11.0);
    p.text(
        rect.min + Vec2::new(6.0, 2.0),
        egui::Align2::LEFT_TOP,
        format!("pane {id}"),
        font.clone(),
        pal.text_main,
    );
    let chip = Rect::from_min_size(
        Pos2::new(rect.max.x - 86.0, rect.min.y + 2.0),
        Vec2::new(80.0, CHIP_H - 4.0),
    );
    p.rect_filled(chip, 8.0, color.gamma_multiply(0.25));
    p.text(
        chip.center(),
        egui::Align2::CENTER_CENTER,
        label,
        font,
        color,
    );
}

fn paint_screen(
    p: &egui::Painter,
    body: Rect,
    snap: &Snapshot,
    (cw, ch): (f32, f32),
    pal: &ThemePalette,
    focus: bool,
) {
    let font = FontId::monospace(FONT_SIZE);
    for r in 0..snap.rows {
        for c in 0..snap.cols {
            let Some(cell) = snap.cells.get(r as usize * snap.cols as usize + c as usize) else {
                continue;
            };
            let (mut fg, mut bg) = (
                to_color(cell.fg, pal.text_main, cell.bold),
                to_color(cell.bg, Color32::TRANSPARENT, false),
            );
            if cell.inverse {
                (fg, bg) = (
                    if bg == Color32::TRANSPARENT {
                        pal.bg_dark
                    } else {
                        bg
                    },
                    fg,
                );
            }
            let pos = body.min + Vec2::new(c as f32 * cw, r as f32 * ch);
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
        let (r, c) = snap.cursor;
        let pos = body.min + Vec2::new(c as f32 * cw, r as f32 * ch);
        p.rect_filled(
            Rect::from_min_size(pos, Vec2::new(cw, ch)),
            0.0,
            pal.primary.gamma_multiply(0.6),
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

/// Translate egui input events into the bytes a terminal expects.
fn keys_to_bytes(events: &[egui::Event]) -> Vec<u8> {
    let mut out = Vec::new();
    for ev in events {
        match ev {
            egui::Event::Text(t) => out.extend_from_slice(t.as_bytes()),
            egui::Event::Paste(t) => out.extend_from_slice(t.as_bytes()),
            egui::Event::Copy => out.push(0x03),
            egui::Event::Cut => out.push(0x18),
            egui::Event::Key {
                key,
                pressed: true,
                modifiers,
                ..
            } => out.extend(key_bytes(*key, modifiers.ctrl)),
            _ => {}
        }
    }
    out
}

fn key_bytes(key: egui::Key, ctrl: bool) -> Vec<u8> {
    use egui::Key::*;
    let seq: &[u8] = match key {
        Enter => b"\r",
        Backspace => &[0x7f],
        Tab => b"\t",
        Escape => &[0x1b],
        ArrowUp => b"\x1b[A",
        ArrowDown => b"\x1b[B",
        ArrowRight => b"\x1b[C",
        ArrowLeft => b"\x1b[D",
        Home => b"\x1b[H",
        End => b"\x1b[F",
        Delete => b"\x1b[3~",
        PageUp => b"\x1b[5~",
        PageDown => b"\x1b[6~",
        _ => {
            // Ctrl+A..Z. Ctrl+C, X and V arrive as Copy, Cut and Paste events instead.
            let name = key.name();
            return match (ctrl, name.as_bytes()) {
                (true, [c @ b'A'..=b'Z']) if !matches!(c, b'C' | b'X' | b'V') => vec![c - b'A' + 1],
                _ => Vec::new(),
            };
        }
    };
    seq.to_vec()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctrl_letters_and_arrows() {
        assert_eq!(key_bytes(egui::Key::D, true), vec![4]);
        assert_eq!(key_bytes(egui::Key::D, false), Vec::<u8>::new());
        assert_eq!(key_bytes(egui::Key::ArrowUp, false), b"\x1b[A".to_vec());
    }

    #[test]
    fn colour_table() {
        assert_eq!(indexed(1), Color32::from_rgb(205, 49, 49));
        assert_eq!(indexed(16), Color32::from_rgb(0, 0, 0));
        assert_eq!(indexed(231), Color32::from_rgb(255, 255, 255));
        assert_eq!(indexed(232), Color32::from_rgb(8, 8, 8));
    }
}
