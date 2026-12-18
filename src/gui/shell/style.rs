// SPDX-License-Identifier: AGPL-3.0-only
//! Ink-and-screentone look of the THME shell: black and white ink panels, halftone dots painted
//! in code, one accent colour. The text pairs are checked against WCAG AA in the tests below.

use eframe::egui::{self, Color32, Painter, Pos2, Rect, Stroke};

pub const INK: Color32 = Color32::from_rgb(11, 11, 12);
pub const INK_RAIL: Color32 = Color32::from_rgb(17, 17, 19);
pub const INK_PANEL: Color32 = Color32::from_rgb(26, 26, 29);
pub const PAPER: Color32 = Color32::from_rgb(244, 243, 238);
pub const MUTED: Color32 = Color32::from_rgb(168, 168, 174);
/// Text colour on a paper bubble (user turns), for metadata lines.
pub const INK_MUTED: Color32 = Color32::from_rgb(60, 60, 66);
pub const ACCENT: Color32 = Color32::from_rgb(255, 59, 47);
/// A calm green for "running" and "on"; the red accent stays for actions and errors.
pub const OK: Color32 = Color32::from_rgb(88, 196, 140);
/// Text selection: a neutral steel grey, distinct from the red used for errors and deletions.
pub const SELECT: Color32 = Color32::from_rgb(70, 78, 96);
/// Slider rail and handle: 3:1 or better against the ink panel.
pub const SLIDER: Color32 = Color32::from_rgb(130, 130, 138);
pub const DOT: Color32 = Color32::from_rgb(46, 46, 50);

/// WCAG relative luminance of an sRGB colour.
pub fn luminance(c: Color32) -> f32 {
    let lin = |v: u8| {
        let s = f32::from(v) / 255.0;
        if s <= 0.03928 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        }
    };
    0.2126 * lin(c.r()) + 0.7152 * lin(c.g()) + 0.0722 * lin(c.b())
}

/// WCAG contrast ratio between two colours, from 1.0 (none) to 21.0 (black on white).
pub fn contrast(a: Color32, b: Color32) -> f32 {
    let (x, y) = (luminance(a), luminance(b));
    let (hi, lo) = if x >= y { (x, y) } else { (y, x) };
    (hi + 0.05) / (lo + 0.05)
}

/// Radius of a halftone dot in a cell of width `cell` for a tone `t` (0 = no ink, 1 = full cell).
pub fn dot_radius(t: f32, cell: f32) -> f32 {
    t.clamp(0.0, 1.0) * cell * 0.5
}

/// Paints a halftone screen over `rect`: dots grow from the top-left corner towards the bottom-right.
pub fn halftone(painter: &Painter, rect: Rect, cell: f32) {
    let cell = cell.max(2.0);
    let painter = painter.with_clip_rect(rect);
    let diag = (rect.width() + rect.height()).max(1.0);
    let mut y = rect.top();
    while y < rect.bottom() {
        let mut x = rect.left();
        while x < rect.right() {
            let k = ((x - rect.left()) + (y - rect.top())) / diag;
            let r = dot_radius(0.6 * k, cell);
            if r > 0.4 {
                let centre = Pos2::new(x + cell / 2.0, y + cell / 2.0);
                painter.circle_filled(centre, r, DOT);
            }
            x += cell;
        }
        y += cell;
    }
}

/// Installs the shell's visuals. The Lab keeps its own theme and sets it while it draws.
pub fn apply(ctx: &egui::Context) {
    let mut v = egui::Visuals::dark();
    v.panel_fill = INK;
    v.window_fill = INK_PANEL;
    v.extreme_bg_color = INK;
    v.override_text_color = Some(PAPER);
    v.hyperlink_color = ACCENT;
    v.selection.bg_fill = SELECT;
    v.selection.stroke = Stroke::new(1.0, PAPER);
    for w in [&mut v.widgets.inactive, &mut v.widgets.noninteractive] {
        w.bg_fill = INK_PANEL;
        w.weak_bg_fill = INK_PANEL;
        w.fg_stroke = Stroke::new(1.0, PAPER);
    }
    v.widgets.inactive.bg_stroke = Stroke::new(1.0, PAPER);
    // egui paints slider rails and handles with inactive.bg_fill; buttons use weak_bg_fill.
    v.widgets.inactive.bg_fill = SLIDER;
    v.widgets.hovered.bg_fill = Color32::from_rgb(44, 44, 48);
    v.widgets.hovered.weak_bg_fill = Color32::from_rgb(44, 44, 48);
    v.widgets.hovered.bg_stroke = Stroke::new(1.5, ACCENT);
    v.widgets.hovered.fg_stroke = Stroke::new(1.5, PAPER);
    v.widgets.active.bg_fill = ACCENT;
    v.widgets.active.weak_bg_fill = ACCENT;
    v.widgets.active.fg_stroke = Stroke::new(1.5, INK);
    ctx.all_styles_mut(|s| s.visuals = v.clone());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn text_pairs_meet_wcag_aa() {
        // normal text needs 4.5:1
        assert!(contrast(PAPER, INK) >= 4.5);
        assert!(contrast(PAPER, INK_PANEL) >= 4.5);
        assert!(contrast(MUTED, INK_PANEL) >= 4.5);
        assert!(contrast(MUTED, INK_RAIL) >= 4.5);
        assert!(contrast(INK, PAPER) >= 4.5);
        assert!(contrast(INK_MUTED, PAPER) >= 4.5);
        // the accent is used for text and for the Send button (ink on accent)
        assert!(contrast(ACCENT, INK) >= 4.5);
        assert!(contrast(INK, ACCENT) >= 4.5);
    }

    #[test]
    fn sliders_and_selection_are_visible_and_not_red() {
        // WCAG 3:1 for non-text parts against the panel
        assert!(contrast(SLIDER, INK_PANEL) >= 3.0);
        assert!(contrast(SLIDER, INK) >= 3.0);
        // selected text stays readable and the colour is not the error red
        assert!(contrast(PAPER, SELECT) >= 4.5);
        assert!(SELECT.r() < SELECT.b());
    }

    #[test]
    fn contrast_is_symmetric_and_bounded() {
        let a = contrast(PAPER, INK);
        assert!((a - contrast(INK, PAPER)).abs() < 1e-6);
        assert!((contrast(INK, INK) - 1.0).abs() < 1e-6);
        assert!(a <= 21.0 && a > 15.0);
    }

    #[test]
    fn dot_radius_grows_and_stays_inside_the_cell() {
        assert_eq!(dot_radius(0.0, 10.0), 0.0);
        assert!(dot_radius(0.3, 10.0) < dot_radius(0.6, 10.0));
        assert_eq!(dot_radius(2.0, 10.0), 5.0);
        assert_eq!(dot_radius(-1.0, 10.0), 0.0);
    }
}
