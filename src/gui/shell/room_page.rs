// SPDX-License-Identifier: AGPL-3.0-only
//! The Room page: the shared master chat of this engine. Every participant (you, Claude, other
//! AIs, Bonsai) is a lane; the page shows the finished conversation on the left and each lane's
//! live output and status on the right, so a swarm can be watched while it works. Agents join
//! through the Server page and `thme room`; you type here.

use super::style;
use super::{page_heading, ShellApp};
use crate::serve::rooms::Event;
use eframe::egui::{self, Color32, Key, Modifiers, RichText};

/// What the page has made of the room's events so far.
pub struct RoomPane {
    pub name: String,
    seen: u64,
    /// Finished turns in order: (lane, text).
    feed: Vec<(String, String)>,
    /// Output still being written: (lane, text so far).
    live: Vec<(String, String)>,
    /// Latest status of each lane in order of first appearance.
    lanes: Vec<(String, String)>,
    input: String,
    speaker: String,
    ask: bool,
}

impl Default for RoomPane {
    fn default() -> Self {
        Self {
            name: "master".into(),
            seen: 0,
            feed: Vec::new(),
            live: Vec::new(),
            lanes: Vec::new(),
            input: String::new(),
            speaker: "owner".into(),
            ask: true,
        }
    }
}

impl RoomPane {
    /// Folds new events into the feed, the live buffers and the lane list.
    pub fn absorb(&mut self, events: Vec<Event>) {
        for e in events {
            self.seen = e.seq;
            if !self.lanes.iter().any(|(l, _)| *l == e.lane) {
                self.lanes.push((e.lane.clone(), "idle".into()));
            }
            match e.kind.as_str() {
                "delta" => match self.live.iter_mut().find(|(l, _)| *l == e.lane) {
                    Some((_, t)) => t.push_str(&e.text),
                    None => self.live.push((e.lane.clone(), e.text)),
                },
                "message" => {
                    self.live.retain(|(l, _)| *l != e.lane);
                    self.feed.push((e.lane, e.text));
                }
                "status" => {
                    if let Some((_, s)) = self.lanes.iter_mut().find(|(l, _)| *l == e.lane) {
                        *s = e.text;
                    }
                }
                _ => self.feed.push((e.lane, format!("({}) {}", e.kind, e.text))),
            }
        }
    }

    fn reset(&mut self) {
        let (name, speaker, ask) = (self.name.clone(), self.speaker.clone(), self.ask);
        *self = Self {
            name,
            speaker,
            ask,
            ..Self::default()
        };
    }
}

/// A steady colour per lane name, so a lane is recognisable at a glance.
fn lane_color(lane: &str) -> Color32 {
    let h = lane
        .bytes()
        .fold(7_u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    egui::ecolor::Hsva::new((h % 360) as f32 / 360.0, 0.45, 0.92, 1.0).into()
}

fn status_color(status: &str) -> Color32 {
    match status {
        "working" => style::ACCENT,
        s if s.starts_with("error") || s == "blocked" => Color32::from_rgb(0xE0, 0x6C, 0x6C),
        _ => style::MUTED,
    }
}

impl ShellApp {
    pub(super) fn room_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        page_heading(
            ui,
            "Room",
            "One chat for you, Claude, other AIs and Bonsai. Everyone's live output shows here.",
        );
        let Some(engine) = self.engine.clone() else {
            ui.label(
                RichText::new("Load a model first (Models). The room lives in the engine.")
                    .color(style::MUTED),
            );
            return;
        };
        let rooms = engine.rooms().clone();
        let Ok(room) = rooms.get(&self.room.name) else {
            ui.label(
                RichText::new("Room names use letters, digits, - and _ only.").color(style::ACCENT),
            );
            ui.text_edit_singleline(&mut self.room.name);
            return;
        };
        let new = room.since(self.room.seen);
        self.room.absorb(new);
        // a lane may be writing: look again soon
        ctx.request_repaint_after(std::time::Duration::from_millis(120));

        ui.horizontal(|ui| {
            ui.label(RichText::new("room").color(style::MUTED));
            let before = self.room.name.clone();
            ui.add(egui::TextEdit::singleline(&mut self.room.name).desired_width(120.0));
            if before != self.room.name {
                self.room.reset();
            }
            ui.add_space(12.0);
            for (lane, status) in &self.room.lanes {
                ui.label(RichText::new("●").color(status_color(status)));
                ui.label(RichText::new(lane).color(lane_color(lane)).strong());
                ui.label(RichText::new(status).size(12.0).color(style::MUTED));
                ui.add_space(8.0);
            }
        });
        ui.add_space(6.0);

        let height = (ui.available_height() - 110.0).max(120.0);
        ui.columns(2, |cols| {
            egui::ScrollArea::vertical()
                .id_salt("room-feed")
                .max_height(height)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(&mut cols[0], |ui| {
                    if self.room.feed.is_empty() {
                        ui.label(RichText::new("No messages yet.").color(style::MUTED));
                    }
                    for (lane, text) in &self.room.feed {
                        ui.label(RichText::new(lane).color(lane_color(lane)).strong());
                        ui.label(text);
                        ui.add_space(6.0);
                    }
                });
            egui::ScrollArea::vertical()
                .id_salt("room-live")
                .max_height(height)
                .stick_to_bottom(true)
                .auto_shrink([false, false])
                .show(&mut cols[1], |ui| {
                    ui.label(RichText::new("Live").size(12.0).color(style::MUTED));
                    if self.room.live.is_empty() {
                        ui.label(RichText::new("Nobody is writing right now.").color(style::MUTED));
                    }
                    for (lane, text) in &self.room.live {
                        ui.label(RichText::new(lane).color(lane_color(lane)).strong());
                        ui.label(text);
                        ui.add_space(6.0);
                    }
                });
        });

        ui.separator();
        let edit_id = egui::Id::unique("shell-room-input");
        let focused = ui.memory(|m| m.has_focus(edit_id));
        let enter = focused && ctx.input(|i| i.key_pressed(Key::Enter) && !i.modifiers.shift);
        if enter {
            ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        }
        let mut send = false;
        ui.horizontal(|ui| {
            ui.add(egui::TextEdit::singleline(&mut self.room.speaker).desired_width(80.0));
            ui.checkbox(&mut self.room.ask, "ask Bonsai");
            let width = (ui.available_width() - 90.0).max(120.0);
            ui.add(
                egui::TextEdit::multiline(&mut self.room.input)
                    .id(edit_id)
                    .desired_rows(2)
                    .desired_width(width)
                    .hint_text("Message the room"),
            );
            let go = egui::Button::new(RichText::new("Send").strong().color(style::INK))
                .fill(style::ACCENT)
                .min_size(egui::vec2(76.0, 44.0));
            send = ui
                .add_enabled(!self.room.input.trim().is_empty(), go)
                .clicked()
                || (enter && !self.room.input.trim().is_empty());
        });
        if send {
            let text = std::mem::take(&mut self.room.input);
            let speaker = self.room.speaker.trim();
            let speaker = if speaker.is_empty() { "owner" } else { speaker };
            if room.push(speaker, "message", text.trim()).is_ok()
                && (self.room.ask || text.to_lowercase().contains("@bonsai"))
            {
                crate::serve::http::bonsai_reply(
                    engine,
                    room,
                    self.room.name.clone(),
                    "bonsai".into(),
                    self.settings.max_tokens.max(512),
                );
            }
        }
        ui.label(
            RichText::new(
                "Enter sends · Shift+Enter new line · start the Server so Claude can post with `thme room say`",
            )
            .size(12.0)
            .color(style::MUTED),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(seq: u64, lane: &str, kind: &str, text: &str) -> Event {
        Event {
            seq,
            at: 0,
            lane: lane.into(),
            kind: kind.into(),
            text: text.into(),
        }
    }

    #[test]
    fn live_output_becomes_a_message_and_statuses_track_lanes() {
        let mut p = RoomPane::default();
        p.absorb(vec![
            ev(1, "claude", "message", "build the forest"),
            ev(2, "bonsai", "status", "working"),
            ev(3, "bonsai", "delta", "Tre"),
            ev(4, "bonsai", "delta", "es"),
        ]);
        assert_eq!(p.live, vec![("bonsai".into(), "Trees".into())]);
        assert_eq!(p.feed.len(), 1);
        p.absorb(vec![ev(5, "bonsai", "message", "Trees")]);
        assert!(p.live.is_empty());
        assert_eq!(
            p.feed.last().unwrap(),
            &("bonsai".to_string(), "Trees".to_string())
        );
        p.absorb(vec![ev(6, "bonsai", "status", "idle")]);
        assert_eq!(p.lanes[1], ("bonsai".into(), "idle".into()));
        assert_eq!(p.seen, 6);
    }
}
