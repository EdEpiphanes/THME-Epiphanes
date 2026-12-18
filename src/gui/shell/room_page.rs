// SPDX-License-Identifier: AGPL-3.0-only
//! The Room page: the shared master chat of this engine. Every participant (you, Claude, other
//! AIs, Bonsai) is a lane. The left column is the finished conversation; the right column is one
//! card per lane with its state, time in that state, what it is doing now and a live tail of its
//! output that is always visible, so a swarm can be watched while it works. A lane named
//! `parent/child` is drawn indented under its parent. Agents join through the Server page and
//! `thme room`; you type here.

use super::style;
use super::{page_heading, ShellApp};
use crate::serve::rooms::Event;
use eframe::egui::{self, Color32, Key, Modifiers, RichText};

/// A lane that says it is working but has written nothing for this long is shown as stalled.
const STALL_SECS: u64 = 45;
/// A working lane quiet for this long gets the "may be buffering" note.
const QUIET_SECS: u64 = 20;
/// Lines of a lane's output kept visible on its card.
const TAIL_LINES: usize = 6;

/// One participant as the page knows it.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Lane {
    pub name: String,
    status: String,
    status_at: u64,
    last_at: u64,
    /// Output being written, or the last finished message.
    tail: String,
    writing: bool,
    /// The last tool or action the lane reported.
    now: String,
}

impl Lane {
    /// The state to show: a working lane that went quiet is `stalled`.
    pub fn state(&self, now: u64) -> &str {
        if self.status == "working" && now.saturating_sub(self.last_at) > STALL_SECS {
            "stalled"
        } else {
            &self.status
        }
    }
}

/// What the page has made of the room's events so far.
pub struct RoomPane {
    pub name: String,
    seen: u64,
    /// Finished turns in order: (lane, text).
    feed: Vec<(String, String)>,
    lanes: Vec<Lane>,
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
            lanes: Vec::new(),
            input: String::new(),
            speaker: "owner".into(),
            ask: true,
        }
    }
}

impl RoomPane {
    /// Folds new events into the feed and the lane cards.
    pub fn absorb(&mut self, events: Vec<Event>) {
        for e in events {
            self.seen = e.seq;
            let i = match self.lanes.iter().position(|l| l.name == e.lane) {
                Some(i) => i,
                None => {
                    self.lanes.push(Lane {
                        name: e.lane.clone(),
                        status: "idle".into(),
                        status_at: e.at,
                        ..Lane::default()
                    });
                    self.lanes.len() - 1
                }
            };
            let lane = &mut self.lanes[i];
            lane.last_at = e.at;
            match e.kind.as_str() {
                "delta" => {
                    if !lane.writing {
                        lane.tail.clear();
                        lane.writing = true;
                    }
                    lane.tail.push_str(&e.text);
                }
                "message" => {
                    lane.writing = false;
                    lane.tail.clone_from(&e.text);
                    self.feed.push((e.lane, e.text));
                }
                "status" => {
                    lane.status = e.text;
                    lane.status_at = e.at;
                }
                _ => {
                    lane.now.clone_from(&e.text);
                    self.feed.push((e.lane, format!("({}) {}", e.kind, e.text)));
                }
            }
        }
        self.lanes.sort_by(|a, b| a.name.cmp(&b.name));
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

/// "12s", "4m", "2h": how long ago, in the smallest useful unit.
fn ago(secs: u64) -> String {
    match secs {
        0..=59 => format!("{secs}s"),
        60..=3599 => format!("{}m", secs / 60),
        _ => format!("{}h", secs / 3600),
    }
}

/// "1m 18s": elapsed time with seconds kept, for a lane that is working.
fn elapsed(secs: u64) -> String {
    match secs {
        0..=59 => format!("{secs}s"),
        60..=3599 => format!("{}m {}s", secs / 60, secs % 60),
        _ => format!("{}h {}m", secs / 3600, secs % 3600 / 60),
    }
}

/// The note for a working lane with no output event for `QUIET_SECS`; none otherwise.
fn quiet_notice(status: &str, now: u64, last_at: u64) -> Option<String> {
    let quiet = now.saturating_sub(last_at);
    (status == "working" && quiet >= QUIET_SECS)
        .then(|| format!("no output for {quiet} s - the command may be buffering"))
}

/// The last `n` lines of `text`.
fn last_lines(text: &str, n: usize) -> String {
    let lines: Vec<&str> = text.lines().collect();
    lines[lines.len().saturating_sub(n)..].join("\n")
}

/// A steady colour per lane name, so a lane is recognisable at a glance.
fn lane_color(lane: &str) -> Color32 {
    let h = lane
        .bytes()
        .fold(7_u32, |a, b| a.wrapping_mul(31).wrapping_add(u32::from(b)));
    egui::ecolor::Hsva::new((h % 360) as f32 / 360.0, 0.45, 0.92, 1.0).into()
}

fn state_color(state: &str) -> Color32 {
    match state {
        "working" => style::OK,
        "stalled" | "blocked" => Color32::from_rgb(0xE0, 0xA0, 0x40),
        s if s.starts_with("error") => style::ACCENT,
        _ => style::MUTED,
    }
}

fn now_secs() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_secs())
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
        // a lane may be writing, and elapsed times tick: look again soon
        ctx.request_repaint_after(std::time::Duration::from_millis(250));

        ui.horizontal(|ui| {
            ui.label(RichText::new("room").color(style::MUTED));
            let before = self.room.name.clone();
            ui.add(egui::TextEdit::singleline(&mut self.room.name).desired_width(120.0));
            if before != self.room.name {
                self.room.reset();
            }
        });
        ui.add_space(6.0);

        let now = now_secs();
        let height = (ui.available_height() - 110.0).max(120.0);
        let mut address: Option<String> = None;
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
                .id_salt("room-lanes")
                .max_height(height)
                .auto_shrink([false, false])
                .show(&mut cols[1], |ui| {
                    if self.room.lanes.is_empty() {
                        ui.label(RichText::new("Nobody has joined yet.").color(style::MUTED));
                    }
                    for lane in &self.room.lanes {
                        lane_card(ui, lane, now, &mut address);
                    }
                });
        });
        if let Some(name) = address {
            self.room.input = format!("@{name} ");
        }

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

/// One lane: state and time in it, the current action, and the live tail of its output.
fn lane_card(ui: &mut egui::Ui, lane: &Lane, now: u64, address: &mut Option<String>) {
    let depth = lane.name.matches('/').count();
    let state = lane.state(now);
    ui.horizontal(|ui| {
        ui.add_space(14.0 * depth as f32);
        egui::Frame::group(ui.style()).show(ui, |ui| {
            ui.set_width(ui.available_width());
            ui.vertical(|ui| {
                ui.horizontal(|ui| {
                    ui.label(RichText::new("●").color(state_color(state)));
                    ui.label(
                        RichText::new(&lane.name)
                            .color(lane_color(&lane.name))
                            .strong(),
                    );
                    ui.label(RichText::new(state).color(state_color(state)));
                    let since = now.saturating_sub(lane.status_at);
                    ui.label(
                        RichText::new(if lane.status == "working" {
                            elapsed(since)
                        } else {
                            ago(since)
                        })
                        .size(12.0)
                        .color(style::MUTED),
                    );
                    if ui
                        .small_button("@")
                        .on_hover_text("Message this lane")
                        .clicked()
                    {
                        *address = Some(lane.name.clone());
                    }
                });
                if !lane.now.is_empty() {
                    ui.label(
                        RichText::new(format!("▸ {}", lane.now))
                            .size(12.0)
                            .color(style::MUTED),
                    );
                }
                if let Some(note) = quiet_notice(&lane.status, now, lane.last_at) {
                    ui.label(RichText::new(note).size(12.0).color(state_color("stalled")));
                } else if lane.status == "working" && lane.tail.is_empty() {
                    ui.label(
                        RichText::new("waiting for output")
                            .size(12.0)
                            .color(style::MUTED),
                    );
                }
                if !lane.tail.is_empty() {
                    ui.label(RichText::new(last_lines(&lane.tail, TAIL_LINES)).monospace());
                }
            });
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(seq: u64, at: u64, lane: &str, kind: &str, text: &str) -> Event {
        Event {
            seq,
            at,
            lane: lane.into(),
            kind: kind.into(),
            text: text.into(),
        }
    }

    #[test]
    fn live_output_becomes_a_message_and_statuses_track_lanes() {
        let mut p = RoomPane::default();
        p.absorb(vec![
            ev(1, 100, "claude", "message", "build the forest"),
            ev(2, 100, "bonsai", "status", "working"),
            ev(3, 101, "bonsai", "delta", "Tre"),
            ev(4, 102, "bonsai", "delta", "es"),
        ]);
        let bonsai = |p: &RoomPane| {
            p.lanes
                .iter()
                .find(|l| l.name == "bonsai")
                .cloned()
                .unwrap()
        };
        assert_eq!(bonsai(&p).tail, "Trees");
        assert_eq!(p.feed.len(), 1);
        p.absorb(vec![
            ev(5, 103, "bonsai", "message", "Trees!"),
            ev(6, 103, "bonsai", "status", "idle"),
        ]);
        assert_eq!(bonsai(&p).tail, "Trees!");
        assert_eq!(bonsai(&p).state(103), "idle");
        assert_eq!(
            p.feed.last().unwrap(),
            &("bonsai".to_string(), "Trees!".to_string())
        );
        assert_eq!(p.seen, 6);
    }

    #[test]
    fn a_working_lane_that_goes_quiet_is_stalled() {
        let mut p = RoomPane::default();
        p.absorb(vec![
            ev(1, 100, "claude/sub1", "status", "working"),
            ev(2, 110, "claude/sub1", "tool", "editing forest.md"),
        ]);
        let lane = &p.lanes[0];
        assert_eq!(lane.now, "editing forest.md");
        assert_eq!(lane.state(110 + STALL_SECS), "working");
        assert_eq!(lane.state(110 + STALL_SECS + 1), "stalled");
    }

    #[test]
    fn elapsed_formats_minutes_and_seconds() {
        assert_eq!(elapsed(7), "7s");
        assert_eq!(elapsed(78), "1m 18s");
        assert_eq!(elapsed(3725), "1h 2m");
    }

    #[test]
    fn quiet_notice_only_after_20s_and_only_while_working() {
        assert_eq!(quiet_notice("working", 119, 100), None);
        assert_eq!(
            quiet_notice("working", 125, 100).as_deref(),
            Some("no output for 25 s - the command may be buffering")
        );
        assert_eq!(quiet_notice("idle", 200, 100), None);
    }

    #[test]
    fn notice_clears_on_output_and_elapsed_resets_on_new_working() {
        let mut p = RoomPane::default();
        p.absorb(vec![ev(1, 100, "bonsai", "status", "working")]);
        let l = |p: &RoomPane| p.lanes[0].clone();
        assert!(quiet_notice(&l(&p).status, 130, l(&p).last_at).is_some());
        p.absorb(vec![ev(2, 130, "bonsai", "delta", "x")]);
        assert_eq!(quiet_notice(&l(&p).status, 131, l(&p).last_at), None);
        assert_eq!(130 - l(&p).status_at, 30);
        p.absorb(vec![ev(3, 140, "bonsai", "status", "working")]);
        assert_eq!(145 - l(&p).status_at, 5);
    }

    #[test]
    fn helpers_format_time_and_tail() {
        assert_eq!(ago(5), "5s");
        assert_eq!(ago(120), "2m");
        assert_eq!(ago(7300), "2h");
        assert_eq!(last_lines("a\nb\nc\nd", 2), "c\nd");
        assert_eq!(last_lines("", 3), "");
    }
}
