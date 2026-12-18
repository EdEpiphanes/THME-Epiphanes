// SPDX-License-Identifier: AGPL-3.0-only
//! The shell's pages: Chat, Models, Server, Share and Options. Each one reads and writes the
//! shell state and calls the worker starters in `mod.rs`; nothing here blocks on the engine.

use super::settings::EngineChoice;
use super::style;
use super::view::{self, Role, Turn};
use super::{page_heading, panel, ShellApp};
use crate::gui::panes_view::PaneColors;
use crate::panes::Dir;
use eframe::egui::{
    self, Align, Color32, CornerRadius, Frame, Key, Layout, Margin, Modifiers, Painter, Pos2, Rect,
    RichText, Shape, Stroke,
};

fn hint(text: &str) -> RichText {
    RichText::new(text).size(12.0).color(style::MUTED)
}

impl ShellApp {
    pub(super) fn chat_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        page_heading(
            ui,
            "Chat",
            "Thinking is off unless you switch it on for this chat.",
        );
        let edit_id = egui::Id::unique("shell-chat-input");
        // Enter sends from the input box; Shift+Enter keeps the newline.
        let focused = ui.memory(|m| m.has_focus(edit_id));
        let enter = focused && ctx.input(|i| i.key_pressed(Key::Enter) && !i.modifiers.shift);
        if enter {
            ctx.input_mut(|i| i.consume_key(Modifiers::NONE, Key::Enter));
        }
        if ctx.input(|i| i.key_pressed(Key::Escape)) {
            self.cancel_chat();
        }

        ui.horizontal(|ui| {
            ui.toggle_value(&mut self.chat.think_on, "Thinking");
            ui.add_enabled(
                self.chat.think_on,
                egui::Slider::new(&mut self.settings.think_budget, 16..=4096).text("think budget"),
            );
            ui.add(egui::Slider::new(&mut self.settings.max_tokens, 16..=4096).text("max tokens"));
            if ui.button("Clear").clicked() {
                self.chat.turns.clear();
                self.chat.last = None;
                self.chat.error = None;
            }
        });
        ui.add_space(6.0);

        let height = (ui.available_height() - 130.0).max(120.0);
        egui::ScrollArea::vertical()
            .id_salt("chat-transcript")
            .max_height(height)
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                if self.chat.turns.is_empty() && self.chat.pending.is_none() {
                    if self.engine.is_some() {
                        ui.label(hint("No messages yet. Type below."));
                    } else {
                        self.chat_start_models(ui, ctx);
                    }
                }
                for (i, turn) in self.chat.turns.iter().enumerate() {
                    bubble(ui, i, turn);
                }
                if let Some(p) = &self.chat.pending {
                    let (reasoning, content) =
                        crate::serve::stream_view(&p.live, self.chat.think_on);
                    if content.is_empty() {
                        generating(ui, self.settings.reduced_motion);
                    }
                    if !content.is_empty() || !reasoning.is_empty() {
                        let live = Turn {
                            role: Role::Assistant,
                            text: content.to_string(),
                            reasoning: (!reasoning.is_empty()).then(|| reasoning.to_string()),
                            stats: None,
                            stopped: false,
                        };
                        bubble(ui, self.chat.turns.len(), &live);
                    }
                }
                if let Some(error) = &self.chat.error {
                    ui.label(RichText::new(error).color(style::ACCENT));
                }
            });

        ui.separator();
        let mut send_now = false;
        ui.horizontal(|ui| {
            let ready = view::chat_ready(
                self.engine.is_some(),
                self.chat.pending.is_some(),
                &self.chat.input,
            );
            let width = (ui.available_width() - 96.0).max(120.0);
            ui.add(
                egui::TextEdit::multiline(&mut self.chat.input)
                    .id(edit_id)
                    .desired_rows(3)
                    .desired_width(width)
                    .hint_text("Message"),
            );
            let send = egui::Button::new(RichText::new("Send").strong().color(style::INK))
                .fill(style::ACCENT)
                .min_size(egui::vec2(84.0, 56.0));
            let clicked = ui.add_enabled(ready, send).clicked();
            send_now = ready && (clicked || enter);
        });
        if send_now {
            self.send_chat(ctx);
        }
        ui.label(hint(
            "Enter sends · Shift+Enter new line · Esc stops the reply",
        ));
    }

    /// First screen without a loaded model: the last used model with a Load button, then recents.
    fn chat_start_models(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        let recent = self.settings.recent.clone();
        let Some(last) = view::last_model(&recent).map(str::to_string) else {
            ui.label(hint(
                "No model loaded. Open Models, pick a file and press Load.",
            ));
            return;
        };
        ui.label(hint("No model loaded. Last used:"));
        let loading = self.load_rx.is_some();
        let label = format!("Load {}", view::model_name(&last));
        if ui.add_enabled(!loading, egui::Button::new(label)).clicked() {
            self.model_path = last.clone();
            self.load_model(ctx);
        }
        if recent.len() > 1 {
            ui.add_space(6.0);
            ui.label(hint("Recent"));
            for path in recent.iter().skip(1).filter(|p| !p.trim().is_empty()) {
                if ui
                    .add_enabled(!loading, egui::Button::new(view::model_name(path)))
                    .on_hover_text(path.as_str())
                    .clicked()
                {
                    self.model_path = path.clone();
                    self.load_model(ctx);
                }
            }
        }
    }

    pub(super) fn terminals_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        // Before the widgets below, so the chords never reach the command field.
        self.terminals.handle_shortcuts(ctx);
        page_heading(
            ui,
            "Terminals",
            "Panes keep running when you switch sections. Esc and other keys go to the program.",
        );
        ui.horizontal(|ui| {
            if ui.button("Split right").clicked() {
                self.terminals.split(Dir::Horizontal);
            }
            if ui.button("Split down").clicked() {
                self.terminals.split(Dir::Vertical);
            }
            if ui.button("Close").clicked() {
                self.terminals.close_focused();
            }
            if ui.button("Next pane").clicked() {
                self.terminals.next_pane();
            }
        });
        ui.horizontal(|ui| {
            let width = (ui.available_width() - 170.0).max(160.0);
            let field = ui.add(
                egui::TextEdit::singleline(&mut self.term_command)
                    .desired_width(width)
                    .hint_text("Agent command line, e.g. opencode"),
            );
            let line = view::terminal_command(&self.term_command);
            let enter = field.lost_focus() && ui.input(|i| i.key_pressed(Key::Enter));
            let clicked = ui
                .add_enabled(line.is_some(), egui::Button::new("New agent pane"))
                .clicked();
            if let Some((program, args)) = line.filter(|_| clicked || enter) {
                let args: Vec<&str> = args.iter().map(String::as_str).collect();
                self.terminals.launch(Dir::Horizontal, &program, &args);
            }
        });
        ui.label(hint(
            "Ctrl+Shift+R split right · Ctrl+Shift+D split down · Ctrl+Shift+W close · Ctrl+Shift+N next pane",
        ));
        if let Some(error) = self.terminals.error() {
            ui.label(RichText::new(error).color(style::ACCENT));
        }
        ui.add_space(6.0);
        if self.terminals.has_panes() {
            self.terminals.ui(ui, &PaneColors::shell());
        } else {
            ui.label(hint("No panes. Split right or start an agent pane."));
        }
    }

    pub(super) fn models_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        page_heading(
            ui,
            "Models",
            "Bring your own model file. Nothing is downloaded or shipped with THME.",
        );
        let dropped = ctx.input(|i| {
            i.raw
                .dropped_files
                .iter()
                .map(|f| f.path().to_path_buf())
                .find(|p| view::is_model_file(p))
        });
        if let Some(path) = dropped {
            self.model_path = path.to_string_lossy().into_owned();
        }

        panel().show(ui, |ui| {
            ui.label("Model file");
            let loading = self.load_rx.is_some();
            ui.horizontal(|ui| {
                let width = (ui.available_width() - 230.0).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.model_path)
                        .desired_width(width)
                        .hint_text(".gguf, .safetensors or .epiph"),
                );
                if ui.button("Browse...").clicked() {
                    let picked = rfd::FileDialog::new()
                        .add_filter("Models", &["gguf", "safetensors", "epiph", "epiphanes"])
                        .pick_file();
                    if let Some(path) = picked {
                        self.model_path = path.to_string_lossy().into_owned();
                    }
                }
                if ui
                    .add_enabled(!loading, egui::Button::new("Load"))
                    .clicked()
                {
                    self.load_model(ctx);
                }
            });
            ui.label(hint("Drop a model file on this window to fill the path."));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                if loading {
                    ui.spinner();
                }
                ui.label(RichText::new(&self.engine_status).color(style::PAPER));
            });
        });
        ui.add_space(8.0);

        panel().show(ui, |ui| {
            ui.label(RichText::new("Recent").strong().color(style::PAPER));
            if self.settings.recent.is_empty() {
                ui.label(hint("No models opened yet."));
            }
            let recent = self.settings.recent.clone();
            for path in recent {
                if ui.button(path.as_str()).clicked() {
                    self.model_path = path;
                }
            }
        });
        ui.add_space(8.0);

        panel().show(ui, |ui| {
            ui.label(RichText::new("Engine").strong().color(style::PAPER));
            ui.label(hint("Applies on the next Load."));
            egui::ComboBox::from_id_salt("shell-engine")
                .selected_text(self.settings.engine.label())
                .show_ui(ui, |ui| {
                    for choice in EngineChoice::ALL {
                        ui.selectable_value(&mut self.settings.engine, choice, choice.label());
                    }
                });
            ui.horizontal(|ui| {
                ui.label("llama-server");
                let width = (ui.available_width() - 90.0).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.llama_server)
                        .desired_width(width)
                        .hint_text("path to llama-server executable"),
                );
                if ui.button("Browse...").clicked() {
                    if let Some(path) = rfd::FileDialog::new().pick_file() {
                        self.settings.llama_server = path.to_string_lossy().into_owned();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("Upstream URL");
                let width = (ui.available_width() - 10.0).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.upstream_url)
                        .desired_width(width)
                        .hint_text("optional, e.g. http://127.0.0.1:1234/v1"),
                );
            });
            ui.horizontal(|ui| {
                ui.label("PolyStrata run config");
                let width = (ui.available_width() - 90.0).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.strata_config)
                        .desired_width(width)
                        .hint_text("optional, a PolyStrata run .json (MedGemma 2 26B)"),
                );
                if ui.button("Browse...").clicked() {
                    if let Some(path) = rfd::FileDialog::new()
                        .add_filter("Run config", &["json"])
                        .pick_file()
                    {
                        self.settings.strata_config = path.to_string_lossy().into_owned();
                    }
                }
            });
            ui.horizontal(|ui| {
                ui.label("PolyStrata folder");
                let width = (ui.available_width() - 90.0).max(160.0);
                ui.add(
                    egui::TextEdit::singleline(&mut self.settings.strata_dir)
                        .desired_width(width)
                        .hint_text("optional, the folder with terminal/ in it"),
                );
                if ui.button("Browse...").clicked() {
                    if let Some(path) = rfd::FileDialog::new().pick_folder() {
                        self.settings.strata_dir = path.to_string_lossy().into_owned();
                    }
                }
            });
            if !self.settings.strata_dir.trim().is_empty() {
                let selected = std::path::Path::new(&self.settings.strata_config)
                    .file_stem()
                    .map_or_else(
                        || "pick a model".to_string(),
                        |s| s.to_string_lossy().into_owned(),
                    );
                ui.horizontal(|ui| {
                    ui.label("PolyStrata model");
                    egui::ComboBox::from_id_salt("strata-model")
                        .selected_text(selected)
                        .show_ui(ui, |ui| {
                            let dir = std::path::PathBuf::from(self.settings.strata_dir.trim());
                            for path in crate::serve::strata::run_configs(&dir) {
                                let name = path
                                    .file_stem()
                                    .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
                                if ui.selectable_label(false, name).clicked() {
                                    self.settings.strata_config =
                                        path.to_string_lossy().into_owned();
                                }
                            }
                        });
                });
            }
        });
    }

    pub(super) fn server_page(&mut self, ui: &mut egui::Ui, ctx: &egui::Context) {
        page_heading(
            ui,
            "Server",
            "One OpenAI-compatible endpoint on this PC only (127.0.0.1). Off by default.",
        );
        let running = self.server.running();
        panel().show(ui, |ui| {
            ui.horizontal(|ui| {
                let mut on = running;
                let label = if running {
                    "Server is ON"
                } else {
                    "Server is OFF"
                };
                if ui.toggle_value(&mut on, label).clicked() {
                    if running {
                        self.stop_server();
                    } else {
                        self.start_server(ctx);
                    }
                }
                if self.engine.is_none() {
                    ui.label(hint("Load a model in Models first."));
                }
            });
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                ui.label("Port");
                ui.add(egui::DragValue::new(&mut self.server.port).range(1024..=65535));
                ui.label(hint("applies on the next start"));
            });
            ui.horizontal(|ui| {
                ui.label("API key");
                ui.add(
                    egui::TextEdit::singleline(&mut self.server.api_key)
                        .password(true)
                        .hint_text("optional, kept in memory only"),
                );
            });
            ui.add_space(6.0);
            ui.label(RichText::new(view::server_url(self.server.port)).monospace());
        });
        ui.add_space(8.0);
        ui.label(RichText::new("Log").strong().color(style::PAPER));
        egui::ScrollArea::vertical()
            .id_salt("server-log")
            .stick_to_bottom(true)
            .auto_shrink([false, false])
            .show(ui, |ui| {
                for line in &self.server.log {
                    ui.label(RichText::new(line).monospace().size(12.0));
                }
            });
    }

    pub(super) fn share_page(&mut self, ui: &mut egui::Ui) {
        use super::share::{
            countdown_text, now_secs, remaining, ShareMode, ShareState, EXPIRY_MINUTES,
        };
        page_heading(
            ui,
            "Share",
            "Local first. Share only with a friend you trust; you can close it any time.",
        );
        panel().show(ui, |ui| {
            let idle = !self.share.active();
            ui.add_enabled_ui(idle, |ui| {
                for m in ShareMode::ALL {
                    ui.radio_value(&mut self.share.mode, m, m.label());
                }
                ui.horizontal(|ui| {
                    ui.label("Expires after");
                    egui::ComboBox::from_id_salt("share-expiry")
                        .selected_text(format!("{} minutes", self.share.minutes()))
                        .show_ui(ui, |ui| {
                            for (i, m) in EXPIRY_MINUTES.iter().enumerate() {
                                ui.selectable_value(
                                    &mut self.share.expiry,
                                    i,
                                    format!("{m} minutes"),
                                );
                            }
                        });
                });
            });
            ui.label(hint(
                "Public links are chat only: no tools, rooms or notes, and the memory is off. \
                 Every request needs the API key. Tailscale or cloudflared must already be \
                 installed; THME changes none of their settings.",
            ));
            ui.add_space(6.0);
            ui.horizontal(|ui| {
                let can_start = idle && !self.share.busy() && self.engine.is_some();
                if ui
                    .add_enabled(can_start, egui::Button::new("Start sharing"))
                    .clicked()
                {
                    if let Some(engine) = self.engine.clone() {
                        self.share.start(engine, ui.ctx());
                    }
                }
                if ui
                    .add_enabled(!idle, egui::Button::new("Stop sharing now"))
                    .clicked()
                {
                    self.share.stop();
                }
                if self.engine.is_none() {
                    ui.label(hint("Load a model in Models first."));
                }
            });
            ui.add_space(6.0);
            match self.share.state.clone() {
                ShareState::Off => {}
                ShareState::Starting => {
                    ui.label(RichText::new("Starting...").color(style::PAPER));
                }
                ShareState::On {
                    url,
                    key,
                    expires_at,
                } => {
                    for (name, value) in [("Link", &url), ("API key", &key)] {
                        ui.horizontal(|ui| {
                            ui.label(format!("{name}:"));
                            ui.label(RichText::new(value).monospace());
                            if ui.small_button("Copy").clicked() {
                                ui.ctx().copy_text(value.clone());
                            }
                        });
                    }
                    let left = countdown_text(remaining(expires_at, now_secs()));
                    ui.label(RichText::new(format!("Closes in {left}")).color(style::ACCENT));
                }
                ShareState::Error(e) => {
                    ui.label(RichText::new(e).color(style::ACCENT));
                }
            }
        });
    }

    pub(super) fn options_page(&mut self, ui: &mut egui::Ui) {
        page_heading(
            ui,
            "Options",
            "Every performance option is one switch away. Changes apply on the next Load.",
        );
        panel().show(ui, |ui| {
            ui.label(RichText::new("Q2 weight layout").strong());
            ui.radio_value(&mut self.settings.repacked_layout, false, "Native");
            ui.radio_value(&mut self.settings.repacked_layout, true, "Repacked");
            ui.add_space(8.0);
            ui.label(
                RichText::new("Speculative decoding")
                    .strong()
                    .color(style::PAPER),
            );
            ui.checkbox(
                &mut self.settings.mtp,
                "Use the MTP block (multi-token prediction)",
            );
            ui.add_space(8.0);
            ui.label(RichText::new("Calculus laws").strong().color(style::PAPER));
            let c = &mut self.settings.calculus;
            ui.checkbox(&mut c.curvature_kl, "Law I: curvature KL");
            ui.checkbox(&mut c.depth_cascade, "Law II: depth cascade");
            ui.checkbox(&mut c.kv_waterfill, "Law III: KV water-filling");
            ui.checkbox(&mut c.hedged_gate, "Law IV: hedged gate");
            ui.checkbox(&mut c.epi_tree, "Law V: epiphanes tree");
            ui.checkbox(&mut c.split_k_decode, "Law VI: split-K decode");
            ui.add_space(8.0);
            ui.add_enabled(
                false,
                egui::Checkbox::new(&mut false, "int8 activations (later, not built)"),
            );
            ui.add_space(8.0);
            ui.label(RichText::new("Motion").strong().color(style::PAPER));
            ui.checkbox(&mut self.settings.reduced_motion, "Reduced motion");
            ui.add_space(8.0);
            ui.checkbox(
                &mut self.settings.no_memory,
                "Load with memory off (needed for public share links; applies on the next Load)",
            );
        });
    }
}

/// One transcript line as a speech bubble: paper for the user, ink panel for the model.
fn bubble(ui: &mut egui::Ui, index: usize, turn: &Turn) {
    let user = turn.role == Role::User;
    let (fill, text, meta) = if user {
        (style::PAPER, style::INK, style::INK_MUTED)
    } else {
        (style::INK_PANEL, style::PAPER, style::MUTED)
    };
    let align = if user { Align::RIGHT } else { Align::LEFT };
    ui.with_layout(Layout::top_down(align), |ui| {
        ui.set_max_width(ui.available_width() * 0.8);
        let frame = Frame::NONE
            .fill(fill)
            .stroke(Stroke::new(1.5, style::PAPER))
            .corner_radius(CornerRadius::same(12))
            .inner_margin(Margin::same(10));
        let response = frame.show(ui, |ui| {
            if let Some(reasoning) = &turn.reasoning {
                egui::CollapsingHeader::new("Reasoning")
                    .id_salt(("reasoning", index))
                    .show(ui, |ui| {
                        ui.label(RichText::new(reasoning).size(12.0).italics().color(meta));
                    });
            }
            ui.label(RichText::new(&turn.text).color(text));
            if turn.stopped {
                ui.label(
                    RichText::new(view::STOPPED_MARK)
                        .size(11.0)
                        .strong()
                        .color(meta),
                );
            }
            if let Some(stats) = &turn.stats {
                ui.label(
                    RichText::new(view::stats_line(stats))
                        .size(11.0)
                        .color(meta),
                );
            }
        });
        tail(ui.painter(), response.response.rect, user, fill);
        ui.add_space(12.0);
    });
    ui.add_space(4.0);
}

/// The bubble's pointer: a small wedge under the corner nearest the speaker.
fn tail(painter: &Painter, r: Rect, user: bool, fill: Color32) {
    let points = if user {
        vec![
            Pos2::new(r.right() - 22.0, r.bottom() - 1.0),
            Pos2::new(r.right() - 8.0, r.bottom() - 1.0),
            Pos2::new(r.right() - 8.0, r.bottom() + 10.0),
        ]
    } else {
        vec![
            Pos2::new(r.left() + 8.0, r.bottom() - 1.0),
            Pos2::new(r.left() + 22.0, r.bottom() - 1.0),
            Pos2::new(r.left() + 8.0, r.bottom() + 10.0),
        ]
    };
    painter.add(Shape::convex_polygon(points, fill, Stroke::NONE));
}

/// The waiting line while a reply runs. Reduced motion keeps the dots still.
fn generating(ui: &mut egui::Ui, reduced: bool) {
    let dots = if reduced {
        "..."
    } else {
        match (ui.input(|i| i.time) * 3.0) as usize % 3 {
            0 => ".",
            1 => "..",
            _ => "...",
        }
    };
    ui.label(hint(&format!("Generating{dots}")));
}
