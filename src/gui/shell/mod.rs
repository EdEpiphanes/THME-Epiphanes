// SPDX-License-Identifier: AGPL-3.0-only
//! The THME main window: a left rail of sections, a bottom status bar and one page at a time.
//! Chat, Models, Server, Share and Options are built here; Lab hosts the ten Studio tabs.
//!
//! Engine work never runs on the UI thread: loading and each reply run on a worker thread that
//! reports back over a channel and wakes the window with `request_repaint`.

mod pages;
mod review;
mod room_page;
pub mod settings;
pub mod style;
pub mod view;

use super::panes_view::PaneView;
use super::THMEApp;
use crate::panes::Dir;
use crate::serve::http::{self, HttpConfig};
use crate::serve::{Answer, Engine};
use eframe::egui::{self, Frame, Margin, RichText, Stroke};
use settings::Settings;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver, TryRecvError};
use std::sync::Arc;
use std::time::Duration;
use view::{reply_turn, Section, Turn};

/// Lines kept in the server log.
const LOG_LINES: usize = 60;

/// Chat state: the transcript and the reply in progress.
#[derive(Default)]
pub struct ChatPane {
    pub input: String,
    pub turns: Vec<Turn>,
    /// Thinking for this chat; off by default and not saved.
    pub think_on: bool,
    pub pending: Option<Pending>,
    pub last: Option<view::ReplyStats>,
    pub error: Option<String>,
}

/// A reply being generated: events from the worker, the stop flag and the text so far.
pub struct Pending {
    rx: Receiver<ChatEvent>,
    cancel: Arc<AtomicBool>,
    pub live: String,
    pub started: std::time::Instant,
}

enum ChatEvent {
    Text(String),
    Done(Result<Answer, String>),
}

pub enum ServerEvent {
    Log(String),
    Ended(String),
}

/// The local HTTP front: on or off, the port and an optional key (kept in memory only).
pub struct ServerPane {
    pub port: u16,
    pub api_key: String,
    stop: Option<Arc<AtomicBool>>,
    events: Option<Receiver<ServerEvent>>,
    pub log: Vec<String>,
}

impl Default for ServerPane {
    fn default() -> Self {
        Self {
            port: 8080,
            api_key: String::new(),
            stop: None,
            events: None,
            log: Vec::new(),
        }
    }
}

impl ServerPane {
    pub fn running(&self) -> bool {
        self.stop.is_some()
    }

    fn push_log(&mut self, line: String) {
        self.log.push(line);
        let excess = self.log.len().saturating_sub(LOG_LINES);
        self.log.drain(..excess);
    }
}

pub struct ShellApp {
    lab: THMEApp,
    section: Section,
    settings: Settings,
    /// Last settings written to disk; differs from `settings` only after an edit.
    saved: Settings,
    settings_path: Option<PathBuf>,
    /// The model path field on the Models page.
    model_path: String,
    engine: Option<Engine>,
    engine_status: String,
    load_rx: Option<Receiver<Result<Engine, String>>>,
    chat: ChatPane,
    room: room_page::RoomPane,
    server: ServerPane,
    /// Share page: a switch and an expiry, UI only. Nothing is started.
    share_on: bool,
    review: review::ReviewState,
    /// What the last Tailscale check said (an address to share on, or why there is none).
    share_note: String,
    /// Terminal panes. They live here, not on the page, so they keep running off-screen.
    terminals: PaneView,
    /// The command line typed for a new agent pane.
    term_command: String,
    /// Panes waiting for the user, refreshed every frame for the rail and the status bar.
    attention: usize,
    /// GPU, VRAM and RAM in one line, refreshed every two seconds on a background thread.
    machine: std::sync::Arc<std::sync::Mutex<String>>,
    status: String,
}

impl ShellApp {
    pub fn new(cc: &eframe::CreationContext<'_>) -> Self {
        let lab = THMEApp::new(cc);
        let settings_path = settings::default_base().map(|b| settings::settings_path(&b));
        let settings = settings_path
            .as_deref()
            .map(Settings::load)
            .unwrap_or_default();
        let mut terminals = PaneView::new();
        terminals.split(Dir::Horizontal);
        Self {
            lab,
            section: Section::Chat,
            model_path: settings.recent.first().cloned().unwrap_or_default(),
            saved: settings.clone(),
            settings,
            settings_path,
            engine: None,
            engine_status: "No model loaded".to_string(),
            load_rx: None,
            chat: ChatPane::default(),
            room: room_page::RoomPane::default(),
            server: ServerPane::default(),
            share_on: false,
            review: review::ReviewState::default(),
            share_note: String::new(),
            terminals,
            term_command: String::new(),
            attention: 0,
            machine: machine_line_updater(),
            status: String::new(),
        }
    }

    /// Starts loading the model in the Models page on a worker thread.
    fn load_model(&mut self, ctx: &egui::Context) {
        let path = PathBuf::from(self.model_path.trim());
        let by_config = !self.settings.strata_config.trim().is_empty();
        if !by_config && !view::is_model_file(&path) {
            self.engine_status = "Pick a .gguf, .safetensors or .epiph file first.".to_string();
            return;
        }
        self.stop_server();
        self.engine = None;
        self.settings.remember(&path.to_string_lossy());
        let spec = self.settings.spec_for(path);
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let result = Engine::start(spec).map_err(|e| format!("{e:#}"));
            let _ = tx.send(result);
            ctx.request_repaint();
        });
        self.load_rx = Some(rx);
        self.engine_status = "Loading the model...".to_string();
    }

    fn poll_load(&mut self) {
        let Some(rx) = self.load_rx.as_ref() else {
            return;
        };
        match rx.try_recv() {
            Ok(Ok(engine)) => {
                self.engine_status = format!("Ready: {}", engine.name());
                self.engine = Some(engine);
                self.load_rx = None;
            }
            Ok(Err(e)) => {
                self.engine_status = format!("Failed: {e}");
                self.load_rx = None;
            }
            Err(TryRecvError::Empty) => {}
            Err(TryRecvError::Disconnected) => {
                self.engine_status = "Failed: the loader stopped".to_string();
                self.load_rx = None;
            }
        }
    }

    /// Sends the chat so far to the engine on a worker thread.
    fn send_chat(&mut self, ctx: &egui::Context) {
        let Some(engine) = self.engine.clone() else {
            return;
        };
        let text = self.chat.input.trim().to_string();
        self.chat.turns.push(Turn::user(&text));
        self.chat.input.clear();
        let think = self.chat.think_on.then_some(self.settings.think_budget);
        match view::build_request(&self.chat.turns, think, self.settings.max_tokens) {
            Err(e) => self.chat.error = Some(format!("{e:#}")),
            Ok(req) => {
                let (tx, rx) = channel();
                let ctx = ctx.clone();
                let cancel = Arc::new(AtomicBool::new(false));
                let flag = cancel.clone();
                std::thread::spawn(move || {
                    let stream_tx = tx.clone();
                    let stream_ctx = ctx.clone();
                    let result = engine
                        .chat_stream(req, flag, move |t| {
                            let _ = stream_tx.send(ChatEvent::Text(t.to_string()));
                            stream_ctx.request_repaint();
                        })
                        .map_err(|e| format!("{e:#}"));
                    let _ = tx.send(ChatEvent::Done(result));
                    ctx.request_repaint();
                });
                self.chat.pending = Some(Pending {
                    rx,
                    cancel,
                    live: String::new(),
                    started: std::time::Instant::now(),
                });
                self.chat.error = None;
            }
        }
    }

    /// Asks the engine to stop the reply in progress; the partial answer still arrives and is kept.
    fn cancel_chat(&self) {
        if let Some(p) = &self.chat.pending {
            p.cancel.store(true, std::sync::atomic::Ordering::Relaxed);
        }
    }

    fn poll_chat(&mut self) {
        let Some(p) = self.chat.pending.as_mut() else {
            return;
        };
        let result = loop {
            match p.rx.try_recv() {
                Ok(ChatEvent::Text(t)) => p.live.push_str(&t),
                Ok(ChatEvent::Done(result)) => break result,
                Err(TryRecvError::Empty) => return,
                Err(TryRecvError::Disconnected) => break Err("the engine stopped".to_string()),
            }
        };
        self.chat.pending = None;
        match result {
            Ok(answer) => {
                let turn = reply_turn(&answer);
                self.chat.last = turn.stats;
                self.chat.turns.push(turn);
            }
            Err(e) => self.chat.error = Some(e),
        }
    }

    fn start_server(&mut self, ctx: &egui::Context) {
        let Some(engine) = self.engine.clone() else {
            return;
        };
        // Sharing listens on the Tailscale address only and always needs a key
        let mut listen = format!("127.0.0.1:{}", self.server.port);
        if self.share_on {
            match crate::serve::share::tailnet_ip() {
                Ok(ip) => listen = format!("{ip}:{}", self.server.port),
                Err(e) => {
                    self.status = e;
                    return;
                }
            }
            if self.server.api_key.trim().is_empty() {
                self.server.api_key = crate::serve::share::new_key();
            }
            self.share_note = format!("http://{listen}/v1");
        }
        let key = self.server.api_key.trim();
        let cfg = HttpConfig {
            listen,
            api_key: (!key.is_empty()).then(|| key.to_string()),
            ..HttpConfig::default()
        };
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let (tx, rx) = channel();
        let ctx = ctx.clone();
        std::thread::spawn(move || {
            let outcome = match http::bind(&cfg) {
                Ok(server) => {
                    let _ = tx.send(ServerEvent::Log(format!("listening on {}", cfg.listen)));
                    let log_tx = tx.clone();
                    let log = move |line: String| {
                        let _ = log_tx.send(ServerEvent::Log(line));
                    };
                    http::serve(&server, &engine, &cfg, &flag, &log)
                        .err()
                        .map(|e| format!("{e:#}"))
                }
                Err(e) => Some(format!("{e:#}")),
            };
            let _ = tx.send(ServerEvent::Ended(
                outcome.unwrap_or_else(|| "stopped".to_string()),
            ));
            ctx.request_repaint();
        });
        self.server.stop = Some(stop);
        self.server.events = Some(rx);
    }

    fn stop_server(&mut self) {
        if let Some(flag) = self.server.stop.take() {
            flag.store(true, Ordering::Relaxed);
        }
    }

    fn poll_server(&mut self) {
        let Some(rx) = self.server.events.take() else {
            return;
        };
        let mut ended = false;
        while let Ok(event) = rx.try_recv() {
            match event {
                ServerEvent::Log(line) => self.server.push_log(line),
                ServerEvent::Ended(reason) => {
                    self.server.push_log(format!("server stopped: {reason}"));
                    ended = true;
                    break;
                }
            }
        }
        if ended {
            self.server.stop = None;
        } else {
            self.server.events = Some(rx);
        }
    }

    /// Rail: the sections, the selected one in the accent colour. Terminals shows how many
    /// panes wait for input.
    fn rail(&mut self, ui: &mut egui::Ui) {
        egui::Panel::left("shell_rail")
            .exact_size(170.0)
            .resizable(false)
            .frame(
                Frame::NONE
                    .fill(style::INK_RAIL)
                    .stroke(Stroke::new(1.5, style::PAPER))
                    .inner_margin(Margin::same(10)),
            )
            .show(ui, |ui| {
                style::halftone(ui.painter(), ui.max_rect(), 9.0);
                ui.label(
                    RichText::new("THME")
                        .font(super::manga::display(24.0))
                        .color(style::PAPER),
                );
                ui.label(RichText::new("Epiphanes").size(11.0).color(style::MUTED));
                ui.add_space(14.0);
                for section in Section::ALL {
                    let button = egui::Button::new(view::rail_label(section, self.attention))
                        .selected(self.section == section)
                        .min_size(egui::vec2(146.0, 32.0));
                    let mut response = ui.add(button);
                    if let (Section::Terminals, Some(text)) =
                        (section, view::needs_input_label(self.attention))
                    {
                        response = response.on_hover_text(text);
                    }
                    if response.clicked() {
                        self.section = section;
                    }
                }
            });
    }

    /// Status bar: engine, the last reply's measured numbers, server and share state.
    fn status_bar(&mut self, ui: &mut egui::Ui) {
        egui::Panel::bottom("shell_status")
            .exact_size(28.0)
            .resizable(false)
            .frame(
                Frame::NONE
                    .fill(style::INK_RAIL)
                    .stroke(Stroke::new(1.0, style::PAPER))
                    .inner_margin(Margin::symmetric(10, 4)),
            )
            .show(ui, |ui| {
                ui.horizontal_centered(|ui| {
                    let muted = |text: String| RichText::new(text).size(12.0).color(style::MUTED);
                    ui.label(muted(self.engine_status.clone()));
                    ui.separator();
                    if let Some(text) = view::needs_input_label(self.attention) {
                        ui.label(RichText::new(text).size(12.0).color(style::ACCENT));
                        ui.separator();
                    }
                    if let Some(p) = &self.chat.pending {
                        ui.label(muted(format!(
                            "generating · {:.1} s · about {} tok so far (exact tok/s at the end)",
                            p.started.elapsed().as_secs_f32(),
                            p.live.len() / 4
                        )));
                    } else if let Some(s) = self.chat.last {
                        ui.label(muted(format!(
                            "{} · think {:.1} s · {} cached tok",
                            view::speed_label(s.tok_per_s),
                            s.think_secs,
                            s.cached_tokens
                        )));
                    } else {
                        ui.label(muted("no reply yet".into()));
                    }
                    ui.separator();
                    let server = if self.server.running() {
                        format!("server on {}", view::server_url(self.server.port))
                    } else {
                        "server off".to_string()
                    };
                    ui.label(muted(server));
                    ui.separator();
                    ui.label(muted(
                        if self.share_on {
                            "share: Tailscale only"
                        } else {
                            "share: off"
                        }
                        .into(),
                    ));
                    if !self.status.is_empty() {
                        ui.separator();
                        ui.label(RichText::new(&self.status).size(12.0).color(style::ACCENT));
                    }
                    // the machine, right-aligned: the same line the agents get as `system_status`
                    let machine = self
                        .machine
                        .lock()
                        .unwrap_or_else(|p| p.into_inner())
                        .clone();
                    if !machine.is_empty() {
                        ui.with_layout(egui::Layout::right_to_left(egui::Align::Center), |ui| {
                            ui.label(muted(machine));
                        });
                    }
                });
            });
    }

    /// Writes the settings when they changed. A failed write is shown in the status bar.
    fn persist(&mut self) {
        if self.settings == self.saved {
            return;
        }
        self.saved = self.settings.clone();
        if let Some(path) = &self.settings_path {
            if let Err(e) = self.settings.save(path) {
                self.status = format!("Could not save settings: {e}");
            }
        }
    }
}

impl Drop for ShellApp {
    fn drop(&mut self) {
        self.stop_server();
    }
}

impl eframe::App for ShellApp {
    fn ui(&mut self, ui: &mut egui::Ui, frame: &mut eframe::Frame) {
        let ctx = ui.ctx().clone();
        style::apply(&ctx);
        self.poll_load();
        self.poll_chat();
        self.poll_server();
        ctx.request_repaint_after(Duration::from_secs(2));
        if self.chat.pending.is_some() || self.server.running() || self.load_rx.is_some() {
            ctx.request_repaint_after(Duration::from_millis(250));
        }
        self.attention = self.terminals.needs_input_count();
        let working = self.terminals.any_working();
        let on_terminals = self.section == Section::Terminals;
        if let Some(wait) =
            view::terminal_repaint(on_terminals, working, self.terminals.has_panes())
        {
            ctx.request_repaint_after(wait);
        }

        self.rail(ui);
        self.status_bar(ui);
        let section = self.section;
        egui::CentralPanel::default()
            .frame(Frame::NONE.fill(style::INK).inner_margin(Margin::same(12)))
            .show(ui, |ui| match section {
                Section::Lab => eframe::App::ui(&mut self.lab, ui, frame),
                Section::Chat => self.chat_page(ui, &ctx),
                Section::Room => self.room_page(ui, &ctx),
                Section::Terminals => self.terminals_page(ui, &ctx),
                Section::Review => self.review_page(ui),
                Section::Models => self.models_page(ui, &ctx),
                Section::Server => self.server_page(ui, &ctx),
                Section::Share => self.share_page(ui),
                Section::Options => self.options_page(ui),
            });
        self.persist();
    }
}

/// Heading line shared by the pages.
fn page_heading(ui: &mut egui::Ui, title: &str, hint: &str) {
    ui.label(
        RichText::new(title)
            .font(super::manga::display(22.0))
            .color(style::PAPER),
    );
    ui.label(RichText::new(hint).size(12.0).color(style::MUTED));
    ui.add_space(8.0);
}

/// Panel fill for page content: an ink panel with a paper edge.
fn panel() -> Frame {
    Frame::NONE
        .fill(style::INK_PANEL)
        .stroke(Stroke::new(1.0, style::PAPER))
        .corner_radius(egui::CornerRadius::same(4))
        .inner_margin(Margin::same(12))
}

/// Starts the thread that keeps the machine line (GPU, VRAM, RAM) fresh. `nvidia-smi` runs
/// there, never in a frame.
fn machine_line_updater() -> std::sync::Arc<std::sync::Mutex<String>> {
    let line = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
    let shared = std::sync::Arc::clone(&line);
    std::thread::spawn(move || loop {
        if let Ok(snap) = crate::profiling::telemetry::SystemTelemetry::collect_snapshot() {
            *shared.lock().unwrap_or_else(|p| p.into_inner()) = crate::serve::tools::summary(&snap);
        }
        std::thread::sleep(Duration::from_secs(2));
    });
    line
}
