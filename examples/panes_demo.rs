// SPDX-License-Identifier: AGPL-3.0-only
//! Demo of the terminal panes widget: `cargo run --example panes_demo [-- program args...]`.

use eframe::egui;
use thme::gui::panes_view::PaneColors;
use thme::gui::{configure_visuals, GuiTheme, PaneView};
use thme::panes::Dir;

struct Demo {
    view: PaneView,
    program: String,
    args: Vec<String>,
    error: Option<String>,
}

impl Demo {
    fn spawn(&mut self, dir: Dir) {
        let args: Vec<&str> = self.args.iter().map(String::as_str).collect();
        self.error = self
            .view
            .spawn(dir, &self.program, &args, None)
            .err()
            .map(|e| format!("{e:#}"));
    }
}

impl eframe::App for Demo {
    fn ui(&mut self, ui: &mut egui::Ui, _: &mut eframe::Frame) {
        let pal = GuiTheme::ALL[0].palette();
        configure_visuals(ui.ctx(), &pal);
        egui::Panel::top("bar").show(ui, |ui| {
            ui.horizontal(|ui| {
                if ui.button("Split right").clicked() {
                    self.spawn(Dir::Horizontal);
                }
                if ui.button("Split down").clicked() {
                    self.spawn(Dir::Vertical);
                }
                if ui.button("Close").clicked() {
                    if let Some(id) = self.view.panes_mut().focused() {
                        self.view.close(id);
                    }
                }
                if let Some(e) = &self.error {
                    ui.colored_label(pal.danger, e);
                }
            });
        });
        self.view.handle_shortcuts(ui.ctx());
        egui::CentralPanel::default().show(ui, |ui| self.view.ui(ui, &PaneColors::shell()));
    }
}

fn main() -> eframe::Result {
    let mut argv = std::env::args().skip(1);
    let program = argv.next().unwrap_or_else(|| {
        if cfg!(windows) {
            "cmd.exe".into()
        } else {
            "sh".into()
        }
    });
    let mut demo = Demo {
        view: PaneView::new(),
        program,
        args: argv.collect(),
        error: None,
    };
    demo.spawn(Dir::Horizontal);
    eframe::run_native(
        "THME panes demo",
        Default::default(),
        Box::new(|_| Ok(Box::new(demo))),
    )
}
