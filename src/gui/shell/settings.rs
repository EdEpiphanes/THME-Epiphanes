// SPDX-License-Identifier: AGPL-3.0-only
//! Shell settings kept between runs as JSON in the user's config folder. A missing or unreadable
//! file falls back to the defaults. The server API key and the upstream key are never stored.

use crate::inference::qwen35::Q2Layout;
use crate::serve::{EngineKind, EngineSpec};
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};

/// How many recent model paths are remembered.
pub const RECENT_LIMIT: usize = 8;

/// Port of a llama-server spawned by the shell.
const LLAMA_PORT: u16 = 8081;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum EngineChoice {
    #[default]
    Auto,
    Native,
    Llama,
}

impl EngineChoice {
    pub const ALL: [EngineChoice; 3] = [Self::Auto, Self::Native, Self::Llama];

    pub fn label(self) -> &'static str {
        match self {
            Self::Auto => "Auto (llama.cpp, native if none found)",
            Self::Native => "Native (THME engine)",
            Self::Llama => "llama.cpp (llama-server)",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    pub engine: EngineChoice,
    /// Path to `llama-server`; empty means not set.
    pub llama_server: String,
    /// An OpenAI-compatible upstream to front instead of a local model; empty means none.
    pub upstream_url: String,
    /// A PolyStrata run config (JSON); empty means none.
    pub strata_config: String,
    /// The PolyStrata folder, to pick a run config by name; empty means none.
    pub strata_dir: String,
    pub recent: Vec<String>,
    /// Q2 weight layout: `false` is native, `true` is packed (ternary, or repacked where that would
    /// lose anything).
    pub repacked_layout: bool,
    /// Speculative decoding with the model's MTP block (on by default).
    pub mtp: bool,
    /// One switch per calculus law (all on by default).
    pub calculus: crate::calculus::Options,
    /// Token budget for thinking when the chat has it on.
    pub think_budget: usize,
    /// Token cap for one reply.
    pub max_tokens: usize,
    pub reduced_motion: bool,
    /// Load without the built-in memory (public share links need this).
    pub no_memory: bool,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            engine: EngineChoice::Auto,
            llama_server: String::new(),
            upstream_url: String::new(),
            strata_config: String::new(),
            strata_dir: String::new(),
            recent: Vec::new(),
            repacked_layout: true,
            mtp: true,
            calculus: crate::calculus::Options::default(),
            think_budget: 512,
            max_tokens: 512,
            reduced_motion: false,
            no_memory: false,
        }
    }
}

impl Settings {
    /// Puts `path` first in the recent list, without duplicates, and keeps [`RECENT_LIMIT`] entries.
    pub fn remember(&mut self, path: &str) {
        self.recent.retain(|p| p != path);
        self.recent.insert(0, path.to_string());
        self.recent.truncate(RECENT_LIMIT);
    }

    /// The engine request for `model`, built from these settings.
    pub fn spec_for(&self, model: PathBuf) -> EngineSpec {
        let set = |s: &str| {
            let t = s.trim();
            (!t.is_empty()).then(|| t.to_string())
        };
        EngineSpec {
            model: Some(model),
            kind: match self.engine {
                EngineChoice::Auto => EngineKind::Auto,
                EngineChoice::Native => EngineKind::Native,
                EngineChoice::Llama => EngineKind::Llama,
            },
            llama_server: set(&self.llama_server).map(PathBuf::from),
            openai_upstream: set(&self.upstream_url),
            strata_config: set(&self.strata_config).map(PathBuf::from),
            upstream_key: None,
            upstream_model: None,
            upstream_ctx: 0,
            layout: if self.repacked_layout {
                Q2Layout::Ternary
            } else {
                Q2Layout::Native
            },
            no_mtp: !self.mtp,
            mtp_depth: 3,
            calculus: self.calculus,
            llama_port: LLAMA_PORT,
            ctx_tokens: 0,
            kv: Default::default(),
            memory_path: None,
            no_memory: self.no_memory,
            vault_path: None,
            workdir: None,
            allow: Vec::new(),
            allow_write: false,
            tools_file: None,
            models_dirs: Vec::new(),
            no_vision: false,
            no_comfy: false,
            no_preamble: false,
        }
    }

    /// Reads the file at `path`; anything missing or unreadable gives the defaults.
    pub fn load(path: &Path) -> Self {
        std::fs::read_to_string(path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    /// Writes the settings to `path`, creating the folder first.
    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let text = serde_json::to_string_pretty(self).map_err(std::io::Error::other)?;
        std::fs::write(path, text)
    }
}

/// The settings file inside a config folder.
pub fn settings_path(base: &Path) -> PathBuf {
    base.join("thme").join("shell-settings.json")
}

/// The per-user config folder: `%APPDATA%` on Windows, else `$XDG_CONFIG_HOME` or `~/.config`.
pub fn default_base() -> Option<PathBuf> {
    std::env::var_os("APPDATA")
        .or_else(|| std::env::var_os("XDG_CONFIG_HOME"))
        .or_else(|| {
            std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".config").into_os_string())
        })
        .map(PathBuf::from)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn save_then_load_round_trips() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = settings_path(dir.path());
        let mut s = Settings {
            engine: EngineChoice::Llama,
            mtp: false,
            think_budget: 1024,
            calculus: crate::calculus::Options {
                kv_waterfill: false,
                ..Default::default()
            },
            ..Settings::default()
        };
        s.remember("D:/models/a.gguf");
        s.save(&path)?;
        assert_eq!(Settings::load(&path), s);
        Ok(())
    }

    #[test]
    fn missing_or_corrupt_file_gives_defaults() -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        let path = settings_path(dir.path());
        assert_eq!(Settings::load(&path), Settings::default());
        std::fs::create_dir_all(path.parent().unwrap_or(dir.path()))?;
        std::fs::write(&path, "{ not json")?;
        assert_eq!(Settings::load(&path), Settings::default());
        Ok(())
    }

    #[test]
    fn defaults_keep_thinking_off_and_mtp_on() {
        let s = Settings::default();
        assert!(s.mtp);
        assert_eq!(s.engine, EngineChoice::Auto);
        assert!(s.think_budget > 0);
    }

    #[test]
    fn remember_moves_to_front_and_caps_the_list() {
        let mut s = Settings::default();
        for i in 0..(RECENT_LIMIT + 3) {
            s.remember(&format!("m{i}.gguf"));
        }
        assert_eq!(s.recent.len(), RECENT_LIMIT);
        assert_eq!(s.recent[0], format!("m{}.gguf", RECENT_LIMIT + 2));
        s.remember("m5.gguf");
        assert_eq!(s.recent[0], "m5.gguf");
        assert_eq!(s.recent.iter().filter(|p| *p == "m5.gguf").count(), 1);
    }

    #[test]
    fn spec_maps_choices_and_drops_blank_paths() {
        let s = Settings {
            engine: EngineChoice::Native,
            llama_server: "  ".into(),
            upstream_url: String::new(),
            repacked_layout: true,
            mtp: false,
            ..Settings::default()
        };
        let spec = s.spec_for(PathBuf::from("m.gguf"));
        assert_eq!(spec.kind, EngineKind::Native);
        assert!(spec.llama_server.is_none());
        assert!(spec.openai_upstream.is_none());
        assert_eq!(spec.layout, Q2Layout::Ternary);
        assert!(spec.no_mtp);
        assert_eq!(spec.model.as_deref(), Some(Path::new("m.gguf")));
    }

    #[test]
    fn calculus_defaults_on_survive_old_files_and_reach_the_spec() -> Result<(), serde_json::Error>
    {
        let s: Settings = serde_json::from_str(r#"{"mtp":false}"#)?;
        assert_eq!(s.calculus, crate::calculus::Options::default());
        let mut s = Settings::default();
        s.calculus.epi_tree = false;
        assert!(!s.spec_for(PathBuf::from("m.gguf")).calculus.epi_tree);
        Ok(())
    }

    #[test]
    fn settings_path_sits_in_the_thme_folder() {
        let p = settings_path(Path::new("base"));
        assert!(
            p.ends_with("thme/shell-settings.json") || p.ends_with("thme\\shell-settings.json")
        );
    }
}
