// SPDX-License-Identifier: AGPL-3.0-only
//! View model of the shell: what a reply shows, how a chat becomes a request, which labels and
//! gates the panels use. No egui here, so every rule is unit-tested.

use crate::serve::http::HttpConfig;
use crate::serve::{parse_request, Answer, ChatRequest, Completion};
use anyhow::Result;
use serde_json::{json, Value};
use std::path::Path;
use std::time::Duration;

/// The left-rail sections. `Lab` holds the ten Studio tabs unchanged.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section {
    Chat,
    Room,
    Terminals,
    Review,
    Models,
    Server,
    Share,
    Options,
    Lab,
}

impl Section {
    pub const ALL: [Section; 9] = [
        Section::Chat,
        Section::Room,
        Section::Terminals,
        Section::Review,
        Section::Models,
        Section::Server,
        Section::Share,
        Section::Options,
        Section::Lab,
    ];

    pub fn label(self) -> &'static str {
        match self {
            Section::Chat => "Chat",
            Section::Room => "Room",
            Section::Terminals => "Terminals",
            Section::Review => "Review",
            Section::Models => "Models",
            Section::Server => "Server",
            Section::Share => "Share",
            Section::Options => "Options",
            Section::Lab => "Lab",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    User,
    Assistant,
}

/// Measured numbers of one reply, from the engine's own timers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReplyStats {
    pub tokens: usize,
    pub think_tokens: usize,
    /// `None` when the timers did not run (for example an upstream that reports no timings).
    pub tok_per_s: Option<f64>,
    pub think_secs: f64,
    pub cached_tokens: usize,
    pub prompt_tokens: usize,
    pub hit_limit: bool,
}

/// Tokens per second over `ms` milliseconds; `None` when either is zero.
pub fn tok_per_s(tokens: usize, ms: f64) -> Option<f64> {
    (tokens > 0 && ms > 0.0).then(|| tokens as f64 / (ms / 1000.0))
}

impl ReplyStats {
    pub fn from_completion(c: &Completion) -> Self {
        Self {
            tokens: c.completion_tokens,
            think_tokens: c.think_tokens,
            // the engine times thinking and answering apart; both count towards the speed
            tok_per_s: tok_per_s(c.completion_tokens, c.think_ms + c.decode_ms),
            think_secs: c.think_ms / 1000.0,
            cached_tokens: c.cached_tokens,
            prompt_tokens: c.prompt_tokens,
            hit_limit: c.hit_limit,
        }
    }
}

/// One line of the chat transcript.
#[derive(Debug, Clone, PartialEq)]
pub struct Turn {
    pub role: Role,
    pub text: String,
    pub reasoning: Option<String>,
    pub stats: Option<ReplyStats>,
    /// The reply was cut short by the user; the transcript shows a marker.
    pub stopped: bool,
}

impl Turn {
    pub fn user(text: &str) -> Self {
        Self {
            role: Role::User,
            text: text.to_string(),
            reasoning: None,
            stats: None,
            stopped: false,
        }
    }
}

/// Marker line shown under a reply the user stopped.
pub const STOPPED_MARK: &str = "[stopped]";

/// Token count for the status bar: exact when the engine reported it, "~" when guessed from text.
pub fn token_label(reported: Option<usize>, chars_so_far: usize) -> String {
    reported.map_or_else(
        || format!("~{} tok", chars_so_far / 4),
        |n| format!("{n} tok"),
    )
}

/// The model to offer first on an empty chat: the newest recent entry that is not blank.
pub fn last_model(recent: &[String]) -> Option<&str> {
    recent.iter().map(|p| p.trim()).find(|p| !p.is_empty())
}

/// File name of a model path, for the one-click button.
pub fn model_name(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// The assistant turn for an engine answer. Reasoning stays apart from the answer text.
pub fn reply_turn(answer: &Answer, stopped: bool) -> Turn {
    Turn {
        role: Role::Assistant,
        text: answer.parsed.content.clone(),
        reasoning: answer.parsed.reasoning.clone(),
        stats: Some(ReplyStats::from_completion(&answer.completion)),
        stopped,
    }
}

/// The request for the whole chat so far. `think` is the thinking budget, or `None` for thinking
/// off. The body goes through the same parser as the HTTP server, so the rules match.
pub fn build_request(
    history: &[Turn],
    think: Option<usize>,
    max_tokens: usize,
) -> Result<ChatRequest> {
    let messages: Vec<Value> = history
        .iter()
        .map(|t| {
            let role = match t.role {
                Role::User => "user",
                Role::Assistant => "assistant",
            };
            json!({"role": role, "content": t.text})
        })
        .collect();
    let mut body = json!({
        "messages": messages,
        "max_tokens": max_tokens,
        "chat_template_kwargs": {"enable_thinking": think.is_some()},
    });
    if let Some(budget) = think {
        body["thinking_budget"] = json!(budget);
    }
    parse_request(&body, max_tokens, HttpConfig::default().max_tokens_cap)
}

pub fn speed_label(tok_per_s: Option<f64>) -> String {
    tok_per_s.map_or_else(|| "n/a".to_string(), |v| format!("{v:.1} tok/s"))
}

/// One metadata line under a reply.
pub fn stats_line(s: &ReplyStats) -> String {
    let think = if s.think_tokens > 0 {
        format!("think {:.1} s ({} tok)", s.think_secs, s.think_tokens)
    } else {
        "thinking off".to_string()
    };
    let mut line = format!(
        "{} · {think} · {} tok · {} cached",
        speed_label(s.tok_per_s),
        s.tokens,
        s.cached_tokens
    );
    if s.hit_limit {
        line.push_str(" · hit the token cap");
    }
    line
}

/// The Send button is live only with a loaded engine, text to send and no reply in progress.
pub fn chat_ready(engine_loaded: bool, reply_pending: bool, input: &str) -> bool {
    engine_loaded && !reply_pending && !input.trim().is_empty()
}

/// Model files the picker and drop zone accept.
pub fn is_model_file(path: &Path) -> bool {
    path.extension().and_then(|e| e.to_str()).is_some_and(|e| {
        matches!(
            e.to_ascii_lowercase().as_str(),
            "gguf" | "safetensors" | "epiph" | "epiphanes"
        )
    })
}

/// Rail label of a section; the Terminals item carries how many panes wait for input.
pub fn rail_label(section: Section, needs_input: usize) -> String {
    match section {
        Section::Terminals if needs_input > 0 => format!("{} ({needs_input})", section.label()),
        _ => section.label().to_string(),
    }
}

/// Status-bar line for panes waiting for input; `None` when none wait.
pub fn needs_input_label(panes: usize) -> Option<String> {
    match panes {
        0 => None,
        1 => Some("1 pane needs input".to_string()),
        n => Some(format!("{n} panes need input")),
    }
}

/// Splits a command line typed for a new agent pane into program and arguments.
/// shortcut: whitespace split only, no quoting, so a path with spaces needs a wrapper on PATH.
pub fn terminal_command(line: &str) -> Option<(String, Vec<String>)> {
    let mut parts = line.split_whitespace().map(str::to_string);
    let program = parts.next()?;
    Some((program, parts.collect()))
}

/// How soon to repaint: 10 fps while the Terminals page shows or a pane works, once a second
/// while panes only sit idle or wait (keeps the badge current), never with no panes.
pub fn terminal_repaint(visible: bool, working: bool, has_panes: bool) -> Option<Duration> {
    if visible || working {
        Some(Duration::from_millis(100))
    } else if has_panes {
        Some(Duration::from_secs(1))
    } else {
        None
    }
}

/// Where the local server answers, for the Server panel and the status bar.
pub fn server_url(port: u16) -> String {
    format!("http://127.0.0.1:{port}/v1")
}

#[cfg(test)]
mod tests {
    #[test]
    fn token_label_marks_estimates() {
        assert_eq!(super::token_label(Some(42), 400), "42 tok");
        assert_eq!(super::token_label(None, 400), "~100 tok");
    }

    #[test]
    fn last_model_skips_blanks() {
        let r = |v: &[&str]| v.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert_eq!(super::last_model(&[]), None);
        assert_eq!(super::last_model(&r(&["", " a.gguf "])), Some("a.gguf"));
        assert_eq!(super::model_name("dir\\sub/m.gguf"), "m.gguf");
        assert_eq!(super::STOPPED_MARK, "[stopped]");
    }

    use super::*;
    use crate::serve::{Parsed, Think};

    fn stats_for(completion_tokens: usize, think_ms: f64, decode_ms: f64) -> Completion {
        Completion {
            completion_tokens,
            think_ms,
            decode_ms,
            think_tokens: 0,
            cached_tokens: 7,
            prompt_tokens: 20,
            ..Completion::default()
        }
    }

    #[test]
    fn speed_uses_thinking_and_answer_time_together() {
        let s = ReplyStats::from_completion(&stats_for(100, 1000.0, 1000.0));
        assert_eq!(s.tok_per_s, Some(50.0));
        assert_eq!(s.cached_tokens, 7);
    }

    #[test]
    fn zero_time_or_zero_tokens_gives_no_speed() {
        assert_eq!(tok_per_s(10, 0.0), None);
        assert_eq!(tok_per_s(0, 500.0), None);
        assert_eq!(speed_label(None), "n/a");
        assert_eq!(speed_label(Some(29.96)), "30.0 tok/s");
    }

    #[test]
    fn stats_line_says_when_thinking_was_off() {
        let s = ReplyStats::from_completion(&stats_for(10, 0.0, 500.0));
        let line = stats_line(&s);
        assert!(line.contains("thinking off"));
        assert!(line.contains("7 cached"));
    }

    #[test]
    fn stats_line_shows_think_time_and_cap() {
        let mut c = stats_for(64, 2000.0, 1000.0);
        c.think_tokens = 32;
        c.hit_limit = true;
        let line = stats_line(&ReplyStats::from_completion(&c));
        assert!(line.contains("think 2.0 s (32 tok)"));
        assert!(line.contains("hit the token cap"));
    }

    #[test]
    fn reply_turn_keeps_reasoning_out_of_the_text() {
        let answer = Answer {
            completion: stats_for(3, 0.0, 10.0),
            parsed: Parsed {
                reasoning: Some("hmm".into()),
                content: "answer".into(),
                tool_calls: Vec::new(),
            },
        };
        let turn = reply_turn(&answer, false);
        assert_eq!(turn.role, Role::Assistant);
        assert_eq!(turn.text, "answer");
        assert_eq!(turn.reasoning.as_deref(), Some("hmm"));
    }

    #[test]
    fn thinking_is_off_unless_a_budget_is_given() -> Result<()> {
        let history = vec![Turn::user("hi")];
        let off = build_request(&history, None, 64)?;
        assert_eq!(off.think, Think::Off);
        assert_eq!(off.messages.len(), 1);
        assert_eq!(off.messages[0].role, "user");
        assert_eq!(off.max_tokens, 64);
        let on = build_request(&history, Some(256), 64)?;
        assert_eq!(on.think, Think::Budget(256));
        Ok(())
    }

    #[test]
    fn a_zero_budget_is_thinking_off() -> Result<()> {
        let req = build_request(&[Turn::user("hi")], Some(0), 64)?;
        assert_eq!(req.think, Think::Off);
        Ok(())
    }

    #[test]
    fn send_needs_engine_text_and_no_pending_reply() {
        assert!(chat_ready(true, false, " hello "));
        assert!(!chat_ready(false, false, "hello"));
        assert!(!chat_ready(true, true, "hello"));
        assert!(!chat_ready(true, false, "   "));
    }

    #[test]
    fn model_files_are_matched_by_extension_only() {
        assert!(is_model_file(Path::new("D:/m/a.GGUF")));
        assert!(is_model_file(Path::new("b.safetensors")));
        assert!(is_model_file(Path::new("c.epiph")));
        assert!(!is_model_file(Path::new("notes.txt")));
        assert!(!is_model_file(Path::new("noext")));
    }

    #[test]
    fn room_and_terminals_follow_chat() {
        let labels: Vec<&str> = Section::ALL.iter().map(|s| s.label()).collect();
        assert_eq!(
            labels,
            [
                "Chat",
                "Room",
                "Terminals",
                "Review",
                "Models",
                "Server",
                "Share",
                "Options",
                "Lab"
            ]
        );
    }

    #[test]
    fn rail_badge_shows_only_when_a_pane_waits() {
        assert_eq!(rail_label(Section::Terminals, 0), "Terminals");
        assert_eq!(rail_label(Section::Terminals, 2), "Terminals (2)");
        assert_eq!(rail_label(Section::Chat, 2), "Chat");
    }

    #[test]
    fn status_bar_says_how_many_panes_wait() {
        assert_eq!(needs_input_label(0), None);
        assert_eq!(needs_input_label(1).as_deref(), Some("1 pane needs input"));
        assert_eq!(needs_input_label(3).as_deref(), Some("3 panes need input"));
    }

    #[test]
    fn agent_command_line_splits_program_and_args() {
        assert_eq!(terminal_command("   "), None);
        assert_eq!(
            terminal_command(" opencode --model x "),
            Some(("opencode".to_string(), vec!["--model".into(), "x".into()]))
        );
    }

    #[test]
    fn terminals_repaint_fast_only_when_visible_or_working() {
        let fast = Some(Duration::from_millis(100));
        assert_eq!(terminal_repaint(true, false, true), fast);
        assert_eq!(terminal_repaint(false, true, true), fast);
        assert_eq!(
            terminal_repaint(false, false, true),
            Some(Duration::from_secs(1))
        );
        assert_eq!(terminal_repaint(false, false, false), None);
    }

    #[test]
    fn server_url_is_loopback_only() {
        assert_eq!(server_url(8080), "http://127.0.0.1:8080/v1");
    }
}
