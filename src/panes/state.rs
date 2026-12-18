// SPDX-License-Identifier: AGPL-3.0-only
//! Agent-state heuristic: is the program in a pane idle, working, or waiting for the user?

/// What the program in a pane appears to be doing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AgentState {
    Idle,
    Working,
    NeedsInput,
}

impl AgentState {
    pub fn label(self) -> &'static str {
        match self {
            AgentState::Idle => "idle",
            AgentState::Working => "working",
            AgentState::NeedsInput => "needs input",
        }
    }
}

/// A pane counts as waiting for the user only while its program is still running.
pub fn needs_input(alive: bool, state: AgentState) -> bool {
    alive && state == AgentState::NeedsInput
}

/// Output newer than this many seconds counts as activity.
const QUIET_SECS: f32 = 2.0;
/// Only the bottom of the screen can hold a live prompt.
const TAIL_LINES: usize = 10;

const INPUT_MARKERS: &[&str] = &[
    "(y/n)",
    "[y/n]",
    "(yes/no)",
    "[yes/no]",
    "do you want to",
    "would you like to",
    "press enter to",
    "waiting for your",
    "allow this",
    "approve",
    "1. yes",
    "proceed?",
    "continue?",
];

const WORKING_MARKERS: &[&str] = &[
    "esc to interrupt",
    "ctrl+c to interrupt",
    "thinking",
    "working (",
];

/// Guess the state from the visible screen text and the time since the last output byte.
///
/// shortcut: plain substring markers, no per-agent profiles; add profiles when a marker misfires.
pub fn detect_state(screen_text: &str, secs_since_output: f32) -> AgentState {
    let tail: Vec<String> = screen_text
        .lines()
        .map(|l| l.trim().to_lowercase())
        .filter(|l| !l.is_empty())
        .collect();
    let tail = &tail[tail.len().saturating_sub(TAIL_LINES)..];
    let has = |markers: &[&str]| tail.iter().any(|l| markers.iter().any(|m| l.contains(m)));

    if secs_since_output >= 0.0 && has(INPUT_MARKERS) && !has(&WORKING_MARKERS[..2]) {
        AgentState::NeedsInput
    } else if secs_since_output < QUIET_SECS || has(WORKING_MARKERS) {
        AgentState::Working
    } else {
        AgentState::Idle
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_a_live_pane_counts_as_needing_input() {
        assert!(needs_input(true, AgentState::NeedsInput));
        assert!(!needs_input(false, AgentState::NeedsInput));
        assert!(!needs_input(true, AgentState::Working));
    }

    #[test]
    fn shell_prompt_is_idle_when_quiet() {
        assert_eq!(detect_state("user@host:~/proj$ ", 30.0), AgentState::Idle);
        assert_eq!(detect_state("", 30.0), AgentState::Idle);
    }

    #[test]
    fn recent_output_is_working() {
        assert_eq!(
            detect_state("Compiling thme v0.2.0", 0.1),
            AgentState::Working
        );
    }

    #[test]
    fn interrupt_hint_is_working_even_when_quiet() {
        let s = "* Pondering...\n\n  esc to interrupt";
        assert_eq!(detect_state(s, 5.0), AgentState::Working);
    }

    #[test]
    fn confirmation_prompt_needs_input() {
        let s = "Edit file src/main.rs\n\nDo you want to apply this change?\n> 1. Yes\n  2. No";
        assert_eq!(detect_state(s, 8.0), AgentState::NeedsInput);
        assert_eq!(
            detect_state("Overwrite? [y/N]", 0.2),
            AgentState::NeedsInput
        );
    }

    #[test]
    fn old_prompt_scrolled_off_is_ignored() {
        let mut s = String::from("Proceed? (y/n)\n");
        for i in 0..20 {
            s.push_str(&format!("line {i}\n"));
        }
        assert_eq!(detect_state(&s, 9.0), AgentState::Idle);
    }
}
