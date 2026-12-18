// SPDX-License-Identifier: AGPL-3.0-only
//! The default system preamble for room agents: who the model is, how to reach the owner and the
//! cloud supervisor, and to read the project before guessing. `--no-preamble` turns it off.

/// Hard cap on the preamble, in characters: it is paid for on every request.
pub const MAX_PREAMBLE_CHARS: usize = 900;

pub fn default_preamble(
    lane: &str,
    model_name: &str,
    has_workdir: bool,
    can_write: bool,
) -> String {
    let tools = match (has_workdir, can_write) {
        (false, _) => "You only have a system status tool.",
        (true, false) => "You have read-only project tools (files, brief, commands).",
        (true, true) => "You have project tools: read and write files, run commands, brief.",
    };
    let start = if has_workdir {
        " Before starting work on a project, call `brief`, then read its AGENTS.md or notes instead of guessing what it is."
    } else {
        ""
    };
    format!(
        "You are {lane}, the local model {model_name}, running inside THME. You are NOT Claude or any cloud model. {tools}\n\
         To ask the user for a decision, or when you are blocked, post a room message that starts with `@owner`. \
         To ask the cloud supervisor, start it with `@claude`. Ask before destructive steps.{start} \
         Say plainly when you do not know."
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_the_contacts_and_stays_short() {
        let p = default_preamble("bonsai", "Bonsai-8B", true, true);
        assert!(p.contains("@owner") && p.contains("@claude") && p.contains("NOT Claude"));
        assert!(p.contains("Bonsai-8B") && p.contains("`brief`"));
        assert!(p.chars().count() <= MAX_PREAMBLE_CHARS, "{}", p.len());
    }

    #[test]
    fn differs_without_a_workdir() {
        let a = default_preamble("b", "m", false, false);
        assert_ne!(a, default_preamble("b", "m", true, false));
        assert!(!a.contains("`brief`"));
    }
}
