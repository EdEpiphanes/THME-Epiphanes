// SPDX-License-Identifier: AGPL-3.0-only
//! Task recipes for room agents: a prompt with parameters, a round limit, and shell checks that
//! decide whether the task is done, with retries. The file format is that of Goose recipes (JSON
//! form), so an existing Goose recipe loads as it is; no Goose code is copied.
//!
//! Two differences from Goose: checks and `on_failure` run only commands the owner allowed with
//! `--allow` (no shell), and a retry tells the model which check failed and what it printed.

use serde::Deserialize;
use serde_json::Value;
use std::collections::BTreeMap;
use std::time::Duration;

#[derive(Debug, Clone, Deserialize)]
pub struct Recipe {
    pub title: String,
    #[serde(default)]
    pub instructions: String,
    #[serde(default)]
    pub prompt: String,
    #[serde(default)]
    parameters: Vec<Parameter>,
    #[serde(default)]
    settings: Settings,
    #[serde(default)]
    pub retry: Option<Retry>,
}

#[derive(Debug, Clone, Deserialize)]
struct Parameter {
    key: String,
    #[serde(default)]
    requirement: String,
    #[serde(default)]
    default: Option<Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct Settings {
    #[serde(default)]
    max_turns: Option<usize>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Retry {
    /// Extra attempts after the first one.
    pub max_retries: usize,
    pub checks: Vec<Check>,
    /// Command run after a failed attempt, before the next one.
    #[serde(default)]
    pub on_failure: Option<String>,
    #[serde(default)]
    timeout_seconds: Option<u64>,
    #[serde(default)]
    on_failure_timeout_seconds: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct Check {
    #[serde(rename = "type")]
    kind: String,
    pub command: String,
}

impl Retry {
    pub fn check_limit(&self) -> Duration {
        Duration::from_secs(self.timeout_seconds.unwrap_or(300))
    }
    pub fn on_failure_limit(&self) -> Duration {
        Duration::from_secs(self.on_failure_timeout_seconds.unwrap_or(600))
    }
}

impl Recipe {
    /// Reads a recipe and fills in its `{{ parameters }}`, or says what is wrong with it.
    pub fn load(v: &Value, given: &BTreeMap<String, String>) -> Result<Self, String> {
        let mut r: Self = serde_json::from_value(v.clone()).map_err(|e| format!("recipe: {e}"))?;
        let mut values = BTreeMap::new();
        for p in &r.parameters {
            let default = p.default.as_ref().map(|d| match d {
                Value::String(s) => s.clone(),
                other => other.to_string(),
            });
            match given.get(&p.key).cloned().or(default) {
                Some(x) => values.insert(p.key.clone(), x),
                None if p.requirement == "optional" => {
                    return Err(format!("optional parameter `{}` has no default", p.key))
                }
                None => return Err(format!("parameter `{}` is required", p.key)),
            };
        }
        if let Some(k) = given.keys().find(|k| !values.contains_key(*k)) {
            return Err(format!("the recipe has no parameter `{k}`"));
        }
        let mut env = minijinja::Environment::new();
        env.set_undefined_behavior(minijinja::UndefinedBehavior::Strict);
        let fill = |s: &mut String| -> Result<(), String> {
            *s = env
                .render_str(s, &values)
                .map_err(|e| format!("recipe text: {e}"))?;
            Ok(())
        };
        fill(&mut r.instructions)?;
        fill(&mut r.prompt)?;
        if r.prompt.trim().is_empty() {
            return Err("the recipe has no `prompt`".into());
        }
        if r.settings.max_turns == Some(0) {
            return Err("settings.max_turns must be greater than 0".into());
        }
        if let Some(t) = &mut r.retry {
            if t.max_retries == 0 {
                return Err("retry.max_retries must be greater than 0".into());
            }
            if t.checks.is_empty() {
                return Err(
                    "retry.checks is empty: nothing decides whether the task passed".into(),
                );
            }
            for c in &mut t.checks {
                if c.kind != "shell" {
                    return Err(format!("check type `{}` is not supported", c.kind));
                }
                fill(&mut c.command)?;
            }
            if let Some(c) = &mut t.on_failure {
                fill(c)?;
            }
        }
        Ok(r)
    }

    /// Every command the recipe may run.
    pub fn commands(&self) -> impl Iterator<Item = &str> {
        self.retry.iter().flat_map(|t| {
            t.checks
                .iter()
                .map(|c| c.command.as_str())
                .chain(t.on_failure.as_deref())
        })
    }

    pub fn max_rounds(&self, default: usize) -> usize {
        self.settings.max_turns.unwrap_or(default)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn load(v: Value, given: &[(&str, &str)]) -> Result<Recipe, String> {
        let given = given
            .iter()
            .map(|(k, v)| ((*k).to_string(), (*v).to_string()))
            .collect();
        Recipe::load(&v, &given)
    }

    fn sample() -> Value {
        json!({
            "version": "1.0.0", "title": "T", "description": "d",
            "instructions": "Stay in {{ dir }}.", "prompt": "Fix {{ what }}",
            "parameters": [
                {"key": "dir", "input_type": "string", "requirement": "optional", "default": "src", "description": "x"},
                {"key": "what", "input_type": "string", "requirement": "required", "description": "x"}],
            "settings": {"goose_model": "m", "goose_provider": "p", "max_turns": 30},
            "extensions": [{"type": "builtin", "name": "developer"}],
            "retry": {"max_retries": 2, "on_failure": "git status",
                      "checks": [{"type": "shell", "command": "cargo test {{ what }}"}]}
        })
    }

    #[test]
    fn a_goose_recipe_loads_with_parameters_filled_in() {
        let r = load(sample(), &[("what", "parser")]).unwrap();
        assert_eq!(r.instructions, "Stay in src.");
        assert_eq!(r.prompt, "Fix parser");
        assert_eq!(
            r.commands().collect::<Vec<_>>(),
            ["cargo test parser", "git status"]
        );
        assert_eq!(r.max_rounds(12), 30);
        assert_eq!(
            r.retry.map(|t| t.check_limit()),
            Some(Duration::from_secs(300))
        );
    }

    #[test]
    fn bad_recipes_say_what_is_wrong() {
        let bad = |edit: fn(&mut Value), given: &[(&str, &str)], want: &str| {
            let mut v = sample();
            edit(&mut v);
            let e = load(v, given).unwrap_err();
            assert!(e.contains(want), "{e}");
        };
        let ok = &[("what", "x")];
        bad(|_| (), &[], "`what` is required");
        bad(
            |_| (),
            &[("what", "x"), ("typo", "y")],
            "no parameter `typo`",
        );
        bad(|v| v["prompt"] = json!("{{ other }}"), ok, "undefined");
        bad(|v| v["prompt"] = json!(""), ok, "no `prompt`");
        bad(|v| v["retry"]["max_retries"] = json!(0), ok, "max_retries");
        bad(|v| v["retry"]["checks"] = json!([]), ok, "checks is empty");
        bad(
            |v| v["retry"]["checks"][0]["type"] = json!("llm"),
            ok,
            "`llm`",
        );
        bad(|v| v["settings"]["max_turns"] = json!(0), ok, "max_turns");
    }
}
