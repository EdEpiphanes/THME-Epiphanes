// SPDX-License-Identifier: AGPL-3.0-only
//! Tools a room agent can call, run by the engine on its behalf: the live system status the user
//! sees in the status bar, and, when the owner names a `--workdir`, files and commands inside it.
//!
//! The owner holds the keys. Files and commands work only inside the work directory; `run` accepts
//! only commands that start with a prefix given by `--allow`; no shell is involved, so `;`, `|`,
//! `&`, redirects and substitutions are refused; writing needs `--allow-write`. The allow list is
//! never read from the vault, which the agent itself can write.

use crate::profiling::telemetry::{SystemTelemetry, SystemTelemetrySnapshot};
use serde::Deserialize;
use serde_json::{json, Value};
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// A status snapshot younger than this is reused (reading the GPU runs `nvidia-smi`).
const FRESH: Duration = Duration::from_secs(2);
/// Longest tool result handed back to the model, in characters (the tail of command output).
const MAX_RESULT: usize = 6000;
/// A command that runs longer than this is killed.
const RUN_LIMIT: Duration = Duration::from_secs(120);

/// What a room agent may do. `Toolbox::default()` has only `system_status`.
#[derive(Default)]
pub struct Toolbox {
    workdir: Option<PathBuf>,
    /// Allowed command prefixes, each split into words.
    allow: Vec<Vec<String>>,
    allow_write: bool,
    /// Jobs the owner defined once (`--tools FILE`): each is one tool call for the model.
    named: Vec<Named>,
    /// Background jobs started with `start_job`, numbered from 1.
    jobs: Mutex<Vec<Job>>,
    /// Where `propose_tool` appends suggestions for the owner to review.
    proposals: Option<PathBuf>,
    /// Folder of skills: `<name>/SKILL.md` or `<name>.md`, read only when asked for.
    skills: Option<PathBuf>,
    /// Small vision model for `look`, started on first use.
    vision: Option<super::senses::Vision>,
    /// ComfyUI for image workflows, started on first use.
    comfy: Option<super::comfy::Comfy>,
    /// `--no-preamble`: room agents get no default preamble.
    pub no_preamble: bool,
    monitor: Mutex<Option<(Instant, SystemTelemetrySnapshot)>>,
}

/// A command running in the background, with what it has printed so far.
struct Job {
    label: String,
    started: Instant,
    child: Child,
    out: Arc<Mutex<String>>,
}

/// Output kept per job, in characters (the newest part).
const JOB_OUT_CAP: usize = 200_000;

/// A repeatable job: a fixed command with named word slots, e.g. `git log --oneline -{count}`.
#[derive(Debug, Clone, Deserialize)]
struct Named {
    name: String,
    description: String,
    /// Words separated by spaces; `{slot}` is replaced by the call's argument of that name.
    #[serde(default)]
    command: String,
    /// Names of other plain tools to run in order in one call, results joined: one model turn
    /// instead of one per step.
    #[serde(default)]
    chain: Vec<String>,
    #[serde(default)]
    timeout_secs: Option<u64>,
}

impl Toolbox {
    pub fn new(workdir: Option<PathBuf>, allow: &[String], allow_write: bool) -> Self {
        Self {
            workdir: workdir.and_then(|d| d.canonicalize().ok()),
            allow: allow
                .iter()
                .map(|a| a.split_whitespace().map(str::to_string).collect())
                .filter(|a: &Vec<String>| !a.is_empty())
                .collect(),
            allow_write,
            named: Vec::new(),
            jobs: Mutex::new(Vec::new()),
            proposals: None,
            skills: None,
            vision: None,
            comfy: None,
            no_preamble: false,
            monitor: Mutex::new(None),
        }
    }

    /// Adds the owner's named jobs from a JSON file (a list of `{name, description, command}`).
    pub fn with_named(mut self, file: &Path) -> Result<Self, String> {
        let text = std::fs::read_to_string(file).map_err(|e| format!("{}: {e}", file.display()))?;
        self.named = serde_json::from_str(&text).map_err(|e| format!("{}: {e}", file.display()))?;
        Ok(self)
    }

    /// Lets agents suggest new tools; suggestions are appended to this file.
    pub fn with_comfy(mut self, c: super::comfy::Comfy) -> Self {
        self.comfy = Some(c);
        self
    }

    pub fn with_vision(mut self, v: super::senses::Vision) -> Self {
        self.vision = Some(v);
        self
    }

    pub fn with_skills(mut self, dir: PathBuf) -> Self {
        self.skills = Some(dir);
        self
    }

    pub fn with_proposals(mut self, file: PathBuf) -> Self {
        self.proposals = Some(file);
        self
    }

    /// The machine right now: GPU, VRAM, RAM, CPU. Cached for two seconds.
    pub fn system(&self) -> Option<SystemTelemetrySnapshot> {
        let mut slot = self.monitor.lock().unwrap_or_else(|p| p.into_inner());
        if let Some((at, snap)) = slot.as_ref() {
            if at.elapsed() < FRESH {
                return Some(snap.clone());
            }
        }
        let snap = SystemTelemetry::collect_snapshot().ok()?;
        *slot = Some((Instant::now(), snap.clone()));
        Some(snap)
    }

    /// One line a model can read: `GPU NVIDIA ...: VRAM 9.1/16.0 GB, 63% busy, 71 C, 140 W; RAM ...`.
    pub fn system_line(&self) -> String {
        let mut line = self
            .system()
            .map_or_else(|| "system status unavailable".into(), |s| summary(&s));
        let mut jobs = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        let running: Vec<String> = jobs
            .iter_mut()
            .enumerate()
            .filter_map(|(i, j)| matches!(j.child.try_wait(), Ok(None)).then_some((i, j)))
            .map(|(i, j)| {
                format!(
                    "{} {} ({} s)",
                    i + 1,
                    j.label,
                    j.started.elapsed().as_secs()
                )
            })
            .collect();
        if !running.is_empty() {
            line.push_str(&format!("; jobs running: {}", running.join(", ")));
        }
        line
    }

    /// The tool definitions (OpenAI function objects) this toolbox offers.
    pub fn specs(&self) -> Vec<Value> {
        let mut v = vec![json!({
            "name": "system_status",
            "description": "Live GPU, VRAM, RAM and CPU use of this machine.",
            "parameters": {"type": "object", "properties": {}}
        })];
        if self.has_git() {
            v.push(json!({
                "name": "brief",
                "description": "Start here on a project: branch, changed files, recent commits and the head of AGENTS.md or README.md in one call.",
                "parameters": {"type": "object", "properties": {}}
            }));
        }
        v.push(json!({
            "name": "calc",
            "description": "Exact arithmetic. Use it for every sum, product or percentage; do not work numbers out yourself. Example: (14+9+230)*2/5",
            "parameters": {"type": "object", "properties": {"expression": {"type": "string"}},
                "required": ["expression"]}
        }));
        if self.workdir.is_some() {
            v.push(json!({
                "name": "list_dir",
                "description": "List a folder inside the project (path relative to the project root; empty for the root).",
                "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
            }));
            v.push(json!({
                "name": "read_file",
                "description": "Read a text file inside the project. Optional line offset and limit.",
                "parameters": {"type": "object", "properties": {
                    "path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}},
                    "required": ["path"]}
            }));
            if self.allow_write {
                v.push(json!({
                    "name": "write_file",
                    "description": "Write (or append to) a text file inside the project.",
                    "parameters": {"type": "object", "properties": {
                        "path": {"type": "string"}, "text": {"type": "string"}, "append": {"type": "boolean"}},
                        "required": ["path", "text"]}
                }));
            }
            if !self.named.is_empty() || !self.allow.is_empty() {
                let id = json!({"type": "object", "properties": {"id": {"type": "integer"}}, "required": ["id"]});
                v.push(json!({
                    "name": "start_job",
                    "description": "Start a long command in the background and return at once with a job id. `tool` is a named tool or `run`; `args` are that tool's arguments. Poll with job_status.",
                    "parameters": {"type": "object", "properties": {
                        "tool": {"type": "string"}, "args": {"type": "object"}}, "required": ["tool"]}
                }));
                v.push(json!({"name": "job_status", "description": "State of a background job and the last lines it printed.", "parameters": id}));
                v.push(json!({
                    "name": "job_output",
                    "description": "The last lines (default 60) a background job printed.",
                    "parameters": {"type": "object", "properties": {
                        "id": {"type": "integer"}, "lines": {"type": "integer"}}, "required": ["id"]}
                }));
                v.push(json!({"name": "stop_job", "description": "Stop a background job.", "parameters": id}));
                v.push(json!({"name": "list_jobs", "description": "All background jobs and their state.", "parameters": {"type": "object", "properties": {}}}));
            }
            if self.allow_write {
                v.push(json!({
                    "name": "edit_file",
                    "description": "Replace one exact piece of text in a file (line endings are matched for you). Fails if the text is missing or appears more than once.",
                    "parameters": {"type": "object", "properties": {
                        "path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                        "required": ["path", "old", "new"]}
                }));
            }
            for n in &self.named {
                let slots = slots_of(&n.command);
                let props: serde_json::Map<String, Value> = slots
                    .iter()
                    .map(|k| (k.clone(), json!({"type": "string"})))
                    .collect();
                v.push(json!({
                    "name": n.name,
                    "description": n.description,
                    "parameters": {"type": "object", "properties": props, "required": slots}
                }));
            }
            if !self.allow.is_empty() {
                let list: Vec<String> = self.allow.iter().map(|a| a.join(" ")).collect();
                v.push(json!({
                    "name": "run",
                    "description": format!(
                        "Run one command in the project folder: no pipes, redirects or chaining; quote an argument that has spaces. Allowed prefixes: {}",
                        list.join(" | ")),
                    "parameters": {"type": "object", "properties": {"command": {"type": "string"}},
                        "required": ["command"]}
                }));
            }
            v.push(json!({
                "name": "spawn_agent",
                "description": "Hand one small, self-contained task to a sub-agent that can only read (it does not see this chat). Returns its final answer. Give it everything it needs in `task`.",
                "parameters": {"type": "object", "properties": {
                    "task": {"type": "string"}, "max_rounds": {"type": "integer"}},
                    "required": ["task"]}
            }));
        }
        if self.vision.is_some() || self.comfy.is_some() {
            v.push(json!({"name": "services", "description": "Helper servers (vision, ComfyUI) with their ports and state.", "parameters": {"type": "object", "properties": {}}}));
        }
        if self.comfy.is_some() && self.workdir.is_some() {
            v.push(json!({"name": "comfy_run", "description": "Make images with ComfyUI. workflow: path of an API-format workflow json in the project. inputs: values for its {slots}. Images are copied to comfy-out/.", "parameters": {"type": "object", "properties": {"workflow": {"type": "string"}, "inputs": {"type": "object"}}, "required": ["workflow"]}}));
            v.push(json!({"name": "comfy_stop", "description": "Unload ComfyUI now to free VRAM.", "parameters": {"type": "object", "properties": {}}}));
        }
        if self.vision.is_some() && self.workdir.is_some() {
            v.push(json!({"name": "look", "description": "Describe a picture (png, jpg, webp in the project) with a small vision model. Ask a specific question to get a specific answer.", "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "question": {"type": "string"}}, "required": ["path"]}}));
        }
        if self.skills.as_ref().is_some_and(|d| d.is_dir()) {
            v.push(json!({"name": "skill_list", "description": "One line per skill you can load: name and what it is for. Check it before doing a known kind of task.", "parameters": {"type": "object", "properties": {}}}));
            v.push(json!({"name": "skill_load", "description": "Read one skill in full, by name. Load only the one you need.", "parameters": {"type": "object", "properties": {"name": {"type": "string"}}, "required": ["name"]}}));
        }
        if self.proposals.is_some() {
            v.push(json!({
                "name": "propose_tool",
                "description": "You did the same manual steps again? Suggest a new one-call tool for the owner to add: a name, what it does, and the exact command with {slots} for variable words.",
                "parameters": {"type": "object", "properties": {
                    "name": {"type": "string"}, "description": {"type": "string"}, "command": {"type": "string"}},
                    "required": ["name", "description", "command"]}
            }));
        }
        // one-call chains first: a small model reads the list top-down and takes the first fit
        let first = |s: &Value| {
            let name = s["name"].as_str().unwrap_or("");
            name != "brief"
                && !self
                    .named
                    .iter()
                    .any(|n| n.name == name && !n.chain.is_empty())
        };
        v.sort_by_key(first);
        v
    }

    /// The cheapest description of the tools for a model that pays per token: one line each,
    /// `name(args) first sentence`, with no JSON schema.
    pub fn index(&self) -> String {
        self.specs()
            .iter()
            .map(|s| {
                let args: Vec<&str> = s["parameters"]["properties"]
                    .as_object()
                    .map(|p| p.keys().map(String::as_str).collect())
                    .unwrap_or_default();
                let d = s["description"].as_str().unwrap_or("");
                // first sentence: stop at ". " plus a capital, so "e.g. x" survives
                let cut = d
                    .match_indices(". ")
                    .find(|(i, _)| d[i + 2..].starts_with(char::is_uppercase))
                    .map_or(d.len(), |(i, _)| i);
                let first = d[..cut].trim_end_matches('.');
                format!(
                    "{}({}) {first}",
                    s["name"].as_str().unwrap_or(""),
                    args.join(", ")
                )
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// The built-in `brief` needs a git workdir; an owner tool of that name wins.
    fn has_git(&self) -> bool {
        self.workdir
            .as_ref()
            .is_some_and(|d| d.join(".git").exists())
            && !self.named.iter().any(|n| n.name == "brief")
    }

    /// The default room-agent preamble, or empty with `--no-preamble`; ends with a blank line.
    pub fn preamble(&self, lane: &str, model_name: &str) -> String {
        if self.no_preamble {
            return String::new();
        }
        let p = super::preamble::default_preamble(
            lane,
            model_name,
            self.workdir.is_some(),
            self.allow_write,
        );
        format!("{p}\n\n")
    }

    /// Runs one tool call and returns its result text (errors come back as text for the model).
    /// Tools that change nothing, so several can run at the same time.
    pub fn read_only(name: &str) -> bool {
        matches!(
            name,
            "system_status"
                | "brief"
                | "calc"
                | "list_dir"
                | "read_file"
                | "job_status"
                | "job_output"
                | "list_jobs"
                | "skill_list"
                | "skill_load"
                | "look"
                | "services"
        )
    }

    /// `spawn_agent` arguments: the task and the round limit (default 4, at most 6).
    pub fn spawn_args(args: &Value) -> Option<(String, usize)> {
        let task = args["task"].as_str()?.trim();
        let rounds = args["max_rounds"]
            .as_u64()
            .map_or(4, |n| n.clamp(1, 6) as usize);
        (!task.is_empty()).then(|| (task.to_string(), rounds))
    }

    /// What a sub-agent may be offered: read-only tools, never `spawn_agent`.
    pub fn sub_specs(specs: &[Value]) -> Vec<Value> {
        let ok = |s: &Value| Self::read_only(s["function"]["name"].as_str().unwrap_or(""));
        specs.iter().filter(|s| ok(s)).cloned().collect()
    }

    /// A sub-agent's answer as the tool result: at most 2000 characters.
    pub fn clip_sub_result(text: &str) -> String {
        match text.char_indices().nth(2000) {
            Some((i, _)) => format!("{}... (cut at 2000 characters)", &text[..i]),
            None => text.to_string(),
        }
    }

    pub fn call(&self, name: &str, args: &Value) -> String {
        if let Some(why) = missing_args(name, args) {
            return format!("error: {why}");
        }
        let s = |k: &str| args.get(k).and_then(Value::as_str).unwrap_or("");
        let n = |k: &str| args.get(k).and_then(Value::as_u64);
        let out = match name {
            "system_status" => self
                .system()
                .map(|s| summary(&s))
                .ok_or_else(|| "system status unavailable".to_string()),
            "brief" if self.has_git() => self
                .workdir
                .as_deref()
                .ok_or_else(|| "no --workdir".to_string())
                .and_then(brief),
            "calc" => calc(s("expression")),
            "list_dir" => self.list_dir(s("path")),
            "read_file" => self.read_file(s("path"), n("offset"), n("limit")),
            "write_file" => self.write_file(
                s("path"),
                s("text"),
                args.get("append").and_then(Value::as_bool) == Some(true),
            ),
            "run" => self.run(s("command")),
            "edit_file" => self.edit_file(s("path"), s("old"), s("new")),
            "start_job" => self.start_job(s("tool"), args.get("args").unwrap_or(&Value::Null)),
            "job_status" => self.job_view(n("id"), Some(30)),
            "job_output" => self.job_view(n("id"), Some(n("lines").unwrap_or(60))),
            "stop_job" => self.stop_job(n("id")),
            "list_jobs" => Ok(self.list_jobs()),
            "services" => Ok(self.services()),
            "comfy_run" => self.comfy_run(s("workflow"), args.get("inputs")),
            "comfy_stop" => {
                if let Some(c) = &self.comfy {
                    c.stop();
                }
                Ok("ComfyUI stopped".into())
            }
            "look" => self.look(s("path"), s("question")),
            "skill_list" => self.skill_list(),
            "skill_load" => self.skill_load(s("name")),
            "spawn_agent" => Err("spawn_agent only works inside a room reply".into()),
            "propose_tool" => self.propose(s("name"), s("description"), s("command")),
            other
                if self
                    .named
                    .iter()
                    .any(|n| n.name == other && !n.chain.is_empty()) =>
            {
                let steps = self
                    .named
                    .iter()
                    .find(|n| n.name == other)
                    .map(|n| n.chain.clone())
                    .unwrap_or_default();
                // a step that is itself a chain is skipped: no loops
                let parts: Vec<String> = steps
                    .iter()
                    .filter(|s| {
                        !self
                            .named
                            .iter()
                            .any(|n| &n.name == *s && !n.chain.is_empty())
                    })
                    .map(|s| format!("## {s}\n{}", self.call(s, args)))
                    .collect();
                Ok(parts.join("\n"))
            }
            other => match self.named.iter().find(|n| n.name == other) {
                Some(n) => self.run_named(n, args),
                None => Err(format!("unknown tool `{other}`")),
            },
        };
        let text = out.unwrap_or_else(|e| format!("error: {e}"));
        cap_tail(&text)
    }

    /// A path inside the work directory, or why it is refused.
    fn resolve(&self, rel: &str) -> Result<PathBuf, String> {
        let root = self
            .workdir
            .as_ref()
            .ok_or("file tools are off: the owner set no --workdir")?;
        let p = Path::new(rel);
        if p.components()
            .any(|c| !matches!(c, Component::Normal(_) | Component::CurDir))
        {
            return Err("use a path inside the project, relative, without `..`".into());
        }
        let full = root.join(p);
        // a link must not lead out of the project
        if let Ok(real) = full.canonicalize() {
            if !real.starts_with(root) {
                return Err("that path leaves the project".into());
            }
        }
        Ok(full)
    }

    fn list_dir(&self, rel: &str) -> Result<String, String> {
        let dir = self.resolve(rel)?;
        let mut names: Vec<String> = std::fs::read_dir(&dir)
            .map_err(|e| e.to_string())?
            .flatten()
            .map(|e| {
                let slash = if e.path().is_dir() { "/" } else { "" };
                format!("{}{slash}", e.file_name().to_string_lossy())
            })
            .collect();
        names.sort();
        Ok(names.join("\n"))
    }

    fn read_file(
        &self,
        rel: &str,
        offset: Option<u64>,
        limit: Option<u64>,
    ) -> Result<String, String> {
        let text = std::fs::read_to_string(self.resolve(rel)?).map_err(|e| e.to_string())?;
        let skip = usize::try_from(offset.unwrap_or(0)).unwrap_or(0);
        let take = usize::try_from(limit.unwrap_or(400)).unwrap_or(400);
        Ok(text
            .lines()
            .skip(skip)
            .take(take)
            .collect::<Vec<_>>()
            .join("\n"))
    }

    fn write_file(&self, rel: &str, text: &str, append: bool) -> Result<String, String> {
        if !self.allow_write {
            return Err("writing is off: the owner did not pass --allow-write".into());
        }
        if Path::new(rel)
            .components()
            .any(|c| c.as_os_str().eq_ignore_ascii_case(".git"))
        {
            return Err("the .git folder is off limits".into());
        }
        let path = self.resolve(rel)?;
        if let Some(dir) = path.parent() {
            std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
        }
        let mut old = String::new();
        if append {
            old = std::fs::read_to_string(&path).unwrap_or_default();
        }
        std::fs::write(&path, format!("{old}{text}")).map_err(|e| e.to_string())?;
        Ok(format!("wrote {} bytes to {rel}", text.len()))
    }

    fn run(&self, command: &str) -> Result<String, String> {
        let words = self.checked_words(command)?;
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        self.exec(&words, RUN_LIMIT)
    }

    /// Why `command` may not run here, before anything is started.
    pub fn refuses(&self, command: &str) -> Option<String> {
        self.checked_words(command).err()
    }

    /// Runs an allowed command as a pass or fail check: whether it exited with 0, and the end of
    /// its output. `Err` when it could not run at all.
    pub fn check(&self, command: &str, limit: Duration) -> Result<(bool, String), String> {
        let words = self.checked_words(command)?;
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        let out = self.exec(&words, limit)?;
        Ok((out.starts_with("exit 0\n"), cap_tail(&out)))
    }

    /// The words of a plain, allowed command, or why it is refused.
    fn checked_words(&self, command: &str) -> Result<Vec<String>, String> {
        if self.workdir.is_none() {
            return Err("commands are off: no --workdir".into());
        }
        let words = split_words(command)?;
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        if words.is_empty() {
            return Err("empty command".into());
        }
        if !self
            .allow
            .iter()
            .any(|a| words.len() >= a.len() && a.iter().zip(&words).all(|(x, y)| x == y))
        {
            return Err(format!(
                "`{}` is not allowed. Allowed: {}",
                words.join(" "),
                self.allow
                    .iter()
                    .map(|a| a.join(" "))
                    .collect::<Vec<_>>()
                    .join(" | ")
            ));
        }
        Ok(words.iter().map(|w| (*w).to_string()).collect())
    }

    fn run_named(&self, n: &Named, args: &Value) -> Result<String, String> {
        let words = self.named_words(n, args)?;
        let words: Vec<&str> = words.iter().map(String::as_str).collect();
        self.exec(
            &words,
            n.timeout_secs.map_or(RUN_LIMIT, Duration::from_secs),
        )
    }

    fn named_words(&self, n: &Named, args: &Value) -> Result<Vec<String>, String> {
        let mut words = Vec::new();
        for w in n.command.split_whitespace() {
            let mut word = w.to_string();
            for k in slots_of(w) {
                let v = args.get(&k).and_then(Value::as_str).unwrap_or("");
                if v.is_empty()
                    || !v
                        .chars()
                        .all(|c| c.is_alphanumeric() || "_-./:=,".contains(c))
                {
                    return Err(format!(
                        "argument `{k}` is missing or has unsafe characters"
                    ));
                }
                word = word.replace(&format!("{{{k}}}"), v);
            }
            words.push(word);
        }
        if words.is_empty() {
            return Err(
                "this tool is a chain of other tools: call it directly, not as a job".into(),
            );
        }
        Ok(words)
    }

    /// One line per helper server: name, port, running or stopped or reused.
    pub fn services(&self) -> String {
        let lines: Vec<String> = [
            self.vision.as_ref().map(super::senses::Vision::status),
            self.comfy.as_ref().map(super::comfy::Comfy::status),
        ]
        .into_iter()
        .flatten()
        .collect();
        if lines.is_empty() {
            "no helper servers".into()
        } else {
            lines.join("\n")
        }
    }

    fn comfy_run(&self, workflow: &str, inputs: Option<&Value>) -> Result<String, String> {
        let c = self.comfy.as_ref().ok_or("ComfyUI was not found")?;
        let mut wf: Value = serde_json::from_str(
            &std::fs::read_to_string(self.resolve(workflow)?).map_err(|e| e.to_string())?,
        )
        .map_err(|e| format!("workflow is not JSON: {e}"))?;
        if let Some(i) = inputs.and_then(Value::as_object) {
            super::comfy::fill(&mut wf, i);
        }
        let root = self.workdir.as_ref().ok_or("no --workdir")?;
        c.run(wf, &root.join("comfy-out"))
    }

    fn look(&self, path: &str, question: &str) -> Result<String, String> {
        let v = self.vision.as_ref().ok_or("no vision model")?;
        v.describe(&self.resolve(path)?, question)
    }

    /// Path of skill `name`: `<dir>/<name>/SKILL.md` or `<dir>/<name>.md`.
    fn skill_path(&self, name: &str) -> Result<PathBuf, String> {
        let dir = self.skills.as_ref().ok_or("no skills folder")?;
        if name.is_empty()
            || !name
                .chars()
                .all(|c| c.is_alphanumeric() || "_-.".contains(c))
        {
            return Err("skill names are letters, digits, _ - and .".into());
        }
        [
            dir.join(name).join("SKILL.md"),
            dir.join(format!("{name}.md")),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| format!("no skill `{name}`; call skill_list"))
    }

    /// `name: what it is for`, one line per skill, from the `description:` line of its front matter.
    fn skill_list(&self) -> Result<String, String> {
        let dir = self.skills.as_ref().ok_or("no skills folder")?;
        let mut lines = Vec::new();
        for e in std::fs::read_dir(dir).map_err(|e| e.to_string())?.flatten() {
            let p = e.path();
            let name = p
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("")
                .to_string();
            let name = if p.is_dir() {
                e.file_name().to_string_lossy().into_owned()
            } else {
                name
            };
            let Ok(file) = self.skill_path(&name) else {
                continue;
            };
            let text = std::fs::read_to_string(file).unwrap_or_default();
            let about = text
                .lines()
                .find_map(|l| l.strip_prefix("description:"))
                .map_or("", str::trim);
            let about: String = about.chars().take(110).collect();
            lines.push(format!("{name}: {about}"));
        }
        lines.sort();
        Ok(if lines.is_empty() {
            "no skills".into()
        } else {
            lines.join("\n")
        })
    }

    fn skill_load(&self, name: &str) -> Result<String, String> {
        std::fs::read_to_string(self.skill_path(name)?).map_err(|e| e.to_string())
    }

    fn propose(&self, name: &str, description: &str, command: &str) -> Result<String, String> {
        let file = self.proposals.as_ref().ok_or("proposals are off")?;
        let mut text = std::fs::read_to_string(file).unwrap_or_default();
        text.push_str(&format!(
            "- **{}**: {}\n  command: `{}`\n",
            name.trim(),
            description.trim(),
            command.trim()
        ));
        std::fs::write(file, text).map_err(|e| e.to_string())?;
        Ok("proposal saved for the owner; keep going by hand for now".into())
    }

    /// Replaces one exact piece of text. The file keeps its own line endings (many project
    /// files mix CRLF and LF, which defeats plain text replacement).
    fn edit_file(&self, rel: &str, old: &str, new: &str) -> Result<String, String> {
        if !self.allow_write {
            return Err("writing is off: the owner did not pass --allow-write".into());
        }
        if old.is_empty() {
            return Err("`old` must not be empty".into());
        }
        let path = self.resolve(rel)?;
        let text = std::fs::read_to_string(&path).map_err(|e| e.to_string())?;
        let crlf = text.contains("\r\n");
        let unix = text.replace("\r\n", "\n");
        let old = old.replace("\r\n", "\n");
        match unix.matches(&old).count() {
            0 => return Err("the text was not found; read the file again".into()),
            1 => {}
            n => return Err(format!("the text appears {n} times; include more context")),
        }
        let mut out = unix.replacen(&old, &new.replace("\r\n", "\n"), 1);
        if crlf {
            out = out.replace('\n', "\r\n");
        }
        std::fs::write(&path, out).map_err(|e| e.to_string())?;
        Ok(format!("edited {rel}"))
    }

    fn start_job(&self, tool: &str, args: &Value) -> Result<String, String> {
        let (words, label) = if tool == "run" {
            let c = args.get("command").and_then(Value::as_str).unwrap_or("");
            (self.checked_words(c)?, format!("run {c}"))
        } else {
            let n = self
                .named
                .iter()
                .find(|n| n.name == tool)
                .ok_or_else(|| format!("`{tool}` is not a named tool"))?;
            (self.named_words(n, args)?, tool.to_string())
        };
        let root = self.workdir.as_ref().ok_or("jobs are off: no --workdir")?;
        let mut child = super::procs::quiet(Command::new(&words[0]))
            .args(&words[1..])
            .current_dir(root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        super::procs::adopt(&child);
        let out = Arc::new(Mutex::new(String::new()));
        let mut feeds = Vec::new();
        feeds.extend(
            child
                .stdout
                .take()
                .map(|r| Box::new(r) as Box<dyn Read + Send>),
        );
        feeds.extend(
            child
                .stderr
                .take()
                .map(|r| Box::new(r) as Box<dyn Read + Send>),
        );
        for mut r in feeds {
            let out = Arc::clone(&out);
            std::thread::spawn(move || {
                let mut buf = [0_u8; 4096];
                while let Ok(n) = r.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let mut o = out.lock().unwrap_or_else(|p| p.into_inner());
                    o.push_str(&String::from_utf8_lossy(&buf[..n]));
                    let extra = o.chars().count().saturating_sub(JOB_OUT_CAP);
                    if extra > 0 {
                        *o = o.chars().skip(extra).collect();
                    }
                }
            });
        }
        let mut jobs = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        jobs.push(Job {
            label,
            started: Instant::now(),
            child,
            out,
        });
        Ok(format!("job {} started; poll with job_status", jobs.len()))
    }

    /// State line plus the last `lines` lines of output of job `id` (numbered from 1).
    fn job_view(&self, id: Option<u64>, lines: Option<u64>) -> Result<String, String> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        let i = usize::try_from(id.ok_or("`id` is required")?).map_err(|e| e.to_string())?;
        let job = jobs
            .get_mut(i.wrapping_sub(1))
            .ok_or_else(|| format!("no job {i}"))?;
        let text = job.out.lock().unwrap_or_else(|p| p.into_inner()).clone();
        let all: Vec<&str> = text.lines().collect();
        let take = usize::try_from(lines.unwrap_or(30)).unwrap_or(30);
        let state = job_state(job);
        Ok(format!(
            "job {i} {}: {state}\n{}",
            job.label,
            all[all.len().saturating_sub(take)..].join("\n")
        ))
    }

    fn stop_job(&self, id: Option<u64>) -> Result<String, String> {
        let mut jobs = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        let i = usize::try_from(id.ok_or("`id` is required")?).map_err(|e| e.to_string())?;
        let job = jobs
            .get_mut(i.wrapping_sub(1))
            .ok_or_else(|| format!("no job {i}"))?;
        let _ = job.child.kill();
        let _ = job.child.wait();
        Ok(format!("job {i} stopped"))
    }

    fn list_jobs(&self) -> String {
        let mut jobs = self.jobs.lock().unwrap_or_else(|p| p.into_inner());
        if jobs.is_empty() {
            return "no jobs".into();
        }
        jobs.iter_mut()
            .enumerate()
            .map(|(i, j)| {
                let state = job_state(j);
                format!("{} {}: {state}", i + 1, j.label)
            })
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Runs the words as one process in the work directory and returns status and output.
    fn exec(&self, words: &[&str], limit: Duration) -> Result<String, String> {
        let root = self
            .workdir
            .as_ref()
            .ok_or("commands are off: no --workdir")?;
        let mut child = super::procs::quiet(Command::new(words[0]))
            .args(&words[1..])
            .current_dir(root)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .map_err(|e| e.to_string())?;
        super::procs::adopt(&child);
        let drain = |mut r: Box<dyn Read + Send>| {
            std::thread::spawn(move || {
                let mut b = Vec::new();
                let _ = r.read_to_end(&mut b);
                b
            })
        };
        let out = child.stdout.take().map(|r| drain(Box::new(r)));
        let err = child.stderr.take().map(|r| drain(Box::new(r)));
        let start = Instant::now();
        let status = loop {
            match child.try_wait() {
                Ok(Some(s)) => break format!("exit {}", s.code().unwrap_or(-1)),
                Ok(None) if start.elapsed() > limit => {
                    let _ = child.kill();
                    let _ = child.wait();
                    break format!("killed after {} s", limit.as_secs());
                }
                Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                Err(e) => return Err(e.to_string()),
            }
        };
        let join = |h: Option<std::thread::JoinHandle<Vec<u8>>>| {
            h.and_then(|h| h.join().ok()).unwrap_or_default()
        };
        let mut text = String::from_utf8_lossy(&join(out)).into_owned();
        text.push_str(&String::from_utf8_lossy(&join(err)));
        Ok(format!("{status}\n{text}"))
    }
}

/// `running 12 s`, or `exit 0` once it ended.
fn job_state(job: &mut Job) -> String {
    match job.child.try_wait() {
        Ok(Some(s)) => format!("exit {}", s.code().unwrap_or(-1)),
        Ok(None) => format!("running {} s", job.started.elapsed().as_secs()),
        Err(e) => format!("unknown ({e})"),
    }
}

/// The `{slot}` names in a command template, in order.
fn slots_of(template: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = template;
    while let Some((_, after)) = rest.split_once('{') {
        let Some((name, next)) = after.split_once('}') else {
            break;
        };
        if !name.is_empty() && !out.iter().any(|o| o == name) {
            out.push(name.to_string());
        }
        rest = next;
    }
    out
}

/// The last `MAX_RESULT` characters, so the end of a long log (where the error is) survives.
fn cap_tail(text: &str) -> String {
    let n = text.chars().count();
    if n <= MAX_RESULT {
        return text.to_string();
    }
    let tail: String = text.chars().skip(n - MAX_RESULT).collect();
    format!("[first {} characters cut]\n{tail}", n - MAX_RESULT)
}

fn gb(bytes: u64) -> f64 {
    bytes as f64 / 1e9
}

/// The one-line form of a snapshot.
/// Branch, short status (40 lines), last 15 commit subjects and the head of AGENTS.md or
/// README.md of the git repo at `root`. Read-only.
pub fn brief(root: &Path) -> Result<String, String> {
    let git = |args: &[&str]| -> Result<String, String> {
        let o = super::procs::quiet(Command::new("git"))
            .arg("-C")
            .arg(root)
            .args(args)
            .output()
            .map_err(|e| format!("git: {e}"))?;
        if !o.status.success() {
            return Err(String::from_utf8_lossy(&o.stderr).trim().to_string());
        }
        Ok(String::from_utf8_lossy(&o.stdout).trim().to_string())
    };
    let head = |s: String, n: usize| s.lines().take(n).collect::<Vec<_>>().join("\n");
    let mut out = format!(
        "branch: {}\n\nstatus:\n{}\n\nrecent commits:\n{}",
        git(&["rev-parse", "--abbrev-ref", "HEAD"])?,
        head(git(&["status", "--short"])?, 40),
        git(&["log", "-15", "--format=%s"])?
    );
    if let Some((n, t)) = ["AGENTS.md", "README.md"]
        .iter()
        .find_map(|n| Some((n, std::fs::read_to_string(root.join(n)).ok()?)))
    {
        out.push_str(&format!("\n\n{n}:\n{}", head(t, 40)));
    }
    Ok(out)
}

pub fn summary(s: &SystemTelemetrySnapshot) -> String {
    let mut parts: Vec<String> = s
        .gpus
        .iter()
        .map(|g| {
            format!(
                "GPU {}: VRAM {:.1}/{:.1} GB, {} busy, {:.0} C, {:.0} W",
                g.name,
                gb(g.vram_used_bytes),
                gb(g.vram_total_bytes),
                g.gpu_utilization_pct
                    .map_or("?".into(), |u| format!("{u:.0}%")),
                g.temp_celsius,
                g.power_draw_watts
            )
        })
        .collect();
    parts.push(format!(
        "RAM {:.1}/{:.1} GB, CPU {:.0}%",
        gb(s.cpu.ram_used_bytes),
        gb(s.cpu.ram_used_bytes + s.cpu.ram_free_bytes),
        s.cpu.global_cpu_usage_pct
    ));
    parts.join("; ")
}

/// Splits a command into words. No shell ever runs it, so quotes only group words (`"` also takes
/// `\"` and `\\`); an operator outside quotes is refused instead of being passed on as text.
fn split_words(command: &str) -> Result<Vec<String>, String> {
    let mut words = Vec::new();
    let mut word: Option<String> = None;
    let mut quote: Option<char> = None;
    let mut chars = command.trim().chars().peekable();
    while let Some(c) = chars.next() {
        match quote {
            Some(q) if c == q => quote = None,
            Some('"') if c == '\\' && matches!(chars.peek(), Some('"' | '\\')) => {
                word.get_or_insert_default().extend(chars.next());
            }
            Some(_) => word.get_or_insert_default().push(c),
            None if c == '"' || c == '\'' => {
                quote = Some(c);
                word.get_or_insert_default();
            }
            None if ";&|<>$`\n\r()".contains(c) => {
                return Err(format!(
                    "`{}` outside quotes: one plain command, no pipes, redirects or chaining",
                    c.escape_default()
                ));
            }
            None if c.is_whitespace() => words.extend(word.take()),
            None => word.get_or_insert_default().push(c),
        }
    }
    if quote.is_some() {
        return Err("a quote is not closed".into());
    }
    words.extend(word);
    Ok(words)
}

/// `calc`: plain arithmetic. Only digits and operators reach the evaluator, so there are no
/// names, strings or calls to abuse.
fn calc(expression: &str) -> Result<String, String> {
    let e = expression.trim();
    if e.is_empty() || e.len() > 500 || !e.chars().all(|c| "0123456789.+-*/%() ".contains(c)) {
        return Err("use only numbers and + - * / % ** ( ), at most 500 characters".into());
    }
    let value = minijinja::Environment::empty()
        .compile_expression(e)
        .and_then(|x| x.eval(()))
        .map_err(|e| format!("cannot work that out: {e}"))?;
    if value.kind() != minijinja::value::ValueKind::Number {
        return Err("that is not one arithmetic expression".into());
    }
    let text = value.to_string();
    Ok(text.strip_suffix(".0").unwrap_or(&text).to_string())
}

/// Names the required arguments a call left out, so the model learns what to fix instead of
/// getting an unrelated file-system error. `None` when nothing is missing or the tool is unknown.
fn missing_args(name: &str, args: &Value) -> Option<String> {
    let required: &[&str] = match name {
        "read_file" => &["path"],
        "write_file" => &["path", "text"],
        "edit_file" => &["path", "old", "new"],
        "run" => &["command"],
        "calc" => &["expression"],
        "start_job" => &["tool"],
        "job_status" | "job_output" | "stop_job" => &["id"],
        _ => return None,
    };
    let missing: Vec<&str> = required
        .iter()
        .copied()
        .filter(|k| args.get(*k).is_none_or(Value::is_null))
        .collect();
    if missing.is_empty() {
        return None;
    }
    let given = args
        .as_object()
        .map(|o| o.keys().cloned().collect::<Vec<_>>().join(", "))
        .unwrap_or_default();
    Some(format!(
        "{name} needs the argument(s) {} but the call had {}; call it again with all of them",
        missing.join(", "),
        if given.is_empty() {
            "none".to_string()
        } else {
            given
        }
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn calc_is_exact_and_takes_nothing_but_arithmetic() {
        for (e, want) in [
            ("14 + 9 + 230 + 31", "284"),
            ("(73+88+19+142)*2", "644"),
            ("7/2", "3.5"),
            ("6/2", "3"),
            ("2**10 % 1000", "24"),
        ] {
            assert_eq!(super::calc(e).as_deref(), Ok(want), "{e}");
        }
        for e in [
            "",
            "1/0",
            "1 +",
            "()",
            "9**9**9**9",
            "range(9)",
            "'a'*9",
            "1,2",
            "x",
        ] {
            assert!(super::calc(e).is_err(), "{e}: {:?}", super::calc(e));
        }
        assert!(super::calc(&"(".repeat(500)).is_err());
    }

    #[test]
    fn quotes_group_words_and_operators_outside_them_are_refused() {
        let w = |c: &str| super::split_words(c).unwrap();
        assert_eq!(
            w(r#"py -c "print(sum(int(n) for n in r'\d+ \"x\"'))""#),
            ["py", "-c", r#"print(sum(int(n) for n in r'\d+ "x"'))"#]
        );
        assert_eq!(
            w(r"git log --format='%h %s' a\b"),
            ["git", "log", "--format=%h %s", r"a\b"]
        );
        assert_eq!(w("a '' b"), ["a", "", "b"]);
        for bad in [
            "a; b", "a && b", "a | b", "a > b", "a $(b)", "a `b`", "a\nb", "a \"b", "a 'b",
        ] {
            assert!(super::split_words(bad).is_err(), "{bad}");
        }
    }

    #[test]
    fn a_call_missing_arguments_names_them() {
        let why = |n: &str, a: Value| missing_args(n, &a);
        let w = why("write_file", json!({})).unwrap_or_default();
        assert!(
            w.contains("path") && w.contains("text") && w.contains("none"),
            "{w}"
        );
        let w = why("write_file", json!({"path": "a.txt"})).unwrap_or_default();
        assert!(w.contains("text") && w.contains("had path"), "{w}");
        assert!(why("write_file", json!({"path": "a", "text": ""})).is_none());
        assert!(why("read_file", json!({"path": "a"})).is_none());
        assert!(why("list_dir", json!({})).is_none());
        assert!(why("unknown_tool", json!({})).is_none());
    }

    use super::*;

    fn box_in(name: &str, allow: &[&str], write: bool) -> (Toolbox, PathBuf) {
        let d = std::env::temp_dir().join(format!("thme-tools-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(d.join("sub")).unwrap();
        std::fs::write(d.join("a.txt"), "one\ntwo\nthree").unwrap();
        let allow: Vec<String> = allow.iter().map(|s| s.to_string()).collect();
        (Toolbox::new(Some(d.clone()), &allow, write), d)
    }

    #[test]
    fn files_stay_inside_the_project() {
        let (t, d) = box_in("files", &[], true);
        assert_eq!(
            t.call(
                "read_file",
                &json!({"path": "a.txt", "offset": 1, "limit": 1})
            ),
            "two"
        );
        assert!(t.call("list_dir", &json!({"path": ""})).contains("sub/"));
        for bad in ["../x", "/etc/passwd", "sub/../../x", "C:/Windows/win.ini"] {
            assert!(
                t.call("read_file", &json!({"path": bad}))
                    .starts_with("error"),
                "{bad}"
            );
        }
        assert!(t
            .call("write_file", &json!({"path": ".git/config", "text": "x"}))
            .starts_with("error"));
        assert!(t
            .call("write_file", &json!({"path": "sub/n.txt", "text": "hi"}))
            .contains("wrote"));
        assert_eq!(std::fs::read_to_string(d.join("sub/n.txt")).unwrap(), "hi");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn writing_needs_the_owner_flag() {
        let (t, d) = box_in("nowrite", &[], false);
        assert!(t
            .call("write_file", &json!({"path": "n.txt", "text": "x"}))
            .starts_with("error"));
        assert!(!t.specs().iter().any(|s| s["name"] == "write_file"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn run_takes_only_allowed_plain_commands() {
        let (t, d) = box_in("run", &["git status", "cargo --version"], false);
        for bad in [
            "rm -rf x",
            "git status; rm x",
            "git status | cat",
            "git statusx",
            "git",
            "echo $HOME",
        ] {
            assert!(
                t.call("run", &json!({"command": bad})).starts_with("error"),
                "{bad}"
            );
        }
        assert!(t
            .call("run", &json!({"command": "cargo --version"}))
            .starts_with("exit 0"));
        assert!(t.specs().iter().any(|s| s["name"] == "run"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn brief_gives_branch_and_commits_and_is_read_only() {
        let d = std::env::temp_dir().join(format!("thme-brief-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        let g = |a: &[&str]| {
            assert!(Command::new("git")
                .arg("-C")
                .arg(&d)
                .args(["-c", "user.name=t", "-c", "user.email=t@t"])
                .args(a)
                .output()
                .unwrap()
                .status
                .success())
        };
        g(&["init", "-q", "-b", "main"]);
        std::fs::write(d.join("README.md"), "hello project").unwrap();
        g(&["add", "."]);
        g(&["commit", "-q", "-m", "feat: first"]);
        let t = Toolbox::new(Some(d.clone()), &[], false);
        let out = t.call("brief", &json!({}));
        assert!(
            out.contains("branch: main") && out.contains("feat: first"),
            "{out}"
        );
        assert!(out.contains("hello project"));
        assert!(t.specs().iter().any(|s| s["name"] == "brief"));
        assert!(Toolbox::read_only("brief"));
        assert!(!Toolbox::default()
            .specs()
            .iter()
            .any(|s| s["name"] == "brief"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn without_a_workdir_only_status_and_arithmetic_exist() {
        let t = Toolbox::default();
        let names: Vec<_> = t.specs().iter().map(|s| s["name"].clone()).collect();
        assert_eq!(names, ["system_status", "calc"]);
        assert_eq!(t.call("calc", &json!({"expression": "14+9+230+31"})), "284");
        assert!(t
            .call("read_file", &json!({"path": "a"}))
            .starts_with("error"));
        assert!(t.call("nope", &json!({})).starts_with("error"));
    }

    #[test]
    fn edit_file_matches_line_endings_and_needs_a_unique_match() {
        let (t, d) = box_in("edit", &[], true);
        std::fs::write(d.join("m.gd"), "a\r\nb\nc\r\nb\n").unwrap();
        let e = |old: &str, new: &str| {
            t.call(
                "edit_file",
                &json!({"path": "m.gd", "old": old, "new": new}),
            )
        };
        assert!(e("b", "x").contains("2 times"));
        assert!(e("zzz", "x").contains("not found"));
        assert!(e("a\nb\nc", "A\nB\nC").starts_with("edited"));
        assert_eq!(
            std::fs::read_to_string(d.join("m.gd")).unwrap(),
            "A\r\nB\r\nC\r\nb\r\n"
        );
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn named_tools_fill_safe_slots_and_proposals_are_saved() {
        let (_, d) = box_in("named", &[], false);
        let file = d.join("tools.json");
        std::fs::write(
            &file,
            r#"[{"name":"ver","description":"cargo version","command":"cargo --{what}"}]"#,
        )
        .unwrap();
        let t = Toolbox::new(Some(d.clone()), &[], false)
            .with_named(&file)
            .unwrap()
            .with_proposals(d.join("p.md"));
        let spec = t.specs().into_iter().find(|s| s["name"] == "ver").unwrap();
        assert_eq!(spec["parameters"]["required"], json!(["what"]));
        assert!(t
            .call("ver", &json!({"what": "version"}))
            .starts_with("exit 0"));
        assert!(t
            .call("ver", &json!({"what": "version; rm x"}))
            .starts_with("error"));
        assert!(t.call("ver", &json!({})).starts_with("error"));
        assert!(t
            .call(
                "propose_tool",
                &json!({"name": "gate", "description": "run tests", "command": "sh tools/gate.sh"})
            )
            .contains("saved"));
        assert!(std::fs::read_to_string(d.join("p.md"))
            .unwrap()
            .contains("sh tools/gate.sh"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn skills_list_one_line_each_and_load_on_demand() {
        let (_, d) = box_in("skills", &[], false);
        let s = d.join("skills");
        std::fs::create_dir_all(s.join("godot")).unwrap();
        std::fs::write(
            s.join("godot/SKILL.md"),
            "---\nname: godot\ndescription: Run Godot tests\n---\nbody text",
        )
        .unwrap();
        std::fs::write(s.join("notes.md"), "plain").unwrap();
        let t = Toolbox::new(Some(d.clone()), &[], false).with_skills(s);
        assert!(t.specs().iter().any(|x| x["name"] == "skill_load"));
        let list = t.call("skill_list", &json!({}));
        assert!(list.contains("godot: Run Godot tests") && list.contains("notes:"));
        assert!(t
            .call("skill_load", &json!({"name": "godot"}))
            .contains("body text"));
        assert!(t
            .call("skill_load", &json!({"name": "../x"}))
            .starts_with("error"));
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn a_chain_runs_its_steps_in_one_call_and_cannot_be_a_job() {
        let (_, d) = box_in("chain", &[], false);
        let file = d.join("tools.json");
        std::fs::write(
            &file,
            r#"[{"name":"ver","description":"v","command":"cargo --version"},
                {"name":"brief","description":"all","chain":["ver","brief","ver"]}]"#,
        )
        .unwrap();
        let t = Toolbox::new(Some(d.clone()), &[], false)
            .with_named(&file)
            .unwrap();
        let out = t.call("brief", &json!({}));
        assert_eq!(out.matches("## ver").count(), 2, "{out}");
        assert!(out.contains("exit 0"));
        assert!(t
            .call("start_job", &json!({"tool": "brief"}))
            .contains("chain"));
        assert!(Toolbox::read_only("read_file") && !Toolbox::read_only("write_file"));
        assert_eq!(t.specs()[0]["name"], "brief", "chains are listed first");
        let _ = std::fs::remove_dir_all(d);
    }

    #[test]
    fn spawn_agent_arguments_limits_and_filter() {
        let (t, n) = Toolbox::spawn_args(&json!({"task": " look "})).unwrap();
        assert_eq!((t.as_str(), n), ("look", 4));
        let n = |v: Value| {
            Toolbox::spawn_args(&json!({"task": "x", "max_rounds": v}))
                .unwrap()
                .1
        };
        assert_eq!((n(json!(99)), n(json!(0)), n(json!(3))), (6, 1, 3));
        assert!(Toolbox::spawn_args(&json!({"task": "  "})).is_none());
        assert!(!Toolbox::read_only("spawn_agent"));
        let wrap = |n: &str| json!({"type": "function", "function": {"name": n}});
        let all: Vec<Value> = ["read_file", "write_file", "spawn_agent", "run", "list_dir"]
            .iter()
            .map(|n| wrap(n))
            .collect();
        let names: Vec<String> = Toolbox::sub_specs(&all)
            .iter()
            .map(|s| s["function"]["name"].as_str().unwrap().to_string())
            .collect();
        assert_eq!(names, ["read_file", "list_dir"]);
        let long = "é".repeat(2500);
        let c = Toolbox::clip_sub_result(&long);
        assert!(c.starts_with(&"é".repeat(2000)) && c.contains("cut at 2000"));
        assert_eq!(Toolbox::clip_sub_result("short"), "short");
    }

    #[test]
    fn spawn_agent_needs_a_workdir_and_is_not_first() {
        assert!(!Toolbox::default()
            .specs()
            .iter()
            .any(|s| s["name"] == "spawn_agent"));
        let d = std::env::temp_dir();
        let t = Toolbox::new(Some(d), &[], false);
        let specs = t.specs();
        assert!(specs.iter().any(|s| s["name"] == "spawn_agent"));
        assert_ne!(specs[0]["name"], "spawn_agent");
    }

    #[test]
    fn system_status_is_one_short_line() {
        let t = Toolbox::default();
        let s = t.call("system_status", &json!({}));
        assert!(!s.contains('{') && s.lines().count() == 1, "{s}");
    }

    #[test]
    fn long_output_keeps_its_tail() {
        let long = format!("{}END", "x".repeat(MAX_RESULT + 50));
        let c = cap_tail(&long);
        assert!(c.ends_with("END") && c.starts_with("[first"));
    }
}
