// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve` backend that fronts any OpenAI-compatible server (Strata, vLLM, LM Studio, a
//! llama-server...). The request is forwarded with THME's rules applied: thinking is switched
//! off unless the request opted in, the token cap is enforced, and whatever reasoning the upstream
//! returns stays in `reasoning_content`, never in `content`.

use super::{Backend, ChatRequest, Completion, Ctl, Think};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::io::BufRead;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct OpenAiBackend {
    base: String,
    model: String,
    key: Option<String>,
    agent: ureq::Agent,
    /// A llama-server this backend started and stops again on drop.
    child: Option<Child>,
    /// Context size of a llama-server this backend started; 0 for an upstream it does not own.
    ctx: usize,
}

impl OpenAiBackend {
    /// `base` is the server root (`http://127.0.0.1:8080`); `/v1/...` is appended.
    pub fn connect(base: &str, key: Option<&str>, model: Option<&str>) -> Result<Self> {
        let mut me = Self {
            base: base
                .trim_end_matches('/')
                .trim_end_matches("/v1")
                .to_string(),
            model: model.unwrap_or_default().to_string(),
            key: key.map(str::to_string),
            agent: ureq::Agent::new_with_defaults(),
            child: None,
            ctx: 0,
        };
        if me.model.is_empty() {
            let v = me.request("GET", "/v1/models", None)?;
            me.model = v
                .pointer("/data/0/id")
                .and_then(Value::as_str)
                .ok_or_else(|| anyhow!("upstream lists no models; pass --upstream-model"))?
                .to_string();
        }
        Ok(me)
    }

    /// Sets the context size reported for an upstream this backend does not own, so the built-in
    /// memory compacts before it. 0 leaves it unknown.
    pub fn set_ctx(&mut self, ctx: usize) {
        if self.child.is_none() && ctx > 0 {
            self.ctx = ctx;
        }
    }

    /// Starts llama.cpp's `llama-server` on `port` with `model` fully offloaded unless `kv.gpu_layers` says otherwise (`--jinja` so the
    /// model's own chat template and tool calling work) and fronts it. A `mmproj-*.gguf` next to
    /// the model is loaded as its vision projector.
    pub fn spawn_llama(
        exe: &Path,
        model: &Path,
        port: u16,
        mtp_depth: usize,
        ctx: usize,
        kv: &super::fit::KvSpec,
    ) -> Result<Self> {
        let kv_type = kv.kv_type.as_str();
        let mut cmd = super::procs::quiet(Command::new(exe));
        // Law III (KV bit water-filling): per-layer KV types, e.g. "q8_0,q4_0,q4_0,q8_0". Only the
        // patched llama.cpp build reads it (docs/third-party.md); stock builds ignore it.
        if let Some(types) = kv
            .kv_layers
            .clone()
            .or_else(|| std::env::var("THME_KV_LAYER_TYPES").ok())
        {
            cmd.env("LLAMA_KV_LAYER_TYPES", types);
        }
        cmd.arg("-m").arg(model).args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-ngl",
            &kv.gpu_layers.unwrap_or(99).to_string(),
            "--parallel",
            &kv.chats.max(1).to_string(),
            "--jinja",
            // the settings that measured fastest for Bonsai on a 16 GB card (docs/benchmarks)
            "--flash-attn",
            "on",
            "--batch-size",
            "2048",
            "--ubatch-size",
            "256",
            "--cache-type-k",
            kv_type,
            "--cache-type-v",
            kv_type,
            "--ctx-size",
            &ctx.to_string(),
        ]);
        if mtp_depth > 0 {
            cmd.args(["--spec-type", "draft-mtp", "--spec-draft-n-max"])
                .arg(mtp_depth.to_string())
                .args(["--cache-type-k-draft", kv_type])
                .args(["--cache-type-v-draft", kv_type]);
        }
        let projector = model
            .parent()
            .and_then(|d| std::fs::read_dir(d).ok())
            .and_then(|rd| {
                rd.filter_map(Result::ok).map(|e| e.path()).find(|p| {
                    p.file_name()
                        .is_some_and(|n| n.to_string_lossy().starts_with("mmproj-"))
                })
            });
        if let Some(p) = projector {
            cmd.arg("--mmproj").arg(p);
        }
        let child = cmd
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("cannot start {}", exe.display()))?;
        // the server must not outlive THME, even when THME is force-stopped
        super::procs::adopt(&child);
        let mut guard = Self {
            base: format!("http://127.0.0.1:{port}"),
            model: String::new(),
            key: None,
            agent: ureq::Agent::new_with_defaults(),
            child: Some(child),
            ctx,
        };
        let start = Instant::now();
        loop {
            if guard.request("GET", "/health", None).is_ok() {
                break;
            }
            if let Some(c) = guard.child.as_mut() {
                if let Some(status) = c.try_wait()? {
                    return Err(anyhow!("llama-server exited early ({status})"));
                }
            }
            if start.elapsed() > Duration::from_secs(300) {
                return Err(anyhow!("llama-server did not become healthy within 300 s"));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        guard.model = model
            .file_stem()
            .map_or_else(|| "llama".into(), |s| s.to_string_lossy().into_owned());
        Ok(guard)
    }

    /// Starts PolyStrata's server (MIT, run from its own folder) from one of its run configs and
    /// fronts it. Nothing is downloaded: `--offline` keeps it from fetching anything.
    pub fn spawn_strata(config: &Path, port: u16) -> Result<Self> {
        let text = std::fs::read_to_string(config)
            .with_context(|| format!("cannot read {}", config.display()))?;
        let cfg: Value = serde_json::from_str(&text)
            .with_context(|| format!("{} is not JSON", config.display()))?;
        let cwd = cfg
            .get("cwd")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .ok_or_else(|| anyhow!("{} has no \"cwd\"", config.display()))?;
        let server = cwd.join("serve").join("server.py");
        if !server.is_file() {
            return Err(anyhow!(
                "PolyStrata server not found at {}",
                server.display()
            ));
        }
        // PolyStrata's own environment (its setup creates it) has the packages its server needs
        let own = cwd.join(".venv").join(if cfg!(windows) {
            "Scripts/python.exe"
        } else {
            "bin/python"
        });
        let python = std::env::var("THME_PYTHON").unwrap_or_else(|_| {
            if own.is_file() {
                own.display().to_string()
            } else if cfg!(windows) {
                "py".to_string()
            } else {
                "python3".to_string()
            }
        });
        let mut cmd = super::procs::quiet(Command::new(&python));
        cmd.arg(&server)
            .args(["--engine", "strata", "--config"])
            .arg(config)
            .args(["--host", "127.0.0.1", "--port", &port.to_string()])
            .args(["--no-api-key", "--offline"])
            .current_dir(&cwd);
        let child = cmd
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("cannot start {python} (set THME_PYTHON)"))?;
        // PolyStrata and the engine it starts must not outlive THME
        super::procs::adopt(&child);
        let mut me = Self {
            base: format!("http://127.0.0.1:{port}"),
            model: String::new(),
            key: None,
            agent: ureq::Agent::new_with_defaults(),
            child: Some(child),
            ctx: 0,
        };
        let start = Instant::now();
        loop {
            // /health answers before the model is in memory; `loaded` says when it is
            let ready = me
                .request("GET", "/health", None)
                .ok()
                .is_some_and(|v| v.get("loaded").and_then(Value::as_bool).unwrap_or(true));
            if ready {
                break;
            }
            if let Some(c) = me.child.as_mut() {
                if let Some(status) = c.try_wait()? {
                    return Err(anyhow!("PolyStrata exited early ({status})"));
                }
            }
            if start.elapsed() > Duration::from_secs(900) {
                return Err(anyhow!("PolyStrata did not load the model within 900 s"));
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        let v = me.request("GET", "/v1/models", None)?;
        me.model = v
            .pointer("/data/0/id")
            .and_then(Value::as_str)
            .map_or_else(|| "strata".to_string(), str::to_string);
        Ok(me)
    }

    fn request(&self, method: &str, path: &str, body: Option<&Value>) -> Result<Value> {
        let url = format!("{}{path}", self.base);
        let auth = self.key.as_ref().map(|k| format!("Bearer {k}"));
        let mut resp = if let Some(b) = body {
            let mut r = self
                .agent
                .post(&url)
                .header("Content-Type", "application/json");
            if let Some(a) = &auth {
                r = r.header("Authorization", a);
            }
            r.send(b.to_string())
        } else {
            let mut r = self.agent.get(&url);
            if let Some(a) = &auth {
                r = r.header("Authorization", a);
            }
            let _ = method;
            r.call()
        }
        .with_context(|| format!("{method} {url}"))?;
        Ok(serde_json::from_str(&resp.body_mut().read_to_string()?)?)
    }
}

impl Drop for OpenAiBackend {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

/// The body sent upstream: the caller's own, with THME's controls applied.
fn upstream_body(req: &ChatRequest, model: &str) -> Value {
    let mut body = req.raw.clone();
    body["model"] = json!(model);
    body["stream"] = json!(false);
    body["max_tokens"] = json!(req.max_tokens);
    body["temperature"] = body.get("temperature").cloned().unwrap_or(json!(0));
    let on = req.think != Think::Off;
    let kwargs = &mut body["chat_template_kwargs"];
    if !kwargs.is_object() {
        *kwargs = json!({});
    }
    kwargs["enable_thinking"] = json!(on);
    if let Think::Budget(n) = req.think {
        body["thinking_budget"] = json!(n);
        body["reasoning_budget"] = json!(n);
    }
    body
}

impl Backend for OpenAiBackend {
    fn name(&self) -> &str {
        &self.model
    }

    fn context_tokens(&self) -> usize {
        self.ctx
    }

    fn complete(
        &mut self,
        _prompt: &str,
        _max: usize,
        _think: &Think,
        _ctl: &mut Ctl<'_>,
    ) -> Result<Completion> {
        Err(anyhow!(
            "an OpenAI upstream is driven through chat(), not raw prompts"
        ))
    }

    fn chat(&mut self, req: &ChatRequest, ctl: &mut Ctl<'_>) -> Result<Completion> {
        let t0 = Instant::now();
        // stream the reply so watchers see tokens as they are produced; the pieces are put back
        // together into the same text a single reply would give
        let mut body = upstream_body(req, &self.model);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        let url = format!("{}/v1/chat/completions", self.base);
        let mut r = self
            .agent
            .post(&url)
            .header("Content-Type", "application/json");
        if let Some(k) = &self.key {
            r = r.header("Authorization", &format!("Bearer {k}"));
        }
        let mut resp = r
            .send(body.to_string())
            .with_context(|| format!("POST {url}"))?;
        let mut text = String::new();
        let (mut in_reasoning, mut reasoned) = (false, false);
        let mut calls: Vec<(String, String)> = Vec::new();
        let (mut usage, mut timings, mut finish) = (Value::Null, Value::Null, None);
        for line in std::io::BufReader::new(resp.body_mut().as_reader()).lines() {
            let line = line.context("reading the upstream stream")?;
            let Some(data) = line.strip_prefix("data:").map(str::trim) else {
                continue;
            };
            if data == "[DONE]" {
                break;
            }
            let Ok(c) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            if !c["usage"].is_null() {
                usage = c["usage"].clone();
            }
            if !c["timings"].is_null() {
                timings = c["timings"].clone();
            }
            let choice = &c["choices"][0];
            if let Some(f) = choice["finish_reason"].as_str() {
                finish = Some(f.to_string());
            }
            let delta = &choice["delta"];
            let mut piece = String::new();
            if let Some(r) = ["reasoning_content", "reasoning"]
                .iter()
                .find_map(|k| delta.get(k).and_then(Value::as_str))
                .filter(|r| !r.is_empty())
            {
                (in_reasoning, reasoned) = (true, true);
                piece.push_str(r);
            }
            if let Some(t) = delta["content"].as_str().filter(|t| !t.is_empty()) {
                if in_reasoning {
                    piece.push_str("\n</think>\n\n");
                    in_reasoning = false;
                }
                piece.push_str(t);
            }
            for tc in delta["tool_calls"].as_array().into_iter().flatten() {
                let i = tc["index"].as_u64().unwrap_or(0) as usize;
                if calls.len() <= i {
                    calls.resize(i + 1, (String::new(), String::new()));
                }
                if let Some(n) = tc["function"]["name"].as_str() {
                    calls[i].0.push_str(n);
                }
                if let Some(a) = tc["function"]["arguments"].as_str() {
                    calls[i].1.push_str(a);
                }
            }
            if !piece.is_empty() {
                text.push_str(&piece);
                (ctl.on_text)(&piece);
            }
            if ctl.cancelled() {
                break;
            }
        }
        if in_reasoning {
            // the reply ended inside its reasoning
            text.push_str("\n</think>\n\n");
            (ctl.on_text)("\n</think>\n\n");
        }
        for (name, args) in calls.iter().filter(|(n, _)| !n.is_empty()) {
            let args = serde_json::from_str(args).unwrap_or(json!({}));
            let tail = format!(
                "\n<tool_call>\n{}\n</tool_call>",
                json!({"name": name, "arguments": args})
            );
            text.push_str(&tail);
            (ctl.on_text)(&tail);
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let num = |v: &Value, p: &str| v.pointer(p).and_then(Value::as_u64).unwrap_or(0) as usize;
        Ok(Completion {
            text,
            prompt_tokens: num(&usage, "/prompt_tokens"),
            completion_tokens: num(&usage, "/completion_tokens"),
            think_tokens: num(&usage, "/completion_tokens_details/reasoning_tokens"),
            // llama.cpp reports its own split of the time; other upstreams only give the total
            prefill_ms: timings["prompt_ms"].as_f64().unwrap_or(0.0),
            decode_ms: timings["predicted_ms"].as_f64().unwrap_or(ms),
            cached_tokens: num(&timings, "/cache_n"),
            hit_limit: finish.as_deref() == Some("length"),
            reasoned,
            ..Completion::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::parse_request;

    #[test]
    fn strata_config_errors_name_what_is_missing() {
        let dir = std::env::temp_dir().join(format!("thme-strata-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let none = dir.join("none.json");
        std::fs::write(&none, "{}").unwrap();
        let e = OpenAiBackend::spawn_strata(&none, 1).err().unwrap();
        assert!(e.to_string().contains("cwd"), "{e}");
        let elsewhere = dir.join("elsewhere.json");
        std::fs::write(
            &elsewhere,
            format!("{{\"cwd\": {:?}}}", dir.display().to_string()),
        )
        .unwrap();
        let e = OpenAiBackend::spawn_strata(&elsewhere, 1).err().unwrap();
        assert!(e.to_string().contains("server.py"), "{e}");
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn an_upstream_context_size_lets_memory_compaction_run() {
        let mut b = OpenAiBackend {
            base: String::new(),
            model: "m".into(),
            key: None,
            agent: ureq::Agent::new_with_defaults(),
            child: None,
            ctx: 0,
        };
        assert_eq!(b.context_tokens(), 0);
        b.set_ctx(4096);
        assert_eq!(b.context_tokens(), 4096);
        let long = "lorem ipsum ".repeat(80);
        let mut msgs = vec![json!({"role": "user", "content": "start"})];
        for i in 0..30 {
            let role = if i % 2 == 0 { "assistant" } else { "user" };
            msgs.push(json!({"role": role, "content": format!("turn {i} {long}")}));
        }
        msgs.push(json!({"role": "user", "content": "last"}));
        let mut req = parse_request(&json!({"messages": msgs}), 512, 4096).unwrap();
        let s = crate::serve::memory::Settings {
            ctx_tokens: b.context_tokens(),
            ..Default::default()
        };
        let mut mem = crate::serve::memory::Memory::open(None);
        let r = crate::serve::memory::prepare(&mut mem, &s, &mut req, &mut |_| Ok("sum".into()));
        assert!(r.compacted > 0, "a known context lets compaction run");
    }

    #[test]
    fn upstream_body_applies_thme_controls() {
        let body = json!({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 999999,
                          "stream": true, "chat_template_kwargs": {"x": 1}});
        let req = parse_request(&body, 512, 4096).unwrap();
        let out = upstream_body(&req, "m");
        assert_eq!(out["max_tokens"], 4096);
        assert_eq!(out["stream"], false);
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], false);
        assert_eq!(out["chat_template_kwargs"]["x"], 1);
        let on = parse_request(&json!({"messages": [], "thinking_budget": 64}), 512, 4096).unwrap();
        let out = upstream_body(&on, "m");
        assert_eq!(out["chat_template_kwargs"]["enable_thinking"], true);
        assert_eq!(out["thinking_budget"], 64);
    }
}
