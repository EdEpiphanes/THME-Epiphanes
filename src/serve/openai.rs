// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve` backend that fronts any OpenAI-compatible server (Strata, vLLM, LM Studio, a
//! llama-server...). The request is forwarded with THME's rules applied: thinking is switched
//! off unless the request opted in, the token cap is enforced, and whatever reasoning the upstream
//! returns stays in `reasoning_content`, never in `content`.

use super::{Backend, ChatRequest, Completion, Ctl, Think};
use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use std::path::Path;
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

    /// Starts llama.cpp's `llama-server` on `port` with `model` fully offloaded (`--jinja` so the
    /// model's own chat template and tool calling work) and fronts it. A `mmproj-*.gguf` next to
    /// the model is loaded as its vision projector.
    pub fn spawn_llama(
        exe: &Path,
        model: &Path,
        port: u16,
        mtp_depth: usize,
        ctx: usize,
    ) -> Result<Self> {
        let mut cmd = Command::new(exe);
        // Law III (KV bit water-filling): per-layer KV types, e.g. "q8_0,q4_0,q4_0,q8_0". Only the
        // patched llama.cpp build reads it (docs/third-party.md); stock builds ignore it.
        if let Ok(types) = std::env::var("THME_KV_LAYER_TYPES") {
            cmd.env("LLAMA_KV_LAYER_TYPES", types);
        }
        cmd.arg("-m").arg(model).args([
            "--host",
            "127.0.0.1",
            "--port",
            &port.to_string(),
            "-ngl",
            "99",
            "--jinja",
            // the settings that measured fastest for Bonsai on a 16 GB card (docs/benchmarks)
            "--flash-attn",
            "on",
            "--batch-size",
            "2048",
            "--ubatch-size",
            "2048",
            "--cache-type-k",
            "q8_0",
            "--cache-type-v",
            "q8_0",
            "--ctx-size",
            &ctx.to_string(),
        ]);
        if mtp_depth > 0 {
            cmd.args(["--spec-type", "draft-mtp", "--spec-draft-n-max"])
                .arg(mtp_depth.to_string());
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
        let v = self.request(
            "POST",
            "/v1/chat/completions",
            Some(&upstream_body(req, &self.model)),
        )?;
        let ms = t0.elapsed().as_secs_f64() * 1e3;
        let msg = v
            .pointer("/choices/0/message")
            .ok_or_else(|| anyhow!("upstream sent no message: {v}"))?;
        let reasoning = ["reasoning_content", "reasoning"]
            .iter()
            .find_map(|k| msg.get(k).and_then(Value::as_str))
            .filter(|r| !r.trim().is_empty());
        let mut text = String::new();
        if let Some(r) = reasoning {
            text.push_str(r);
            text.push_str("\n</think>\n\n");
        }
        text.push_str(
            msg.get("content")
                .and_then(Value::as_str)
                .unwrap_or_default(),
        );
        for call in msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let f = &call["function"];
            let args = match &f["arguments"] {
                Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
                other => other.clone(),
            };
            let one = json!({"name": f["name"], "arguments": args});
            text.push_str(&format!("\n<tool_call>\n{one}\n</tool_call>"));
        }
        // shortcut: the upstream call is not streamed, so the sink gets the whole text at once
        (ctl.on_text)(&text);
        let num = |p: &str| v.pointer(p).and_then(Value::as_u64).unwrap_or(0) as usize;
        Ok(Completion {
            text,
            prompt_tokens: num("/usage/prompt_tokens"),
            completion_tokens: num("/usage/completion_tokens"),
            think_tokens: num("/usage/completion_tokens_details/reasoning_tokens"),
            // llama.cpp reports its own split of the time; other upstreams only give the total
            prefill_ms: v
                .pointer("/timings/prompt_ms")
                .and_then(Value::as_f64)
                .unwrap_or(0.0),
            decode_ms: v
                .pointer("/timings/predicted_ms")
                .and_then(Value::as_f64)
                .unwrap_or(ms),
            cached_tokens: num("/timings/cache_n"),
            hit_limit: v
                .pointer("/choices/0/finish_reason")
                .and_then(Value::as_str)
                == Some("length"),
            reasoned: reasoning.is_some(),
            ..Completion::default()
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::parse_request;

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
