// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve` backend that drives a prebuilt llama.cpp `llama-server` (MIT, bridged at run time,
//! not bundled). It gives THME every architecture llama.cpp supports; THME adds what llama.cpp's
//! server lacks: thinking off by default, budget forcing, `reasoning_content`, tool-call parsing
//! and a hard token cap. Prompt caching comes from llama-server (`cache_prompt`).

use super::{flat_messages, render_prompt, think_prefix, Backend, ChatRequest, Completion, Think};
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

pub struct LlamaBackend {
    base: String,
    name: String,
    /// Whether the model's chat format uses `<think>` blocks (Qwen family and similar).
    think_tags: bool,
    agent: ureq::Agent,
    child: Option<Child>,
}

struct Run {
    text: String,
    /// `eos`, `limit` or `word` (a stop string matched; llama-server omits it from `text`).
    stop: String,
    tokens: usize,
    prompt_n: usize,
    prompt_ms: f64,
    predicted_ms: f64,
}

fn uses_think_tags(name: &str) -> bool {
    let n = name.to_lowercase();
    ["qwen", "bonsai", "deepseek", "qwq", "glm", "think"]
        .iter()
        .any(|k| n.contains(k))
}

impl LlamaBackend {
    /// Talks to a `llama-server` that is already running at `base` (for example `http://127.0.0.1:8080`).
    pub fn attach(base: &str, name: &str) -> Self {
        Self {
            base: base.trim_end_matches('/').to_string(),
            name: name.to_string(),
            think_tags: uses_think_tags(name),
            agent: ureq::Agent::new_with_defaults(),
            child: None,
        }
    }

    /// Starts `exe` on `port` with `model` fully offloaded and waits until it answers `/health`.
    pub fn spawn(exe: &Path, model: &Path, port: u16) -> Result<Self> {
        let child = Command::new(exe)
            .args(["-m"])
            .arg(model)
            .args([
                "--host",
                "127.0.0.1",
                "--port",
                &port.to_string(),
                "-ngl",
                "99",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .with_context(|| format!("cannot start {}", exe.display()))?;
        let name = model
            .file_stem()
            .map_or_else(|| "llama".into(), |s| s.to_string_lossy().into_owned());
        let mut me = Self::attach(&format!("http://127.0.0.1:{port}"), &name);
        me.child = Some(child);
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(300) {
            if me.get("/health").is_ok() {
                return Ok(me);
            }
            if let Some(c) = me.child.as_mut() {
                if let Some(status) = c.try_wait()? {
                    bail!("llama-server exited early ({status})");
                }
            }
            std::thread::sleep(Duration::from_millis(500));
        }
        bail!("llama-server did not become healthy within 300 s")
    }

    fn get(&self, path: &str) -> Result<Value> {
        let mut r = self.agent.get(format!("{}{path}", self.base)).call()?;
        Ok(serde_json::from_str(&r.body_mut().read_to_string()?)?)
    }

    fn post(&self, path: &str, body: &Value) -> Result<Value> {
        let mut r = self
            .agent
            .post(format!("{}{path}", self.base))
            .header("Content-Type", "application/json")
            .send(body.to_string())
            .with_context(|| format!("POST {path}"))?;
        Ok(serde_json::from_str(&r.body_mut().read_to_string()?)?)
    }

    fn run(&self, prompt: &str, n_predict: usize, stop: &[&str]) -> Result<Run> {
        let v = self.post(
            "/completion",
            &json!({
                "prompt": prompt, "n_predict": n_predict, "temperature": 0,
                "cache_prompt": true, "stop": stop,
            }),
        )?;
        let num = |p: &str| v.pointer(p).and_then(Value::as_f64).unwrap_or(0.0);
        Ok(Run {
            text: v["content"].as_str().unwrap_or_default().to_string(),
            stop: v["stop_type"].as_str().unwrap_or("eos").to_string(),
            tokens: num("/tokens_predicted") as usize,
            prompt_n: num("/tokens_evaluated") as usize,
            prompt_ms: num("/timings/prompt_ms"),
            predicted_ms: num("/timings/predicted_ms"),
        })
    }
}

impl Drop for LlamaBackend {
    fn drop(&mut self) {
        if let Some(c) = self.child.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Backend for LlamaBackend {
    fn name(&self) -> &str {
        &self.name
    }

    fn render(&self, req: &ChatRequest) -> Result<String> {
        let messages: Vec<Value> = flat_messages(req)
            .into_iter()
            .map(|(role, content)| json!({"role": role, "content": content}))
            .collect();
        // the model's own template via llama-server; ChatML only if the server cannot render it
        let Ok(v) = self.post("/apply-template", &json!({"messages": messages})) else {
            return Ok(render_prompt(req));
        };
        let mut prompt = v["prompt"]
            .as_str()
            .ok_or_else(|| anyhow!("/apply-template returned no prompt"))?
            .to_string();
        if self.think_tags {
            prompt.push_str(think_prefix(&req.think));
        }
        Ok(prompt)
    }

    fn complete(&mut self, prompt: &str, max_tokens: usize, think: &Think) -> Result<Completion> {
        let mut c = Completion::default();
        let tool_stop = ["</tool_call>"];
        let finish = |c: &mut Completion, r: &Run, text: &mut String| {
            text.push_str(&r.text);
            if r.stop == "word" {
                text.push_str("</tool_call>");
            }
            c.completion_tokens += r.tokens;
            c.hit_limit = r.stop == "limit";
            c.decode_ms += r.prompt_ms + r.predicted_ms;
        };
        let Think::Budget(budget) = think else {
            let r = self.run(prompt, max_tokens, &tool_stop)?;
            c.prompt_tokens = r.prompt_n;
            c.prefill_ms = r.prompt_ms;
            c.decode_ms = -r.prompt_ms;
            let mut text = String::new();
            finish(&mut c, &r, &mut text);
            c.text = text;
            return Ok(c);
        };
        let think_cap = (*budget).min(max_tokens);
        let r1 = self.run(prompt, think_cap, &["</think>"])?;
        c.prompt_tokens = r1.prompt_n;
        c.prefill_ms = r1.prompt_ms;
        c.think_tokens = r1.tokens;
        c.think_ms = r1.predicted_ms;
        c.completion_tokens = r1.tokens;
        let mut text = r1.text.clone();
        match r1.stop.as_str() {
            "word" => text.push_str("</think>"),
            "limit" if think_cap < max_tokens => text.push_str("\n</think>\n\n"),
            _ => {
                c.hit_limit = r1.stop == "limit";
                c.text = text;
                return Ok(c);
            }
        }
        let r2 = self.run(
            &format!("{prompt}{text}"),
            max_tokens - r1.tokens,
            &tool_stop,
        )?;
        finish(&mut c, &r2, &mut text);
        c.text = text;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::uses_think_tags;

    #[test]
    fn think_tags_follow_the_model_family() {
        assert!(uses_think_tags("Ternary-Bonsai-2.5-27B"));
        assert!(uses_think_tags("Qwen3-8B-Q4_K_M"));
        assert!(!uses_think_tags("Llama-3.2-3B-Instruct"));
    }
}
