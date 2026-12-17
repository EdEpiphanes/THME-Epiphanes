// SPDX-License-Identifier: AGPL-3.0-only
//! OpenAI-compatible chat protocol for `thme serve`: request parsing, Qwen ChatML prompt
//! rendering, output splitting (reasoning / content / tool calls) and response JSON.
//!
//! Anti-overthinking rules (owner, 2026-12-17): thinking is OFF unless the request opts in, an
//! opted-in think block always has a token budget, reasoning goes to `reasoning_content` and never
//! into `content`, think tokens are timed separately, and `max_tokens` is capped by the server.
//! The server is stateless: every request is rendered and prefilled from scratch.

use anyhow::{bail, Result};
use serde_json::{json, Value};

pub mod engine;
pub mod http;
pub mod openai;
pub mod qwen35;

pub use engine::{Answer, Engine, EngineKind, EngineSpec};

/// Think budget when a request enables thinking without naming one.
pub const DEFAULT_THINK_BUDGET: usize = 512;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Think {
    Off,
    Budget(usize),
}

#[derive(Debug, Clone)]
pub struct Message {
    pub role: String,
    pub content: String,
    /// Tool calls an earlier assistant turn made (`{"name":…,"arguments":…}` objects).
    pub tool_calls: Vec<Value>,
}

#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub messages: Vec<Message>,
    pub tools: Vec<Value>,
    pub max_tokens: usize,
    pub think: Think,
    pub stream: bool,
    /// The request body as received, for backends that forward it to another server.
    pub raw: Value,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCall {
    pub name: String,
    pub arguments: Value,
}

#[derive(Debug, Clone, PartialEq, Default)]
pub struct Parsed {
    pub reasoning: Option<String>,
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

/// What a backend returns for one prompt.
#[derive(Debug, Clone, Default)]
pub struct Completion {
    /// Generated text, starting inside the think block when thinking was on.
    pub text: String,
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub think_tokens: usize,
    pub prefill_ms: f64,
    pub think_ms: f64,
    pub decode_ms: f64,
    pub hit_limit: bool,
    /// The backend already separated reasoning, so `text` holds it before a `</think>` marker.
    pub reasoned: bool,
    /// Prompt tokens served from the cached prefix instead of being processed again.
    pub cached_tokens: usize,
}

/// A model that turns a rendered prompt into text.
pub trait Backend {
    fn name(&self) -> &str;
    /// The prompt text for `req`; ChatML unless the engine knows the model's own template.
    fn render(&self, req: &ChatRequest) -> Result<String> {
        Ok(render_prompt(req))
    }
    /// Answers a whole request. Backends that talk chat to another server override this.
    fn chat(&mut self, req: &ChatRequest) -> Result<Completion> {
        let prompt = self.render(req)?;
        self.complete(&prompt, req.max_tokens, &req.think)
    }
    fn complete(&mut self, prompt: &str, max_tokens: usize, think: &Think) -> Result<Completion>;
}

fn text_of(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

/// Parses an OpenAI `chat/completions` body. `max_cap` is the server's hard ceiling on tokens and
/// `default_max` what a request without `max_tokens` gets.
pub fn parse_request(body: &Value, default_max: usize, max_cap: usize) -> Result<ChatRequest> {
    let Some(msgs) = body.get("messages").and_then(Value::as_array) else {
        bail!("`messages` must be an array");
    };
    let mut messages = Vec::new();
    for m in msgs {
        let Some(role) = m.get("role").and_then(Value::as_str) else {
            bail!("every message needs a `role`");
        };
        let tool_calls = m
            .get("tool_calls")
            .and_then(Value::as_array)
            .map(|calls| {
                calls
                    .iter()
                    .filter_map(|c| {
                        let f = c.get("function")?;
                        let args = match f.get("arguments")? {
                            Value::String(s) => serde_json::from_str(s).unwrap_or(json!({})),
                            other => other.clone(),
                        };
                        Some(json!({"name": f.get("name")?, "arguments": args}))
                    })
                    .collect()
            })
            .unwrap_or_default();
        messages.push(Message {
            role: role.to_string(),
            content: m.get("content").map(text_of).unwrap_or_default(),
            tool_calls,
        });
    }
    let tools = body
        .get("tools")
        .and_then(Value::as_array)
        .map(|t| {
            t.iter()
                .filter_map(|x| x.get("function").cloned())
                .collect()
        })
        .unwrap_or_default();
    let max_tokens = body
        .get("max_completion_tokens")
        .or_else(|| body.get("max_tokens"))
        .and_then(Value::as_u64)
        .map_or(default_max, |n| usize::try_from(n).unwrap_or(max_cap))
        .clamp(1, max_cap);
    Ok(ChatRequest {
        messages,
        tools,
        max_tokens,
        think: parse_think(body),
        stream: body.get("stream").and_then(Value::as_bool).unwrap_or(false),
        raw: body.clone(),
    })
}

/// Thinking is off unless asked for: `chat_template_kwargs.enable_thinking`, a
/// `thinking_budget` / `reasoning_budget` number, or `reasoning_effort` low|medium|high.
fn parse_think(body: &Value) -> Think {
    let budget = body
        .get("thinking_budget")
        .or_else(|| body.get("reasoning_budget"))
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok());
    let kwarg = body
        .pointer("/chat_template_kwargs/enable_thinking")
        .and_then(Value::as_bool);
    let effort = match body.get("reasoning_effort").and_then(Value::as_str) {
        Some("low") => Some(256),
        Some("medium") => Some(1024),
        Some("high") => Some(4096),
        _ => None,
    };
    match (kwarg, budget, effort) {
        (Some(false), _, _) | (None, None, None) => Think::Off,
        (_, Some(0), _) => Think::Off,
        (_, Some(n), _) => Think::Budget(n),
        (_, None, Some(n)) => Think::Budget(n),
        (Some(true), None, None) => Think::Budget(DEFAULT_THINK_BUDGET),
    }
}

const TOOL_HEADER: &str = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>";
const TOOL_FOOTER: &str = "</tools>\n\nFor each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>";

/// The conversation as plain (role, text) turns: tools are described in the system turn, earlier
/// tool calls are replayed as `<tool_call>` blocks and tool results come back as user turns.
pub fn flat_messages(req: &ChatRequest) -> Vec<(String, String)> {
    let mut out = Vec::new();
    let system = req.messages.iter().find(|m| m.role == "system");
    if system.is_some() || !req.tools.is_empty() {
        let mut text = String::new();
        if let Some(s) = system {
            text.push_str(s.content.trim());
            if !req.tools.is_empty() {
                text.push_str("\n\n");
            }
        }
        if !req.tools.is_empty() {
            text.push_str(TOOL_HEADER);
            for t in &req.tools {
                text.push('\n');
                text.push_str(&t.to_string());
            }
            text.push('\n');
            text.push_str(TOOL_FOOTER);
        }
        out.push(("system".to_string(), text));
    }
    for m in req.messages.iter().filter(|m| m.role != "system") {
        if m.role == "tool" {
            out.push((
                "user".to_string(),
                format!("<tool_response>\n{}\n</tool_response>", m.content),
            ));
            continue;
        }
        let mut text = m.content.clone();
        for c in &m.tool_calls {
            text.push_str(&format!("\n<tool_call>\n{c}\n</tool_call>"));
        }
        out.push((m.role.clone(), text));
    }
    out
}

/// What the assistant turn starts with: an empty think block when thinking is off, an open one
/// when it is on.
pub fn think_prefix(think: &Think) -> &'static str {
    match think {
        Think::Off => "<think>\n\n</think>\n\n",
        Think::Budget(_) => "<think>\n",
    }
}

/// Renders the request as a Qwen ChatML prompt ending where the assistant starts writing.
pub fn render_prompt(req: &ChatRequest) -> String {
    let mut out = String::new();
    for (role, text) in flat_messages(req) {
        out.push_str(&format!("<|im_start|>{role}\n{text}<|im_end|>\n"));
    }
    out.push_str("<|im_start|>assistant\n");
    out.push_str(think_prefix(&req.think));
    out
}

/// Splits generated text into reasoning, visible content and tool calls.
pub fn split_output(text: &str, thinking: bool) -> Parsed {
    let (reasoning, rest) = if thinking {
        match text.split_once("</think>") {
            Some((r, rest)) => (Some(r.trim().to_string()), rest),
            // cut off inside the think block: all of it is reasoning, nothing to show
            None => {
                return Parsed {
                    reasoning: Some(text.trim().to_string()),
                    ..Parsed::default()
                }
            }
        }
    } else {
        (None, text)
    };
    let (mut content, mut tool_calls, mut tail) = (String::new(), Vec::new(), rest);
    while let Some((before, after)) = tail.split_once("<tool_call>") {
        content.push_str(before);
        let (body, next) = after.split_once("</tool_call>").unwrap_or((after, ""));
        match serde_json::from_str::<Value>(body.trim()) {
            Ok(v) if v.get("name").and_then(Value::as_str).is_some() => {
                tool_calls.push(ToolCall {
                    name: v["name"].as_str().unwrap_or_default().to_string(),
                    arguments: v.get("arguments").cloned().unwrap_or(json!({})),
                });
            }
            // not a call we can run: leave it visible so the caller sees what the model wrote
            _ => content.push_str(&format!("<tool_call>{body}</tool_call>")),
        }
        tail = next;
    }
    content.push_str(tail);
    Parsed {
        reasoning,
        content: content.trim().to_string(),
        tool_calls,
    }
}

fn finish_reason(p: &Parsed, c: &Completion) -> &'static str {
    if !p.tool_calls.is_empty() {
        "tool_calls"
    } else if c.hit_limit {
        "length"
    } else {
        "stop"
    }
}

fn message_json(p: &Parsed, id_base: u64) -> Value {
    let mut m = json!({"role": "assistant", "content": p.content});
    if let Some(r) = &p.reasoning {
        m["reasoning_content"] = json!(r);
    }
    if !p.tool_calls.is_empty() {
        m["tool_calls"] = p
            .tool_calls
            .iter()
            .enumerate()
            .map(|(i, c)| {
                json!({
                    "id": format!("call_{id_base}_{i}"),
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments.to_string()},
                })
            })
            .collect();
    }
    m
}

fn timings_json(c: &Completion) -> Value {
    json!({
        "prompt_ms": c.prefill_ms,
        "think_ms": c.think_ms,
        "predicted_ms": c.decode_ms,
        "think_tokens": c.think_tokens,
    })
}

/// The non-streaming `chat.completion` object.
pub fn response_json(model: &str, id: u64, c: &Completion, p: &Parsed) -> Value {
    json!({
        "id": format!("chatcmpl-{id}"),
        "object": "chat.completion",
        "model": model,
        "choices": [{"index": 0, "message": message_json(p, id), "finish_reason": finish_reason(p, c)}],
        "usage": {
            "prompt_tokens": c.prompt_tokens,
            "completion_tokens": c.completion_tokens,
            "total_tokens": c.prompt_tokens + c.completion_tokens,
            "prompt_tokens_details": {"cached_tokens": c.cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": c.think_tokens},
        },
        "timings": timings_json(c),
    })
}

/// Server-sent events for `stream: true`. The reply is generated first, then sent as one content
/// chunk plus the finish chunk; token-by-token streaming is not implemented yet.
pub fn stream_events(model: &str, id: u64, c: &Completion, p: &Parsed) -> String {
    let chunk = |delta: Value, finish: Value| {
        let o = json!({
            "id": format!("chatcmpl-{id}"),
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
        });
        format!("data: {o}\n\n")
    };
    let mut delta = message_json(p, id);
    if let Some(calls) = delta.get_mut("tool_calls").and_then(Value::as_array_mut) {
        for (i, call) in calls.iter_mut().enumerate() {
            call["index"] = json!(i);
        }
    }
    let mut out = chunk(delta, Value::Null);
    out.push_str(&chunk(json!({}), json!(finish_reason(p, c))));
    out.push_str("data: [DONE]\n\n");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(body: Value) -> ChatRequest {
        parse_request(&body, 512, 4096).unwrap()
    }

    #[test]
    fn thinking_is_off_by_default_and_budgeted_when_on() {
        let base = json!({"messages": [{"role": "user", "content": "hi"}]});
        assert_eq!(req(base.clone()).think, Think::Off);
        let mut on = base.clone();
        on["chat_template_kwargs"] = json!({"enable_thinking": true});
        assert_eq!(req(on).think, Think::Budget(DEFAULT_THINK_BUDGET));
        let mut b = base.clone();
        b["thinking_budget"] = json!(64);
        assert_eq!(req(b).think, Think::Budget(64));
        let mut e = base.clone();
        e["reasoning_effort"] = json!("low");
        assert_eq!(req(e).think, Think::Budget(256));
        let mut off = base;
        off["chat_template_kwargs"] = json!({"enable_thinking": false});
        off["reasoning_effort"] = json!("high");
        assert_eq!(req(off).think, Think::Off);
    }

    #[test]
    fn max_tokens_is_capped() {
        let r = req(json!({"messages": [], "max_tokens": 999_999}));
        assert_eq!(r.max_tokens, 4096);
        assert_eq!(req(json!({"messages": []})).max_tokens, 512);
    }

    #[test]
    fn prompt_closes_the_think_block_when_off() {
        let r = req(json!({"messages": [{"role": "user", "content": "hi"}]}));
        assert_eq!(
            render_prompt(&r),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
    }

    #[test]
    fn prompt_lists_tools_and_replays_calls_and_results() {
        let r = req(json!({
        "tools": [{"type": "function", "function": {"name": "ping", "parameters": {}}}],
        "messages": [
            {"role": "system", "content": "be brief"},
            {"role": "user", "content": "go"},
            {"role": "assistant", "content": "", "tool_calls": [
                {"id": "x", "type": "function", "function": {"name": "ping", "arguments": "{\"a\":1}"}}]},
            {"role": "tool", "content": "pong"}
        ]}));
        let p = render_prompt(&r);
        assert!(p.starts_with("<|im_start|>system\nbe brief\n\n# Tools"));
        assert!(p.contains("<tools>\n{\"name\":\"ping\",\"parameters\":{}}\n</tools>"));
        assert!(
            p.contains("<tool_call>\n{\"arguments\":{\"a\":1},\"name\":\"ping\"}\n</tool_call>")
        );
        assert!(p.contains("<tool_response>\npong\n</tool_response>"));
    }

    #[test]
    fn output_splits_reasoning_content_and_calls() {
        let p = split_output(
            "plan it\n</think>\n\nSure.\n<tool_call>\n{\"name\":\"run\",\"arguments\":{\"cmd\":\"ls\"}}\n</tool_call>",
            true,
        );
        assert_eq!(p.reasoning.as_deref(), Some("plan it"));
        assert_eq!(p.content, "Sure.");
        assert_eq!(
            p.tool_calls,
            vec![ToolCall {
                name: "run".into(),
                arguments: json!({"cmd": "ls"})
            }]
        );
    }

    #[test]
    fn unfinished_think_block_shows_no_content() {
        let p = split_output("still thinking", true);
        assert_eq!(p.reasoning.as_deref(), Some("still thinking"));
        assert!(p.content.is_empty());
    }

    #[test]
    fn broken_tool_call_stays_visible() {
        let p = split_output("<tool_call>{oops</tool_call>", false);
        assert!(p.tool_calls.is_empty());
        assert!(p.content.contains("{oops"));
    }

    #[test]
    fn response_carries_reasoning_separately_and_finish_reason() {
        let c = Completion {
            prompt_tokens: 3,
            completion_tokens: 5,
            think_tokens: 2,
            ..Completion::default()
        };
        let p = split_output("hmm</think>\n\n42", true);
        let r = response_json("m", 1, &c, &p);
        assert_eq!(r["choices"][0]["message"]["content"], "42");
        assert_eq!(r["choices"][0]["message"]["reasoning_content"], "hmm");
        assert_eq!(r["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            r["usage"]["completion_tokens_details"]["reasoning_tokens"],
            2
        );
    }
}
