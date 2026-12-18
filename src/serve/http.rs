// SPDX-License-Identifier: AGPL-3.0-only
//! The OpenAI-compatible HTTP front of an [`Engine`]: `/v1/chat/completions`, `/v1/models`,
//! `/health`. It polls a stop flag so a GUI switch can turn it off.

use super::{parse_request, response_json, stream_delta, stream_end, stream_view, Engine, Think};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::io::Read;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{channel, Receiver};
use std::sync::Arc;
use std::time::Duration;

#[derive(Debug, Clone)]
pub struct HttpConfig {
    pub listen: String,
    /// Require `Authorization: Bearer KEY` when set.
    pub api_key: Option<String>,
    pub default_max_tokens: usize,
    pub max_tokens_cap: usize,
}

impl Default for HttpConfig {
    fn default() -> Self {
        Self {
            listen: "127.0.0.1:8080".into(),
            api_key: None,
            default_max_tokens: 512,
            max_tokens_cap: 4096,
        }
    }
}

type Reply = tiny_http::Response<std::io::Cursor<Vec<u8>>>;

fn text_response(status: u16, mime: &str, body: String) -> Reply {
    let r = tiny_http::Response::from_string(body).with_status_code(status);
    match tiny_http::Header::from_bytes(&b"Content-Type"[..], mime.as_bytes()) {
        Ok(h) => r.with_header(h),
        Err(()) => r,
    }
}

fn json_response(status: u16, body: &Value) -> Reply {
    text_response(status, "application/json", body.to_string())
}

fn log_line(log: &dyn Fn(String), n: u64, c: &super::Completion) {
    log(format!(
        "#{n}: {} prompt tok ({} cached) in {:.0} ms, {} tok ({} thinking, {:.0} ms) + {:.0} ms",
        c.prompt_tokens,
        c.cached_tokens,
        c.prefill_ms,
        c.completion_tokens,
        c.think_tokens,
        c.think_ms,
        c.decode_ms
    ));
}

/// Feeds server-sent events to the HTTP writer as they are produced.
struct EventReader {
    rx: Receiver<Vec<u8>>,
    buf: Vec<u8>,
    at: usize,
}

impl Read for EventReader {
    fn read(&mut self, out: &mut [u8]) -> std::io::Result<usize> {
        while self.at >= self.buf.len() {
            match self.rx.recv() {
                Ok(b) => (self.buf, self.at) = (b, 0),
                Err(_) => return Ok(0),
            }
        }
        let n = out.len().min(self.buf.len() - self.at);
        out[..n].copy_from_slice(&self.buf[self.at..self.at + n]);
        self.at += n;
        Ok(n)
    }
}

/// Answers a `stream: true` request token by token. The response is written from a helper
/// thread while this one runs the model; a client that disconnects cancels the generation.
fn stream_reply(
    request: tiny_http::Request,
    engine: &Engine,
    req: super::ChatRequest,
    id: u64,
    log: &dyn Fn(String),
) {
    let (tx, rx) = channel::<Vec<u8>>();
    let mut headers = Vec::new();
    for (k, v) in [
        ("Content-Type", "text/event-stream"),
        ("Cache-Control", "no-cache"),
    ] {
        if let Ok(h) = tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()) {
            headers.push(h);
        }
    }
    let writer = std::thread::spawn(move || {
        let body = EventReader {
            rx,
            buf: Vec::new(),
            at: 0,
        };
        let response =
            tiny_http::Response::new(tiny_http::StatusCode(200), headers, body, None, None);
        request.respond(response)
    });
    let cancel = Arc::new(AtomicBool::new(false));
    let (model, thinking) = (engine.name().to_string(), req.think != Think::Off);
    let (mut text, mut sent_r, mut sent_c, mut first) = (String::new(), 0, 0, true);
    let send = |chunk: String| {
        if tx.send(chunk.into_bytes()).is_err() {
            cancel.store(true, Ordering::Relaxed);
        }
    };
    let result = engine.chat_stream(req, Arc::clone(&cancel), |piece| {
        text.push_str(piece);
        let (reasoning, content) = stream_view(&text, thinking);
        for (field, whole, sent) in [
            ("reasoning_content", reasoning, &mut sent_r),
            ("content", content, &mut sent_c),
        ] {
            if let Some(new) = whole.get(*sent..).filter(|n| !n.is_empty()) {
                send(stream_delta(&model, id, field, new, first));
                (*sent, first) = (whole.len(), false);
            }
        }
    });
    match &result {
        Ok(a) => {
            log_line(log, id, &a.completion);
            send(stream_end(&model, id, &a.completion, &a.parsed));
        }
        Err(e) => send(format!(
            "data: {}\n\ndata: [DONE]\n\n",
            json!({"error": {"message": format!("{e:#}")}})
        )),
    }
    drop(tx);
    if let Ok(Err(e)) = writer.join() {
        log(format!("stream ended early: {e}"));
    }
}

/// `POST /v1/memory` `{"text":…, "source":…}` stores text; `POST /v1/memory/search`
/// `{"query":…, "k":…}` returns the best matches. The same store feeds every chat request.
fn memory_reply(engine: &Engine, path: &str, body: &str) -> Reply {
    let Some(mem) = engine.memory() else {
        return json_response(404, &json!({"error": {"message": "memory is turned off"}}));
    };
    let Ok(v) = serde_json::from_str::<Value>(body) else {
        return json_response(400, &json!({"error": {"message": "body must be JSON"}}));
    };
    let mut mem = mem.lock().unwrap_or_else(|p| p.into_inner());
    if path == "/v1/memory/search" {
        let k = v["k"].as_u64().map_or(5, |k| k.min(50) as usize);
        let hits: Vec<Value> = mem
            .search(v["query"].as_str().unwrap_or_default(), k)
            .into_iter()
            .map(|(s, c)| json!({"score": s, "source": c.source, "text": c.text}))
            .collect();
        return json_response(200, &json!({"data": hits}));
    }
    match v["text"].as_str() {
        Some(text) => match mem.add(v["source"].as_str().unwrap_or("note"), text) {
            Ok(n) => json_response(200, &json!({"added": n, "total": mem.len()})),
            Err(e) => json_response(500, &json!({"error": {"message": format!("{e:#}")}})),
        },
        None => json_response(400, &json!({"error": {"message": "`text` is required"}})),
    }
}

/// Binds the address now, so a busy port fails here rather than inside the serving thread.
pub fn bind(cfg: &HttpConfig) -> Result<tiny_http::Server> {
    tiny_http::Server::http(&cfg.listen).map_err(|e| anyhow!("listen on {}: {e}", cfg.listen))
}

/// Answers requests until `stop` is set. `log` receives one line per chat request.
pub fn serve(
    server: &tiny_http::Server,
    engine: &Engine,
    cfg: &HttpConfig,
    stop: &AtomicBool,
    log: &dyn Fn(String),
) -> Result<()> {
    let mut counter = 0_u64;
    while !stop.load(Ordering::Relaxed) {
        let Some(mut request) = server.recv_timeout(Duration::from_millis(250))? else {
            continue;
        };
        let authorized = cfg.api_key.as_ref().is_none_or(|key| {
            request.headers().iter().any(|h| {
                h.field.equiv("Authorization") && h.value.as_str() == format!("Bearer {key}")
            })
        });
        let path = request.url().split('?').next().unwrap_or("").to_string();
        let reply = if !authorized {
            json_response(
                401,
                &json!({"error": {"message": "bad or missing API key"}}),
            )
        } else if path == "/health" {
            json_response(200, &json!({"status": "ok"}))
        } else if path == "/v1/models" {
            json_response(
                200,
                &json!({"object": "list", "data": [{"id": engine.name(), "object": "model"}]}),
            )
        } else if path == "/v1/memory" || path == "/v1/memory/search" {
            let mut body = String::new();
            let _ = request.as_reader().read_to_string(&mut body);
            memory_reply(engine, &path, &body)
        } else if path == "/v1/chat/completions" {
            counter += 1;
            let mut raw = String::new();
            let parsed = request
                .as_reader()
                .read_to_string(&mut raw)
                .map_err(anyhow::Error::from)
                .and_then(|_| Ok(serde_json::from_str::<Value>(&raw)?))
                .and_then(|b| parse_request(&b, cfg.default_max_tokens, cfg.max_tokens_cap));
            let result = match parsed {
                Ok(req) if req.stream => {
                    stream_reply(request, engine, req, counter, log);
                    continue;
                }
                Ok(req) => engine.chat(req),
                Err(e) => Err(e),
            };
            match result {
                Ok(a) => {
                    log_line(log, counter, &a.completion);
                    json_response(
                        200,
                        &response_json(engine.name(), counter, &a.completion, &a.parsed),
                    )
                }
                Err(e) => json_response(400, &json!({"error": {"message": format!("{e:#}")}})),
            }
        } else {
            json_response(404, &json!({"error": {"message": "not found"}}))
        };
        if let Err(e) = request.respond(reply) {
            log(format!("respond failed: {e}"));
        }
    }
    Ok(())
}
