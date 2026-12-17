// SPDX-License-Identifier: AGPL-3.0-only
//! The OpenAI-compatible HTTP front of an [`Engine`]: `/v1/chat/completions`, `/v1/models`,
//! `/health`. It polls a stop flag so a GUI switch can turn it off.

use super::{parse_request, response_json, stream_events, Engine};
use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicBool, Ordering};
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
        } else if path == "/v1/chat/completions" {
            counter += 1;
            let mut raw = String::new();
            let parsed = request
                .as_reader()
                .read_to_string(&mut raw)
                .map_err(anyhow::Error::from)
                .and_then(|_| Ok(serde_json::from_str::<Value>(&raw)?))
                .and_then(|b| parse_request(&b, cfg.default_max_tokens, cfg.max_tokens_cap));
            match parsed.and_then(|req| {
                let stream = req.stream;
                engine.chat(req).map(|a| (stream, a))
            }) {
                Ok((stream, a)) => {
                    let c = &a.completion;
                    log(format!(
                        "#{counter}: {} prompt tok ({} cached) in {:.0} ms, {} tok ({} thinking, {:.0} ms) + {:.0} ms",
                        c.prompt_tokens, c.cached_tokens, c.prefill_ms, c.completion_tokens,
                        c.think_tokens, c.think_ms, c.decode_ms
                    ));
                    if stream {
                        text_response(
                            200,
                            "text/event-stream",
                            stream_events(engine.name(), counter, c, &a.parsed),
                        )
                    } else {
                        json_response(200, &response_json(engine.name(), counter, c, &a.parsed))
                    }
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
