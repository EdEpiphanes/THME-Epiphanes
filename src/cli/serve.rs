// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve`: an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`) for a
//! local Qwen3.5 GGUF. Thinking is off unless a request opts in, with a budget (see `crate::serve`).

use anyhow::{anyhow, Result};
use clap::Args;
use serde_json::{json, Value};
use std::path::PathBuf;

use crate::inference::qwen35::gpu::Q2Layout;
use crate::serve::qwen35::Qwen35Backend;
use crate::serve::{
    parse_request, render_prompt, response_json, split_output, stream_events, Backend,
};

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// Qwen3.5 GGUF model file (for example Bonsai)
    #[arg(value_name = "MODEL_GGUF")]
    pub model: PathBuf,

    /// Address to listen on (loopback by default; put a tunnel or proxy in front to share it)
    #[arg(long, default_value = "127.0.0.1:8080")]
    pub listen: String,

    /// Require `Authorization: Bearer KEY` on every request
    #[arg(long, value_name = "KEY")]
    pub api_key: Option<String>,

    /// Tokens a request gets when it names no `max_tokens`
    #[arg(long, default_value_t = 512)]
    pub default_max_tokens: usize,

    /// Hard ceiling on tokens per request, whatever the request asks for
    #[arg(long, default_value_t = 4096)]
    pub max_tokens_cap: usize,

    /// Q2_0 weight layout on the GPU: native (default, fastest measured) or repacked
    #[arg(long, default_value = "native", value_parser = ["native", "repacked"])]
    pub layout: String,
}

fn text_response(
    status: u16,
    mime: &str,
    body: String,
) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    let r = tiny_http::Response::from_string(body).with_status_code(status);
    match tiny_http::Header::from_bytes(&b"Content-Type"[..], mime.as_bytes()) {
        Ok(h) => r.with_header(h),
        Err(()) => r,
    }
}

fn json_response(status: u16, body: &Value) -> tiny_http::Response<std::io::Cursor<Vec<u8>>> {
    text_response(status, "application/json", body.to_string())
}

pub fn execute(args: ServeArgs) -> Result<()> {
    let layout = if args.layout == "repacked" {
        Q2Layout::Repacked
    } else {
        Q2Layout::Native
    };
    eprintln!("loading model...");
    let mut backend = Qwen35Backend::load(&args.model, layout)?;
    let server = tiny_http::Server::http(&args.listen).map_err(|e| anyhow!("listen: {e}"))?;
    eprintln!(
        "serving {} on http://{} (thinking off unless a request opts in)",
        backend.name(),
        args.listen
    );
    let mut counter = 0_u64;
    for mut request in server.incoming_requests() {
        let authorized = args.api_key.as_ref().is_none_or(|key| {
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
                &json!({"object": "list", "data": [{"id": backend.name(), "object": "model"}]}),
            )
        } else if path == "/v1/chat/completions" {
            counter += 1;
            let mut raw = String::new();
            let parsed = request
                .as_reader()
                .read_to_string(&mut raw)
                .map_err(anyhow::Error::from)
                .and_then(|_| Ok(serde_json::from_str::<Value>(&raw)?))
                .and_then(|b| parse_request(&b, args.default_max_tokens, args.max_tokens_cap));
            match parsed.and_then(|req| {
                let done = backend.complete(&render_prompt(&req), req.max_tokens, &req.think)?;
                let out = split_output(&done.text, req.think != crate::serve::Think::Off);
                eprintln!(
                    "#{counter}: {} prompt tok in {:.0} ms, {} tok ({} thinking, {:.0} ms) + {:.0} ms",
                    done.prompt_tokens, done.prefill_ms, done.completion_tokens,
                    done.think_tokens, done.think_ms, done.decode_ms
                );
                Ok((req.stream, done, out))
            }) {
                Ok((true, done, out)) => {
                    text_response(
                        200,
                        "text/event-stream",
                        stream_events(backend.name(), counter, &done, &out),
                    )
                }
                Ok((false, done, out)) => {
                    json_response(200, &response_json(backend.name(), counter, &done, &out))
                }
                Err(e) => json_response(400, &json!({"error": {"message": format!("{e:#}")}})),
            }
        } else {
            json_response(404, &json!({"error": {"message": "not found"}}))
        };
        if let Err(e) = request.respond(reply) {
            eprintln!("respond failed: {e}");
        }
    }
    Ok(())
}
