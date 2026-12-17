// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve`: an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`) for a
//! local Qwen3.5 GGUF. Thinking is off unless a request opts in, with a budget (see `crate::serve`).

use anyhow::{anyhow, Result};
use clap::Args;
use serde_json::{json, Value};
use std::path::PathBuf;

use crate::inference::qwen35::gpu::Q2Layout;
use crate::serve::llama::LlamaBackend;
use crate::serve::openai::OpenAiBackend;
use crate::serve::qwen35::Qwen35Backend;
use crate::serve::{parse_request, response_json, split_output, stream_events, Backend};

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// GGUF model file. Qwen3.5 (Bonsai) runs on THME's own CUDA engine; other architectures go
    /// through llama.cpp's llama-server (see --llama-server)
    #[arg(value_name = "MODEL_GGUF", required_unless_present_any = ["upstream", "openai_upstream"])]
    pub model: Option<PathBuf>,

    /// Engine: auto picks THME's own for Qwen3.5 and llama.cpp for everything else
    #[arg(long, default_value = "auto", value_parser = ["auto", "native", "llama"])]
    pub engine: String,

    /// Path to llama.cpp's llama-server executable (started and stopped by this command)
    #[arg(long, value_name = "EXE")]
    pub llama_server: Option<PathBuf>,

    /// Use an already running llama-server at this URL instead of loading a model here
    #[arg(long, value_name = "URL", conflicts_with = "openai_upstream")]
    pub upstream: Option<String>,

    /// Front any OpenAI-compatible server (Strata, vLLM, LM Studio...) at this base URL
    /// (for example http://127.0.0.1:8080), adding THME's thinking and tool-call controls
    #[arg(long, value_name = "URL")]
    pub openai_upstream: Option<String>,

    /// API key to send to --openai-upstream
    #[arg(long, value_name = "KEY", requires = "openai_upstream")]
    pub upstream_key: Option<String>,

    /// Model name to send to --openai-upstream (default: the first one it lists)
    #[arg(long, value_name = "NAME", requires = "openai_upstream")]
    pub upstream_model: Option<String>,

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

fn open_backend(args: &ServeArgs, layout: Q2Layout) -> Result<Box<dyn Backend>> {
    if let Some(url) = &args.openai_upstream {
        return Ok(Box::new(OpenAiBackend::connect(
            url,
            args.upstream_key.as_deref(),
            args.upstream_model.as_deref(),
        )?));
    }
    if let Some(url) = &args.upstream {
        return Ok(Box::new(LlamaBackend::attach(url, "upstream")));
    }
    let model = args
        .model
        .as_ref()
        .ok_or_else(|| anyhow!("no model given"))?;
    let arch = crate::parser::ModelImporter::import(model)?
        .source_gguf_metadata
        .get("general.architecture")
        .and_then(|v| match v {
            crate::ir::model::ModelMetadataValue::String(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_default();
    let native = match args.engine.as_str() {
        "native" => true,
        "llama" => false,
        _ => arch == "qwen35",
    };
    if native {
        return Ok(Box::new(Qwen35Backend::load(model, layout)?));
    }
    let exe = args.llama_server.as_ref().ok_or_else(|| {
        anyhow!("architecture '{arch}' runs through llama.cpp: pass --llama-server PATH (or --upstream URL)")
    })?;
    let port = args
        .listen
        .rsplit(':')
        .next()
        .and_then(|p| p.parse::<u16>().ok())
        .map_or(8181, |p| p.wrapping_add(1));
    Ok(Box::new(LlamaBackend::spawn(exe, model, port)?))
}

pub fn execute(args: ServeArgs) -> Result<()> {
    let layout = if args.layout == "repacked" {
        Q2Layout::Repacked
    } else {
        Q2Layout::Native
    };
    eprintln!("loading model...");
    let mut backend = open_backend(&args, layout)?;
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
                let done = backend.chat(&req)?;
                let out = split_output(
                    &done.text,
                    req.think != crate::serve::Think::Off || done.reasoned,
                );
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
