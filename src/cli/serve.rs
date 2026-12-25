// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve`: an OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`) for a
//! local Qwen3.5 GGUF. Thinking is off unless a request opts in, with a budget (see `crate::serve`).

use anyhow::Result;
use clap::Args;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

use crate::inference::qwen35::Q2Layout;
use crate::serve::http::{self, HttpConfig};
use crate::serve::{Engine, EngineKind, EngineSpec};

#[derive(Args, Debug)]
pub struct ServeArgs {
    /// GGUF or .epiph model file. Runs through llama.cpp's llama-server by default (see
    /// --llama-server); THME's own CUDA engine handles Qwen3.5 when no llama-server is found
    #[arg(
        value_name = "MODEL_GGUF",
        required_unless_present_any = ["openai_upstream", "strata_config", "brain"]
    )]
    pub model: Option<PathBuf>,

    /// Engine: auto = llama.cpp when a llama-server is found, else THME's own (Qwen3.5 only)
    #[arg(long, default_value = "auto", value_parser = ["auto", "native", "llama"])]
    pub engine: String,

    /// Path to llama.cpp's llama-server executable (started and stopped by this command)
    #[arg(long, value_name = "EXE")]
    pub llama_server: Option<PathBuf>,

    /// Start PolyStrata's server from one of its run configs and front it, for models llama.cpp
    /// cannot run, such as MedGemma 2 26B. A run config file, or part of its name with
    /// --strata-dir (for example `medgemma-2-26b`)
    #[arg(long, value_name = "RUN_JSON_OR_NAME")]
    pub strata_config: Option<String>,

    /// The PolyStrata folder (the one with `terminal/`), to pick a run config by name (THME_POLYSTRATA_DIR also works)
    #[arg(long, value_name = "FOLDER")]
    pub strata_dir: Option<PathBuf>,

    /// Share the model. `tailscale`: your own devices only, on this PC's Tailscale address.
    /// `funnel` (Tailscale Funnel) or `cloudflare` (Cloudflare quick tunnel): a public HTTPS link
    /// for someone outside your network, closed after --share-minutes. Every mode requires an API
    /// key, made for you and printed once if --api-key is not given
    #[arg(long, value_parser = ["tailscale", "funnel", "cloudflare"])]
    pub share: Option<String>,

    /// Minutes until a public link (funnel, cloudflare) closes: the server answers 410 and stops
    /// after that, whatever started it (tailscale and no sharing have no expiry)
    #[arg(
        long,
        alias = "share-expiry-minutes",
        default_value_t = 60,
        value_name = "MINUTES"
    )]
    pub share_minutes: u64,

    /// Front any OpenAI-compatible server (Strata, vLLM, LM Studio...) at this base URL
    /// (for example http://127.0.0.1:8080), adding THME's thinking and tool-call controls
    #[arg(long, value_name = "URL")]
    pub openai_upstream: Option<String>,

    /// Use a cloud model as the brain instead of a local one. `claude` fronts Anthropic's
    /// OpenAI-compatible API (the key comes from the ANTHROPIC_API_KEY environment variable,
    /// which you set yourself; THME never asks for it). Everything the agent reads, including
    /// tool results and file contents, is sent to the provider while this is on
    #[arg(long, value_parser = ["claude"], conflicts_with_all = ["openai_upstream", "strata_config"])]
    pub brain: Option<String>,

    /// Context size in tokens to assume for --openai-upstream or --brain, so the built-in memory
    /// compacts at 75% of it (default 200000 for --brain claude, otherwise unknown: no compaction)
    #[arg(long, value_name = "TOKENS", value_parser = crate::serve::fit::parse_ctx)]
    pub upstream_ctx: Option<usize>,

    /// API key to send to --openai-upstream
    #[arg(long, value_name = "KEY", requires = "openai_upstream")]
    pub upstream_key: Option<String>,

    /// Model name to send to --openai-upstream or --brain (default: the first one the server
    /// lists; for `--brain claude`, claude-haiku-5-5)
    #[arg(long, value_name = "NAME")]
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

    /// Turn off MTP speculative decoding (on by default when the model has an MTP block)
    #[arg(long)]
    pub no_mtp: bool,

    /// Drafts per MTP speculative cycle, 1 to 3 (default 3, the fastest of 1 to 3 after the two-row verify kernel)
    #[arg(long, default_value_t = 3, value_parser = clap::value_parser!(u8).range(1..=3))]
    pub mtp_depth: u8,

    /// Calculus laws to switch off: comma list of curvature_kl, depth_cascade, kv_waterfill, hedged_gate, epi_tree, split_k_decode, or `all` (falls back to THME_CALCULUS_OFF)
    #[arg(long, value_name = "LIST", value_parser = crate::calculus::options_from_off_list)]
    pub calculus_off: Option<crate::calculus::Options>,

    /// Context size in tokens (default 16384; suffixes 256k and 1m work; up to 1m with llama-server, 65536 with the
    /// native engine, whose default is lowered when the free VRAM is short). The built-in memory
    /// compacts the conversation before it reaches 75% of this
    #[arg(long, default_value = "0", value_name = "TOKENS", value_parser = crate::serve::fit::parse_ctx)]
    pub ctx: usize,

    /// KV cache type for a spawned llama-server: q8_0 (default), q4_0 or f16
    #[arg(long, default_value = "q8_0", value_name = "TYPE", value_parser = crate::serve::fit::parse_kv_type)]
    pub kv_type: String,

    /// Per-layer KV types, comma list such as q8_0,q4_0,q4_0 (Law III; needs the patched llama-server; falls back to THME_KV_LAYER_TYPES)
    #[arg(long, value_name = "LIST")]
    pub kv_layers: Option<String>,

    /// Layers a spawned llama-server keeps on the GPU, counted from the output end (default: all).
    /// Fewer layers use less VRAM and write more slowly
    #[arg(long, value_name = "N")]
    pub gpu_layers: Option<u16>,

    /// Chats a spawned llama-server answers at the same time; others wait their turn. Each one
    /// more costs VRAM
    #[arg(long, default_value_t = 1, value_name = "N", value_parser = clap::value_parser!(u8).range(1..=16))]
    pub chats: u8,

    /// Lower --ctx to the largest context that fits in free VRAM instead of only warning
    #[arg(long)]
    pub ctx_auto: bool,

    /// File for the built-in memory (one JSON object per line; default: thme/memory.jsonl in the local data folder)
    #[arg(long, value_name = "FILE")]
    pub memory: Option<PathBuf>,

    /// Markdown vault folder (Obsidian layout): its notes are searched as memory, AGENTS.md or SYSTEM.md joins every system prompt, rooms/NAME.md instructs one room. Open the same folder in Obsidian to edit it
    #[arg(long, value_name = "FOLDER")]
    pub vault: Option<PathBuf>,

    /// Project folder room agents may read and work in (files and commands stay inside it). Without it agents only get the system status tool
    #[arg(long, value_name = "FOLDER")]
    pub workdir: Option<PathBuf>,

    /// Command prefix the agents `run` tool accepts, e.g. "git status" (repeat the flag). Needs --workdir
    #[arg(long, value_name = "PREFIX")]
    pub allow: Vec<String>,

    /// Let agents write and edit files inside --workdir
    #[arg(long)]
    pub allow_write: bool,

    /// JSON file of named one-call jobs for agents: a list of {name, description, command with {slots}, timeout_secs}
    #[arg(long, value_name = "FILE")]
    pub tools: Option<PathBuf>,

    /// Extra folder to search for the small helper models such as the vision model (repeat the flag; THME_MODELS_DIR also works)
    #[arg(long, value_name = "FOLDER")]
    pub models_dir: Vec<PathBuf>,

    /// Do not offer the look (vision) tool to agents
    #[arg(long)]
    pub no_vision: bool,

    /// Do not offer the ComfyUI tools to agents
    #[arg(long)]
    pub no_comfy: bool,

    /// Do not put the default room-agent preamble (who the model is, how to reach @owner and @claude) first in its system prompt
    #[arg(long)]
    pub no_preamble: bool,

    /// Turn off automatic context compaction and memory retrieval
    #[arg(long)]
    pub no_memory: bool,

    /// Q2_0 weight layout on the GPU: ternary (default; lossless, a fifth smaller, fastest measured; weights that do not pack use repacked), repacked or native
    #[arg(long, default_value = "ternary", value_parser = ["ternary", "repacked", "native"])]
    pub layout: String,
}

pub fn execute(args: ServeArgs) -> Result<()> {
    let calculus = match args.calculus_off {
        Some(o) => o,
        None => crate::calculus::options_from_env().map_err(anyhow::Error::msg)?,
    };
    eprintln!(
        "calculus: {}",
        if calculus == crate::calculus::Options::OFF {
            "off"
        } else {
            "on"
        }
    );
    let strata_dir = args
        .strata_dir
        .clone()
        .or_else(|| std::env::var_os("THME_POLYSTRATA_DIR").map(PathBuf::from));
    let strata_config = args
        .strata_config
        .as_deref()
        .map(|n| crate::serve::strata::resolve(strata_dir.as_deref(), n))
        .transpose()
        .map_err(anyhow::Error::msg)?;
    let (openai_upstream, upstream_key, upstream_model) = match args.brain.as_deref() {
        Some("claude") => {
            let key = std::env::var("ANTHROPIC_API_KEY").unwrap_or_default();
            if key.trim().is_empty() {
                anyhow::bail!(
                    "--brain claude needs the ANTHROPIC_API_KEY environment variable (create a key in \
                     the Anthropic console and set it yourself; THME never asks for keys in chat)"
                );
            }
            eprintln!(
                "BRAIN: Claude (cloud). What the agent reads, including tool results and file \
                 contents, is sent to Anthropic while this server runs."
            );
            (
                Some("https://api.anthropic.com".to_string()),
                Some(key),
                Some(
                    args.upstream_model
                        .clone()
                        .unwrap_or_else(|| "claude-haiku-5-5".to_string()),
                ),
            )
        }
        _ => (
            args.openai_upstream.clone(),
            args.upstream_key.clone(),
            args.upstream_model.clone(),
        ),
    };
    let share = args.share.as_deref();
    // a public link is chat only and never reads the owner's memory
    let link_mode = matches!(share, Some("funnel" | "cloudflare"));
    let (listen, api_key) = if let Some(mode) = share {
        let port = args.listen.rsplit(':').next().unwrap_or("8080");
        let key = match &args.api_key {
            Some(k) => k.clone(),
            None => crate::serve::share::new_key(),
        };
        if key.is_empty() {
            anyhow::bail!("cannot make an API key (no system randomness); pass --api-key");
        }
        let listen = if mode == "tailscale" {
            let ip = crate::serve::share::tailnet_ip().map_err(anyhow::Error::msg)?;
            eprintln!("sharing on your Tailscale network only: http://{ip}:{port}/v1");
            format!("{ip}:{port}")
        } else {
            // a public link: the server itself stays on this PC and the tunnel reaches it
            format!("127.0.0.1:{port}")
        };
        eprintln!("API key (send it as Authorization: Bearer KEY): {key}");
        (listen, Some(key))
    } else {
        (args.listen.clone(), args.api_key.clone())
    };
    let spec = EngineSpec {
        model: args.model.clone(),
        kind: match args.engine.as_str() {
            "native" => EngineKind::Native,
            "llama" => EngineKind::Llama,
            _ => EngineKind::Auto,
        },
        llama_server: args.llama_server.clone(),
        openai_upstream,
        strata_config,
        upstream_key,
        upstream_model,
        upstream_ctx: args
            .upstream_ctx
            .unwrap_or(if args.brain.is_some() { 200_000 } else { 0 }),
        no_mtp: args.no_mtp,
        mtp_depth: usize::from(args.mtp_depth),
        calculus,
        ctx_tokens: args.ctx,
        kv: crate::serve::fit::KvSpec {
            kv_type: args.kv_type.clone(),
            kv_layers: args.kv_layers.clone(),
            ctx_auto: args.ctx_auto,
            gpu_layers: args.gpu_layers,
            chats: args.chats,
        },
        memory_path: args.memory.clone(),
        no_memory: args.no_memory || link_mode,
        vault_path: args.vault.clone(),
        workdir: args.workdir.clone(),
        allow: args.allow.clone(),
        allow_write: args.allow_write,
        tools_file: args.tools.clone(),
        models_dirs: args.models_dir.clone(),
        no_vision: args.no_vision,
        no_comfy: args.no_comfy,
        no_preamble: args.no_preamble,
        layout: match args.layout.as_str() {
            "ternary" => Q2Layout::Ternary,
            "repacked" => Q2Layout::Repacked,
            _ => Q2Layout::Native,
        },
        // a spawned llama-server sits one port above the API
        llama_port: listen
            .rsplit(':')
            .next()
            .and_then(|p| p.parse::<u16>().ok())
            .map_or(8181, |p| p.wrapping_add(1)),
    };
    eprintln!("loading model...");
    let engine = Engine::start(spec)?;
    let cfg = HttpConfig {
        listen,
        api_key,
        chat_only: link_mode,
        expires_at: link_mode.then(|| {
            crate::serve::http::expires_at(crate::serve::http::now_secs(), args.share_minutes)
        }),
        default_max_tokens: args.default_max_tokens,
        max_tokens_cap: args.max_tokens_cap,
    };
    let server = http::bind(&cfg)?;
    eprintln!(
        "serving {} on http://{} (thinking off unless a request opts in)",
        engine.name(),
        cfg.listen
    );
    let stop = std::sync::Arc::new(AtomicBool::new(false));
    // dropped when serving ends, which closes the public link
    let _tunnel = match share {
        Some(mode @ ("funnel" | "cloudflare")) => {
            let port = cfg.listen.rsplit(':').next().and_then(|p| p.parse().ok());
            let port = port.ok_or_else(|| anyhow::anyhow!("cannot read the port from --listen"))?;
            let opened = if mode == "funnel" {
                crate::serve::share::open_funnel(port)
            } else {
                crate::serve::share::open_cloudflare(port)
            };
            let tunnel = opened.map_err(anyhow::Error::msg)?;
            eprintln!(
                "public link (chat only, needs the API key, closes in {} minutes): {}/v1",
                args.share_minutes,
                tunnel.url.trim_end_matches('/')
            );
            let (flag, minutes) = (stop.clone(), args.share_minutes);
            std::thread::spawn(move || {
                std::thread::sleep(std::time::Duration::from_secs(minutes.saturating_mul(60)));
                flag.store(true, std::sync::atomic::Ordering::SeqCst);
            });
            Some(tunnel)
        }
        _ => None,
    };
    http::serve(&server, &engine, &cfg, &stop, &|l| eprintln!("{l}"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::Parser;

    #[derive(Parser)]
    struct W {
        #[command(flatten)]
        a: ServeArgs,
    }

    #[test]
    fn calculus_off_flag_parses_lists_all_and_rejects_typos() {
        let ok = |l: &str| W::try_parse_from(["t", "m.gguf", "--calculus-off", l]);
        let o = ok("kv_waterfill,epi_tree").map(|w| w.a.calculus_off);
        assert!(matches!(o, Ok(Some(o)) if !o.kv_waterfill && !o.epi_tree && o.hedged_gate));
        assert!(
            matches!(ok("all").map(|w| w.a.calculus_off), Ok(Some(o)) if o == crate::calculus::Options::OFF)
        );
        assert!(ok("kv_waterfal").is_err());
        assert!(matches!(
            W::try_parse_from(["t", "m.gguf"]).map(|w| w.a.calculus_off),
            Ok(None)
        ));
    }
}
