// SPDX-License-Identifier: AGPL-3.0-only
//! The loaded model as a shared handle. One worker thread owns the [`Backend`] (GPU state is not
//! shared across threads); the chat tab, the HTTP server and any other caller send requests
//! through a cloneable [`Engine`] and wait for the answer. Requests run one at a time.

use super::memory::{self, Memory};
use super::openai::OpenAiBackend;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use super::qwen35::Qwen35Backend;
use super::rooms::Rooms;
use super::tools::Toolbox;
use super::{parse_request, split_output, Backend, ChatRequest, Completion, Ctl, Parsed, Think};
use crate::inference::qwen35::Q2Layout;
use anyhow::{anyhow, Result};
use std::path::Path;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};

/// Which engine runs the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineKind {
    /// THME's own for Qwen3.5, llama.cpp for everything else.
    #[default]
    Auto,
    Native,
    Llama,
}

/// Port of the lazily started vision server.
const VISION_PORT: u16 = 18500;

/// Everything needed to load a model.
#[derive(Debug, Clone, Default)]
pub struct EngineSpec {
    pub model: Option<PathBuf>,
    pub kind: EngineKind,
    /// llama.cpp's `llama-server` executable, needed for non-native architectures.
    pub llama_server: Option<PathBuf>,
    /// Front this OpenAI-compatible server instead of loading `model`.
    pub openai_upstream: Option<String>,
    /// A PolyStrata run config (JSON): THME starts that engine's server from it and fronts it,
    /// for models llama.cpp cannot run (MedGemma 2 26B).
    pub strata_config: Option<PathBuf>,
    pub upstream_key: Option<String>,
    pub upstream_model: Option<String>,
    /// Context size reported for an upstream (0 = unknown, so no automatic compaction).
    pub upstream_ctx: usize,
    pub layout: Q2Layout,
    /// Skip speculative decoding even when the model has an MTP block.
    pub no_mtp: bool,
    /// Drafts per speculative cycle (1 to 3).
    pub mtp_depth: usize,
    /// Calculus law switches (all on by default): native split-K decode and the llama.cpp KV plan read them.
    pub calculus: crate::calculus::Options,
    /// Port for a spawned llama-server.
    pub llama_port: u16,
    /// Context size of the loaded model; 0 means [`DEFAULT_CTX`] (less on the native engine when
    /// that does not fit the free VRAM).
    pub ctx_tokens: usize,
    /// KV cache type, per-layer mix and `--ctx-auto` of a spawned llama-server.
    pub kv: super::fit::KvSpec,
    /// Where the built-in memory is kept; `None` uses the default file.
    pub memory_path: Option<PathBuf>,
    /// Turn off automatic compaction and memory retrieval.
    pub no_memory: bool,
    /// A folder of markdown notes (Obsidian layout) used as memory and standing instructions.
    /// `None` uses `thme/vault` next to the memory file when that folder exists.
    pub vault_path: Option<PathBuf>,
    /// Project folder room agents may read, and work in when allowed (see `serve::tools`).
    pub workdir: Option<PathBuf>,
    /// Command prefixes the `run` tool accepts.
    pub allow: Vec<String>,
    /// Let agents write and edit files in the work folder.
    pub allow_write: bool,
    /// JSON file of named one-call jobs (see `serve::tools`).
    pub tools_file: Option<PathBuf>,
    /// Extra folders to search for the small helper models (vision). The model's own folder and
    /// `THME_MODELS_DIR` are always searched.
    pub models_dirs: Vec<PathBuf>,
    /// Do not offer the `look` tool.
    pub no_vision: bool,
    /// Do not offer the ComfyUI tools.
    pub no_comfy: bool,
    /// Do not put the default preamble first in room agents' system prompt.
    pub no_preamble: bool,
}

/// Context size a loaded model gets unless `--ctx` says otherwise.
pub const DEFAULT_CTX: usize = 16384;

/// The default memory file: `thme/memory.jsonl` under the local data folder.
fn default_memory_path() -> Option<PathBuf> {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".local/share")))?;
    Some(base.join("thme/memory.jsonl"))
}

/// One answered request: what the model produced and how it splits into parts.
#[derive(Debug, Clone)]
pub struct Answer {
    pub completion: Completion,
    pub parsed: Parsed,
}

/// What the worker sends back for one request: pieces of text while it runs, then the answer.
enum Msg {
    Text(String),
    Done(Result<Answer>),
}

type Job = (ChatRequest, Arc<AtomicBool>, Sender<Msg>);

#[derive(Clone)]
pub struct Engine {
    tx: Sender<Job>,
    name: Arc<String>,
    /// The built-in memory, shared with the worker that compacts and recalls.
    memory: Option<Arc<Mutex<Memory>>>,
    rooms: Arc<Rooms>,
    tools: Arc<Toolbox>,
}

fn open_backend(spec: &EngineSpec) -> Result<Box<dyn Backend>> {
    if let Some(config) = &spec.strata_config {
        let port = std::net::TcpListener::bind("127.0.0.1:0")?
            .local_addr()?
            .port();
        return Ok(Box::new(OpenAiBackend::spawn_strata(config, port)?));
    }
    if let Some(url) = &spec.openai_upstream {
        let mut backend = OpenAiBackend::connect(
            url,
            spec.upstream_key.as_deref(),
            spec.upstream_model.as_deref(),
        )?;
        backend.set_ctx(spec.upstream_ctx);
        return Ok(Box::new(backend));
    }
    let model = spec
        .model
        .as_ref()
        .ok_or_else(|| anyhow!("no model given"))?;
    // llama.cpp reads GGUF only: an .epiph file is exported once (GGUF-origin files come back
    // as they were, see docs/formats/epiph-v1.md) and the result is kept for the next start
    let converted;
    let model = if spec.kind == EngineKind::Native {
        model
    } else {
        converted = llama_readable(model)?;
        &converted
    };
    let meta = header_metadata(model)?;
    let arch = meta
        .get("general.architecture")
        .and_then(|v| match v {
            crate::ir::model::ModelMetadataValue::String(s) => Some(s.clone()),
            _ => None,
        })
        .unwrap_or_default();
    let native = match spec.kind {
        EngineKind::Native => true,
        EngineKind::Llama => false,
        // llama.cpp is the default engine (faster prefill and long-context decode, every
        // architecture); the native CUDA engine is chosen with `--engine native`, or used as the
        // fallback for Qwen3.5 when no llama-server can be found
        EngineKind::Auto => arch == "qwen35" && find_llama_server(spec).is_none(),
    };
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if native {
        let ctx = pick_native_ctx(spec, model, &meta);
        return Ok(Box::new(Qwen35Backend::load(
            model,
            spec.layout,
            !spec.no_mtp,
            spec.mtp_depth,
            ctx,
            &spec.calculus,
        )?));
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    if native {
        anyhow::bail!(
            "the native Qwen3.5 engine needs CUDA (Windows or Linux); use the llama.cpp path here"
        );
    }
    let exe = find_llama_server(spec).ok_or_else(|| {
        anyhow!("architecture '{arch}' runs through llama.cpp: set --llama-server or THME_LLAMA_SERVER (or an OpenAI upstream)")
    })?;
    let mtp = meta
        .get(&format!("{arch}.nextn_predict_layers"))
        .is_some_and(|v| matches!(v, crate::ir::model::ModelMetadataValue::Uint32(n) if *n > 0));
    let kv_type = if spec.kv.kv_type.is_empty() {
        "q8_0"
    } else {
        spec.kv.kv_type.as_str()
    };
    let mut kv_layers = spec
        .kv
        .kv_layers
        .clone()
        .or_else(|| std::env::var("THME_KV_LAYER_TYPES").ok());
    let (line, plan) = super::fit::calculus_kv_plan(
        &spec.calculus,
        super::fit::kv_shape(&meta).map(|s| s.0),
        kv_type,
        kv_layers.is_some(),
    );
    if let Some(l) = line {
        eprintln!("{l}");
    }
    kv_layers = kv_layers.or(plan);
    if kv_type != "q8_0" || kv_layers.is_some() {
        // the patch is not detectable from the exe cheaply; stock builds accept q4_0/f16 for the
        // whole cache but silently ignore the per-layer list
        eprintln!(
            "KV: {kv_type}{} requested; only the patched llama-server (patches/llama-cpp-kv-layer-types.patch) reads the per-layer list, stock builds ignore it",
            kv_layers.as_deref().map_or(String::new(), |l| format!(" with layers {l}"))
        );
    }
    let mut ctx = if spec.ctx_tokens == 0 {
        DEFAULT_CTX
    } else {
        spec.ctx_tokens
    };
    // with --gpu-layers part of the weights stays in RAM, which the estimate does not know about
    let too_big = if spec.kv.gpu_layers.is_some() {
        None
    } else {
        check_fit(model, super::fit::kv_from_meta(&meta, kv_type), ctx)
    };
    if let Some(max) = too_big {
        eprintln!("FIT: --ctx {ctx} needs more than the free VRAM; the largest that fits is about {max} tokens");
        if spec.kv.ctx_auto && max > 0 {
            ctx = max;
            eprintln!("FIT: --ctx-auto lowered the context to {ctx}");
        }
    }
    Ok(Box::new(OpenAiBackend::spawn_llama(
        &exe,
        model,
        spec.llama_port,
        if mtp && !spec.no_mtp {
            spec.mtp_depth
        } else {
            0
        },
        ctx,
        &super::fit::KvSpec {
            kv_type: kv_type.to_string(),
            kv_layers,
            ..spec.kv.clone()
        },
    )?))
}

/// Context for the native engine from `--ctx`, `--ctx-auto` and the free VRAM, with a printed note
/// when it differs from what was asked or will not fit.
#[cfg(any(target_os = "windows", target_os = "linux"))]
fn pick_native_ctx(
    spec: &EngineSpec,
    model: &Path,
    meta: &std::collections::BTreeMap<String, crate::ir::model::ModelMetadataValue>,
) -> usize {
    use crate::inference::qwen35::gpu;
    // one layer more than the header counts: the MTP block keeps its own cache
    let per_token = super::fit::kv_shape(meta)
        .and_then(|(n, kv, hd)| super::fit::kv_bytes_per_token(n + 1, kv, hd, "q8_0"));
    let (ctx, max) = super::fit::native_ctx(
        spec.ctx_tokens,
        DEFAULT_CTX,
        gpu::DEFAULT_CTX,
        gpu::MAX_CTX,
        spec.kv.ctx_auto,
        |want| check_fit(model, per_token, want),
    );
    if spec.ctx_tokens > gpu::MAX_CTX {
        eprintln!(
            "CTX: the native engine holds at most {} tokens; --ctx {} was lowered",
            gpu::MAX_CTX,
            spec.ctx_tokens
        );
    }
    if let Some(max) = max {
        eprintln!("FIT: about {max} tokens of context fit in the free VRAM");
    }
    eprintln!("CTX: native engine, {ctx} tokens");
    ctx
}

/// `Some(largest ctx that fits)` when `ctx` does not fit in the first GPU's free VRAM; `None` when
/// it fits or a fact is unknown (no GPU reading, no header facts): never blocks a launch.
fn check_fit(model: &Path, per_token: Option<u64>, ctx: usize) -> Option<usize> {
    let per_token = per_token?;
    let weights = std::fs::metadata(model).ok()?.len();
    let free = crate::profiling::telemetry::SystemTelemetry::collect_snapshot()
        .ok()?
        .gpus
        .first()?
        .vram_free_bytes;
    let f = super::fit::fit(weights, per_token, free, ctx, 0.1);
    (!f.fits).then_some(f.max_ctx)
}

/// Asks the model for a short summary of an old part of the conversation (thinking off).
fn summarize(backend: &mut dyn Backend, block: &str) -> Result<String> {
    let body = serde_json::json!({"messages": [
        {"role": "system", "content": "Summarise the conversation below in at most 12 short lines. Keep every name, number, date, code, password and decision exactly as written."},
        {"role": "user", "content": block},
    ], "max_tokens": 320});
    let req = parse_request(&body, 320, 320)?;
    let cancel = AtomicBool::new(false);
    let mut sink = |_: &str| {};
    let mut ctl = Ctl {
        cancel: &cancel,
        on_text: &mut sink,
    };
    let done = backend.chat(&req, &mut ctl)?;
    Ok(split_output(&done.text, done.reasoned).content)
}

/// GGUF metadata of `model` after the safety scan, reading only the header, key-value table and
/// tensor-info table (never the tensor data); other formats fall back to a full import.
pub(crate) fn header_metadata(
    model: &Path,
) -> Result<std::collections::BTreeMap<String, crate::ir::model::ModelMetadataValue>> {
    if model.is_file() && !crate::epiph::is_epiph(model) {
        crate::parser::ModelImporter::check_safety(model)?;
        return Ok(
            crate::parser::gguf::GgufParser::parse_header_from_file(model)?.source_gguf_metadata,
        );
    }
    Ok(crate::parser::ModelImporter::import(model)?.source_gguf_metadata)
}

fn llama_readable(model: &Path) -> Result<PathBuf> {
    if !crate::epiph::is_epiph(model) {
        return Ok(model.to_path_buf());
    }
    let meta = std::fs::metadata(model)?;
    let stamp = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_secs());
    let stem = model
        .file_stem()
        .map_or_else(|| "model".to_string(), |s| s.to_string_lossy().into_owned());
    let dir = std::env::var_os("THME_CACHE_DIR")
        .map_or_else(|| std::env::temp_dir().join("thme-gguf"), PathBuf::from);
    let out = dir.join(format!("{stem}-{}-{stamp}.gguf", meta.len()));
    if out.is_file() {
        return Ok(out);
    }
    std::fs::create_dir_all(&dir)?;
    let mut ir = crate::parser::ModelImporter::import(model)?;
    let from_gguf = !ir.source_gguf_metadata.is_empty();
    // FP32 as the selected format means "keep as stored" to the per-tensor exporter
    for t in &mut ir.tensors {
        t.selected_format = crate::ir::TensorFormat::FP32;
    }
    // write beside the final name first so an interrupted export never looks finished
    let part = out.with_extension("gguf.part");
    let scratch = std::env::temp_dir().join(format!("thme-tok-{}", std::process::id()));
    let tokenizer_json_path = if from_gguf {
        None
    } else {
        crate::epiph::extract_hf_files(model, &scratch)?
            .iter()
            .any(|n| n == "tokenizer.json")
            .then(|| scratch.join("tokenizer.json"))
    };
    crate::exporter::ModelExporter::export(
        &ir,
        &crate::exporter::ExportConfig {
            format: crate::exporter::ExportFormat::GGUFv3,
            quant_type: crate::exporter::ExportQuantType::PerTensor,
            output_path: part.clone(),
            compute_checksum: false,
            llama_cpp_layout: !from_gguf,
            tokenizer_json_path,
        },
    )?;
    let _ = std::fs::remove_dir_all(&scratch);
    std::fs::rename(&part, &out)?;
    Ok(out)
}

/// The llama-server to run: the explicit path, `THME_LLAMA_SERVER`, or the newest build in the
/// Hermes tools folder.
fn find_llama_server(spec: &EngineSpec) -> Option<PathBuf> {
    if let Some(p) = &spec.llama_server {
        return Some(p.clone());
    }
    if let Some(p) = std::env::var_os("THME_LLAMA_SERVER") {
        return Some(PathBuf::from(p));
    }
    let tools = PathBuf::from(std::env::var_os("LOCALAPPDATA")?).join("hermes/tools");
    let mut dirs: Vec<PathBuf> = std::fs::read_dir(tools)
        .ok()?
        .filter_map(Result::ok)
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .is_some_and(|n| n.to_string_lossy().starts_with("llamacpp"))
        })
        .collect();
    dirs.sort();
    dirs.pop()
        .map(|d| d.join("llama-server.exe"))
        .filter(|p| p.exists())
}

impl Engine {
    /// Loads the model on a new worker thread and returns once it is ready (or failed to load).
    pub fn start(spec: EngineSpec) -> Result<Self> {
        let path = spec.memory_path.clone().or_else(default_memory_path);
        let rooms_dir = path
            .as_ref()
            .and_then(|p| p.parent())
            .map(|d| d.join("rooms"));
        let vault = spec.vault_path.clone().or_else(|| {
            let d = path.as_ref()?.parent()?.join("vault");
            d.is_dir().then_some(d)
        });
        // suggestions for new tools sit in the vault (or next to the memory file) for the owner
        let proposals = vault
            .clone()
            .or_else(|| path.as_ref()?.parent().map(Path::to_path_buf))
            .map(|d| d.join("tool-proposals.md"));
        let mut tools = Toolbox::new(spec.workdir.clone(), &spec.allow, spec.allow_write);
        tools.no_preamble = spec.no_preamble;
        if let Some(file) = &spec.tools_file {
            tools = tools
                .with_named(file)
                .map_err(|e| anyhow!("tools file: {e}"))?;
        }
        if let Some(p) = proposals {
            tools = tools.with_proposals(p);
        }
        // image generation by default: a portable ComfyUI found in the same folders
        if !spec.no_comfy {
            let mut dirs = spec.models_dirs.clone();
            for var in ["THME_COMFY_DIR", "THME_MODELS_DIR"] {
                if let Some(d) = std::env::var_os(var) {
                    dirs.extend(std::env::split_paths(&d));
                }
            }
            if let Some(dir) = super::comfy::find_comfy(&dirs) {
                tools = tools.with_comfy(super::comfy::Comfy::new(dir));
            }
        }
        // eyes by default: the smallest vision model found next to the main model or in a models folder
        if !spec.no_vision {
            let mut dirs = spec.models_dirs.clone();
            if let Some(d) = std::env::var_os("THME_MODELS_DIR") {
                dirs.extend(std::env::split_paths(&d));
            }
            dirs.extend(
                spec.model
                    .as_ref()
                    .and_then(|m| m.parent())
                    .map(Path::to_path_buf),
            );
            if let (Some(exe), Some((model, mmproj))) =
                (find_llama_server(&spec), super::senses::find_vision(&dirs))
            {
                tools =
                    tools.with_vision(super::senses::Vision::new(exe, model, mmproj, VISION_PORT));
            }
        }
        if let Some(v) = &vault {
            tools = tools.with_skills(v.join("skills"));
        }
        let memory = (!spec.no_memory).then(|| {
            let mut m = Memory::open(path);
            if let Some(v) = vault {
                m.attach_vault(v);
            }
            m
        });
        let mut engine = Self::start_inner(move || open_backend(&spec), memory, rooms_dir)?;
        engine.tools = Arc::new(tools);
        Ok(engine)
    }

    /// What room agents may call: system status, and the owner's project tools.
    pub fn tools(&self) -> &Arc<Toolbox> {
        &self.tools
    }

    #[cfg(test)]
    pub fn with_tools(mut self, tools: Toolbox) -> Self {
        self.tools = Arc::new(tools);
        self
    }

    /// Like [`Self::start`] with a caller-made backend; the closure runs on the worker thread.
    /// No memory: requests go to the backend as they are.
    pub fn start_with<F>(make: F) -> Result<Self>
    where
        F: FnOnce() -> Result<Box<dyn Backend>> + Send + 'static,
    {
        Self::start_inner(make, None, None)
    }

    fn start_inner<F>(make: F, memory: Option<Memory>, rooms_dir: Option<PathBuf>) -> Result<Self>
    where
        F: FnOnce() -> Result<Box<dyn Backend>> + Send + 'static,
    {
        let memory = memory.map(|m| Arc::new(Mutex::new(m)));
        let worker_memory = memory.clone();
        let (tx, rx) = channel::<Job>();
        let (ready_tx, ready_rx) = channel::<Result<String>>();
        std::thread::Builder::new()
            .name("thme-engine".into())
            .spawn(move || {
                let mut backend = match make() {
                    Ok(b) => {
                        let _ = ready_tx.send(Ok(b.name().to_string()));
                        b
                    }
                    Err(e) => {
                        let _ = ready_tx.send(Err(e));
                        return;
                    }
                };
                // ends when every Engine handle is gone; dropping the backend frees the GPU
                while let Ok((mut req, cancel, reply)) = rx.recv() {
                    if let Some(mem) = &worker_memory {
                        let settings = memory::Settings {
                            ctx_tokens: backend.context_tokens(),
                            ..memory::Settings::default()
                        };
                        let mut guard = mem.lock().unwrap_or_else(|p| p.into_inner());
                        memory::prepare(&mut guard, &settings, &mut req, &mut |block| {
                            summarize(backend.as_mut(), block)
                        });
                    }
                    let mut sink = |t: &str| {
                        let _ = reply.send(Msg::Text(t.to_string()));
                    };
                    let mut ctl = Ctl {
                        cancel: &cancel,
                        on_text: &mut sink,
                    };
                    let answer = backend.chat(&req, &mut ctl).map(|completion| {
                        let thinking = req.think != Think::Off || completion.reasoned;
                        let parsed = split_output(&completion.text, thinking);
                        Answer { completion, parsed }
                    });
                    let _ = reply.send(Msg::Done(answer));
                }
            })?;
        let name = ready_rx
            .recv()
            .map_err(|_| anyhow!("engine thread ended while loading"))??;
        Ok(Self {
            tx,
            name: Arc::new(name),
            memory,
            rooms: Arc::new(Rooms::new(rooms_dir)),
            tools: Arc::new(Toolbox::default()),
        })
    }

    /// The shared rooms (master chat) served by this engine.
    pub fn rooms(&self) -> &Arc<Rooms> {
        &self.rooms
    }

    /// The built-in memory, or `None` when it was turned off.
    pub fn memory(&self) -> Option<&Arc<Mutex<Memory>>> {
        self.memory.as_ref()
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    /// Runs one request and waits for the answer.
    pub fn chat(&self, req: ChatRequest) -> Result<Answer> {
        self.chat_stream(req, Arc::new(AtomicBool::new(false)), |_| {})
    }

    /// Like [`Self::chat`], calling `on_text` with each new piece of text as it is produced.
    /// Setting `cancel` ends the request early; the partial answer comes back as usual.
    pub fn chat_stream(
        &self,
        req: ChatRequest,
        cancel: Arc<AtomicBool>,
        mut on_text: impl FnMut(&str),
    ) -> Result<Answer> {
        let (reply_tx, reply_rx) = channel();
        self.tx
            .send((req, cancel, reply_tx))
            .map_err(|_| anyhow!("engine has stopped"))?;
        loop {
            match reply_rx
                .recv()
                .map_err(|_| anyhow!("engine stopped before answering"))?
            {
                Msg::Text(t) => on_text(&t),
                Msg::Done(answer) => return answer,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::serve::parse_request;
    use serde_json::json;

    #[test]
    fn header_metadata_matches_full_import_without_profiling_tensor_data() {
        use crate::exporter::gguf_writer::GgufWriter;
        use crate::parser::gguf::{GgmlType, GgufParser};
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("m.gguf");
        let mut w = GgufWriter::new();
        w.add_string("general.architecture", "qwen35")
            .add_u32("qwen35.nextn_predict_layers", 1);
        let data: Vec<u8> = (0..4096u32)
            .flat_map(|i| (i as f32).to_le_bytes())
            .collect();
        w.add_tensor("blk.0.w", vec![64, 64], GgmlType::F32, data);
        w.write_to_file(&path).unwrap();

        let facts = header_metadata(&path).unwrap();
        let full = GgufParser::parse_from_file(&path).unwrap();
        assert_eq!(facts, full.source_gguf_metadata);
        // the header-only parse never ran the weight profiler over the tensor payload
        let light = GgufParser::parse_header_from_file(&path).unwrap();
        assert_eq!(light.tensors.len(), 1);
        assert_ne!(
            format!("{:?}", light.tensors[0].weight_profile),
            format!("{:?}", full.tensors[0].weight_profile)
        );
        // and it still works when the tensor payload is cut off entirely
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes[..bytes.len() - 16384]).unwrap();
        assert_eq!(header_metadata(&path).unwrap(), full.source_gguf_metadata);
    }

    struct Echo;
    impl Backend for Echo {
        fn name(&self) -> &str {
            "echo"
        }
        fn complete(
            &mut self,
            _p: &str,
            _m: usize,
            _t: &Think,
            ctl: &mut Ctl<'_>,
        ) -> Result<Completion> {
            (ctl.on_text)("pong");
            Ok(Completion {
                text: "pong".into(),
                completion_tokens: 1,
                ..Completion::default()
            })
        }
    }

    #[test]
    fn handles_share_one_worker_and_answer_in_order() {
        let engine = Engine::start_with(|| Ok(Box::new(Echo) as Box<dyn Backend>)).unwrap();
        let req = parse_request(
            &json!({"messages": [{"role": "user", "content": "ping"}]}),
            64,
            64,
        )
        .unwrap();
        let other = engine.clone();
        let a = engine.chat(req.clone()).unwrap();
        let b = other.chat(req).unwrap();
        assert_eq!(engine.name(), "echo");
        assert_eq!(a.parsed.content, "pong");
        assert_eq!(b.completion.completion_tokens, 1);
    }

    #[test]
    fn text_streams_before_the_answer_arrives() {
        let engine = Engine::start_with(|| Ok(Box::new(Echo) as Box<dyn Backend>)).unwrap();
        let req = parse_request(
            &json!({"messages": [{"role": "user", "content": "ping"}]}),
            64,
            64,
        )
        .unwrap();
        let mut seen = String::new();
        let a = engine
            .chat_stream(req, Arc::new(AtomicBool::new(false)), |t| seen.push_str(t))
            .unwrap();
        assert_eq!(seen, "pong");
        assert_eq!(a.parsed.content, "pong");
    }

    #[test]
    fn load_failure_is_returned_to_the_caller() {
        let err = Engine::start_with(|| Err(anyhow!("no gpu"))).err().unwrap();
        assert!(format!("{err}").contains("no gpu"));
    }
}
