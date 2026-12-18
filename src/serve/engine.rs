// SPDX-License-Identifier: AGPL-3.0-only
//! The loaded model as a shared handle. One worker thread owns the [`Backend`] (GPU state is not
//! shared across threads); the chat tab, the HTTP server and any other caller send requests
//! through a cloneable [`Engine`] and wait for the answer. Requests run one at a time.

use super::openai::OpenAiBackend;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use super::qwen35::Qwen35Backend;
use super::{split_output, Backend, ChatRequest, Completion, Ctl, Parsed, Think};
use crate::inference::qwen35::Q2Layout;
use anyhow::{anyhow, Result};
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::mpsc::{channel, Sender};
use std::sync::Arc;

/// Which engine runs the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum EngineKind {
    /// THME's own for Qwen3.5, llama.cpp for everything else.
    #[default]
    Auto,
    Native,
    Llama,
}

/// Everything needed to load a model.
#[derive(Debug, Clone, Default)]
pub struct EngineSpec {
    pub model: Option<PathBuf>,
    pub kind: EngineKind,
    /// llama.cpp's `llama-server` executable, needed for non-native architectures.
    pub llama_server: Option<PathBuf>,
    /// Front this OpenAI-compatible server instead of loading `model`.
    pub openai_upstream: Option<String>,
    pub upstream_key: Option<String>,
    pub upstream_model: Option<String>,
    pub layout: Q2Layout,
    /// Skip speculative decoding even when the model has an MTP block.
    pub no_mtp: bool,
    /// Drafts per speculative cycle (1 to 3).
    pub mtp_depth: usize,
    /// Calculus law switches (all on by default). No engine path reads them yet.
    pub calculus: crate::calculus::Options,
    /// Port for a spawned llama-server.
    pub llama_port: u16,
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
}

fn open_backend(spec: &EngineSpec) -> Result<Box<dyn Backend>> {
    if let Some(url) = &spec.openai_upstream {
        return Ok(Box::new(OpenAiBackend::connect(
            url,
            spec.upstream_key.as_deref(),
            spec.upstream_model.as_deref(),
        )?));
    }
    let model = spec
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
    let native = match spec.kind {
        EngineKind::Native => true,
        EngineKind::Llama => false,
        EngineKind::Auto => arch == "qwen35",
    };
    #[cfg(any(target_os = "windows", target_os = "linux"))]
    if native {
        return Ok(Box::new(Qwen35Backend::load(
            model,
            spec.layout,
            !spec.no_mtp,
            spec.mtp_depth,
        )?));
    }
    #[cfg(not(any(target_os = "windows", target_os = "linux")))]
    if native {
        anyhow::bail!(
            "the native Qwen3.5 engine needs CUDA (Windows or Linux); use the llama.cpp path here"
        );
    }
    let exe = spec.llama_server.as_ref().ok_or_else(|| {
        anyhow!("architecture '{arch}' runs through llama.cpp: set the llama-server path (or an OpenAI upstream)")
    })?;
    Ok(Box::new(OpenAiBackend::spawn_llama(
        exe,
        model,
        spec.llama_port,
    )?))
}

impl Engine {
    /// Loads the model on a new worker thread and returns once it is ready (or failed to load).
    pub fn start(spec: EngineSpec) -> Result<Self> {
        Self::start_with(move || open_backend(&spec))
    }

    /// Like [`Self::start`] with a caller-made backend; the closure runs on the worker thread.
    pub fn start_with<F>(make: F) -> Result<Self>
    where
        F: FnOnce() -> Result<Box<dyn Backend>> + Send + 'static,
    {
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
                while let Ok((req, cancel, reply)) = rx.recv() {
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
        })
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
