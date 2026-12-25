// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve` backend for Qwen3.5 GGUFs (Bonsai) on the CUDA decode path. Greedy unless a request
//! names a temperature. Successive requests reuse the state up to the assistant's turn.

use super::{Backend, ChatRequest, Completion, Ctl, Think};
use crate::inference::qwen35::gpu::{Qwen35Gpu, Room};
use crate::inference::qwen35::Q2Layout;
use crate::inference::qwen35::Qwen35Model;
use crate::inference::sampler::SamplerConfig;
use crate::text::Tokenizer;
use anyhow::{anyhow, Result};
use serde_json::Value;
use std::hash::{BuildHasher, Hasher};
use std::path::Path;
use std::time::Instant;

pub struct Qwen35Backend {
    gpu: Qwen35Gpu,
    tok: Tokenizer,
    end: u32,
    think_end: Option<u32>,
    /// The filters the model file recommends, for sampled requests that name none.
    filters: SamplerConfig,
    name: String,
    /// Token ids the GPU snapshot was taken after (the prompt up to where the assistant starts).
    snap_ids: Vec<u32>,
}

impl Qwen35Backend {
    /// `mtp` turns on speculative decoding when the model file carries an MTP block; `depth` is the
    /// number of drafts per cycle, `cache` sizes the KV cache ([`Qwen35Gpu::with_cache`]).
    pub fn load(
        path: &Path,
        layout: Q2Layout,
        mtp: bool,
        depth: usize,
        cache: impl FnOnce(Room) -> (usize, [usize; 2]),
        calculus: &crate::calculus::Options,
    ) -> Result<Self> {
        let tok = Tokenizer::from_gguf(path)?;
        let end = tok
            .token_id("<|im_end|>")
            .ok_or_else(|| anyhow!("tokenizer has no <|im_end|>"))?;
        let model = Qwen35Model::load(path)?;
        let mut gpu = Qwen35Gpu::with_cache(&model, layout, cache)?;
        gpu.set_split_k(native_split_k(calculus));
        gpu.use_mtp(mtp);
        gpu.set_mtp_depth(depth)?;
        Ok(Self {
            gpu,
            think_end: tok.token_id("</think>"),
            filters: model.filters,
            snap_ids: Vec::new(),
            end,
            name: path
                .file_stem()
                .map_or_else(|| "qwen35".into(), |s| s.to_string_lossy().into_owned()),
            tok,
        })
    }
}

/// Native-engine option driven by the calculus switch: Law VI split-K decode.
fn native_split_k(c: &crate::calculus::Options) -> bool {
    c.split_k_decode
}

/// How a request wants its tokens chosen: greedy unless it names a temperature above 0. Filters it
/// leaves out come from `model`; without a `seed` every reply is a new draw.
fn sampling(body: &Value, model: &SamplerConfig) -> SamplerConfig {
    let num = |key: &str| body.get(key).and_then(Value::as_f64).map(|v| v as f32);
    let Some(temperature) = num("temperature").filter(|t| *t > 0.0) else {
        return SamplerConfig::default();
    };
    let whole = |key: &str| body.get(key).and_then(Value::as_i64);
    SamplerConfig {
        temperature,
        top_k: whole("top_k").map_or(model.top_k, |k| usize::try_from(k).unwrap_or(0)),
        top_p: num("top_p").map_or(model.top_p, |p| p.clamp(0.0, 1.0)),
        min_p: num("min_p").map_or(model.min_p, |p| p.clamp(0.0, 1.0)),
        seed: whole("seed").map_or_else(
            || std::hash::RandomState::new().build_hasher().finish(),
            |s| s as u64,
        ),
        ..SamplerConfig::default()
    }
}

/// What the decode loop does after a token.
#[derive(Debug, PartialEq, Eq)]
enum After {
    Go,
    /// The think budget is used up: close the think block.
    CloseThink,
    /// A tool call is complete.
    Stop,
}

/// A reply as it grows. It takes one token at a time, so the text, the think budget and the end come
/// out the same whether the engine feeds tokens alone or several per cycle.
struct Reply {
    decoder: tokenizers::DecodeStream,
    think_end: Option<u32>,
    text: String,
    /// Bytes of `text` the caller has seen.
    sent: usize,
    tokens: usize,
    think_tokens: usize,
    /// Tokens the open think block may still take; `None` outside it.
    think_left: Option<usize>,
}

impl Reply {
    fn new(tok: &Tokenizer, think_end: Option<u32>, think: &Think) -> Self {
        Reply {
            decoder: tok.stream(),
            think_end,
            text: String::new(),
            sent: 0,
            tokens: 0,
            think_tokens: 0,
            think_left: match think {
                Think::Off => None,
                Think::Budget(b) => Some((*b).max(1)),
            },
        }
    }

    /// Most tokens the next cycle may feed without passing `max_tokens` or the think budget.
    fn room(&self, max_tokens: usize) -> usize {
        max_tokens
            .saturating_sub(self.tokens)
            .min(self.think_left.unwrap_or(usize::MAX))
    }

    /// Adds the text of `t`.
    fn say(&mut self, t: u32) -> Result<()> {
        let piece = self.decoder.step(&[t]);
        if let Some(piece) = piece.map_err(|e| anyhow!("cannot decode token {t}: {e}"))? {
            self.text.push_str(&piece);
        }
        Ok(())
    }

    /// Adds a token the model fed.
    fn push(&mut self, t: u32) -> Result<After> {
        self.tokens += 1;
        self.say(t)?;
        if let Some(left) = self.think_left {
            self.think_tokens += 1;
            self.think_left = None;
            if Some(t) == self.think_end {
                return Ok(After::Go);
            }
            if left <= 1 {
                return Ok(After::CloseThink);
            }
            self.think_left = Some(left - 1);
        } else if self.text.trim_end().ends_with("</tool_call>") {
            return Ok(After::Stop);
        }
        Ok(After::Go)
    }

    /// Hands the caller the text it has not seen.
    fn send(&mut self, ctl: &mut Ctl<'_>) {
        if let Some(piece) = self.text.get(self.sent..).filter(|p| !p.is_empty()) {
            (ctl.on_text)(piece);
            self.sent = self.text.len();
        }
    }
}

impl Backend for Qwen35Backend {
    fn name(&self) -> &str {
        &self.name
    }

    /// The CUDA path holds the positions it was opened with; saying so lets the built-in memory
    /// compact the conversation before it hits that wall.
    fn context_tokens(&self) -> usize {
        self.gpu.max_ctx()
    }

    fn chat(&mut self, req: &ChatRequest, ctl: &mut Ctl<'_>) -> Result<Completion> {
        let prompt = self.render(req)?;
        self.gpu.set_sampling(&sampling(&req.raw, &self.filters))?;
        self.complete(&prompt, req.max_tokens, &req.think, ctl)
    }

    fn complete(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        think: &Think,
        ctl: &mut Ctl<'_>,
    ) -> Result<Completion> {
        let Self {
            gpu,
            tok,
            end,
            think_end,
            snap_ids,
            ..
        } = self;
        let ids = tok.encode(prompt, false)?;
        // Successive chat requests share everything before the assistant's turn, so the state
        // there is snapshotted and reused; anything else starts from scratch.
        const ASSISTANT: &str = "<|im_start|>assistant\n";
        let head = prompt
            .rfind(ASSISTANT)
            .map(|i| i + ASSISTANT.len())
            .and_then(|n| tok.encode(&prompt[..n], false).ok())
            .filter(|h| h.len() < ids.len() && ids.starts_with(h))
            .unwrap_or_default();
        let t0 = Instant::now();
        let start =
            if !snap_ids.is_empty() && snap_ids.len() < ids.len() && ids.starts_with(snap_ids) {
                gpu.restore()?;
                snap_ids.len()
            } else {
                snap_ids.clear();
                gpu.reset()?;
                0
            };
        let mut at = start;
        if head.len() > start {
            gpu.prefill(&ids[start..head.len()])?;
            gpu.snapshot()?;
            at = head.len();
            *snap_ids = head;
        }
        gpu.prefill(&ids[at..])?;
        let mut next = gpu.next_token()?;
        let mut c = Completion {
            prompt_tokens: ids.len(),
            cached_tokens: start,
            prefill_ms: t0.elapsed().as_secs_f64() * 1e3,
            ..Completion::default()
        };
        let mut r = Reply::new(tok, *think_end, think);
        let t1 = Instant::now();
        let mut think_done = None;
        'reply: while next != *end && r.tokens < max_tokens && !ctl.cancelled() {
            let mut fed = vec![next];
            // The last token before a limit is not fed, as nothing the model says after it is wanted.
            // Its own `</think>` is: the answer follows, also when it takes the last of the budget.
            let ahead = r.room(max_tokens) - usize::from(Some(next) != *think_end);
            if ahead > 0 {
                if gpu.spec_ready() {
                    fed = gpu.spec_step(next, ahead)?;
                } else {
                    gpu.step(None)?;
                }
                next = gpu.next_token()?;
            }
            let thinking = r.think_left.is_some();
            for t in fed {
                if t == *end {
                    next = t;
                    break 'reply;
                }
                match r.push(t)? {
                    After::Go => {}
                    After::CloseThink => {
                        // the budget is spent: close the block ourselves so the answer starts now
                        let forced = tok.encode("\n</think>\n\n", false)?;
                        gpu.prefill(&[&[t], &forced[..]].concat())?;
                        next = gpu.next_token()?;
                        for t in forced {
                            r.say(t)?;
                        }
                    }
                    After::Stop => break 'reply,
                }
            }
            if thinking && r.think_left.is_none() {
                think_done = Some(Instant::now());
            }
            r.send(ctl);
        }
        r.send(ctl);
        let done = Instant::now();
        let think_at = think_done.unwrap_or(if r.think_left.is_some() { done } else { t1 });
        c.think_ms = (think_at - t1).as_secs_f64() * 1e3;
        c.decode_ms = (done - think_at).as_secs_f64() * 1e3;
        c.hit_limit = next != *end && r.tokens >= max_tokens;
        c.completion_tokens = r.tokens;
        c.think_tokens = r.think_tokens;
        c.text = r.text;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calculus::Options;
    use crate::ir::model::ModelMetadataValue as V;
    use serde_json::json;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn split_k_follows_the_calculus_switch() {
        assert!(native_split_k(&Options::default()));
        assert!(!native_split_k(&Options::OFF));
    }

    const FILTERS: SamplerConfig = SamplerConfig {
        temperature: 0.0,
        top_k: 20,
        top_p: 0.95,
        min_p: 0.05,
        min_keep: 1,
        mirostat: crate::inference::sampler::MirostatMode::Disabled,
        tau: 5.0,
        eta: 0.1,
        mirostat_m: 100,
        seed: 0,
    };

    #[test]
    fn replies_are_greedy_until_a_request_names_a_temperature() {
        for body in [
            json!({}),
            json!({"temperature": 0, "top_p": 0.5, "seed": 3}),
            json!({"temperature": null}),
        ] {
            assert_eq!(sampling(&body, &FILTERS), SamplerConfig::default());
        }
        let c = sampling(&json!({"temperature": 0.7, "seed": 9}), &FILTERS);
        let want = SamplerConfig {
            temperature: 0.7,
            seed: 9,
            ..FILTERS
        };
        assert_eq!(c, want);
        let body = json!({"temperature": 1.5, "top_k": -1, "top_p": 7, "min_p": 0, "seed": -2});
        let c = sampling(&body, &FILTERS);
        assert_eq!((c.top_k, c.top_p, c.min_p), (0, 1.0, 0.0));
        assert_eq!(c.seed, u64::MAX - 1);
        c.validate().unwrap();
        // without a seed two replies are two draws
        let free = json!({"temperature": 1});
        assert_ne!(
            sampling(&free, &FILTERS).seed,
            sampling(&free, &FILTERS).seed
        );
    }

    /// Byte-level tokens: 0 `a`, 1 and 2 the two bytes of `é`, 3 `</think>`, 4 `</tool_call>`.
    fn tokenizer() -> Tokenizer {
        let text = |s: &[&str]| V::Array(s.iter().map(|t| V::String((*t).into())).collect());
        let kinds = [1, 1, 1, 4, 4].map(V::Int32).to_vec();
        let meta = [
            ("tokenizer.ggml.model", V::String("gpt2".into())),
            ("tokenizer.ggml.pre", V::String("qwen35".into())),
            (
                "tokenizer.ggml.tokens",
                text(&["a", "Ã", "©", "</think>", "</tool_call>"]),
            ),
            ("tokenizer.ggml.merges", text(&[])),
            ("tokenizer.ggml.token_type", V::Array(kinds)),
        ];
        Tokenizer::from_gguf_metadata(&meta.map(|(k, v)| (k.to_string(), v)).into()).unwrap()
    }

    #[test]
    fn the_think_budget_is_closed_on_its_last_token_and_never_passed() {
        let mut r = Reply::new(&tokenizer(), Some(3), &Think::Budget(3));
        assert_eq!((r.room(100), r.room(2)), (3, 2));
        assert_eq!(r.push(0).unwrap(), After::Go);
        // a tool call inside the thoughts is not one
        assert_eq!(r.push(4).unwrap(), After::Go);
        assert_eq!(r.room(100), 1);
        assert_eq!(r.push(0).unwrap(), After::CloseThink);
        assert_eq!((r.think_tokens, r.think_left), (3, None));
        assert_eq!(r.room(100), 97);
        assert_eq!(r.push(4).unwrap(), After::Stop);
        assert_eq!((r.tokens, r.think_tokens), (4, 3));
    }

    #[test]
    fn a_model_that_stops_thinking_by_itself_is_not_closed_again() {
        // `</think>` on the last token of the budget: still the model's own end
        for early in [false, true] {
            let think = Think::Budget(if early { 9 } else { 2 });
            let mut r = Reply::new(&tokenizer(), Some(3), &think);
            assert_eq!(r.push(0).unwrap(), After::Go);
            assert_eq!(r.push(3).unwrap(), After::Go);
            assert_eq!((r.think_tokens, r.think_left), (2, None));
            assert_eq!(r.push(0).unwrap(), After::Go);
            assert_eq!(r.text, "a</think>a");
        }
    }

    #[test]
    fn half_a_character_waits_for_the_rest() {
        let (cancel, mut seen) = (AtomicBool::new(false), Vec::new());
        let mut r = Reply::new(&tokenizer(), None, &Think::Off);
        for t in [0, 1, 2, 0] {
            r.push(t).unwrap();
            let mut keep = |s: &str| seen.push(s.to_string());
            r.send(&mut Ctl {
                cancel: &cancel,
                on_text: &mut keep,
            });
        }
        assert_eq!(seen, ["a", "é", "a"]);
        assert_eq!(r.text, "aéa");
    }

    /// Drafts never change a reply, wherever the think budget and the token limit fall.
    #[test]
    fn limits_and_drafts_only_change_where_a_reply_ends() -> Result<()> {
        let Some(path) = crate::inference::qwen35::gpu::tests::real_model() else {
            return Ok(());
        };
        let laws = Options::default();
        let mut b =
            Qwen35Backend::load(&path, Q2Layout::Ternary, true, 3, |_| (4096, [8, 8]), &laws)?;
        let mut ask = |drafts, temperature: f32, budget, max_tokens| -> Result<Completion> {
            b.gpu.use_mtp(drafts);
            let req = ChatRequest {
                messages: vec![super::super::Message {
                    role: "user".into(),
                    content: "A farmer has 17 sheep and sells all but 9. How many are left?".into(),
                    tool_calls: Vec::new(),
                }],
                tools: Vec::new(),
                max_tokens,
                think: Think::Budget(budget),
                stream: false,
                raw: json!({"temperature": temperature, "seed": 5}),
            };
            let cancel = AtomicBool::new(false);
            let on_text = &mut |_: &str| {};
            let c = b.chat(
                &req,
                &mut Ctl {
                    cancel: &cancel,
                    on_text,
                },
            )?;
            assert!(c.think_tokens <= budget && c.completion_tokens <= max_tokens);
            Ok(c)
        };
        for temperature in [0.0, 1.0] {
            let whole = ask(true, temperature, 1500, 2000)?;
            let own = whole.think_tokens;
            assert!(own < 1500 && !whole.hit_limit, "{own} tokens of thoughts");
            // the budget runs out on the model's own `</think>`
            for drafts in [true, false] {
                let c = ask(drafts, temperature, own, 2000)?;
                assert_eq!((c.think_tokens, &c.text), (own, &whole.text));
            }
            let end = whole.completion_tokens;
            for (budget, max) in [(own - 1, 2000), (30, 60), (30, 30), (30, 31), (1500, end)] {
                let plain = ask(false, temperature, budget, max)?;
                let drafted = ask(true, temperature, budget, max)?;
                assert_eq!(plain.text, drafted.text, "budget {budget}, limit {max}");
                assert_eq!(plain.completion_tokens, drafted.completion_tokens);
                assert_eq!(plain.think_tokens, budget.min(own));
            }
        }
        Ok(())
    }
}
