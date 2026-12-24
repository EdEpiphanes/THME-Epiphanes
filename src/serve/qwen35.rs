// SPDX-License-Identifier: AGPL-3.0-only
//! `thme serve` backend for Qwen3.5 GGUFs (Bonsai) on the CUDA decode path. Greedy, stateless:
//! every call resets the model and prefills the whole rendered prompt.

use super::{Backend, Completion, Ctl, Think};
use crate::inference::qwen35::gpu::Qwen35Gpu;
use crate::inference::qwen35::Q2Layout;
use crate::inference::qwen35::Qwen35Model;
use crate::text::Tokenizer;
use anyhow::{anyhow, Result};
use std::path::Path;
use std::time::Instant;

pub struct Qwen35Backend {
    gpu: Qwen35Gpu,
    tok: Tokenizer,
    end: u32,
    think_end: Option<u32>,
    name: String,
    /// Token ids the GPU snapshot was taken after (the prompt up to where the assistant starts).
    snap_ids: Vec<u32>,
}

impl Qwen35Backend {
    /// `mtp` turns on speculative decoding when the model file carries an MTP block; `depth` is the
    /// number of drafts per cycle, `ctx` the positions the KV cache holds.
    pub fn load(
        path: &Path,
        layout: Q2Layout,
        mtp: bool,
        depth: usize,
        ctx: usize,
        calculus: &crate::calculus::Options,
    ) -> Result<Self> {
        let tok = Tokenizer::from_gguf(path)?;
        let end = tok
            .token_id("<|im_end|>")
            .ok_or_else(|| anyhow!("tokenizer has no <|im_end|>"))?;
        let model = Qwen35Model::load(path)?;
        let mut gpu = Qwen35Gpu::with_ctx(&model, layout, ctx)?;
        gpu.set_split_k(native_split_k(calculus));
        gpu.use_mtp(mtp);
        gpu.set_mtp_depth(depth)?;
        Ok(Self {
            gpu,
            think_end: tok.token_id("</think>"),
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

/// Sends the text decoded since the last call, holding back a trailing half-decoded character.
fn emit(text: &str, sent: &mut usize, ctl: &mut Ctl<'_>) {
    let end = text.len() - if text.ends_with('\u{FFFD}') { 3 } else { 0 };
    if let Some(piece) = text.get(*sent..end).filter(|p| !p.is_empty()) {
        (ctl.on_text)(piece);
        *sent = end;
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

    fn complete(
        &mut self,
        prompt: &str,
        max_tokens: usize,
        think: &Think,
        ctl: &mut Ctl<'_>,
    ) -> Result<Completion> {
        let ids = self.tok.encode(prompt, false)?;
        // Successive chat requests share everything before the assistant's turn, so the state
        // there is snapshotted and reused; anything else starts from scratch.
        const ASSISTANT: &str = "<|im_start|>assistant\n";
        let head = prompt
            .rfind(ASSISTANT)
            .map(|i| i + ASSISTANT.len())
            .and_then(|n| self.tok.encode(&prompt[..n], false).ok())
            .filter(|h| h.len() < ids.len() && ids.starts_with(h))
            .unwrap_or_default();
        let t0 = Instant::now();
        let start = if !self.snap_ids.is_empty()
            && self.snap_ids.len() < ids.len()
            && ids.starts_with(&self.snap_ids)
        {
            self.gpu.restore()?;
            self.snap_ids.len()
        } else {
            self.snap_ids.clear();
            self.gpu.reset()?;
            0
        };
        let mut at = start;
        if head.len() > start {
            self.gpu.prefill(&ids[start..head.len()])?;
            self.gpu.snapshot()?;
            self.snap_ids = head.clone();
            at = head.len();
        }
        self.gpu.prefill(&ids[at..])?;
        let mut next = self.gpu.greedy_token()?;
        let mut c = Completion {
            prompt_tokens: ids.len(),
            cached_tokens: start,
            prefill_ms: t0.elapsed().as_secs_f64() * 1e3,
            ..Completion::default()
        };
        let (mut out, mut n) = (Vec::new(), 0_usize);
        let (mut in_think, budget) = match think {
            Think::Off => (false, 0),
            Think::Budget(b) => (true, *b),
        };
        let t1 = Instant::now();
        let mut think_done: Option<Instant> = None;
        let mut sent = 0_usize;
        'decode: while next != self.end && n < max_tokens && !ctl.cancelled() {
            // speculative cycles only outside thinking, where budget forcing never interleaves
            if !in_think && self.gpu.spec_ready() {
                let fed = self.gpu.spec_step(next)?;
                for (i, &t) in fed.iter().enumerate() {
                    if (i > 0 && t == self.end) || n >= max_tokens {
                        next = t;
                        break 'decode;
                    }
                    out.push(t);
                    n += 1;
                }
                next = self.gpu.greedy_token()?;
                let text = self.tok.decode(&out)?;
                emit(&text, &mut sent, ctl);
                if text.trim_end().ends_with("</tool_call>") {
                    break;
                }
                continue;
            }
            out.push(next);
            n += 1;
            self.gpu.step(None)?;
            if in_think {
                c.think_tokens += 1;
                if Some(next) == self.think_end {
                    in_think = false;
                    think_done = Some(Instant::now());
                } else if c.think_tokens >= budget {
                    // budget forcing: close the think block ourselves so the answer starts now
                    in_think = false;
                    let forced = self.tok.encode("\n</think>\n\n", false)?;
                    for &t in &forced {
                        self.gpu.step(Some(t))?;
                    }
                    out.extend(forced);
                    think_done = Some(Instant::now());
                }
            }
            next = self.gpu.greedy_token()?;
            let text = self.tok.decode(&out)?;
            emit(&text, &mut sent, ctl);
            if !in_think && text.trim_end().ends_with("</tool_call>") {
                break;
            }
        }
        c.hit_limit = next != self.end && n >= max_tokens;
        c.completion_tokens = n;
        c.text = self.tok.decode(&out)?;
        if let Some(rest) = c.text.get(sent..).filter(|r| !r.is_empty()) {
            (ctl.on_text)(rest);
        }
        let done = Instant::now();
        let think_at = think_done.unwrap_or(if in_think { done } else { t1 });
        c.think_ms = (think_at - t1).as_secs_f64() * 1e3;
        c.decode_ms = (done - think_at).as_secs_f64() * 1e3;
        Ok(c)
    }
}

#[cfg(test)]
mod tests {
    use crate::calculus::Options;

    #[test]
    fn split_k_follows_the_calculus_switch() {
        assert!(super::native_split_k(&Options::default()));
        assert!(!super::native_split_k(&Options::OFF));
    }
}
