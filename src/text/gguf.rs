// SPDX-License-Identifier: AGPL-3.0-only
//! Builds a [`Tokenizer`] from the vocabulary stored inside a GGUF file, so any GGUF model works
//! without a separate `tokenizer.json`.
//!
//! Supported: byte-level BPE (`tokenizer.ggml.model = "gpt2"`: Qwen, Llama 3, GPT-2/NeoX style).
//! The pre-tokenizer split pattern comes from `tokenizer.ggml.pre`; an unknown name fails with
//! the name in the message instead of guessing, because a wrong split silently changes the ids.
//! Not yet supported: SentencePiece (`"llama"`) vocabularies.

use super::Tokenizer;
use crate::ir::model::ModelMetadataValue as V;
use anyhow::{anyhow, bail, Context, Result};
use std::collections::BTreeMap;
use tokenizers::decoders::byte_level::ByteLevel as ByteLevelDecoder;
use tokenizers::models::bpe::BPE;
use tokenizers::pre_tokenizers::byte_level::ByteLevel;
use tokenizers::pre_tokenizers::sequence::Sequence;
use tokenizers::pre_tokenizers::split::{Split, SplitPattern};
use tokenizers::{AddedToken, SplitDelimiterBehavior};

const QWEN_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const LLAMA3_SPLIT: &str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+";
const GPT2_SPLIT: &str =
    r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";

/// The split pattern for a GGUF `tokenizer.ggml.pre` name.
fn split_pattern(pre: &str) -> Result<&'static str> {
    Ok(match pre {
        "qwen2" | "qwen35" | "qwen3" | "qwen4" | "deepseek-r1-qwen" => QWEN_SPLIT,
        "llama3" | "llama-bpe" | "smaug-bpe" => LLAMA3_SPLIT,
        "gpt2" | "default" | "" | "gpt-neox" | "olmo" | "starcoder" | "refact" => GPT2_SPLIT,
        other => bail!("unsupported GGUF pre-tokenizer '{other}' (add its split pattern)"),
    })
}

fn strings(meta: &BTreeMap<String, V>, key: &str) -> Result<Vec<String>> {
    match meta.get(key) {
        Some(V::Array(items)) => items
            .iter()
            .map(|v| match v {
                V::String(s) => Ok(s.clone()),
                _ => Err(anyhow!("'{key}' holds a non-string entry")),
            })
            .collect(),
        _ => bail!("GGUF metadata has no '{key}' array"),
    }
}

impl Tokenizer {
    /// Builds the tokenizer from a GGUF file's own `tokenizer.ggml.*` metadata.
    pub fn from_gguf_metadata(meta: &BTreeMap<String, V>) -> Result<Self> {
        let kind = match meta.get("tokenizer.ggml.model") {
            Some(V::String(s)) => s.as_str(),
            _ => bail!("GGUF has no tokenizer.ggml.model"),
        };
        if kind != "gpt2" {
            bail!("GGUF tokenizer type '{kind}' is not supported yet (only byte-level BPE 'gpt2')");
        }
        let pre = match meta.get("tokenizer.ggml.pre") {
            Some(V::String(s)) => s.as_str(),
            _ => "default",
        };
        let tokens = strings(meta, "tokenizer.ggml.tokens")?;
        let merges = strings(meta, "tokenizer.ggml.merges")?;
        let vocab: tokenizers::models::bpe::Vocab = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| u32::try_from(i).map(|i| (t.clone(), i)))
            .collect::<Result<_, _>>()?;
        let pairs = merges
            .iter()
            .map(|m| {
                m.split_once(' ')
                    .map(|(a, b)| (a.to_string(), b.to_string()))
                    .ok_or_else(|| anyhow!("bad merge entry '{m}'"))
            })
            .collect::<Result<Vec<_>>>()?;
        let bpe = BPE::builder()
            .vocab_and_merges(vocab, pairs)
            .build()
            .map_err(|e| anyhow!("cannot build BPE: {e}"))?;
        let mut inner = tokenizers::Tokenizer::new(bpe);
        let split = Split::new(
            SplitPattern::Regex(split_pattern(pre)?.to_string()),
            SplitDelimiterBehavior::Isolated,
            false,
        )
        .map_err(|e| anyhow!("bad split pattern: {e}"))?;
        inner.with_pre_tokenizer(Some(Sequence::new(vec![
            split.into(),
            ByteLevel::new(false, false, false).into(),
        ])));
        inner.with_decoder(Some(ByteLevelDecoder::default()));
        // control (3) and user-defined (4) tokens are matched whole, as llama.cpp does
        if let Some(V::Array(types)) = meta.get("tokenizer.ggml.token_type") {
            let (mut control, mut user) = (Vec::new(), Vec::new());
            for (t, s) in types.iter().zip(&tokens) {
                match t {
                    V::Int32(3) | V::Uint32(3) => control.push(AddedToken::from(s.clone(), true)),
                    V::Int32(4) | V::Uint32(4) => user.push(AddedToken::from(s.clone(), false)),
                    _ => {}
                }
            }
            inner.add_special_tokens(&control);
            inner.add_tokens(&user);
        }
        Ok(Self { inner })
    }

    /// Reads the file's metadata and builds the tokenizer from it.
    pub fn from_gguf(path: &std::path::Path) -> Result<Self> {
        let model = crate::parser::ModelImporter::import(path)
            .with_context(|| format!("cannot read {}", path.display()))?;
        Self::from_gguf_metadata(&model.source_gguf_metadata)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Needs a real GGUF: set `THME_TEST_GGUF` and `THME_TEST_PROMPT_IDS` (comma separated ids
    /// from a reference run) and run with `--ignored`.
    #[test]
    #[ignore]
    fn gguf_vocab_reproduces_reference_ids() {
        let (Ok(path), Ok(ids)) = (
            std::env::var("THME_TEST_GGUF"),
            std::env::var("THME_TEST_PROMPT_IDS"),
        ) else {
            return;
        };
        let want: Vec<u32> = ids
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let tok = Tokenizer::from_gguf(std::path::Path::new(&path)).unwrap();
        let got = tok
            .encode("The capital of France is the city of", false)
            .unwrap();
        assert_eq!(got, want);
        assert_eq!(
            tok.decode(&got).unwrap(),
            "The capital of France is the city of"
        );
    }

    #[test]
    fn unknown_pre_tokenizer_is_named_in_the_error() {
        let err = split_pattern("mystery-pre").unwrap_err().to_string();
        assert!(err.contains("mystery-pre"), "{err}");
    }
}
