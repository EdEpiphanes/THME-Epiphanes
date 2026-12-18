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
        // The standard tokenizer.json structure, loaded by the crate's own reader: the same
        // route a model folder takes, so both paths build the tokenizer the same way.
        let vocab: serde_json::Map<String, serde_json::Value> = tokens
            .iter()
            .enumerate()
            .map(|(i, t)| (t.clone(), serde_json::json!(i)))
            .collect();
        let merges = merges
            .iter()
            .map(|m| {
                m.split_once(' ')
                    .map(|(a, b)| serde_json::json!([a, b]))
                    .ok_or_else(|| anyhow!("bad merge entry '{m}'"))
            })
            .collect::<Result<Vec<_>>>()?;
        // control (3) and user-defined (4) tokens are matched whole, as llama.cpp does
        let mut added = Vec::new();
        if let Some(V::Array(types)) = meta.get("tokenizer.ggml.token_type") {
            for (i, (t, s)) in types.iter().zip(&tokens).enumerate() {
                let special = match t {
                    V::Int32(3) | V::Uint32(3) => true,
                    V::Int32(4) | V::Uint32(4) => false,
                    _ => continue,
                };
                added.push(serde_json::json!({
                    "id": i, "content": s, "single_word": false, "lstrip": false,
                    "rstrip": false, "normalized": false, "special": special
                }));
            }
        }
        let json = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
                {"type": "Split", "pattern": {"Regex": split_pattern(pre)?},
                 "behavior": "Isolated", "invert": false},
                {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                 "use_regex": false}
            ]},
            "post_processor": null,
            "decoder": {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": false,
                        "use_regex": false},
            "model": {"type": "BPE", "dropout": null, "unk_token": null,
                      "continuing_subword_prefix": null, "end_of_word_suffix": null,
                      "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                      "vocab": vocab, "merges": merges}
        });
        let mut json = json;
        tokenizers::canonicalize_value(&mut json).map_err(|e| anyhow!("cannot build BPE: {e}"))?;
        let inner = tokenizers::from_json(&json.to_string())
            .map_err(|e| anyhow!("cannot build BPE: {e}"))?;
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

    /// Parity and speed check for a `tokenizers` upgrade: encodes a fixed mixed-script corpus and
    /// prints a digest of every id plus the time taken. Same digest before and after = same ids.
    /// Needs `THME_TEST_GGUF`; run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn gguf_encode_digest() {
        let Ok(path) = std::env::var("THME_TEST_GGUF") else {
            return;
        };
        let tok = Tokenizer::from_gguf(std::path::Path::new(&path)).unwrap();
        let parts = [
            "The capital of France is Paris, and 3.14159 is roughly pi.",
            "fn main() { let x: Vec<u32> = (0..10).collect(); println!(\"{x:?}\"); }",
            "مرحبا بالعالم، هذا اختبار للترميز",
            "你好，世界！这是一个分词测试。",
            "Привет, мир! Ünïcödé façade naïve café",
            "Emoji 😀🚀 and tabs\tand   spaces\n\nnew lines  ",
            "x = 1234567890; y = 0.000123; z = -42",
        ];
        let text = parts.join("\n").repeat(400);
        let start = std::time::Instant::now();
        let mut digest: u64 = 0xcbf2_9ce4_8422_2325;
        let mut count = 0usize;
        for _ in 0..5 {
            let ids = tok.encode(&text, false).unwrap();
            count = ids.len();
            for id in ids {
                digest = (digest ^ u64::from(id)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        println!(
            "DIGEST {digest:016x} tokens {count} chars {} ms {}",
            text.chars().count(),
            start.elapsed().as_millis()
        );
    }

    #[test]
    fn unknown_pre_tokenizer_is_named_in_the_error() {
        let err = split_pattern("mystery-pre").unwrap_err().to_string();
        assert!(err.contains("mystery-pre"), "{err}");
    }
}
