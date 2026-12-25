// SPDX-License-Identifier: AGPL-3.0-only
//! Will-it-fit check for `thme serve`: weights plus KV cache against free VRAM, and the
//! `--ctx` / `--kv-type` parsers. Pure arithmetic; the caller supplies the numbers.

use crate::ir::model::ModelMetadataValue as V;
use std::collections::BTreeMap;

/// Largest context `--ctx` accepts.
pub const MAX_CTX: usize = 1_048_576;

/// KV cache options.
#[derive(Debug, Clone, Default)]
pub struct KvSpec {
    /// `q8_0`, `q4_0` or `f16`. Empty: `q8_0`; the native engine then stores values in 4 bits, and keys
    /// too when the context does not fit.
    pub kv_type: String,
    /// Per-layer mix (`q8_0,q4_0,...`), sent as `LLAMA_KV_LAYER_TYPES`; wins over the env var.
    pub kv_layers: Option<String>,
    /// Lower `--ctx` to the largest that fits instead of only warning.
    pub ctx_auto: bool,
}

/// `--ctx` value: plain tokens or a `k`/`m` suffix (`256k` = 262144, `1m` = 1048576).
pub fn parse_ctx(s: &str) -> Result<usize, String> {
    let t = s.trim().to_ascii_lowercase();
    let (num, mul) = match t.strip_suffix('k') {
        Some(n) => (n, 1024),
        None => match t.strip_suffix('m') {
            Some(n) => (n, 1024 * 1024),
            None => (t.as_str(), 1),
        },
    };
    let n: usize = num
        .parse::<usize>()
        .ok()
        .and_then(|n| n.checked_mul(mul))
        .ok_or_else(|| format!("'{s}' is not a token count (use 16384, 256k or 1m)"))?;
    if n > MAX_CTX {
        return Err(format!("--ctx {n} is above the limit of {MAX_CTX} (1m)"));
    }
    Ok(n)
}

/// `--kv-type` value.
pub fn parse_kv_type(s: &str) -> Result<String, String> {
    match s {
        "q8_0" | "q4_0" | "f16" => Ok(s.to_string()),
        _ => Err(format!("'{s}' is not a KV type (q8_0, q4_0 or f16)")),
    }
}

/// Bytes of one value in cache type `t`, or `None` for an unknown type.
fn bytes_per_value(t: &str) -> Option<f64> {
    match t {
        "q8_0" => Some(34.0 / 32.0),
        "q4_0" => Some(18.0 / 32.0),
        "f16" => Some(2.0),
        _ => None,
    }
}

/// KV bytes for one token: K and V of every attention layer.
pub fn kv_bytes_per_token(
    n_attn_layers: usize,
    n_kv_heads: usize,
    head_dim: usize,
    kv_type: &str,
) -> Option<u64> {
    let per = bytes_per_value(kv_type)?;
    Some((2.0 * n_attn_layers as f64 * n_kv_heads as f64 * head_dim as f64 * per).ceil() as u64)
}

/// Cache of the native engine: positions, and which of its three formats (8-bit keys and values, 4-bit
/// values, both in 4 bits). `asked` 0 means `default`; `fits` holds the positions that fit the free
/// VRAM in each format. Unless `kv` names a type, values take 4 bits, which costs no measurable
/// quality, and keys too when that does not fit. A size that still does not fit is lowered, down to
/// `floor`, if it is the default or with `--ctx-auto`.
pub fn native_cache(
    asked: usize,
    (default, floor): (usize, usize),
    limit: usize,
    fits: [usize; 3],
    kv: &KvSpec,
) -> (usize, usize) {
    let want = if asked == 0 { default } else { asked }.min(limit);
    let format = match kv.kv_type.as_str() {
        "" if fits[1] >= want => 1,
        "" if fits[2] > fits[0] => 2,
        "q4_0" => 2,
        _ => 0,
    };
    if want > fits[format] && (asked == 0 || kv.ctx_auto) {
        (fits[format].clamp(floor.min(want), want), format)
    } else {
        (want, format)
    }
}

/// Result of [`fit`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fit {
    pub fits: bool,
    /// Largest context that fits in the budget (0 when even the weights do not).
    pub max_ctx: usize,
    pub needed_bytes: u64,
}

/// `headroom` is the fraction of VRAM kept free for compute buffers (0.1 = 10%).
pub fn fit(
    weights_bytes: u64,
    kv_bytes_per_token: u64,
    vram_bytes: u64,
    ctx: usize,
    headroom: f64,
) -> Fit {
    let needed_bytes = weights_bytes.saturating_add(kv_bytes_per_token.saturating_mul(ctx as u64));
    let budget = (vram_bytes as f64 * (1.0 - headroom)) as u64;
    let max_ctx = budget
        .saturating_sub(weights_bytes)
        .checked_div(kv_bytes_per_token)
        .map_or(usize::MAX, |n| n as usize);
    Fit {
        fits: needed_bytes <= budget,
        max_ctx,
        needed_bytes,
    }
}

fn num(meta: &BTreeMap<String, V>, key: &str) -> Option<usize> {
    match meta.get(key)? {
        V::Uint8(v) => Some(usize::from(*v)),
        V::Uint16(v) => Some(usize::from(*v)),
        V::Uint32(v) => usize::try_from(*v).ok(),
        V::Uint64(v) => usize::try_from(*v).ok(),
        V::Int32(v) => usize::try_from(*v).ok(),
        _ => None,
    }
}

/// KV bytes per token from GGUF header facts; `None` (Unknown) when a fact is missing.
/// Hybrid models (a `full_attention_interval` key) cache only every Nth layer.
pub fn kv_from_meta(meta: &BTreeMap<String, V>, kv_type: &str) -> Option<u64> {
    let (attn, kv_heads, head_dim) = kv_shape(meta)?;
    kv_bytes_per_token(attn, kv_heads, head_dim, kv_type)
}

/// KV layer count, KV heads and head size from GGUF header facts.
pub fn kv_shape(meta: &BTreeMap<String, V>) -> Option<(usize, usize, usize)> {
    let arch = match meta.get("general.architecture")? {
        V::String(s) => s.as_str(),
        _ => return None,
    };
    let k = |s: &str| num(meta, &format!("{arch}.{s}"));
    let layers = k("block_count")?.saturating_sub(k("nextn_predict_layers").unwrap_or(0));
    let attn = match k("full_attention_interval") {
        Some(n) if n > 0 => layers / n,
        Some(_) => return None,
        // an ssm block with no interval key: the pattern is unknown
        None if k("ssm.conv_kernel").is_some() => return None,
        None => layers,
    };
    let heads = k("attention.head_count")?;
    let kv_heads = k("attention.head_count_kv").unwrap_or(heads);
    let head_dim = k("attention.key_length").or_else(|| Some(k("embedding_length")? / heads))?;
    Some((attn, kv_heads, head_dim))
}

/// Law III KV plan for the llama.cpp path. Returns the stderr line and, only for `q4_0`, the
/// per-layer list. Nothing when the switch is off, the user chose layers, or the shape is unknown.
/// shortcut: layers share one placeholder sensitivity (the measured sweep was flat), so the plan
/// is uniform at 4 bits; swap in measured per-layer modes when THME-3192 produces them.
pub fn calculus_kv_plan(
    opts: &crate::calculus::Options,
    n_layers: Option<usize>,
    kv_type: &str,
    user_layers: bool,
) -> (Option<String>, Option<String>) {
    let Some(n) = n_layers.filter(|&n| n > 0 && opts.kv_waterfill && !user_layers) else {
        return (None, None);
    };
    if kv_type != "q4_0" {
        return (
            Some(format!("calculus: kv plan skipped (kv-type {kv_type})")),
            None,
        );
    }
    let modes = vec![
        crate::calculus::waterfill::Mode {
            psi: 1.0,
            rho: 1.0,
            sigma2: 1.0
        };
        n
    ];
    let menu = [4u8, 8];
    let Ok(plan) = crate::calculus::waterfill::plan(&modes, 1.0, 1.0, 4 * n as u64, &menu) else {
        return (
            Some("calculus: kv plan failed, using --kv-type".into()),
            None,
        );
    };
    let names: Vec<&str> = plan
        .bits
        .iter()
        .map(|&b| if b >= 8 { "q8_0" } else { "q4_0" })
        .collect();
    let q8 = names.iter().filter(|&&t| t == "q8_0").count();
    (
        Some(format!(
            "calculus: kv plan {n} layers, {q8} q8_0, {} q4_0",
            n - q8
        )),
        Some(names.join(",")),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ctx_suffixes_and_limit() {
        assert_eq!(parse_ctx("16384"), Ok(16384));
        assert_eq!(parse_ctx("256k"), Ok(262_144));
        assert_eq!(parse_ctx("1M"), Ok(1_048_576));
        assert!(parse_ctx("2m").unwrap_err().contains("limit"));
        assert!(parse_ctx("abc").is_err());
    }

    #[test]
    fn kv_type_values() {
        assert!(parse_kv_type("q4_0").is_ok());
        assert!(parse_kv_type("q5_0").is_err());
    }

    #[test]
    fn bytes_per_token_known_numbers() {
        // 8 attention layers, 2 KV heads, head 256: 2*8*2*256 = 8192 values per token
        assert_eq!(kv_bytes_per_token(8, 2, 256, "f16"), Some(16384));
        assert_eq!(kv_bytes_per_token(8, 2, 256, "q8_0"), Some(8704));
        assert_eq!(kv_bytes_per_token(8, 2, 256, "q4_0"), Some(4608));
        assert_eq!(kv_bytes_per_token(8, 2, 256, "x"), None);
    }

    #[test]
    fn native_cache_sizes() {
        let pick = |asked, fits, kv: &str, ctx_auto| {
            let kv = KvSpec {
                kv_type: kv.into(),
                ctx_auto,
                ..KvSpec::default()
            };
            native_cache(asked, (16_384, 4096), 262_144, fits, &kv)
        };
        let roomy = [300_000, 400_000, 600_000];
        let tight = [9000, 12_000, 17_000];
        assert_eq!(pick(0, roomy, "", false), (16_384, 1));
        assert_eq!(pick(0, roomy, "q8_0", false), (16_384, 0));
        // a smaller format before a shorter context, and a shorter context only for the default or
        // on request
        assert_eq!(pick(10_000, tight, "", false), (10_000, 1));
        assert_eq!(pick(0, tight, "", false), (16_384, 2));
        assert_eq!(pick(32_768, tight, "", false), (32_768, 2));
        assert_eq!(pick(32_768, tight, "", true), (17_000, 2));
        // a named type stays
        assert_eq!(pick(0, tight, "q8_0", false), (9000, 0));
        assert_eq!(pick(0, roomy, "q4_0", false), (16_384, 2));
        assert_eq!(pick(0, [0; 3], "", false), (4096, 0));
        assert_eq!(pick(2048, [0; 3], "", true), (2048, 0));
        assert_eq!(pick(1_000_000, roomy, "", false), (262_144, 1));
        // no 4-bit formats for this head size
        assert_eq!(pick(0, [9000, 0, 0], "", false), (9000, 0));
    }

    #[test]
    fn fit_budget() {
        // 10 GB card, 10% headroom -> 9e9 budget; 4e9 weights; 1e4 B/token -> 5e5 tokens
        let f = fit(4_000_000_000, 10_000, 10_000_000_000, 262_144, 0.1);
        assert!(f.fits);
        assert_eq!(f.max_ctx, 500_000);
        assert_eq!(f.needed_bytes, 4_000_000_000 + 2_621_440_000);
        let f = fit(4_000_000_000, 10_000, 10_000_000_000, 600_000, 0.1);
        assert!(!f.fits);
        assert_eq!(
            fit(9_500_000_000, 10_000, 10_000_000_000, 1, 0.1).max_ctx,
            0
        );
    }

    #[test]
    fn hybrid_counts_only_attention_layers() {
        let mut m = BTreeMap::new();
        m.insert("general.architecture".into(), V::String("qwen35".into()));
        for (k, v) in [
            ("block_count", 32u32),
            ("full_attention_interval", 4),
            ("attention.head_count", 16),
            ("attention.head_count_kv", 2),
            ("attention.key_length", 256),
        ] {
            m.insert(format!("qwen35.{k}"), V::Uint32(v));
        }
        assert_eq!(
            kv_from_meta(&m, "q8_0"),
            kv_bytes_per_token(8, 2, 256, "q8_0")
        );
        m.remove("qwen35.full_attention_interval");
        m.insert("qwen35.ssm.conv_kernel".into(), V::Uint32(4));
        assert_eq!(kv_from_meta(&m, "q8_0"), None);
    }

    #[test]
    fn calculus_plan_rules() {
        let on = crate::calculus::Options::default();
        let off = crate::calculus::Options::OFF;
        let (l, p) = calculus_kv_plan(&on, Some(4), "q4_0", false);
        assert_eq!(p.as_deref(), Some("q4_0,q4_0,q4_0,q4_0"));
        assert!(l.is_some_and(|l| l.starts_with("calculus: kv plan 4 layers")));
        let (l, p) = calculus_kv_plan(&on, Some(4), "q8_0", false);
        assert_eq!(
            l.as_deref(),
            Some("calculus: kv plan skipped (kv-type q8_0)")
        );
        assert!(p.is_none());
        assert_eq!(calculus_kv_plan(&off, Some(4), "q4_0", false), (None, None));
        assert_eq!(calculus_kv_plan(&on, Some(4), "q4_0", true), (None, None));
        assert_eq!(calculus_kv_plan(&on, None, "q4_0", false), (None, None));
    }
}
