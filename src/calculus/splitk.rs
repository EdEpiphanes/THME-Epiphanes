// SPDX-License-Identifier: AGPL-3.0-only
//! Law VI split-K decode: attention over a key range cut into `S` partials, merged exactly.
//!
//! Each partial keeps `(max, sum_exp, weighted value vector)` in the running-max form, so the
//! log-sum-exp merge gives the same softmax as one pass over all keys. The merge is an exact
//! identity in real arithmetic; the f64 arithmetic here matches the one-pass result to about
//! 1e-15 on unit-scale data (the tests assert 1e-12).
//!
//! [`best_split`] picks `S` from caller-supplied timings. It holds no hardware numbers: the
//! paper's RTX figures are estimates and belong in a committed benchmark report, not here.
//! The CUDA kernels (`attn_split`, `attn_merge` in qwen35.cu) follow this merge; the CPU path is the reference.

use std::ops::Range;

use super::Options;
use crate::engine::error::{EngineError, EngineResult};

/// One decode head: a query, its keys and values (row-major), and the softmax scale.
#[derive(Debug, Clone, Copy)]
pub struct Head<'a> {
    pub q: &'a [f32],
    pub keys: &'a [f32],
    pub values: &'a [f32],
    /// Query and key width.
    pub d: usize,
    /// Value width.
    pub dv: usize,
    /// Multiplier on each dot product, usually `1 / sqrt(d)`.
    pub scale: f64,
}

impl Head<'_> {
    /// Number of keys, checking that the flat buffers have the declared shape.
    pub fn keys_len(&self) -> EngineResult<usize> {
        if self.d == 0 || self.dv == 0 {
            return Err(EngineError::InvalidInput(
                "head widths must be non-zero".into(),
            ));
        }
        if self.q.len() != self.d {
            return Err(EngineError::InvalidInput(format!(
                "query length {} != d {}",
                self.q.len(),
                self.d
            )));
        }
        if !self.keys.len().is_multiple_of(self.d) {
            return Err(EngineError::InvalidInput(format!(
                "key buffer {} is not a multiple of d {}",
                self.keys.len(),
                self.d
            )));
        }
        let n = self.keys.len() / self.d;
        if self.values.len() != n * self.dv {
            return Err(EngineError::InvalidInput(format!(
                "value buffer {} != {n} keys * dv {}",
                self.values.len(),
                self.dv
            )));
        }
        Ok(n)
    }
}

/// Partial softmax state for one key range: running max, sum of exp(s - max), and the
/// exp-weighted value sum. An empty range has `max = -inf`, `sum = 0`, `acc = 0`.
#[derive(Debug, Clone, PartialEq)]
pub struct Partial {
    pub max: f64,
    pub sum: f64,
    pub acc: Vec<f64>,
}

/// Computes the partial state for `keys[range]`.
pub fn partial(head: &Head<'_>, range: Range<usize>) -> EngineResult<Partial> {
    let n = head.keys_len()?;
    if range.start > range.end || range.end > n {
        return Err(EngineError::InvalidInput(format!(
            "key range {range:?} outside 0..{n}"
        )));
    }
    let mut out = Partial {
        max: f64::NEG_INFINITY,
        sum: 0.0,
        acc: vec![0.0; head.dv],
    };
    let scores: Vec<f64> = range
        .clone()
        .map(|i| {
            let k = &head.keys[i * head.d..(i + 1) * head.d];
            let dot: f64 = head
                .q
                .iter()
                .zip(k)
                .map(|(a, b)| f64::from(*a) * f64::from(*b))
                .sum();
            dot * head.scale
        })
        .collect();
    for (s, i) in scores.iter().zip(range) {
        let new_max = out.max.max(*s);
        // Rescale the running state to the new max before adding this key.
        let shift = (out.max - new_max).exp();
        let w = (*s - new_max).exp();
        out.sum = out.sum * shift + w;
        let v = &head.values[i * head.dv..(i + 1) * head.dv];
        for (a, x) in out.acc.iter_mut().zip(v) {
            *a = *a * shift + w * f64::from(*x);
        }
        out.max = new_max;
    }
    Ok(out)
}

/// Log-sum-exp merge of partial states into the attention output for the head.
pub fn merge(parts: &[Partial]) -> EngineResult<Vec<f64>> {
    let dv = parts.first().map(|p| p.acc.len()).unwrap_or(0);
    if parts.iter().any(|p| p.acc.len() != dv) {
        return Err(EngineError::InvalidInput(
            "partials disagree on value width".into(),
        ));
    }
    let global = parts
        .iter()
        .map(|p| p.max)
        .fold(f64::NEG_INFINITY, f64::max);
    if !global.is_finite() {
        return Err(EngineError::InvalidInput("attention over zero keys".into()));
    }
    let mut sum = 0.0;
    let mut acc = vec![0.0; dv];
    for p in parts {
        // An empty partial has max = -inf, so its weight is exp(-inf) = 0.
        let w = (p.max - global).exp();
        sum += w * p.sum;
        for (a, x) in acc.iter_mut().zip(&p.acc) {
            *a += w * x;
        }
    }
    Ok(acc.into_iter().map(|a| a / sum).collect())
}

/// Attention output for one head. With `split_k_decode` off, or `splits <= 1`, this is one
/// pass over all keys; otherwise the keys are cut into `splits` contiguous ranges (the last
/// ranges may be empty) and merged.
pub fn attention(opts: &Options, head: &Head<'_>, splits: usize) -> EngineResult<Vec<f64>> {
    let n = head.keys_len()?;
    if !opts.split_k_decode || splits <= 1 {
        return merge(&[partial(head, 0..n)?]);
    }
    let chunk = n.div_ceil(splits).max(1);
    let parts = (0..splits)
        .map(|i| {
            let lo = (i * chunk).min(n);
            let hi = ((i + 1) * chunk).min(n);
            partial(head, lo..hi)
        })
        .collect::<EngineResult<Vec<_>>>()?;
    merge(&parts)
}

/// Split factor `S` in `1..=max_s` minimising `t_attn(N/S) + t_merge(S)`, with
/// `t_attn(k) = t_attn_per_key * ceil(N/S)` (the largest split sets the wave) and
/// `t_merge(S) = t_merge_per_split * S`. Ties go to the smaller `S`. Costs are inputs.
pub fn best_split(n: usize, t_attn_per_key: f64, t_merge_per_split: f64, max_s: usize) -> usize {
    if n == 0 || max_s <= 1 {
        return 1;
    }
    let mut best = (f64::INFINITY, 1);
    for s in 1..=max_s.min(n) {
        let cost = t_attn_per_key * n.div_ceil(s) as f64 + t_merge_per_split * s as f64;
        if cost < best.0 {
            best = (cost, s);
        }
    }
    best.1
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic pseudo-random f32 in [-1, 1) (xorshift, no dependency).
    fn rnd(state: &mut u64) -> f32 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        ((*state >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn data(n: usize, d: usize, dv: usize, seed: u64) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut s = seed | 1;
        let q = (0..d).map(|_| rnd(&mut s)).collect();
        let k = (0..n * d).map(|_| rnd(&mut s)).collect();
        let v = (0..n * dv).map(|_| rnd(&mut s)).collect();
        (q, k, v)
    }

    /// Naive two-pass softmax attention, the oracle.
    fn oracle(h: &Head<'_>) -> Vec<f64> {
        let n = h.keys.len() / h.d;
        let s: Vec<f64> = (0..n)
            .map(|i| {
                let dot: f64 = (0..h.d)
                    .map(|j| f64::from(h.q[j]) * f64::from(h.keys[i * h.d + j]))
                    .sum();
                dot * h.scale
            })
            .collect();
        let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let z: f64 = s.iter().map(|x| (x - m).exp()).sum();
        (0..h.dv)
            .map(|c| {
                (0..n)
                    .map(|i| (s[i] - m).exp() * f64::from(h.values[i * h.dv + c]))
                    .sum::<f64>()
                    / z
            })
            .collect()
    }

    fn head<'a>(q: &'a [f32], k: &'a [f32], v: &'a [f32], d: usize, dv: usize) -> Head<'a> {
        Head {
            q,
            keys: k,
            values: v,
            d,
            dv,
            scale: 1.0 / (d as f64).sqrt(),
        }
    }

    #[test]
    fn merged_splits_equal_single_pass_and_oracle_for_awkward_shapes() {
        let on = Options::default();
        for &(n, d, dv) in &[
            (1usize, 4usize, 3usize),
            (7, 8, 5),
            (100, 16, 4),
            (97, 8, 8),
            (250, 6, 2),
        ] {
            for seed in 1..4u64 {
                let (q, k, v) = data(n, d, dv, seed * 977 + n as u64);
                let h = head(&q, &k, &v, d, dv);
                let want = oracle(&h);
                for splits in [1usize, 2, 3, 5, 7, 16, n + 3] {
                    let got = attention(&on, &h, splits).expect("attention");
                    for (a, b) in got.iter().zip(&want) {
                        assert!((a - b).abs() < 1e-12, "n={n} S={splits}: {a} vs {b}");
                    }
                }
            }
        }
    }

    #[test]
    fn empty_split_in_the_middle_is_neutral() {
        let (q, k, v) = data(10, 4, 3, 5);
        let h = head(&q, &k, &v, 4, 3);
        let a = partial(&h, 0..4).expect("a");
        let empty = partial(&h, 4..4).expect("empty");
        let b = partial(&h, 4..10).expect("b");
        assert_eq!(empty.max, f64::NEG_INFINITY);
        assert_eq!(empty.sum, 0.0);
        let merged = merge(&[a.clone(), empty, b.clone()]).expect("merge");
        let direct = merge(&[a, b]).expect("merge");
        for (x, y) in merged.iter().zip(&direct) {
            assert!((x - y).abs() < 1e-15);
        }
    }

    #[test]
    fn switch_off_is_single_pass_regardless_of_splits() {
        let (q, k, v) = data(33, 8, 4, 9);
        let h = head(&q, &k, &v, 8, 4);
        let single = attention(&Options::OFF, &h, 1).expect("single");
        let off_split = attention(&Options::OFF, &h, 6).expect("off");
        assert_eq!(single, off_split);
    }

    #[test]
    fn zero_keys_and_bad_shapes_are_errors_not_panics() {
        let (q, k, v) = data(0, 4, 2, 3);
        let h = head(&q, &k, &v, 4, 2);
        assert!(attention(&Options::default(), &h, 2).is_err());
        let bad = Head {
            q: &q[..3],
            keys: &k,
            values: &v,
            d: 4,
            dv: 2,
            scale: 1.0,
        };
        assert!(bad.keys_len().is_err());
    }

    #[test]
    fn best_split_matches_brute_force_and_extremes() {
        // Cheap merge: more splits win up to max_s. Free attention per key: one split.
        assert_eq!(best_split(1024, 1.0, 0.0, 64), 64);
        assert_eq!(best_split(1024, 1.0, 1e9, 64), 1);
        assert_eq!(best_split(0, 1.0, 1.0, 64), 1);
        assert_eq!(best_split(10, 1.0, 1.0, 0), 1);
        for &(n, ta, tm, cap) in &[
            (4096usize, 0.5, 3.0, 128usize),
            (1000, 2.0, 0.7, 40),
            (37, 1.0, 9.0, 37),
        ] {
            let mut want = (f64::INFINITY, 1);
            for s in 1..=cap.min(n) {
                let c = ta * n.div_ceil(s) as f64 + tm * s as f64;
                if c < want.0 {
                    want = (c, s);
                }
            }
            assert_eq!(best_split(n, ta, tm, cap), want.1);
        }
    }
}
