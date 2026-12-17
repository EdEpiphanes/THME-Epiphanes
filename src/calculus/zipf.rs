// SPDX-License-Identifier: AGPL-3.0-only
//! Law VI Zipf-rank embedding split: hot head rows at f32, cold tail rows at FP8 E4M3.
//!
//! Tokens are ranked by frequency (ties keep the lower id). The top `hot_rows` ranks stay
//! at full f32 and round-trip exactly. Every other row is stored as FP8 E4M3 codes with one
//! f32 scale per row (`scale = absmax / 448`), so a cold element is off by at most
//! `scale * error_bound(x / scale)`, the minifloat half-ulp bound.
//!
//! [`storage_bytes`] reports the before and after size for a vocab; it does not assert the
//! paper's ratio. The rank map (`slot`) is a runtime lookup table and is not counted, as the
//! export would store rows in rank order.
//! shortcut: CPU reference only; no mmap or GPU placement of the split table yet.

use crate::engine::error::{EngineError, EngineResult};
use crate::engine::minifloat::FP8_E4M3;

/// Frequency-ranked embedding table with a hot f32 head and a cold FP8 tail.
#[derive(Debug, Clone, PartialEq)]
pub struct ZipfSplit {
    dim: usize,
    hot_rows: usize,
    /// Rank of each token id (`0` is the most frequent).
    slot: Vec<usize>,
    /// Hot rows in rank order, `hot_rows * dim` f32 values.
    hot: Vec<f32>,
    /// Cold rows in rank order after the head, one FP8 code per element.
    cold: Vec<u8>,
    /// One scale per cold row.
    cold_scale: Vec<f32>,
}

/// Largest finite FP8 E4M3 magnitude; a cold row is scaled to fit under it.
const E4M3_MAX: f32 = 448.0;

impl ZipfSplit {
    /// Splits a row-major `vocab x dim` table. `freq[t]` is the frequency of token `t`.
    pub fn build(table: &[f32], dim: usize, freq: &[u64], hot_rows: usize) -> EngineResult<Self> {
        if dim == 0 {
            return Err(EngineError::InvalidInput(
                "embedding dim must be non-zero".into(),
            ));
        }
        let vocab = freq.len();
        if table.len() != vocab * dim {
            return Err(EngineError::InvalidInput(format!(
                "table length {} != vocab {vocab} * dim {dim}",
                table.len()
            )));
        }
        if hot_rows > vocab {
            return Err(EngineError::InvalidInput(format!(
                "hot_rows {hot_rows} exceeds vocab {vocab}"
            )));
        }
        if let Some(index) = table.iter().position(|v| !v.is_finite()) {
            return Err(EngineError::NonFinite {
                what: "embedding table".into(),
                index,
            });
        }
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| freq[b].cmp(&freq[a]));
        let mut slot = vec![0usize; vocab];
        for (rank, &token) in order.iter().enumerate() {
            slot[token] = rank;
        }
        let mut hot = Vec::with_capacity(hot_rows * dim);
        let mut cold = Vec::with_capacity((vocab - hot_rows) * dim);
        let mut cold_scale = Vec::with_capacity(vocab - hot_rows);
        for (rank, &token) in order.iter().enumerate() {
            let row = &table[token * dim..(token + 1) * dim];
            if rank < hot_rows {
                hot.extend_from_slice(row);
                continue;
            }
            let peak = row.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let scale = if peak > 0.0 { peak / E4M3_MAX } else { 1.0 };
            cold_scale.push(scale);
            cold.extend(row.iter().map(|v| FP8_E4M3.encode(v / scale) as u8));
        }
        Ok(Self {
            dim,
            hot_rows,
            slot,
            hot,
            cold,
            cold_scale,
        })
    }

    /// The embedding row for `token`: exact for hot tokens, FP8-rounded for cold ones.
    pub fn row(&self, token: usize) -> EngineResult<Vec<f32>> {
        let rank = *self.slot.get(token).ok_or_else(|| {
            EngineError::InvalidInput(format!("token {token} outside vocab {}", self.slot.len()))
        })?;
        if rank < self.hot_rows {
            return Ok(self.hot[rank * self.dim..(rank + 1) * self.dim].to_vec());
        }
        let c = rank - self.hot_rows;
        let scale = self.cold_scale[c];
        Ok(self.cold[c * self.dim..(c + 1) * self.dim]
            .iter()
            .map(|&bits| FP8_E4M3.decode(u32::from(bits)) * scale)
            .collect())
    }

    /// Bytes of the split payload (hot f32 rows, cold FP8 rows, one f32 scale per cold row).
    pub fn payload_bytes(&self) -> usize {
        self.hot.len() * 4 + self.cold.len() + self.cold_scale.len() * 4
    }

    /// Worst-case absolute error allowed for a cold row element `x` at scale `scale`.
    pub fn cold_error_bound(x: f32, scale: f32) -> f64 {
        f64::from(scale) * FP8_E4M3.error_bound(f64::from(x / scale))
    }
}

/// Bytes before (every row f32) and after (hot f32 plus cold FP8 with a scale per cold row).
pub fn storage_bytes(vocab: usize, dim: usize, hot_rows: usize) -> EngineResult<(usize, usize)> {
    if hot_rows > vocab {
        return Err(EngineError::InvalidInput(format!(
            "hot_rows {hot_rows} exceeds vocab {vocab}"
        )));
    }
    let before = vocab * dim * 4;
    let cold = vocab - hot_rows;
    let after = hot_rows * dim * 4 + cold * (dim + 4);
    Ok((before, after))
}

/// `before / after` from [`storage_bytes`]; a ratio, not a claim about any model.
pub fn storage_ratio(vocab: usize, dim: usize, hot_rows: usize) -> EngineResult<f64> {
    let (before, after) = storage_bytes(vocab, dim, hot_rows)?;
    if after == 0 {
        return Err(EngineError::InvalidInput("empty table has no ratio".into()));
    }
    Ok(before as f64 / after as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn table(vocab: usize, dim: usize) -> (Vec<f32>, Vec<u64>) {
        let t = (0..vocab * dim)
            .map(|i| ((i * 7919 % 2003) as f32 / 1001.0) - 1.0)
            .collect();
        // Zipf-like: token t has frequency about vocab / (t + 1).
        let f = (0..vocab).map(|t| (vocab / (t + 1)) as u64).collect();
        (t, f)
    }

    #[test]
    fn hot_rows_round_trip_exactly_and_cold_rows_stay_within_the_bound() {
        let (vocab, dim, hot) = (64usize, 12usize, 8usize);
        let (t, f) = table(vocab, dim);
        let split = ZipfSplit::build(&t, dim, &f, hot).expect("build");
        let mut order: Vec<usize> = (0..vocab).collect();
        order.sort_by(|&a, &b| f[b].cmp(&f[a]));
        for &token in &order[..hot] {
            let want = &t[token * dim..(token + 1) * dim];
            assert_eq!(split.row(token).expect("row"), want);
        }
        for &token in &order[hot..] {
            let want = &t[token * dim..(token + 1) * dim];
            let got = split.row(token).expect("row");
            let peak = want.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
            let scale = peak / E4M3_MAX;
            for (x, y) in want.iter().zip(&got) {
                let err = f64::from((x - y).abs());
                assert!(
                    err <= ZipfSplit::cold_error_bound(*x, scale) + 1e-12,
                    "{x} -> {y}"
                );
            }
        }
    }

    #[test]
    fn storage_bytes_match_the_built_payload() {
        let (vocab, dim, hot) = (64usize, 12usize, 8usize);
        let (t, f) = table(vocab, dim);
        let split = ZipfSplit::build(&t, dim, &f, hot).expect("build");
        let (before, after) = storage_bytes(vocab, dim, hot).expect("bytes");
        assert_eq!(before, vocab * dim * 4);
        assert_eq!(after, split.payload_bytes());
        assert!(storage_ratio(vocab, dim, hot).expect("ratio") > 1.0);
        // All-cold is smaller than all-hot; all-hot has ratio 1.
        assert!(storage_ratio(vocab, dim, 0).expect("ratio") >= 2.5);
        assert_eq!(storage_ratio(vocab, dim, vocab).expect("ratio"), 1.0);
    }

    #[test]
    fn bad_inputs_are_errors() {
        let (t, f) = table(4, 3);
        assert!(ZipfSplit::build(&t[..5], 3, &f, 1).is_err());
        assert!(ZipfSplit::build(&t, 3, &f, 5).is_err());
        assert!(ZipfSplit::build(&t, 0, &f, 1).is_err());
        let mut nan = t.clone();
        nan[2] = f32::NAN;
        assert!(ZipfSplit::build(&nan, 3, &f, 1).is_err());
        let split = ZipfSplit::build(&t, 3, &f, 1).expect("build");
        assert!(split.row(4).is_err());
    }
}
