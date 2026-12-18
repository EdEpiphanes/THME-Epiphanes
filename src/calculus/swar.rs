// SPDX-License-Identifier: AGPL-3.0-only
//! Law VI SWAR integer kernels (CPU reference): ternary dot products by popcount.
//!
//! A ternary weight row (`-1`, `0`, `+1`) is two bit masks per 64 weights: `pos` and `neg`.
//! An `i8` activation is split into its eight two's-complement bit planes, so
//! `sum_i w_i x_i = sum_b c_b (popcount(pos & X_b) - popcount(neg & X_b))`, with `c_b = 2^b`
//! for `b < 7` and `c_7 = -128`. Every term is an exact integer, so the result equals the
//! scalar dot product for every length.
//!
//! [`popcount64_swar`] is the classic bit-parallel Hamming weight; it is checked against
//! `u64::count_ones`. [`pack_base6_octet21`] is the 21-bit arithmetic for eight base-6 digits
//! (`6^8 = 1_679_616 <= 2^21`); the mapping from a BITCOS 2:4 quad to a base-6 digit is not
//! defined here.
//! shortcut: the per-element bit-plane split is a scalar loop; a transposed SIMD layout comes
//! with the integer GEMV kernel. Speed is not measured.

use crate::engine::error::{EngineError, EngineResult};

/// A ternary row packed as two bit masks, 64 weights per word. Unused high bits are zero.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TernaryRow {
    len: usize,
    pos: Vec<u64>,
    neg: Vec<u64>,
}

/// Packs weights that must each be `-1`, `0` or `+1`.
pub fn pack_ternary(w: &[i8]) -> EngineResult<TernaryRow> {
    let words = w.len().div_ceil(64);
    let mut pos = vec![0u64; words];
    let mut neg = vec![0u64; words];
    for (i, &v) in w.iter().enumerate() {
        let bit = 1u64 << (i % 64);
        match v {
            1 => pos[i / 64] |= bit,
            -1 => neg[i / 64] |= bit,
            0 => {}
            other => {
                return Err(EngineError::InvalidInput(format!(
                    "ternary weight must be -1, 0 or 1, got {other} at {i}"
                )))
            }
        }
    }
    Ok(TernaryRow {
        len: w.len(),
        pos,
        neg,
    })
}

impl TernaryRow {
    /// Number of weights.
    pub fn len(&self) -> usize {
        self.len
    }

    /// True when the row holds no weights.
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Unpacks back to `-1`, `0`, `+1` values.
    pub fn unpack(&self) -> Vec<i8> {
        (0..self.len)
            .map(|i| {
                let bit = 1u64 << (i % 64);
                if self.pos[i / 64] & bit != 0 {
                    1
                } else if self.neg[i / 64] & bit != 0 {
                    -1
                } else {
                    0
                }
            })
            .collect()
    }
}

/// Classic SWAR Hamming weight (no `count_ones`, no table).
pub fn popcount64_swar(x: u64) -> u32 {
    let x = x - ((x >> 1) & 0x5555_5555_5555_5555);
    let x = (x & 0x3333_3333_3333_3333) + ((x >> 2) & 0x3333_3333_3333_3333);
    let x = (x + (x >> 4)) & 0x0F0F_0F0F_0F0F_0F0F;
    (x.wrapping_mul(0x0101_0101_0101_0101) >> 56) as u32
}

/// Scalar reference: `sum_i w_i * x_i` in exact `i64`.
pub fn dot_scalar(w: &[i8], x: &[i8]) -> EngineResult<i64> {
    if w.len() != x.len() {
        return Err(EngineError::InvalidInput(format!(
            "dot lengths differ: {} vs {}",
            w.len(),
            x.len()
        )));
    }
    Ok(w.iter()
        .zip(x)
        .map(|(&a, &b)| i64::from(a) * i64::from(b))
        .sum())
}

/// Popcount dot product of a packed ternary row with `i8` activations.
pub fn dot_swar(t: &TernaryRow, x: &[i8]) -> EngineResult<i64> {
    if t.len != x.len() {
        return Err(EngineError::InvalidInput(format!(
            "dot lengths differ: {} vs {}",
            t.len,
            x.len()
        )));
    }
    let mut total: i64 = 0;
    for (word, (&p, &n)) in t.pos.iter().zip(&t.neg).enumerate() {
        let base = word * 64;
        let end = (base + 64).min(t.len);
        for b in 0..8u32 {
            // Bit plane b of the activations in this word.
            let mut plane = 0u64;
            for (j, &v) in x[base..end].iter().enumerate() {
                plane |= u64::from((v as u8 >> b) & 1) << j;
            }
            let diff =
                i64::from(popcount64_swar(p & plane)) - i64::from(popcount64_swar(n & plane));
            let coeff: i64 = if b == 7 { -128 } else { 1 << b };
            total += coeff * diff;
        }
    }
    Ok(total)
}

/// Packs eight base-6 digits (each `0..=5`) into 21 bits, least significant digit first.
pub fn pack_base6_octet21(digits: &[u8; 8]) -> EngineResult<u32> {
    let mut v: u32 = 0;
    for &d in digits.iter().rev() {
        if d > 5 {
            return Err(EngineError::InvalidInput(format!("base-6 digit {d} > 5")));
        }
        v = v * 6 + u32::from(d);
    }
    Ok(v)
}

/// Inverse of [`pack_base6_octet21`]; rejects values at or above `6^8`.
pub fn unpack_base6_octet21(v: u32) -> EngineResult<[u8; 8]> {
    const LIMIT: u32 = 6u32.pow(8);
    if v >= LIMIT {
        return Err(EngineError::InvalidInput(format!("value {v} >= 6^8")));
    }
    let mut out = [0u8; 8];
    let mut rest = v;
    for d in out.iter_mut() {
        *d = (rest % 6) as u8;
        rest /= 6;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rnd(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn swar_popcount_matches_count_ones_on_edges_and_random_words() {
        let mut s = 0x9E37_79B9_7F4A_7C15u64;
        let mut cases = vec![0u64, 1, u64::MAX, 0x5555_5555_5555_5555, 1 << 63];
        cases.extend((0..2000).map(|_| rnd(&mut s)));
        for x in cases {
            assert_eq!(popcount64_swar(x), x.count_ones());
        }
    }

    #[test]
    fn ternary_dot_equals_scalar_for_every_length_up_to_200() {
        let mut s = 12345u64;
        for len in 0..200usize {
            let w: Vec<i8> = (0..len).map(|_| (rnd(&mut s) % 3) as i8 - 1).collect();
            let x: Vec<i8> = (0..len).map(|_| rnd(&mut s) as u8 as i8).collect();
            let row = pack_ternary(&w).expect("pack");
            assert_eq!(row.unpack(), w);
            assert_eq!(
                dot_swar(&row, &x).expect("swar"),
                dot_scalar(&w, &x).expect("scalar")
            );
        }
    }

    #[test]
    fn extreme_activations_are_exact() {
        let w = vec![1i8, -1, 0, 1, -1];
        let x = vec![-128i8, -128, 127, -1, 127];
        let row = pack_ternary(&w).expect("pack");
        assert_eq!(
            dot_swar(&row, &x).expect("swar"),
            dot_scalar(&w, &x).expect("scalar")
        );
    }

    #[test]
    fn bad_ternary_value_and_length_mismatch_are_errors() {
        assert!(pack_ternary(&[1, 2]).is_err());
        let row = pack_ternary(&[1, 0, -1]).expect("pack");
        assert!(dot_swar(&row, &[1, 2]).is_err());
        assert!(dot_scalar(&[1], &[1, 2]).is_err());
    }

    #[test]
    fn base6_octet_round_trips_over_all_values_in_21_bits() {
        let mut seen = 0u32;
        for v in 0..6u32.pow(8) {
            let digits = unpack_base6_octet21(v).expect("unpack");
            assert_eq!(pack_base6_octet21(&digits).expect("pack"), v);
            assert!(v < (1 << 21));
            seen += 1;
        }
        assert_eq!(seen, 1_679_616);
        assert!(unpack_base6_octet21(6u32.pow(8)).is_err());
        assert!(pack_base6_octet21(&[6, 0, 0, 0, 0, 0, 0, 0]).is_err());
    }
}
