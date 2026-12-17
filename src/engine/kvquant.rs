// SPDX-License-Identifier: AGPL-3.0-only
//! Token-wise KV quantization with block-diagonal Walsh-Hadamard rotation.
//!
//! One scale per token vector, symmetric integer codes, and a rotation applied first so a
//! few outlier channels do not set the scale for the whole vector. This is the serving-
//! friendly design reported by public INT4-KV studies (token-wise INT4 plus block-diagonal
//! rotation); the implementation here is written from that description, not copied.
//! Everything is a measured-later candidate: no quality number is claimed by this module.

use super::basis::walsh_hadamard_blocks;
use super::error::{EngineError, EngineResult};
use crate::calculus::{waterfill, Options};

/// Per-mode KV bits under a total bit budget. With `kv_waterfill` on, the water-filling plan;
/// off, the best uniform menu entry that fits the budget (the reference plan the water-filling
/// result is never worse than).
/// shortcut: the off path checks only the budget, not gamma, c_q or the modes; the modes are
/// caller-supplied, not yet estimated from a real KV cache (THME-3092 pending).
pub fn kv_bit_plan(
    opts: &Options,
    modes: &[waterfill::Mode],
    gamma: f64,
    c_q: f64,
    budget: u64,
    menu: &[u8],
) -> EngineResult<Vec<u8>> {
    if opts.kv_waterfill {
        return Ok(waterfill::plan(modes, gamma, c_q, budget, menu)?.bits);
    }
    let n = modes.len() as u64;
    match menu
        .iter()
        .copied()
        .filter(|&m| u64::from(m) * n <= budget)
        .max()
    {
        Some(u) => Ok(vec![u; modes.len()]),
        None => Err(EngineError::Infeasible(format!(
            "no uniform menu entry fits budget {budget} for {n} KV modes"
        ))),
    }
}

/// One quantized token vector: a single scale and one signed code per element.
#[derive(Debug, Clone, PartialEq)]
pub struct QuantToken {
    pub scale: f32,
    pub bits: u8,
    pub codes: Vec<i8>,
}

impl QuantToken {
    /// Bytes this token would occupy bit-packed (codes plus the f32 scale).
    pub fn packed_bytes(&self) -> usize {
        (self.codes.len() * usize::from(self.bits)).div_ceil(8) + 4
    }
}

/// Quantizes `x` to `bits` (2..=8) after rotating every `block` values with the normalized
/// Walsh-Hadamard transform. `block` must be a power of two dividing `x.len()`.
pub fn quantize_token(x: &[f32], block: usize, bits: u8) -> EngineResult<QuantToken> {
    if !(2..=8).contains(&bits) {
        return Err(EngineError::InvalidInput(format!(
            "KV bits must be in 2..=8, got {bits}"
        )));
    }
    if let Some(index) = x.iter().position(|v| !v.is_finite()) {
        return Err(EngineError::NonFinite {
            what: "KV token".into(),
            index,
        });
    }
    let mut r = x.to_vec();
    walsh_hadamard_blocks(&mut r, block)?;
    let qmax = f32::from((1_u16 << (bits - 1)) - 1);
    let peak = r.iter().fold(0.0_f32, |m, v| m.max(v.abs()));
    let scale = if peak > 0.0 { peak / qmax } else { 1.0 };
    let codes = r
        .iter()
        .map(|v| (v / scale).round().clamp(-qmax, qmax) as i8)
        .collect();
    Ok(QuantToken { scale, bits, codes })
}

/// Reverses [`quantize_token`] (the rotation is its own inverse).
pub fn dequantize_token(q: &QuantToken, block: usize) -> EngineResult<Vec<f32>> {
    let mut r: Vec<f32> = q.codes.iter().map(|&c| f32::from(c) * q.scale).collect();
    walsh_hadamard_blocks(&mut r, block)?;
    Ok(r)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(seed: &mut u64) -> f32 {
        *seed = seed
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*seed >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn mse(a: &[f32], b: &[f32]) -> f32 {
        a.iter().zip(b).map(|(x, y)| (x - y) * (x - y)).sum::<f32>() / a.len() as f32
    }

    fn outlier_vec() -> Vec<f32> {
        let mut s = 7;
        let mut v: Vec<f32> = (0..128).map(|_| lcg(&mut s)).collect();
        v[3] = 40.0;
        v[77] = -35.0;
        v
    }

    #[test]
    fn eight_bit_roundtrip_is_close() {
        let v = outlier_vec();
        let q = quantize_token(&v, 128, 8).unwrap();
        assert!(mse(&v, &dequantize_token(&q, 128).unwrap()) < 0.01);
    }

    #[test]
    fn rotation_cuts_error_on_outlier_vectors() {
        let v = outlier_vec();
        // block 1 = no rotation (identity); block 128 = full rotation.
        let plain = dequantize_token(&quantize_token(&v, 1, 4).unwrap(), 1).unwrap();
        let rot = dequantize_token(&quantize_token(&v, 128, 4).unwrap(), 128).unwrap();
        assert!(mse(&v, &rot) < mse(&v, &plain));
    }

    #[test]
    fn more_bits_never_hurt_and_size_matches() {
        let v = outlier_vec();
        let e4 = mse(
            &v,
            &dequantize_token(&quantize_token(&v, 32, 4).unwrap(), 32).unwrap(),
        );
        let e6 = mse(
            &v,
            &dequantize_token(&quantize_token(&v, 32, 6).unwrap(), 32).unwrap(),
        );
        assert!(e6 < e4);
        assert_eq!(
            quantize_token(&v, 32, 4).unwrap().packed_bytes(),
            128 / 2 + 4
        );
    }

    fn kv_modes() -> Vec<waterfill::Mode> {
        [
            (1.0, 0.9, 0.5),
            (0.4, 0.8, 4.0),
            (2.0, 0.6, 0.1),
            (0.7, 0.9, 9.0),
            (1.5, 0.5, 1.0),
            (0.2, 1.0, 2.5),
        ]
        .iter()
        .map(|&(psi, rho, sigma2)| waterfill::Mode { psi, rho, sigma2 })
        .collect()
    }

    #[test]
    fn kv_plan_on_keeps_budget_and_is_not_worse_than_uniform() {
        let modes = kv_modes();
        let menu = [2, 3, 4, 8];
        let budget = 18; // six modes at 3 bits each
        let on = kv_bit_plan(&Options::default(), &modes, 1.0, 1.0, budget, &menu).unwrap();
        let off = kv_bit_plan(&Options::OFF, &modes, 1.0, 1.0, budget, &menu).unwrap();
        assert_eq!(off, vec![3; 6]);
        assert!(on.iter().map(|&b| u64::from(b)).sum::<u64>() <= budget);
        assert_ne!(on, off, "water-filling should move bits between modes here");
        let loss_on = waterfill::loss(&modes, &on, 1.0, 1.0).unwrap();
        let loss_off = waterfill::loss(&modes, &off, 1.0, 1.0).unwrap();
        assert!(loss_on <= loss_off, "on {loss_on} vs off {loss_off}");
    }

    #[test]
    fn kv_plan_off_reports_infeasible_budget() {
        // Below the smallest menu entry times the mode count: no uniform plan fits.
        let err = kv_bit_plan(&Options::OFF, &kv_modes(), 1.0, 1.0, 5, &[2, 3, 4, 8]);
        assert!(matches!(err, Err(EngineError::Infeasible(_))));
    }

    #[test]
    fn bad_input_is_an_error_not_a_panic() {
        assert!(quantize_token(&[1.0; 8], 8, 1).is_err());
        assert!(quantize_token(&[1.0; 8], 3, 4).is_err());
        assert!(quantize_token(&[f32::NAN; 8], 8, 4).is_err());
        assert_eq!(quantize_token(&[0.0; 8], 8, 4).unwrap().codes, vec![0; 8]);
    }
}
