// SPDX-License-Identifier: AGPL-3.0-only
//! Level-set choice for 2-bit weights after Hadamard rotation.
//!
//! Public 2026 work argues the usual 2-bit level set {-2,-1,0,1} is a poor fit once a
//! rotation makes weights near-Gaussian. This module quantizes one channel against any
//! 4-level set with a least-squares scale, and picks the set with the lowest error. It
//! reports reconstruction MSE only; model quality is a later measurement.

use super::error::{EngineError, EngineResult};

/// Candidate level sets, in units of the per-channel scale.
pub const LEVEL_SETS: [(&str, [f32; 4]); 3] = [
    ("standard", [-2.0, -1.0, 0.0, 1.0]),
    ("symmetric", [-1.5, -0.5, 0.5, 1.5]),
    // 4-level Lloyd-Max quantizer for a unit Gaussian.
    ("lloyd-max", [-1.510, -0.4528, 0.4528, 1.510]),
];

#[derive(Debug, Clone, PartialEq)]
pub struct ChannelQuant {
    pub scale: f32,
    pub codes: Vec<u8>,
    pub mse: f32,
}

fn nearest(v: f32, levels: &[f32; 4]) -> usize {
    (0..4)
        .min_by(|&a, &b| (v - levels[a]).abs().total_cmp(&(v - levels[b]).abs()))
        .unwrap_or(0)
}

/// Quantizes `w` to 2-bit codes against `levels`, alternating nearest-level assignment and
/// the closed-form least-squares scale (`s = <w,l> / <l,l>`) for a few rounds.
pub fn quantize_channel(w: &[f32], levels: &[f32; 4]) -> EngineResult<ChannelQuant> {
    if w.is_empty() || w.iter().any(|v| !v.is_finite()) {
        return Err(EngineError::InvalidInput(
            "empty or non-finite channel".into(),
        ));
    }
    let rms = (w.iter().map(|v| v * v).sum::<f32>() / w.len() as f32).sqrt();
    let mut scale = if rms > 0.0 { rms } else { 1.0 };
    let mut codes = vec![0_u8; w.len()];
    for _ in 0..8 {
        let (mut num, mut den) = (0.0_f32, 0.0_f32);
        for (c, &x) in codes.iter_mut().zip(w) {
            let i = nearest(x / scale, levels);
            *c = i as u8;
            num += x * levels[i];
            den += levels[i] * levels[i];
        }
        let next = if den > 0.0 && num > 0.0 {
            num / den
        } else {
            scale
        };
        if (next - scale).abs() < 1e-7 * scale {
            break;
        }
        scale = next;
    }
    let mse = w
        .iter()
        .zip(&codes)
        .map(|(x, &c)| (x - scale * levels[usize::from(c)]).powi(2))
        .sum::<f32>()
        / w.len() as f32;
    Ok(ChannelQuant { scale, codes, mse })
}

/// Index into [`LEVEL_SETS`] with the lowest summed MSE over `channels`.
pub fn select_level_set(channels: &[&[f32]]) -> EngineResult<usize> {
    if channels.is_empty() {
        return Err(EngineError::InvalidInput("no channels".into()));
    }
    let mut best = (0, f32::INFINITY);
    for (i, (_, levels)) in LEVEL_SETS.iter().enumerate() {
        let mut total = 0.0;
        for c in channels {
            total += quantize_channel(c, levels)?.mse;
        }
        if total < best.1 {
            best = (i, total);
        }
    }
    Ok(best.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic standard-normal samples (Box-Muller over an LCG).
    fn gaussian(n: usize) -> Vec<f32> {
        let mut s: u64 = 12345;
        let mut u = || {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 11) as f64 / (1u64 << 53) as f64).max(1e-12)
        };
        (0..n)
            .map(|_| ((-2.0 * u().ln()).sqrt() * (2.0 * std::f64::consts::PI * u()).cos()) as f32)
            .collect()
    }

    #[test]
    fn lloyd_max_beats_standard_on_gaussian_weights() {
        let w = gaussian(20_000);
        let std = quantize_channel(&w, &LEVEL_SETS[0].1).unwrap().mse;
        let lm = quantize_channel(&w, &LEVEL_SETS[2].1).unwrap().mse;
        assert!(lm < std, "lloyd-max {lm} vs standard {std}");
        // Theory: 0.1175 for the 4-level Gaussian Lloyd-Max quantizer.
        assert!((lm - 0.1175).abs() < 0.01, "lloyd-max mse {lm}");
        assert_eq!(select_level_set(&[&w]).unwrap(), 2);
    }

    #[test]
    fn rejects_bad_channels() {
        assert!(quantize_channel(&[], &LEVEL_SETS[0].1).is_err());
        assert!(quantize_channel(&[f32::NAN], &LEVEL_SETS[0].1).is_err());
        assert!(select_level_set(&[]).is_err());
    }
}
