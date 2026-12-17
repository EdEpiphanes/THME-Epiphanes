// SPDX-License-Identifier: AGPL-3.0-only
//! Law II (THME paper v8.1): horizon-coupled projective depth cascade, critical bitrate
//! and the randomized Walsh-Hadamard block-chain check.
//!
//! Oracle-tested math, not a model result: the tests check the recurrence against its
//! closed forms, the critical bitrate against its defining equation and the Hadamard
//! blocks against a naive matrix. Nothing here measures a model.

use crate::calculus::Options;
use crate::engine::error::EngineError;
use std::f64::consts::PI;

/// One pre-norm block of the cascade: gain g_l and the weight and KV error drives.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeLayer {
    /// g_l, the norm gain carried through the block.
    pub gain: f64,
    /// D_{W,l}, the weight-quantization error drive.
    pub d_w: f64,
    /// D_{KV,l}, the KV-quantization error drive.
    pub d_kv: f64,
    /// rho_{ret,l}, the retention factor on the KV drive.
    pub rho_ret: f64,
}

/// Global cascade constants shared by every layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CascadeParams {
    /// c_flip, the SwiGLU sign-flip coupling.
    pub c_flip: f64,
    /// c_act, the activation coupling.
    pub c_act: f64,
    /// c_N, the horizon coupling in gamma_KV(N) = 1 + c_N ln(N / N0).
    pub c_n: f64,
    /// N, the context length the cascade is evaluated at.
    pub n_ctx: f64,
    /// N0, the reference context length.
    pub n0: f64,
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidInput(msg.into())
}

fn check_nonneg(name: &str, v: f64) -> Result<(), EngineError> {
    if v.is_finite() && v >= 0.0 {
        Ok(())
    } else {
        Err(invalid(format!(
            "{name} must be finite and non-negative, got {v}"
        )))
    }
}

fn check_params(p: &CascadeParams) -> Result<(), EngineError> {
    if !p.c_n.is_finite() {
        return Err(invalid(format!("c_N must be finite, got {}", p.c_n)));
    }
    check_nonneg("c_flip", p.c_flip)?;
    check_nonneg("c_act", p.c_act)?;
    check_nonneg("N", p.n_ctx)?;
    if p.n_ctx <= 0.0 || p.n0 <= 0.0 || !p.n0.is_finite() {
        return Err(invalid("context lengths N and N0 must be positive"));
    }
    Ok(())
}

/// Sheppard flip probability p_flip(Theta) = Theta / pi, with Theta = atan(sqrt(s)) so that
/// tan^2 Theta = s.
///
/// shortcut: the paper writes p_flip(s_l) in the recurrence but defines p_flip(Theta_l); this
/// follows the definition. Unverified against the paper's own code, which is not in the repo.
pub fn flip_probability(s: f64) -> f64 {
    s.max(0.0).sqrt().atan() / PI
}

/// gamma_KV(N) = 1 + c_N ln(N / N0): the horizon coupling on the KV drive.
pub fn gamma_kv(c_n: f64, n: f64, n0: f64) -> f64 {
    1.0 + c_n * (n / n0).ln()
}

/// Iterates s_{l+1} = g (1 + c_flip p_flip(s)) s + (D_W + gamma_KV rho D_KV)(1 + c_act s).
///
/// Returns the trajectory s_0 .. s_L (length `layers.len() + 1`).
pub fn cascade(
    layers: &[CascadeLayer],
    params: &CascadeParams,
    s0: f64,
) -> Result<Vec<f64>, EngineError> {
    check_params(params)?;
    check_nonneg("s_0", s0)?;
    let gamma = gamma_kv(params.c_n, params.n_ctx, params.n0);
    let mut s = s0;
    let mut trajectory = Vec::with_capacity(layers.len() + 1);
    trajectory.push(s);
    for (idx, layer) in layers.iter().enumerate() {
        check_nonneg("gain", layer.gain)?;
        check_nonneg("D_W", layer.d_w)?;
        check_nonneg("D_KV", layer.d_kv)?;
        check_nonneg("rho_ret", layer.rho_ret)?;
        let flip = 1.0 + params.c_flip * flip_probability(s);
        let drive = layer.d_w + gamma * layer.rho_ret * layer.d_kv;
        s = layer.gain * flip * s + drive * (1.0 + params.c_act * s);
        if !s.is_finite() {
            return Err(EngineError::NonFinite {
                what: "projective error s_l".to_string(),
                index: idx + 1,
            });
        }
        trajectory.push(s);
    }
    Ok(trajectory)
}

/// Critical bitrate R_crit(L) = 0.5 log2(L c_act sigma^2) under uniform bitrate R with
/// D_W(R) = sigma^2 2^(-2R). Above it the cascade stays bounded.
pub fn critical_bitrate(layers: usize, c_act: f64, sigma2: f64) -> Result<f64, EngineError> {
    if layers == 0 {
        return Err(invalid("layer count must be at least one"));
    }
    if !(c_act.is_finite() && c_act > 0.0) {
        return Err(invalid(format!("c_act must be positive, got {c_act}")));
    }
    if !(sigma2.is_finite() && sigma2 > 0.0) {
        return Err(invalid(format!("sigma^2 must be positive, got {sigma2}")));
    }
    Ok(0.5 * (layers as f64 * c_act * sigma2).log2())
}

/// R_crit(2L) - R_crit(L): the half-bit-per-doubling corollary, equal to +0.5 bit.
pub fn half_bit_per_doubling(layers: usize, c_act: f64, sigma2: f64) -> Result<f64, EngineError> {
    let doubled = layers
        .checked_mul(2)
        .ok_or_else(|| invalid("layer count overflows when doubled"))?;
    Ok(critical_bitrate(doubled, c_act, sigma2)? - critical_bitrate(layers, c_act, sigma2)?)
}

/// True when a uniform bit plan sits under the cliff (bitrate below R_crit(L)).
///
/// Invalid parameters or a NaN bitrate return `true`: the conservative answer, treating the
/// plan as diverging until the inputs are fixed.
pub fn under_cliff(bits_per_weight: f64, layers: usize, c_act: f64, sigma2: f64) -> bool {
    match critical_bitrate(layers, c_act, sigma2) {
        Ok(r) => bits_per_weight.is_nan() || bits_per_weight < r,
        Err(_) => true,
    }
}

/// Warning text for a plan summary when `depth_cascade` is on and the mean bit width is under
/// the cliff; `None` when the plan is safe, the switch is off, or there are no layers.
/// shortcut: uses the uniform-bitrate form on the mean bits of a mixed plan; `c_act` and
/// `sigma2` are the caller's constants, not measured for any model.
pub fn depth_warning(
    opts: &Options,
    mean_bits: f64,
    layers: usize,
    c_act: f64,
    sigma2: f64,
) -> Option<String> {
    if !opts.depth_cascade || layers == 0 || !under_cliff(mean_bits, layers, c_act, sigma2) {
        return None;
    }
    Some(format!(
        "mean {mean_bits:.2} bits per weight is under the depth cliff R_crit({layers}) = \
         {:.2} bits (c_act {c_act}, sigma^2 {sigma2})",
        critical_bitrate(layers, c_act, sigma2).unwrap_or(f64::NAN)
    ))
}

/// Splitmix-style xorshift64 for deterministic Hadamard signs and probes.
struct XorShift64(u64);

impl XorShift64 {
    fn new(seed: u64) -> Self {
        let s = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
        Self(if s == 0 { 1 } else { s })
    }
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }
    fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

/// Unnormalized in-place fast Walsh-Hadamard transform; `v.len()` must be a power of two.
fn fwht(v: &mut [f64]) {
    let n = v.len();
    let mut h = 1;
    while h < n {
        for start in (0..n).step_by(2 * h) {
            for i in start..start + h {
                let (a, b) = (v[i], v[i + h]);
                v[i] = a + b;
                v[i + h] = a - b;
            }
        }
        h *= 2;
    }
}

/// Applies the orthogonal block Q = (1/sqrt n) H D with Rademacher diagonal `signs`.
fn apply_block(v: &mut [f64], signs: &[f64]) {
    let scale = 1.0 / (v.len() as f64).sqrt();
    for (x, s) in v.iter_mut().zip(signs) {
        *x *= s;
    }
    fwht(v);
    for x in v.iter_mut() {
        *x *= scale;
    }
}

/// Norm of a chain of `blocks` randomized Walsh-Hadamard blocks, each scaled by `gain`.
///
/// Each block is gain * Q_j with Q_j = (1/sqrt n) H D_j, seeded by `seed`. Q_j is orthogonal,
/// so the true chain norm is gain^blocks; the function returns the largest norm growth over a
/// set of deterministic random probes, a lower estimate of ||P||_2.
///
/// shortcut: blocks are scaled orthogonal matrices, not the real block Jacobians, so the
/// paper's 1.4669 (99% HP) and 2.52 (deterministic) figures are not reproduced here. Upgrade
/// when the real block Jacobians are exported from a model run.
pub fn hadamard_chain_norm(
    n: usize,
    blocks: usize,
    seed: u64,
    gain: f64,
) -> Result<f64, EngineError> {
    if n == 0 || !n.is_power_of_two() {
        return Err(invalid(format!(
            "dimension must be a power of two, got {n}"
        )));
    }
    if blocks == 0 {
        return Err(invalid("chain needs at least one block"));
    }
    check_nonneg("gain", gain)?;
    let mut rng = XorShift64::new(seed);
    let signs: Vec<Vec<f64>> = (0..blocks)
        .map(|_| {
            (0..n)
                .map(|_| if rng.next_u64() & 1 == 0 { 1.0 } else { -1.0 })
                .collect()
        })
        .collect();
    const PROBES: usize = 8;
    let mut best: f64 = 0.0;
    for _ in 0..PROBES {
        let mut v: Vec<f64> = (0..n).map(|_| rng.unit() - 0.5).collect();
        let start = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        if start == 0.0 {
            continue;
        }
        for x in &mut v {
            *x /= start;
        }
        for block in &signs {
            apply_block(&mut v, block);
            for x in &mut v {
                *x *= gain;
            }
        }
        let end = v.iter().map(|x| x * x).sum::<f64>().sqrt();
        best = best.max(end);
    }
    Ok(best)
}

/// Switch-aware entry point: `None` when `depth_cascade` is off, else the trajectory.
pub fn cascade_or_none(
    opts: &Options,
    layers: &[CascadeLayer],
    params: &CascadeParams,
    s0: f64,
) -> Result<Option<Vec<f64>>, EngineError> {
    if !opts.depth_cascade {
        return Ok(None);
    }
    cascade(layers, params, s0).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(c_n: f64) -> CascadeParams {
        CascadeParams {
            c_flip: 0.4,
            c_act: 0.7,
            c_n,
            n_ctx: 8192.0,
            n0: 2048.0,
        }
    }

    fn layer(gain: f64, d_w: f64) -> CascadeLayer {
        CascadeLayer {
            gain,
            d_w,
            d_kv: 0.0,
            rho_ret: 0.0,
        }
    }

    #[test]
    fn flip_probability_matches_sheppard_definition() {
        assert_eq!(flip_probability(0.0), 0.0);
        // tan(Theta) = 1 at s = 1, so p_flip = (pi/4) / pi = 1/4.
        assert!((flip_probability(1.0) - 0.25).abs() < 1e-15);
        assert!((flip_probability(1e12) - 0.5).abs() < 1e-6);
    }

    #[test]
    fn linear_cascade_matches_closed_form() {
        // gain 1, no coupling: s_L = s0 + sum of drives.
        let p = CascadeParams {
            c_flip: 0.0,
            c_act: 0.0,
            c_n: 0.0,
            n_ctx: 1.0,
            n0: 1.0,
        };
        let layers = [layer(1.0, 0.1), layer(1.0, 0.2), layer(1.0, 0.3)];
        let t = cascade(&layers, &p, 0.5).unwrap();
        assert_eq!(t.len(), 4);
        assert!((t[3] - (0.5 + 0.6)).abs() < 1e-12);
    }

    #[test]
    fn horizon_coupling_raises_the_kv_drive_with_context() {
        let layers = [CascadeLayer {
            gain: 1.0,
            d_w: 0.0,
            d_kv: 0.05,
            rho_ret: 0.8,
        }];
        let short = CascadeParams {
            n_ctx: 2048.0,
            ..params(0.3)
        };
        let long = CascadeParams {
            n_ctx: 8192.0,
            ..params(0.3)
        };
        let a = cascade(&layers, &short, 0.0).unwrap()[1];
        let b = cascade(&layers, &long, 0.0).unwrap()[1];
        assert!(b > a, "longer context must add KV error: {a} vs {b}");
        // c_N = 0 removes the coupling: gamma is 1 at any N.
        let flat_short = cascade(
            &layers,
            &CascadeParams {
                n_ctx: 2048.0,
                ..params(0.0)
            },
            0.0,
        )
        .unwrap()[1];
        let flat_long = cascade(
            &layers,
            &CascadeParams {
                n_ctx: 8192.0,
                ..params(0.0)
            },
            0.0,
        )
        .unwrap()[1];
        assert_eq!(flat_short, flat_long);
    }

    #[test]
    fn critical_bitrate_satisfies_its_defining_equation() {
        for &(l, c, s2) in &[(12usize, 0.8, 0.02), (32, 1.5, 0.3), (80, 0.1, 4.0)] {
            let r = critical_bitrate(l, c, s2).unwrap();
            let exponent = l as f64 * c * s2 * 2f64.powf(-2.0 * r);
            assert!((exponent - 1.0).abs() < 1e-12, "L {l}: {exponent}");
        }
    }

    #[test]
    fn doubling_the_depth_costs_half_a_bit() {
        for &(l, c, s2) in &[(1usize, 0.5, 1.0), (24, 0.9, 0.05), (64, 2.0, 0.7)] {
            let inc = half_bit_per_doubling(l, c, s2).unwrap();
            assert!((inc - 0.5).abs() < 1e-12, "L {l}: {inc}");
        }
    }

    #[test]
    fn depth_warning_flags_an_under_cliff_plan_only_when_switched_on() {
        // R_crit(32) = 0.5 log2(32 * 0.7 * 1) ~ 2.24 bits: 2-bit is under, 4-bit is safe.
        let on = Options::default();
        let under = depth_warning(&on, 2.0, 32, 0.7, 1.0).expect("2-bit plan is under the cliff");
        assert!(under.contains("under the depth cliff"));
        assert!(depth_warning(&on, 4.0, 32, 0.7, 1.0).is_none());
        assert!(depth_warning(&Options::OFF, 2.0, 32, 0.7, 1.0).is_none());
        assert!(depth_warning(&on, 2.0, 0, 0.7, 1.0).is_none());
    }

    #[test]
    fn under_cliff_splits_at_the_critical_bitrate() {
        let (l, c, s2) = (24usize, 0.9, 0.05);
        let r = critical_bitrate(l, c, s2).unwrap();
        assert!(under_cliff(r - 0.01, l, c, s2));
        assert!(!under_cliff(r + 0.01, l, c, s2));
        // Conservative on bad input.
        assert!(under_cliff(4.0, 0, c, s2));
        assert!(under_cliff(f64::NAN, l, c, s2));
    }

    #[test]
    fn hadamard_block_matches_naive_matrix() {
        // H_8 entries are (-1)^popcount(i & j); the fast transform must agree.
        let n = 8;
        let x: Vec<f64> = (0..n).map(|i| (i as f64) * 0.37 - 1.1).collect();
        let mut fast = x.clone();
        fwht(&mut fast);
        for (i, f) in fast.iter().enumerate() {
            let naive: f64 = (0..n)
                .map(|j| {
                    let sign = if (i & j).count_ones() % 2 == 0 {
                        1.0
                    } else {
                        -1.0
                    };
                    sign * x[j]
                })
                .sum();
            assert!((f - naive).abs() < 1e-12, "row {i}");
        }
    }

    #[test]
    fn randomized_hadamard_chain_is_norm_preserving() {
        for &n in &[16usize, 64, 256] {
            for seed in 0..5u64 {
                let norm = hadamard_chain_norm(n, 24, seed, 1.0).unwrap();
                assert!((norm - 1.0).abs() < 1e-9, "n {n} seed {seed}: {norm}");
                let scaled = hadamard_chain_norm(n, 24, seed, 0.9).unwrap();
                assert!(
                    (scaled - 0.9f64.powi(24)).abs() < 1e-9,
                    "gain case {scaled}"
                );
            }
        }
        assert!(hadamard_chain_norm(12, 4, 0, 1.0).is_err());
        assert!(hadamard_chain_norm(16, 0, 0, 1.0).is_err());
    }

    #[test]
    fn cascade_rejects_bad_input_and_respects_the_switch() {
        let p = params(0.2);
        assert!(cascade(&[layer(1.0, 0.1)], &p, -1.0).is_err());
        assert!(cascade(&[layer(f64::NAN, 0.1)], &p, 0.0).is_err());
        assert!(cascade(&[layer(1.0, 0.1)], &CascadeParams { n0: 0.0, ..p }, 0.0).is_err());
        let on = cascade_or_none(&Options::default(), &[layer(1.0, 0.1)], &p, 0.0).unwrap();
        assert!(on.is_some());
        let off = cascade_or_none(&Options::OFF, &[layer(1.0, 0.1)], &p, 0.0).unwrap();
        assert_eq!(off, None);
    }
}
