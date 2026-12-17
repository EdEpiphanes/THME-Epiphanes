// SPDX-License-Identifier: AGPL-3.0-only
//! Law I (THME paper v8.1): curvature kernel, exact log-epiphanes KL identity, core-tail
//! sandwich and the peaked-softmax spectral bound.
//!
//! Oracle-tested math, not a model result: each function is checked in the tests below
//! against a closed form, a brute-force KL or a power-iteration eigenvalue. Nothing here
//! measures a model.

use crate::calculus::Options;
use crate::engine::error::EngineError;

/// Core size of the core-tail sandwich (the paper's top-64 core).
pub const CORE_SIZE: usize = 64;

/// |u| below which E_alpha uses its power series (the closed form cancels there).
const SERIES_RADIUS: f64 = 1.0;

/// Series terms kept. Term k is at most |u|^(k-2)/k!, far below f64 epsilon at |u| < 1 by k = 24.
const SERIES_TERMS: u32 = 24;

/// Allowed deviation of a probability row's sum from one.
const SUM_TOL: f64 = 1e-9;

/// Lower and upper bounds on KL(a0 || a_theta) from the core-tail sandwich.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KlBounds {
    pub lower: f64,
    pub upper: f64,
}

fn invalid(msg: impl Into<String>) -> EngineError {
    EngineError::InvalidInput(msg.into())
}

fn non_finite(what: &str) -> EngineError {
    EngineError::NonFinite {
        what: what.to_string(),
        index: 0,
    }
}

/// Neumaier compensated sum. Keeps the N = 1e5 identity within 1e-12 of the direct KL.
fn compensated_sum(values: impl Iterator<Item = f64>) -> f64 {
    let mut sum = 0.0;
    let mut comp = 0.0;
    for x in values {
        let t = sum + x;
        if sum.abs() >= x.abs() {
            comp += (sum - t) + x;
        } else {
            comp += (x - t) + sum;
        }
        sum = t;
    }
    sum + comp
}

/// Checks a base row (non-negative, sums to one) and a matching shift vector.
fn check_row(a0: &[f64], delta_s: &[f64]) -> Result<(), EngineError> {
    if a0.is_empty() {
        return Err(invalid("attention row is empty"));
    }
    if a0.len() != delta_s.len() {
        return Err(invalid(format!(
            "row has {} weights but {} shifts",
            a0.len(),
            delta_s.len()
        )));
    }
    if let Some(i) = a0.iter().position(|x| !x.is_finite() || *x < 0.0) {
        return Err(invalid(format!(
            "weight {i} must be finite and non-negative"
        )));
    }
    if let Some(i) = delta_s.iter().position(|x| !x.is_finite()) {
        return Err(EngineError::NonFinite {
            what: "attention shift".to_string(),
            index: i,
        });
    }
    let sum = compensated_sum(a0.iter().copied());
    if (sum - 1.0).abs() > SUM_TOL {
        return Err(invalid(format!("row must sum to one, got {sum}")));
    }
    Ok(())
}

/// Centred shifts d_i = ds_i - sum_j a0_j ds_j, so that sum_i a0_i d_i = 0.
fn centre(a0: &[f64], delta_s: &[f64]) -> Vec<f64> {
    let mean = compensated_sum(a0.iter().zip(delta_s).map(|(a, d)| a * d));
    delta_s.iter().map(|d| d - mean).collect()
}

/// Law I curvature kernel E_alpha(u) for alpha in (0, 1]; E_1 is the exponential-minus-linear kernel.
///
/// Closed form: E_alpha(u) = (expm1(u) - expm1((1-alpha) u) / (1-alpha)) / u^2, which cancels
/// for |u| < 1, so there the power series sum_{k>=2} (1 - (1-alpha)^(k-1)) u^(k-2) / k! is used.
pub fn e_alpha(alpha: f64, u: f64) -> Result<f64, EngineError> {
    if !(alpha.is_finite() && alpha > 0.0 && alpha <= 1.0) {
        return Err(invalid(format!("alpha must lie in (0, 1], got {alpha}")));
    }
    if !u.is_finite() {
        return Err(non_finite("E_alpha argument"));
    }
    let value = if u.abs() < SERIES_RADIUS {
        // shortcut: fixed 24-term series, exact to f64 epsilon for |u| < 1 only.
        let log_b = (-alpha).ln_1p(); // ln(1 - alpha), -inf at alpha = 1
        let mut power = 1.0;
        let mut inv_fact = 1.0; // 1/1!, divided up to 1/k! inside the loop
        let mut sum = 0.0;
        for k in 2..=SERIES_TERMS {
            inv_fact /= f64::from(k);
            let weight = -((f64::from(k) - 1.0) * log_b).exp_m1(); // 1 - (1-alpha)^(k-1)
            sum += weight * inv_fact * power;
            power *= u;
        }
        sum
    } else {
        let b = 1.0 - alpha;
        let x = u.exp_m1();
        if b == 0.0 {
            (x - u) / (u * u)
        } else {
            (x - (b * u).exp_m1() / b) / (u * u)
        }
    };
    if value.is_finite() {
        Ok(value)
    } else {
        Err(non_finite("E_alpha(u)"))
    }
}

/// E_1(u) = (e^u - 1 - u) / u^2, the kernel in the KL identity.
pub fn e1(u: f64) -> Result<f64, EngineError> {
    e_alpha(1.0, u)
}

/// Exact identity: KL(a0 || a_theta) = ln(1 + sum a_i d_i^2 E_1(d_i)) with centred shifts d_i.
pub fn kl_identity(a0: &[f64], delta_s: &[f64]) -> Result<f64, EngineError> {
    check_row(a0, delta_s)?;
    let d = centre(a0, delta_s);
    let terms: Vec<f64> = a0
        .iter()
        .zip(&d)
        .map(|(a, di)| -> Result<f64, EngineError> { Ok(a * di * di * e1(*di)?) })
        .collect::<Result<_, EngineError>>()?;
    Ok(compensated_sum(terms.into_iter()).ln_1p())
}

/// Brute-force KL between a0 and the softmax of the shifted logits, for checking the identity.
pub fn kl_direct(a0: &[f64], delta_s: &[f64]) -> Result<f64, EngineError> {
    check_row(a0, delta_s)?;
    let top = delta_s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = a0
        .iter()
        .zip(delta_s)
        .map(|(a, s)| a * (s - top).exp())
        .collect();
    let z = compensated_sum(w.iter().copied());
    let kl = compensated_sum(
        a0.iter()
            .zip(&w)
            .filter(|(a, _)| **a > 0.0)
            .map(|(a, wi)| a * (a / (wi / z)).ln()),
    );
    if kl.is_finite() {
        Ok(kl)
    } else {
        Err(non_finite("direct KL"))
    }
}

/// Core-tail sandwich with the `core_size` largest-weight tokens as the core.
///
/// Upper and lower bounds bracket KL(a0 || a_theta) because E_1 is increasing: each core
/// term is bounded by its core extreme, and each tail term by the global extreme.
pub fn core_tail_bounds(
    a0: &[f64],
    delta_s: &[f64],
    core_size: usize,
) -> Result<KlBounds, EngineError> {
    check_row(a0, delta_s)?;
    if core_size == 0 {
        return Err(invalid("core size must be at least one token"));
    }
    let n = a0.len();
    let d = centre(a0, delta_s);
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a0[j].total_cmp(&a0[i]));
    let core_len = core_size.min(n);
    let (core, tail) = order.split_at(core_len);

    let core_plus = core.iter().map(|&i| d[i]).fold(f64::NEG_INFINITY, f64::max);
    let core_minus = core
        .iter()
        .map(|&i| -d[i])
        .fold(f64::NEG_INFINITY, f64::max);
    let glob_plus = d.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let glob_minus = d.iter().map(|x| -x).fold(f64::NEG_INFINITY, f64::max);

    let v_c = compensated_sum(core.iter().map(|&i| a0[i] * d[i] * d[i]));
    let v_t = compensated_sum(tail.iter().map(|&i| a0[i] * d[i] * d[i]));

    // A zero-weight part contributes nothing; skipping it avoids 0 * inf at extreme shifts.
    let part = |v: f64, u: f64| -> Result<f64, EngineError> {
        if v == 0.0 {
            Ok(0.0)
        } else {
            Ok(v * e1(u)?)
        }
    };
    let lower = (part(v_c, -core_minus)? + part(v_t, -glob_minus)?).ln_1p();
    let upper = (part(v_c, core_plus)? + part(v_t, glob_plus)?).ln_1p();
    Ok(KlBounds { lower, upper })
}

/// Peaked-softmax spectral bound 2 p_(1) (1 - p_(1)) for max p >= 0.5, bounding
/// lambda_max(diag(p) - p p^T).
pub fn peaked_spectral_bound(p: &[f64]) -> Result<f64, EngineError> {
    if p.is_empty() {
        return Err(invalid("distribution is empty"));
    }
    if let Some(i) = p.iter().position(|x| !x.is_finite() || *x < 0.0) {
        return Err(invalid(format!(
            "probability {i} must be finite and non-negative"
        )));
    }
    let sum = compensated_sum(p.iter().copied());
    if (sum - 1.0).abs() > SUM_TOL {
        return Err(invalid(format!("distribution must sum to one, got {sum}")));
    }
    let top = p.iter().copied().fold(0.0, f64::max);
    if top < 0.5 {
        return Err(invalid(format!("bound needs max p >= 0.5, got {top}")));
    }
    Ok(2.0 * top * (1.0 - top))
}

/// Switch-aware entry point: `None` when `curvature_kl` is off, else the exact identity KL.
pub fn kl_or_none(opts: &Options, a0: &[f64], delta_s: &[f64]) -> Result<Option<f64>, EngineError> {
    if !opts.curvature_kl {
        return Ok(None);
    }
    kl_identity(a0, delta_s).map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Deterministic xorshift64 for the oracle heads.
    struct XorShift(u64);

    impl XorShift {
        fn new(seed: u64) -> Self {
            Self(
                seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                    .wrapping_add(0x2545_F491)
                    | 1,
            )
        }
        fn next_u64(&mut self) -> u64 {
            let mut x = self.0;
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            self.0 = x;
            x
        }
        /// Uniform in [0, 1).
        fn unit(&mut self) -> f64 {
            (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
        }
        /// Uniform in [-scale, scale).
        fn signed(&mut self, scale: f64) -> f64 {
            (2.0 * self.unit() - 1.0) * scale
        }
    }

    fn softmax(logits: &[f64]) -> Vec<f64> {
        let m = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let e: Vec<f64> = logits.iter().map(|&x| (x - m).exp()).collect();
        let z: f64 = e.iter().sum();
        e.into_iter().map(|x| x / z).collect()
    }

    /// Random head: softmax of logits in [-spread, spread], shifts in [-shift, shift].
    fn random_head(rng: &mut XorShift, n: usize, spread: f64, shift: f64) -> (Vec<f64>, Vec<f64>) {
        let logits: Vec<f64> = (0..n).map(|_| rng.signed(spread)).collect();
        let shifts: Vec<f64> = (0..n).map(|_| rng.signed(shift)).collect();
        (softmax(&logits), shifts)
    }

    /// Adversarial head: the lowest-weight quarter gets extreme shifts of both signs, so the
    /// largest deviations sit outside the top-64 core.
    fn adversarial_head(rng: &mut XorShift, n: usize) -> (Vec<f64>, Vec<f64>) {
        let logits: Vec<f64> = (0..n).map(|_| rng.signed(6.0)).collect();
        let a0 = softmax(&logits);
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&i, &j| a0[i].total_cmp(&a0[j]));
        let mut shifts: Vec<f64> = (0..n).map(|_| rng.signed(0.5)).collect();
        let tail = (n / 4).max(1);
        for (k, &i) in order[..tail].iter().enumerate() {
            let sign = if k % 2 == 0 { 1.0 } else { -1.0 };
            shifts[i] = sign * (4.0 + 6.0 * rng.unit());
        }
        (a0, shifts)
    }

    fn close(a: f64, b: f64, rel: f64) -> bool {
        (a - b).abs() <= rel * b.abs().max(1e-300)
    }

    #[test]
    fn e1_and_e_half_match_closed_forms() {
        for &u in &[-4.0_f64, -1.5, -0.5, 0.5, 1.5, 4.0] {
            let e1_closed = (u.exp() - 1.0 - u) / (u * u);
            assert!(close(e1(u).unwrap(), e1_closed, 1e-12), "E1({u})");
            let half_closed = ((u / 2.0).exp() - 1.0).powi(2) / (u * u);
            assert!(
                close(e_alpha(0.5, u).unwrap(), half_closed, 1e-12),
                "E0.5({u})"
            );
        }
    }

    #[test]
    fn series_and_closed_form_agree_across_the_radius() {
        for &alpha in &[0.1, 0.5, 0.9, 1.0] {
            let below = e_alpha(alpha, 0.999_999).unwrap();
            let above = e_alpha(alpha, 1.000_001).unwrap();
            assert!(close(below, above, 1e-5), "continuity at alpha {alpha}");
        }
    }

    #[test]
    fn small_u_limit_is_alpha_over_two() {
        for &alpha in &[0.05, 0.5, 1.0] {
            let v = e_alpha(alpha, 1e-9).unwrap();
            assert!(close(v, alpha / 2.0, 1e-7), "limit at alpha {alpha}: {v}");
        }
    }

    #[test]
    fn reflection_duality_holds() {
        // (a): (1 - alpha) E_alpha(-u) == alpha e^{-u} E_{1-alpha}(u)
        for &alpha in &[0.1, 0.3, 0.5, 0.9] {
            for i in -20..=20 {
                let u = f64::from(i) * 0.25;
                let lhs = (1.0 - alpha) * e_alpha(alpha, -u).unwrap();
                let rhs = alpha * (-u).exp() * e_alpha(1.0 - alpha, u).unwrap();
                assert!(
                    close(lhs, rhs, 1e-10),
                    "alpha {alpha} u {u}: {lhs} vs {rhs}"
                );
            }
        }
    }

    #[test]
    fn kl_identity_matches_direct_kl_on_random_heads() {
        let sizes = [2usize, 5, 63, 64, 65, 300, 4000];
        for seed in 0..20u64 {
            let mut rng = XorShift::new(seed);
            for &n in &sizes {
                let (a0, ds) = random_head(&mut rng, n, 3.0, 1.0);
                let direct = kl_direct(&a0, &ds).unwrap();
                let identity = kl_identity(&a0, &ds).unwrap();
                // Relative to KL above 1e-3; below that the direct oracle's own rounding
                // (about 1e-16 per term) dominates, so the floor keeps the check honest.
                let scale = direct.abs().max(1e-3);
                assert!(
                    (identity - direct).abs() <= 1e-12 * scale,
                    "n {n} seed {seed}: {identity} vs {direct}"
                );
            }
        }
    }

    #[test]
    fn kl_identity_matches_direct_kl_at_n_1e5() {
        let mut rng = XorShift::new(777);
        let (a0, ds) = random_head(&mut rng, 100_000, 3.0, 1.0);
        let direct = kl_direct(&a0, &ds).unwrap();
        let identity = kl_identity(&a0, &ds).unwrap();
        assert!(close(identity, direct, 1e-12), "{identity} vs {direct}");
    }

    #[test]
    fn core_tail_sandwich_brackets_true_kl_on_random_heads() {
        for seed in 0..60u64 {
            let mut rng = XorShift::new(1000 + seed);
            let n = [3usize, 64, 65, 200, 2000][(seed % 5) as usize];
            let (a0, ds) = random_head(&mut rng, n, 3.0, 1.5);
            let kl = kl_direct(&a0, &ds).unwrap();
            let b = core_tail_bounds(&a0, &ds, CORE_SIZE).unwrap();
            let tol = 1e-12 * kl.max(1.0);
            assert!(b.lower <= b.upper + tol, "seed {seed}: order");
            assert!(
                b.lower <= kl + tol,
                "seed {seed}: lower {} > kl {kl}",
                b.lower
            );
            assert!(
                kl <= b.upper + tol,
                "seed {seed}: upper {} < kl {kl}",
                b.upper
            );
        }
    }

    #[test]
    fn core_tail_sandwich_brackets_true_kl_on_adversarial_heads() {
        for seed in 0..60u64 {
            let mut rng = XorShift::new(5000 + seed);
            let n = [70usize, 129, 500, 3000][(seed % 4) as usize];
            let (a0, ds) = adversarial_head(&mut rng, n);
            let kl = kl_direct(&a0, &ds).unwrap();
            let b = core_tail_bounds(&a0, &ds, CORE_SIZE).unwrap();
            let tol = 1e-12 * kl.max(1.0);
            assert!(
                b.lower <= kl + tol,
                "adv seed {seed}: lower {} > kl {kl}",
                b.lower
            );
            assert!(
                kl <= b.upper + tol,
                "adv seed {seed}: upper {} < kl {kl}",
                b.upper
            );
        }
    }

    #[test]
    fn zero_shift_gives_zero_bounds() {
        let a0 = softmax(&[0.3, -1.0, 2.0, 0.5]);
        let ds = [0.7; 4];
        let b = core_tail_bounds(&a0, &ds, CORE_SIZE).unwrap();
        assert!(b.lower.abs() < 1e-15 && b.upper.abs() < 1e-15);
        assert!(kl_identity(&a0, &ds).unwrap().abs() < 1e-15);
    }

    #[test]
    fn peaked_bound_dominates_power_iteration_eigenvalue() {
        // M = diag(p) - p p^T; power iteration approaches lambda_max from below.
        let mut rng = XorShift::new(42);
        for trial in 0..200 {
            let n = 2 + trial % 7;
            let top = 0.5 + 0.49 * rng.unit();
            let mut rest: Vec<f64> = (1..n).map(|_| rng.unit() + 0.01).collect();
            let rsum: f64 = rest.iter().sum();
            for r in &mut rest {
                *r *= (1.0 - top) / rsum;
            }
            let mut p = vec![top];
            p.extend(rest);
            let bound = peaked_spectral_bound(&p).unwrap();
            let lambda = power_iteration_lambda(&p);
            assert!(lambda <= bound + 1e-9, "trial {trial}: {lambda} > {bound}");
        }
    }

    #[test]
    fn peaked_bound_is_tight_for_two_points() {
        for &q in &[0.5, 0.6, 0.8, 0.95] {
            let p = [q, 1.0 - q];
            let bound = peaked_spectral_bound(&p).unwrap();
            let lambda = power_iteration_lambda(&p);
            assert!((bound - lambda).abs() < 1e-7, "q {q}: {bound} vs {lambda}");
        }
    }

    fn power_iteration_lambda(p: &[f64]) -> f64 {
        let n = p.len();
        let apply = |v: &[f64]| -> Vec<f64> {
            let pv: f64 = p.iter().zip(v).map(|(a, b)| a * b).sum();
            (0..n).map(|i| p[i] * v[i] - p[i] * pv).collect()
        };
        let mut rng = XorShift::new(9);
        let mut v: Vec<f64> = (0..n).map(|_| rng.signed(1.0) + 0.1).collect();
        let mut lambda = 0.0;
        for _ in 0..4000 {
            let w = apply(&v);
            let norm = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm == 0.0 {
                return 0.0;
            }
            lambda = v.iter().zip(&w).map(|(a, b)| a * b).sum::<f64>()
                / v.iter().map(|a| a * a).sum::<f64>();
            v = w.into_iter().map(|x| x / norm).collect();
        }
        lambda
    }

    #[test]
    fn kl_or_none_honours_the_switch() {
        let a0 = softmax(&[0.1, 0.9, -0.4]);
        let ds = [0.2, -0.3, 0.5];
        let on = kl_or_none(&Options::default(), &a0, &ds).unwrap();
        assert_eq!(on, Some(kl_identity(&a0, &ds).unwrap()));
        assert_eq!(kl_or_none(&Options::OFF, &a0, &ds).unwrap(), None);
    }

    #[test]
    fn invalid_inputs_are_errors_not_panics() {
        let a0 = softmax(&[0.0, 1.0]);
        assert!(kl_identity(&[], &[]).is_err());
        assert!(kl_identity(&a0, &[0.1]).is_err());
        assert!(
            kl_identity(&[0.5, 0.2], &[0.0, 0.0]).is_err(),
            "row must sum to one"
        );
        assert!(kl_identity(&a0, &[f64::NAN, 0.0]).is_err());
        assert!(e_alpha(0.0, 1.0).is_err());
        assert!(e_alpha(1.5, 1.0).is_err());
        assert!(e_alpha(0.5, f64::INFINITY).is_err());
        assert!(core_tail_bounds(&a0, &[0.0, 0.0], 0).is_err());
        assert!(
            peaked_spectral_bound(&[0.4, 0.35, 0.25]).is_err(),
            "needs max >= 0.5"
        );
    }
}
