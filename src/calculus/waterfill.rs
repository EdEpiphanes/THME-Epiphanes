// SPDX-License-Identifier: AGPL-3.0-only
//! Law III: discrete corner linearization and KV bit water-filling (paper v8.1, Theorem III).
//!
//! Each KV mode `i` has a sensitivity `psi`, a retention `rho` and a variance `sigma2`. Its
//! distortion at `b` bits is `D_i = c_q sigma2 2^(-2b)`, and the score loss is
//! `sum_i Psi_i D_i` with `Psi_i = psi gamma rho`. Minimising that loss under a total bit budget
//! gives the water level `nu` and `b_i* = max(0, 0.5 log2(w_i / nu))`, where
//! `w_i = Psi_i c_q sigma2_i`. On every active mode (`b_i* > 0`), `Psi_i D_i* = nu`.
//!
//! Integer plans use a bit menu. The closed form is floored onto the menu, then repaired to
//! the budget and improved greedily. The result is never worse than the best uniform menu
//! plan (checked in [`plan`]). The exact DP ([`crate::engine::alloc::min_cost_choice`]) is the
//! oracle in the tests. Nothing here is a measured quality result; it is an allocator.

use super::Options;
use crate::engine::error::{ensure_finite, EngineError, EngineResult};

/// Bit widths a KV mode may take when no menu is given.
pub const DEFAULT_MENU: [u8; 4] = [2, 3, 4, 8];

/// One KV mode (a layer's K or V channel group, or one token block).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Mode {
    /// Sensitivity `psi` of the score to this mode's distortion (Pontryagin adjoint).
    pub psi: f64,
    /// Retention `rho` of this mode.
    pub rho: f64,
    /// Variance `sigma^2` of this mode's coefficients.
    pub sigma2: f64,
}

/// A plan on the bit menu.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// Bits per mode, in input order. Each value is a menu entry.
    pub bits: Vec<u8>,
    /// Total bits used (at most the budget).
    pub used: u64,
    /// Score loss `sum_i Psi_i c_q sigma2_i 2^(-2 b_i)` of this plan.
    pub loss: f64,
    /// Water level of the continuous solution the plan was rounded from.
    pub water_level: f64,
}

/// Numerator `w_i = psi gamma rho c_q sigma2` of the water-filling rule.
fn weight(m: &Mode, gamma: f64, c_q: f64) -> f64 {
    m.psi * gamma * m.rho * c_q * m.sigma2
}

fn validate(modes: &[Mode], gamma: f64, c_q: f64) -> EngineResult<()> {
    // shortcut: finite and non-negative checks only; no upper bound on the inputs.
    if !(gamma.is_finite() && gamma > 0.0 && c_q.is_finite() && c_q > 0.0) {
        return Err(EngineError::InvalidInput(
            "gamma and c_q must be finite and positive".into(),
        ));
    }
    for (i, m) in modes.iter().enumerate() {
        let ok = [m.psi, m.rho, m.sigma2]
            .iter()
            .all(|v| v.is_finite() && *v >= 0.0);
        if !ok {
            return Err(EngineError::InvalidInput(format!(
                "mode {i} needs finite non-negative psi, rho and sigma2"
            )));
        }
    }
    Ok(())
}

/// Continuous water-filling: bits per mode and the water level `nu` that meets `budget`.
///
/// Solves `sum_i max(0, 0.5 log2(w_i / nu)) = budget` by bisection on `log2(nu)`. When no
/// mode has a positive weight the budget cannot be spent and every bit count is zero.
pub fn continuous_bits(
    modes: &[Mode],
    gamma: f64,
    c_q: f64,
    budget: f64,
) -> EngineResult<(Vec<f64>, f64)> {
    validate(modes, gamma, c_q)?;
    if !(budget.is_finite() && budget >= 0.0) {
        return Err(EngineError::InvalidInput(
            "budget must be finite and non-negative".into(),
        ));
    }
    let w: Vec<f64> = modes.iter().map(|m| weight(m, gamma, c_q)).collect();
    let w_max = w.iter().copied().fold(0.0_f64, f64::max);
    let Some(w_min) = w.iter().copied().filter(|&v| v > 0.0).reduce(f64::min) else {
        return Ok((vec![0.0; modes.len()], w_max));
    };
    let bits_at = |log_nu: f64| -> f64 {
        w.iter()
            .filter(|&&v| v > 0.0)
            .map(|&v| (0.5 * (v.log2() - log_nu)).max(0.0))
            .sum()
    };
    // At the top, nothing is spent; at the bottom, every active mode takes >= 64 bits.
    let hi = w_max.log2();
    let lo = w_min.log2() - 128.0;
    if bits_at(lo) < budget {
        return Err(EngineError::Infeasible(format!(
            "budget {budget} is more than the modes can take"
        )));
    }
    let (mut lo, mut hi) = (lo, hi);
    for _ in 0..200 {
        let mid = 0.5 * (lo + hi);
        if bits_at(mid) > budget {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let log_nu = 0.5 * (lo + hi);
    let bits = w
        .iter()
        .map(|&v| {
            if v > 0.0 {
                (0.5 * (v.log2() - log_nu)).max(0.0)
            } else {
                0.0
            }
        })
        .collect();
    Ok((bits, log_nu.exp2()))
}

/// Score loss `sum_i w_i 2^(-2 b_i)` of a bit assignment (one entry per mode).
pub fn loss(modes: &[Mode], bits: &[u8], gamma: f64, c_q: f64) -> EngineResult<f64> {
    validate(modes, gamma, c_q)?;
    if bits.len() != modes.len() {
        return Err(EngineError::InvalidInput(format!(
            "{} bit counts for {} modes",
            bits.len(),
            modes.len()
        )));
    }
    Ok(modes
        .iter()
        .zip(bits)
        .map(|(m, &b)| weight(m, gamma, c_q) * (-2.0 * f64::from(b)).exp2())
        .sum())
}

/// Integer plan on `menu` that spends at most `budget` bits.
///
/// Returns the better of the greedy rounding and the best uniform menu plan, so the result is
/// never worse than uniform. Fails with `Infeasible` when even the lightest menu plan
/// exceeds the budget.
pub fn plan(modes: &[Mode], gamma: f64, c_q: f64, budget: u64, menu: &[u8]) -> EngineResult<Plan> {
    validate(modes, gamma, c_q)?;
    let mut menu = menu.to_vec();
    menu.sort_unstable();
    menu.dedup();
    let (Some(&lo), Some(&hi)) = (menu.first(), menu.last()) else {
        return Err(EngineError::InvalidInput("the bit menu is empty".into()));
    };
    let n = modes.len() as u64;
    if budget < u64::from(lo) * n || budget > u64::from(hi) * n {
        return Err(EngineError::Infeasible(format!(
            "budget {budget} is outside [{}, {}] for {n} modes",
            u64::from(lo) * n,
            u64::from(hi) * n
        )));
    }
    let (_, water_level) = continuous_bits(modes, gamma, c_q, budget as f64)?;
    let w: Vec<f64> = modes.iter().map(|m| weight(m, gamma, c_q)).collect();
    let loss_at = |i: usize, b: u8| w[i] * (-2.0 * f64::from(b)).exp2();
    let used = |bits: &[u8]| bits.iter().map(|&b| u64::from(b)).sum::<u64>();
    // Menu rounding by a Lagrange multiplier: each mode takes the entry that minimises
    // loss + lambda * bits. Bisection on lambda (log2 domain) gives the largest spend that
    // still fits. This beats flooring the continuous optimum, which wastes bits on the
    // heaviest modes.
    let assign = |t: f64| -> Vec<u8> {
        let lambda = t.exp2();
        w.iter()
            .enumerate()
            .map(|(i, _)| {
                menu.iter()
                    .copied()
                    .min_by(|&a, &b| {
                        let ca = loss_at(i, a) + lambda * f64::from(a);
                        let cb = loss_at(i, b) + lambda * f64::from(b);
                        ca.total_cmp(&cb)
                    })
                    .unwrap_or(lo)
            })
            .collect()
    };
    // Invariant: assign(hi) fits the budget (at a huge lambda every mode takes `lo`).
    let (mut t_lo, mut t_hi) = (-1000.0_f64, 1000.0_f64);
    for _ in 0..200 {
        let mid = 0.5 * (t_lo + t_hi);
        if used(&assign(mid)) > budget {
            t_lo = mid;
        } else {
            t_hi = mid;
        }
    }
    let mut bits = assign(t_hi);
    // Spend what is left: move a mode to any higher entry that fits and gains the most loss
    // reduction per extra bit.
    loop {
        let spent = used(&bits);
        let mut best: Option<(usize, u8, f64)> = None;
        for (i, &b) in bits.iter().enumerate() {
            for &higher in menu.iter().filter(|&&m| m > b) {
                let extra = u64::from(higher - b);
                if spent + extra > budget {
                    continue;
                }
                let gain = (loss_at(i, b) - loss_at(i, higher)) / extra as f64;
                if best.is_none_or(|(_, _, g)| gain > g) {
                    best = Some((i, higher, gain));
                }
            }
        }
        match best {
            Some((i, higher, gain)) if gain > 0.0 => bits[i] = higher,
            _ => break,
        }
    }
    // Exchange: move one mode up and another down when the budget still holds and the loss
    // falls. Each accepted move strictly lowers the loss, so the loop ends.
    // shortcut: the search is O(n^2 |menu|^2) per move, fine for tens of modes; use the exact
    // DP (`engine::alloc`) for much larger mode counts.
    loop {
        let spent = i64::try_from(used(&bits)).unwrap_or(i64::MAX);
        let cap = i64::try_from(budget).unwrap_or(i64::MAX);
        let mut best: Option<(usize, u8, usize, u8, f64)> = None;
        for (i, &bi) in bits.iter().enumerate() {
            for &hi in menu.iter().filter(|&&m| m > bi) {
                for (j, &bj) in bits.iter().enumerate().filter(|&(j, _)| j != i) {
                    for &lj in menu.iter().filter(|&&m| m < bj) {
                        let change =
                            i64::from(hi) - i64::from(bi) - (i64::from(bj) - i64::from(lj));
                        if spent + change > cap {
                            continue;
                        }
                        let delta =
                            loss_at(i, hi) - loss_at(i, bi) + loss_at(j, lj) - loss_at(j, bj);
                        if delta < -1e-12 && best.is_none_or(|b| delta < b.4) {
                            best = Some((i, hi, j, lj, delta));
                        }
                    }
                }
            }
        }
        match best {
            Some((i, hi, j, lj, _)) => {
                bits[i] = hi;
                bits[j] = lj;
            }
            None => break,
        }
    }
    // Never worse than the best uniform menu plan that fits.
    let greedy_loss = loss(modes, &bits, gamma, c_q)?;
    if let Some(u) = menu
        .iter()
        .copied()
        .filter(|&m| u64::from(m) * n <= budget)
        .max()
    {
        let uniform = vec![u; modes.len()];
        if loss(modes, &uniform, gamma, c_q)? < greedy_loss {
            bits = uniform;
        }
    }
    let total_loss = loss(modes, &bits, gamma, c_q)?;
    Ok(Plan {
        used: used(&bits),
        bits,
        loss: total_loss,
        water_level,
    })
}

/// Discrete corner linearization gap `|sqrt(sum_f eps_f x_f) - sum_f sqrt(eps_f) x_f|`.
///
/// Zero for every one-hot selector (`x` has one 1 and zeros); the gap is not zero in general
/// for other `x`. Fails on a length mismatch, a non-finite value, a negative `eps`, or a
/// negative `sum_f eps_f x_f`.
pub fn corner_linearization_gap(eps: &[f64], x: &[f64]) -> EngineResult<f64> {
    if eps.len() != x.len() {
        return Err(EngineError::InvalidInput(format!(
            "{} eps values for {} selector entries",
            eps.len(),
            x.len()
        )));
    }
    ensure_finite("eps", eps)?;
    ensure_finite("x", x)?;
    if eps.iter().any(|&e| e < 0.0) {
        return Err(EngineError::InvalidInput("eps must be non-negative".into()));
    }
    let inside: f64 = eps.iter().zip(x).map(|(e, v)| e * v).sum();
    if inside < 0.0 {
        return Err(EngineError::InvalidInput(
            "sum of eps times x must be non-negative".into(),
        ));
    }
    let outside: f64 = eps.iter().zip(x).map(|(e, v)| e.sqrt() * v).sum();
    Ok((inside.sqrt() - outside).abs())
}

/// Runs [`plan`] only when [`Options::kv_waterfill`] is on; `None` when the law is off.
pub fn plan_if_enabled(
    opts: &Options,
    modes: &[Mode],
    gamma: f64,
    c_q: f64,
    budget: u64,
    menu: &[u8],
) -> Option<EngineResult<Plan>> {
    opts.kv_waterfill
        .then(|| plan(modes, gamma, c_q, budget, menu))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine::alloc::{min_cost_choice, Choice};

    /// Deterministic xorshift64 in [0, 1), for reproducible random instances.
    fn unit(s: &mut u64) -> f64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 11) as f64 / (1u64 << 53) as f64
    }

    fn random_modes(s: &mut u64, n: usize) -> Vec<Mode> {
        (0..n)
            .map(|_| Mode {
                psi: 0.1 + unit(s) * 2.0,
                rho: 0.2 + unit(s) * 0.8,
                sigma2: (unit(s) * 4.0).powi(2) + 1e-3,
            })
            .collect()
    }

    #[test]
    fn closed_form_meets_the_budget_and_clamps_at_zero() {
        let modes = vec![
            Mode {
                psi: 1.0,
                rho: 1.0,
                sigma2: 1.0,
            },
            Mode {
                psi: 1.0,
                rho: 1.0,
                sigma2: 1e-9,
            },
            Mode {
                psi: 0.0,
                rho: 1.0,
                sigma2: 1.0,
            },
        ];
        let (bits, nu) = continuous_bits(&modes, 1.0, 1.0, 6.0).unwrap();
        let total: f64 = bits.iter().sum();
        assert!((total - 6.0).abs() < 1e-9, "total {total}");
        assert_eq!(bits[1], 0.0, "tiny variance takes no bits");
        assert_eq!(bits[2], 0.0, "zero sensitivity takes no bits");
        assert!(nu > 0.0);
    }

    #[test]
    fn psi_times_distortion_is_the_water_level_on_active_modes() {
        let mut s = 0x9e37_79b9_u64;
        for _ in 0..50 {
            let modes = random_modes(&mut s, 6);
            let (bits, nu) = continuous_bits(&modes, 0.9, 1.3, 20.0).unwrap();
            for (m, &b) in modes.iter().zip(&bits) {
                if b > 1e-9 {
                    let psi_d = m.psi * 0.9 * m.rho * 1.3 * m.sigma2 * (-2.0 * b).exp2();
                    assert!((psi_d / nu - 1.0).abs() < 1e-9, "{psi_d} vs {nu}");
                }
            }
        }
    }

    #[test]
    fn corner_linearization_is_exact_on_one_hot_selectors() {
        let mut s = 77_u64;
        for _ in 0..200 {
            let k = 2 + (unit(&mut s) * 6.0) as usize;
            let eps: Vec<f64> = (0..k).map(|_| unit(&mut s) * 10.0).collect();
            for pick in 0..k {
                let x: Vec<f64> = (0..k).map(|i| f64::from(u8::from(i == pick))).collect();
                let gap = corner_linearization_gap(&eps, &x).unwrap();
                assert!(gap < 1e-12, "gap {gap}");
            }
        }
        // Not one-hot: the identity is not expected to hold.
        let gap = corner_linearization_gap(&[1.0, 4.0], &[1.0, 1.0]).unwrap();
        assert!(gap > 0.1);
    }

    #[test]
    fn rounded_plan_keeps_budget_and_is_never_worse_than_uniform() {
        let mut s = 4242_u64;
        for _ in 0..200 {
            let n = 2 + (unit(&mut s) * 6.0) as usize;
            let modes = random_modes(&mut s, n);
            let budget = (n as u64) * 3 + (unit(&mut s) * 2.0 * n as f64) as u64;
            let p = plan(&modes, 0.95, 1.0, budget, &DEFAULT_MENU).unwrap();
            assert!(p.used <= budget);
            assert!(p.bits.iter().all(|b| DEFAULT_MENU.contains(b)));
            let uniform = DEFAULT_MENU
                .iter()
                .copied()
                .filter(|&u| u as u64 * n as u64 <= budget)
                .max()
                .unwrap_or(DEFAULT_MENU[0]);
            let uni_bits = vec![uniform; n];
            let uni = loss(&modes, &uni_bits, 0.95, 1.0).unwrap();
            assert!(p.loss <= uni * (1.0 + 1e-12), "{} > {uni}", p.loss);
        }
    }

    #[test]
    fn rounded_plan_is_close_to_the_exact_dp() {
        let mut s = 99_u64;
        let mut worst: f64 = 1.0;
        let mut exact = 0;
        for _ in 0..200 {
            let n = 2 + (unit(&mut s) * 4.0) as usize;
            let modes = random_modes(&mut s, n);
            let budget = (n as u64) * 4;
            let p = plan(&modes, 1.0, 1.0, budget, &DEFAULT_MENU).unwrap();
            let items: Vec<Vec<Choice>> = modes
                .iter()
                .map(|m| {
                    DEFAULT_MENU
                        .iter()
                        .map(|&b| Choice {
                            weight: u64::from(b),
                            cost: weight(m, 1.0, 1.0) * (-2.0 * f64::from(b)).exp2(),
                        })
                        .collect()
                })
                .collect();
            let dp = min_cost_choice(&items, budget).unwrap();
            assert!(p.loss >= dp.cost - 1e-12, "plan beats the exact DP");
            worst = worst.max(p.loss / dp.cost.max(1e-300));
            exact += usize::from(p.loss <= dp.cost * (1.0 + 1e-9) + 1e-300);
        }
        // Measured on this seed (200 instances, 2 to 5 modes): 179 equal the DP, worst 2.07.
        // shortcut: rounding is a heuristic, not the exact DP; the DP stays the oracle.
        assert!(exact >= 170, "only {exact}/200 match the DP");
        assert!(worst < 2.5, "worst ratio to DP {worst}");
    }

    #[test]
    fn off_switch_and_bad_inputs() {
        let modes = vec![Mode {
            psi: 1.0,
            rho: 1.0,
            sigma2: 1.0,
        }];
        assert!(plan_if_enabled(&Options::OFF, &modes, 1.0, 1.0, 4, &DEFAULT_MENU).is_none());
        assert!(plan_if_enabled(&Options::default(), &modes, 1.0, 1.0, 4, &DEFAULT_MENU).is_some());
        let neg = vec![Mode {
            psi: -1.0,
            rho: 1.0,
            sigma2: 1.0,
        }];
        assert!(matches!(
            continuous_bits(&neg, 1.0, 1.0, 2.0),
            Err(EngineError::InvalidInput(_))
        ));
        // One mode cannot take fewer than the lightest menu entry.
        assert!(matches!(
            plan(&modes, 1.0, 1.0, 1, &DEFAULT_MENU),
            Err(EngineError::Infeasible(_))
        ));
    }
}
