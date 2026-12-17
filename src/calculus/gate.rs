// SPDX-License-Identifier: AGPL-3.0-only
//! Law IV: hedged Cantelli e-process and stratified four-channel test (paper v8.1, Theorem IV).
//!
//! The null is "the candidate is good": `E[X_b | past] >= tau` with `Var <= var`. Rejecting it
//! is evidence of a drop. A channel is an e-process `K_t = prod_b E_b`; each factor is
//! non-negative and has conditional mean at most 1 under the null, so by Ville's inequality
//! `P(sup_t K_t >= 1/eta) <= eta`. The four channels are intersected (intersection-union
//! test): the rejection is sticky and fires only when every channel's product is at least
//! `1/eta`, so the level stays `eta`.
//!
//! Channels: `mean` (the stratified macro-block means), `tail` and `aa` (caller-supplied
//! Cantelli streams), and `recall` (a Bernoulli needle stream).
//! shortcut: the paper's exact RU-tail and J_{0.5}^AA definitions are not in THME-3212, so the
//! caller prepares those two streams. The bet window (20) is a tuning choice; any predictable
//! bet keeps validity, but only the window changes the power.

use std::collections::VecDeque;

use super::Options;
use crate::engine::error::{ensure_finite, EngineError, EngineResult};
use crate::quality::gate::CriterionOutcome;

/// Hedge weight `gamma` of the Cantelli factor (paper default).
pub const DEFAULT_GAMMA: f64 = 0.98;
/// Cap on the predictable bet `beta_b`.
const BETA_MAX: f64 = 1.0;
/// Number of past observations the predictable bet looks at.
const WINDOW: usize = 20;

/// What the test is about: the null margin, the variance bound and the recall rate under null.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Spec {
    pub tau: f64,
    pub var: f64,
    pub recall_p0: f64,
    pub eta: f64,
}

/// One time step: a value for each Cantelli channel and the needle outcome.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Step {
    pub mean: f64,
    pub tail: f64,
    pub aa: f64,
    pub recall: bool,
}

/// Final state of the test: the log-product of each channel and the sticky decision.
#[derive(Debug, Clone, PartialEq)]
pub struct GateOutcome {
    pub rejected: bool,
    pub steps: usize,
    /// `[mean, tail, aa, recall]` log-products `ln K_t`.
    pub log_k: [f64; 4],
}

/// Cantelli channel: `E_b = (1-g) + g max(0, 1 + beta (tau - X))^2 / (1 + beta^2 var)`.
#[derive(Debug, Clone)]
struct Cantelli {
    tau: f64,
    var: f64,
    window: VecDeque<f64>,
    sum: f64,
    log_k: f64,
}

impl Cantelli {
    fn new(tau: f64, var: f64) -> Self {
        Self {
            tau,
            var,
            window: VecDeque::with_capacity(WINDOW + 1),
            sum: 0.0,
            log_k: 0.0,
        }
    }

    fn observe(&mut self, x: f64) {
        // Predictable bet: built only from past values, so it is F_{b-1}-measurable.
        let mu = if self.window.is_empty() {
            self.tau
        } else {
            self.sum / self.window.len() as f64
        };
        let d = (self.tau - mu).max(0.0);
        let beta = (d / (self.var + d * d)).min(BETA_MAX);
        let z = (1.0 + beta * (self.tau - x)).max(0.0);
        let e = (1.0 - DEFAULT_GAMMA) + DEFAULT_GAMMA * z * z / (1.0 + beta * beta * self.var);
        self.log_k += e.ln();
        self.window.push_back(x);
        self.sum += x;
        if self.window.len() > WINDOW {
            if let Some(old) = self.window.pop_front() {
                self.sum -= old;
            }
        }
    }
}

/// Needle-recall channel: `E_i = 1 + lambda (y_i - p0)` with `lambda` in `[-1/(1-p0), 0]`.
/// The null is "recall >= p0", so `lambda <= 0` keeps `E[E_i] <= 1`.
#[derive(Debug, Clone)]
struct Recall {
    p0: f64,
    window: VecDeque<bool>,
    hits: usize,
    log_k: f64,
}

impl Recall {
    fn new(p0: f64) -> Self {
        Self {
            p0,
            window: VecDeque::with_capacity(WINDOW + 1),
            hits: 0,
            log_k: 0.0,
        }
    }

    fn observe(&mut self, y: bool) {
        let recent = if self.window.is_empty() {
            self.p0
        } else {
            self.hits as f64 / self.window.len() as f64
        };
        let lambda =
            -((self.p0 - recent).max(0.0) / (self.p0 * (1.0 - self.p0))).min(1.0 / (1.0 - self.p0));
        let e = 1.0 + lambda * (f64::from(u8::from(y)) - self.p0);
        self.log_k += e.ln();
        self.window.push_back(y);
        self.hits += usize::from(y);
        if self.window.len() > WINDOW {
            if let Some(old) = self.window.pop_front() {
                self.hits -= usize::from(old);
            }
        }
    }
}

/// The four-channel test.
#[derive(Debug, Clone)]
pub struct HedgedGate {
    threshold: f64,
    mean: Cantelli,
    tail: Cantelli,
    aa: Cantelli,
    recall: Recall,
    steps: usize,
    rejected: bool,
}

impl HedgedGate {
    pub fn new(spec: Spec) -> EngineResult<Self> {
        let ok = spec.tau.is_finite()
            && spec.var.is_finite()
            && spec.var > 0.0
            && spec.recall_p0 > 0.0
            && spec.recall_p0 < 1.0
            && spec.eta > 0.0
            && spec.eta < 1.0;
        if !ok {
            return Err(EngineError::InvalidInput(
                "need finite tau, var > 0, recall_p0 in (0,1), eta in (0,1)".into(),
            ));
        }
        Ok(Self {
            threshold: (1.0 / spec.eta).ln(),
            mean: Cantelli::new(spec.tau, spec.var),
            tail: Cantelli::new(spec.tau, spec.var),
            aa: Cantelli::new(spec.tau, spec.var),
            recall: Recall::new(spec.recall_p0),
            steps: 0,
            rejected: false,
        })
    }

    /// Feeds one step. Once all four products reach `1/eta` the rejection stays (Ville).
    pub fn observe(&mut self, step: Step) -> EngineResult<()> {
        ensure_finite("test stream", &[step.mean, step.tail, step.aa])?;
        self.mean.observe(step.mean);
        self.tail.observe(step.tail);
        self.aa.observe(step.aa);
        self.recall.observe(step.recall);
        self.steps += 1;
        let t = self.threshold;
        if [
            self.mean.log_k,
            self.tail.log_k,
            self.aa.log_k,
            self.recall.log_k,
        ]
        .iter()
        .all(|&k| k >= t)
        {
            self.rejected = true;
        }
        Ok(())
    }

    pub fn outcome(&self) -> GateOutcome {
        GateOutcome {
            rejected: self.rejected,
            steps: self.steps,
            log_k: [
                self.mean.log_k,
                self.tail.log_k,
                self.aa.log_k,
                self.recall.log_k,
            ],
        }
    }
}

/// Runs the test over `steps`. Returns `None` when [`Options::hedged_gate`] is off.
pub fn run_if_enabled(
    opts: &Options,
    spec: Spec,
    steps: &[Step],
) -> Option<EngineResult<GateOutcome>> {
    opts.hedged_gate.then(|| run(spec, steps))
}

/// The hedged test as a quality-gate channel for `GateSpec::judge_with_channels`. `None` when
/// [`Options::hedged_gate`] is off; `not measured` when `steps` is empty (which fails the gate).
pub fn channel_if_enabled(
    opts: &Options,
    spec: Spec,
    steps: &[Step],
    metric: &str,
) -> Option<EngineResult<CriterionOutcome>> {
    opts.hedged_gate
        .then(|| run(spec, steps).map(|o| criterion_outcome(&o, metric)))
}

/// Runs the test over `steps` unconditionally.
pub fn run(spec: Spec, steps: &[Step]) -> EngineResult<GateOutcome> {
    let mut gate = HedgedGate::new(spec)?;
    for &s in steps {
        gate.observe(s)?;
    }
    Ok(gate.outcome())
}

/// Stratified macro-block means: `deciles` has ten rows (one per position decile), each of
/// the same length `M`. Macro-block `m` takes one item from every decile, at a seeded
/// per-decile permutation `pi_d(m)`, and its value is the mean of those ten items.
/// shortcut: the permutation is seeded, not a random sample; blocks are assumed to be
/// independent after the shuffle, which is not proven.
pub fn stratified_means(deciles: &[Vec<f64>], seed: u64) -> EngineResult<Vec<f64>> {
    if deciles.len() != 10 {
        return Err(EngineError::InvalidInput(format!(
            "expected 10 deciles, got {}",
            deciles.len()
        )));
    }
    let m = deciles[0].len();
    if m == 0 || deciles.iter().any(|d| d.len() != m) {
        return Err(EngineError::InvalidInput(
            "every decile needs the same non-zero length".into(),
        ));
    }
    let mut out = vec![0.0; m];
    for (d, items) in deciles.iter().enumerate() {
        let perm = seeded_permutation(m, seed ^ (d as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
        for (slot, &i) in out.iter_mut().zip(&perm) {
            *slot += items[i] / 10.0;
        }
    }
    ensure_finite("stratified mean", &out)?;
    Ok(out)
}

/// Fisher-Yates shuffle of `0..n` driven by xorshift64 (`seed` 0 is remapped).
fn seeded_permutation(n: usize, seed: u64) -> Vec<usize> {
    let mut s = if seed == 0 {
        0x2545_f491_4f6c_dd1d
    } else {
        seed
    };
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        let j = (s % (i as u64 + 1)) as usize;
        perm.swap(i, j);
    }
    perm
}

/// Adapter for the three-state quality gate: a rejection is a `fail`; no rejection is
/// `inconclusive`, never a `pass`, since a sequential test that does not reject proves
/// nothing about quality. Zero steps is `not measured`.
/// Feed the result to `GateSpec::judge_with_channels`.
pub fn criterion_outcome(outcome: &GateOutcome, metric: &str) -> CriterionOutcome {
    let status = match (outcome.steps, outcome.rejected) {
        (0, _) => "not measured",
        (_, true) => "fail",
        (_, false) => "inconclusive",
    };
    CriterionOutcome {
        metric: metric.to_string(),
        status,
        baseline: None,
        candidate: None,
        degradation: None,
        relative_degradation: None,
        degradation_interval: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: Spec = Spec {
        tau: 0.5,
        var: 0.25,
        recall_p0: 0.5,
        eta: 0.1,
    };
    const RUNS: usize = 20_000;
    const T: usize = 200;

    fn unit(s: &mut u64) -> f64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        (*s >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Null stream: Bernoulli(0.5) everywhere, so E[X] = tau and Var = var exactly.
    fn null_step(s: &mut u64) -> Step {
        Step {
            mean: f64::from(u8::from(unit(s) < 0.5)),
            tail: f64::from(u8::from(unit(s) < 0.5)),
            aa: f64::from(u8::from(unit(s) < 0.5)),
            recall: unit(s) < 0.5,
        }
    }

    #[test]
    fn false_reject_rate_under_the_null_stays_below_eta() {
        let mut s = 0x51_u64;
        let mut rejects = 0;
        for _ in 0..RUNS {
            let steps: Vec<Step> = (0..T).map(|_| null_step(&mut s)).collect();
            if run(SPEC, &steps).unwrap().rejected {
                rejects += 1;
            }
        }
        let rate = rejects as f64 / RUNS as f64;
        assert!(rate <= SPEC.eta + 0.01, "false reject rate {rate}");
    }

    /// Always-valid: a single Cantelli channel on a skewed, cap-free null (mean tau, var 0.25,
    /// values 0.33 w.p. 0.9 and 2.0 w.p. 0.1). Rejection at any time must stay within eta.
    #[test]
    fn product_exceeds_one_over_eta_at_most_eta_of_the_time() {
        let a = 1.0 / 6.0;
        let mut s = 0x77_u64;
        let mut crossings = 0;
        let threshold = (1.0 / SPEC.eta).ln();
        for _ in 0..RUNS {
            let mut c = Cantelli::new(SPEC.tau, SPEC.var);
            let mut crossed = false;
            for _ in 0..T {
                let x = if unit(&mut s) < 0.9 {
                    SPEC.tau - a
                } else {
                    SPEC.tau + 9.0 * a
                };
                c.observe(x);
                crossed |= c.log_k >= threshold;
            }
            crossings += usize::from(crossed);
        }
        let rate = crossings as f64 / RUNS as f64;
        assert!(rate <= SPEC.eta + 0.01, "crossing rate {rate}");
    }

    /// 400 good steps (value 0.9, recall yes), then 40 steps at 0 (recall no).
    fn late_drop() -> Vec<Step> {
        let good = Step {
            mean: 0.9,
            tail: 0.9,
            aa: 0.9,
            recall: true,
        };
        let bad = Step {
            mean: 0.0,
            tail: 0.0,
            aa: 0.0,
            recall: false,
        };
        let mut v = vec![good; 400];
        v.extend(vec![bad; 40]);
        v
    }

    #[test]
    fn late_drop_is_rejected_while_a_prefix_mean_test_passes_it() {
        let steps = late_drop();
        let out = run(SPEC, &steps).unwrap();
        assert!(out.rejected, "log K {:?}", out.log_k);
        // Naive sequential prefix test: reject when the mean of everything so far is below tau.
        let prefix_mean = steps.iter().map(|s| s.mean).sum::<f64>() / steps.len() as f64;
        assert!(
            prefix_mean >= SPEC.tau,
            "prefix mean {prefix_mean} would reject"
        );
    }

    #[test]
    fn good_stream_never_moves_the_product() {
        let good = Step {
            mean: 0.9,
            tail: 0.9,
            aa: 0.9,
            recall: true,
        };
        let out = run(SPEC, &vec![good; T]).unwrap();
        assert!(!out.rejected);
        assert!(
            out.log_k.iter().all(|&k| k.abs() < 1e-12),
            "{:?}",
            out.log_k
        );
    }

    #[test]
    fn stratified_means_take_one_item_per_decile() {
        let deciles: Vec<Vec<f64>> = (0..10)
            .map(|d| (0..4).map(|i| (d * 4 + i) as f64).collect())
            .collect();
        let out = stratified_means(&deciles, 9).unwrap();
        assert_eq!(out.len(), 4);
        let total: f64 = out.iter().sum();
        let all: f64 = deciles.iter().flatten().sum::<f64>() / 10.0;
        assert!((total - all).abs() < 1e-9, "{total} vs {all}");
        assert!(stratified_means(&deciles[..9], 1).is_err());
        assert!(stratified_means(&vec![vec![]; 10], 1).is_err());
    }

    #[test]
    fn hedged_channel_only_tightens_the_quality_gate_verdict() {
        use crate::quality::gate::{Criterion, GateSpec, Measure};
        let gate = GateSpec {
            name: "demo".into(),
            version: 1,
            criteria: vec![Criterion {
                metric: "perplexity".into(),
                lower_is_better: true,
                max_abs: Some(0.5),
                max_rel: None,
                switch_at: None,
            }],
        };
        let pass = [Measure::new("perplexity", 20.0, 20.1)];
        let fail = [Measure::new("perplexity", 20.0, 22.0)];
        let late = late_drop();
        let good = vec![
            Step {
                mean: 0.9,
                tail: 0.9,
                aa: 0.9,
                recall: true,
            };
            T
        ];
        // Switch off: no channel, so the verdict is the plain judge.
        assert!(channel_if_enabled(&Options::OFF, SPEC, &late, "hedged").is_none());
        let plain = gate.judge(&pass);
        assert!(plain.accepted);
        // Switch on, drop stream: the rejection turns a pass into a fail, never the reverse.
        let drop = channel_if_enabled(&Options::default(), SPEC, &late, "hedged")
            .unwrap()
            .unwrap();
        assert_eq!(drop.status, "fail");
        let v = gate.judge_with_channels(&pass, std::slice::from_ref(&drop));
        assert!(!v.accepted && !v.inconclusive);
        // Switch on, no rejection: a pass becomes inconclusive, never a pass.
        let calm = channel_if_enabled(&Options::default(), SPEC, &good, "hedged")
            .unwrap()
            .unwrap();
        assert_eq!(calm.status, "inconclusive");
        let v = gate.judge_with_channels(&pass, std::slice::from_ref(&calm));
        assert!(!v.accepted && v.inconclusive);
        // A base fail stays a fail whatever a channel says, including a channel `pass`.
        let mut extra_pass = calm.clone();
        extra_pass.status = "pass";
        let v = gate.judge_with_channels(&fail, &[extra_pass]);
        assert!(!v.accepted && !v.inconclusive);
        assert_eq!(gate.judge_with_channels(&pass, &[]), plain);
    }

    #[test]
    fn off_switch_validation_and_adapter() {
        let steps = late_drop();
        assert!(run_if_enabled(&Options::OFF, SPEC, &steps).is_none());
        assert!(run_if_enabled(&Options::default(), SPEC, &steps).is_some());
        assert!(HedgedGate::new(Spec { eta: 0.0, ..SPEC }).is_err());
        assert!(HedgedGate::new(Spec { var: 0.0, ..SPEC }).is_err());
        let nan = Step {
            mean: f64::NAN,
            tail: 0.0,
            aa: 0.0,
            recall: true,
        };
        assert!(HedgedGate::new(SPEC).unwrap().observe(nan).is_err());
        let dropped = run(SPEC, &steps).unwrap();
        assert_eq!(criterion_outcome(&dropped, "m").status, "fail");
        let none = run(SPEC, &[]).unwrap();
        assert_eq!(criterion_outcome(&none, "m").status, "not measured");
    }
}
