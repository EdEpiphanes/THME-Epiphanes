// SPDX-License-Identifier: AGPL-3.0-only
//! The quality gate (roadmap v0.2.8.1).
//!
//! A gate is versioned data: a name, a version and one or more criteria. Each criterion names a
//! metric, its direction, and the degradation it allows as an absolute margin, a relative
//! margin, or both (both must hold). Every report records the gate's name, version and content
//! hash, so a result is never re-labelled under a different gate. A criterion whose metric was
//! not measured fails as `not measured`; nothing passes by omission.
//!
//! Every gate decision in THME goes through [`GateSpec::judge`].

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::path::Path;

/// One requirement of a gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Criterion {
    /// Metric name as the measuring tool reports it, e.g. `perplexity`, `cross_entropy_nats`.
    pub metric: String,
    /// `true` for losses and perplexity, `false` for accuracies and scores.
    pub lower_is_better: bool,
    /// Largest allowed degradation in the metric's own units.
    #[serde(default)]
    pub max_abs: Option<f64>,
    /// Largest allowed degradation as a fraction of the baseline (0.01 = 1%).
    #[serde(default)]
    pub max_rel: Option<f64>,
    /// Two-regime rule (gate v2): when set, a baseline whose absolute value is below this uses
    /// `max_abs` alone and a baseline at or above it uses `max_rel` alone (a relative margin
    /// misbehaves near zero, an absolute one is too strict for high baselines). Requires both
    /// margins. Absent in v1 gates, so their canonical JSON and hash do not change.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub switch_at: Option<f64>,
}

/// A versioned quality gate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GateSpec {
    pub name: String,
    pub version: u32,
    pub criteria: Vec<Criterion>,
}

/// One measured metric: its value on the baseline and on the candidate, and optionally a
/// confidence interval for the degradation (positive = worse, in the metric's units).
#[derive(Debug, Clone, PartialEq)]
pub struct Measure {
    pub metric: String,
    pub baseline: f64,
    pub candidate: f64,
    pub degradation_interval: Option<(f64, f64)>,
}

impl Measure {
    /// A point measurement: judged as pass or fail, never inconclusive.
    pub fn new(metric: &str, baseline: f64, candidate: f64) -> Self {
        Self {
            metric: metric.to_string(),
            baseline,
            candidate,
            degradation_interval: None,
        }
    }

    /// A measurement with an interval for the degradation: judged pass, fail or inconclusive.
    pub fn with_interval(metric: &str, baseline: f64, candidate: f64, low: f64, high: f64) -> Self {
        Self {
            degradation_interval: Some((low, high)),
            ..Self::new(metric, baseline, candidate)
        }
    }
}

/// The three possible gate decisions (dossier R.5): an interval that straddles the allowed
/// degradation is inconclusive, not a pass by luck.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Decision {
    Pass,
    Fail,
    Inconclusive,
}

/// How one criterion came out.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CriterionOutcome {
    pub metric: String,
    /// `pass`, `fail`, `inconclusive` or `not measured`.
    pub status: &'static str,
    pub baseline: Option<f64>,
    pub candidate: Option<f64>,
    /// Signed so that positive is worse, in the metric's units.
    pub degradation: Option<f64>,
    pub relative_degradation: Option<f64>,
    /// Confidence interval for the degradation, when one was measured.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub degradation_interval: Option<(f64, f64)>,
}

/// The gate's decision.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct GateVerdict {
    pub gate: String,
    pub gate_hash: String,
    pub accepted: bool,
    /// True when no criterion failed but at least one interval straddles its margin.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub inconclusive: bool,
    pub outcomes: Vec<CriterionOutcome>,
}

impl GateVerdict {
    pub fn decision(&self) -> Decision {
        if self.accepted {
            Decision::Pass
        } else if self.inconclusive {
            Decision::Inconclusive
        } else {
            Decision::Fail
        }
    }
}

/// Name of THME's default gate.
pub const DEFAULT_GATE: &str = "thme-perplexity";
/// Default absolute perplexity margin, as used by every committed measured report.
pub const DEFAULT_MAX_PPL_DELTA: f64 = 0.45;

impl GateSpec {
    /// A gate with one perplexity criterion and an absolute margin.
    pub fn perplexity(max_abs: f64) -> Self {
        Self {
            name: DEFAULT_GATE.into(),
            version: 1,
            criteria: vec![Criterion {
                metric: "perplexity".into(),
                lower_is_better: true,
                max_abs: Some(max_abs),
                max_rel: None,
                switch_at: None,
            }],
        }
    }

    /// Reads a gate from a JSON file and checks it.
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("Failed to read gate {path:?}"))?;
        let spec: Self = serde_json::from_str(&text)
            .with_context(|| format!("Gate file {path:?} is not a valid gate"))?;
        spec.validate()?;
        Ok(spec)
    }

    /// Refuses gates that cannot decide anything or would decide nonsense.
    pub fn validate(&self) -> Result<()> {
        if self.name.trim().is_empty() {
            bail!("A gate needs a name");
        }
        if self.criteria.is_empty() {
            bail!("Gate '{}' has no criteria", self.name);
        }
        let mut seen = BTreeSet::new();
        for c in &self.criteria {
            if !seen.insert(c.metric.as_str()) {
                bail!("Gate '{}' lists metric '{}' twice", self.name, c.metric);
            }
            if c.max_abs.is_none() && c.max_rel.is_none() {
                bail!(
                    "Criterion '{}' of gate '{}' has neither max_abs nor max_rel",
                    c.metric,
                    self.name
                );
            }
            for m in [c.max_abs, c.max_rel].into_iter().flatten() {
                if !m.is_finite() || m < 0.0 {
                    bail!("Criterion '{}' has an invalid margin {m}", c.metric);
                }
            }
            if let Some(t) = c.switch_at {
                if !t.is_finite() || t <= 0.0 {
                    bail!("Criterion '{}' has an invalid switch_at {t}", c.metric);
                }
                if c.max_abs.is_none() || c.max_rel.is_none() {
                    bail!(
                        "Criterion '{}' sets switch_at, which needs both max_abs and max_rel",
                        c.metric
                    );
                }
            }
        }
        Ok(())
    }

    /// `name@vN`.
    pub fn id(&self) -> String {
        format!("{}@v{}", self.name, self.version)
    }

    /// SHA-256 of the gate's canonical JSON; changes with any threshold.
    pub fn hash(&self) -> String {
        let bytes = serde_json::to_vec(self).unwrap_or_default();
        crate::exporter::compute_sha256(&bytes)
    }

    /// Evaluates anytime-valid `[L_t, U_t]` bounds via Epiphanes Math
    /// (`hedged_epiphanes_bounds`) on block-wise normalized drifts and judges
    /// the result through [`GateSpec::judge`].
    pub fn judge_epiphanes_drifts(
        &self,
        metric: &str,
        baseline_mean: f64,
        candidate_mean: f64,
        block_drifts: &[f64],
        eta: f64,
    ) -> Result<GateVerdict> {
        let tau_ra = self
            .criteria
            .iter()
            .find(|c| c.metric == metric)
            .and_then(|c| c.max_rel.or(c.max_abs))
            .unwrap_or(0.05);
        let (low_rel, high_rel, _) = crate::quality::epiphanes::hedged_epiphanes_bounds(
            block_drifts,
            eta,
            tau_ra,
            crate::quality::epiphanes::DEFAULT_DECLARED_RANGE,
        )
        .map_err(|e| anyhow::anyhow!("{e}"))?;
        let scale = baseline_mean.abs().max(1e-12);
        let measure = Measure::with_interval(
            metric,
            baseline_mean,
            candidate_mean,
            low_rel * scale,
            high_rel * scale,
        );
        Ok(self.judge(&[measure]))
    }

    /// Judges a candidate on the measured metrics. Every criterion must pass. A criterion with a
    /// degradation interval passes when the whole interval is within its margin, fails when the
    /// whole interval is beyond it, and is inconclusive otherwise; a point measurement is the
    /// zero-width case and is never inconclusive.
    pub fn judge(&self, measures: &[Measure]) -> GateVerdict {
        self.judge_with_channels(measures, &[])
    }

    /// [`GateSpec::judge`] plus extra channels, such as the hedged gate. A channel is one more
    /// outcome: the verdict is accepted only when every outcome passes, so a channel can make the
    /// verdict stricter or inconclusive but never turn a fail into a pass.
    pub fn judge_with_channels(
        &self,
        measures: &[Measure],
        channels: &[CriterionOutcome],
    ) -> GateVerdict {
        let mut outcomes: Vec<CriterionOutcome> = self
            .criteria
            .iter()
            .map(|c| {
                let Some(m) = measures.iter().find(|m| m.metric == c.metric) else {
                    return CriterionOutcome {
                        metric: c.metric.clone(),
                        status: "not measured",
                        baseline: None,
                        candidate: None,
                        degradation: None,
                        relative_degradation: None,
                        degradation_interval: None,
                    };
                };
                let degradation = if c.lower_is_better {
                    m.candidate - m.baseline
                } else {
                    m.baseline - m.candidate
                };
                let relative = (m.baseline != 0.0).then(|| degradation / m.baseline.abs());
                let (low, high) = m.degradation_interval.unwrap_or((degradation, degradation));
                // The allowed degradation is the tighter of the margins; a relative margin
                // cannot be applied to a zero baseline.
                let rel_allowed = c
                    .max_rel
                    .map(|r| (m.baseline != 0.0).then(|| r * m.baseline.abs()));
                let allowed = match (c.switch_at, c.max_abs, rel_allowed) {
                    // Gate v2: the baseline picks one regime.
                    (Some(t), Some(a), Some(r)) => {
                        if m.baseline.abs() < t {
                            Some(a)
                        } else {
                            r
                        }
                    }
                    (_, _, Some(None)) => None,
                    (_, Some(a), Some(Some(r))) => Some(a.min(r)),
                    (_, Some(a), None) => Some(a),
                    (_, None, Some(Some(r))) => Some(r),
                    (_, None, None) => None,
                };
                let finite = [m.baseline, m.candidate, low, high]
                    .iter()
                    .all(|x| x.is_finite());
                let status = match allowed {
                    Some(t) if finite && low <= high => {
                        if high <= t {
                            "pass"
                        } else if low > t {
                            "fail"
                        } else {
                            "inconclusive"
                        }
                    }
                    _ => "fail",
                };
                CriterionOutcome {
                    metric: c.metric.clone(),
                    status,
                    baseline: Some(m.baseline),
                    candidate: Some(m.candidate),
                    degradation: Some(degradation),
                    relative_degradation: relative,
                    degradation_interval: m.degradation_interval,
                }
            })
            .collect();
        outcomes.extend(channels.iter().cloned());
        let accepted = outcomes.iter().all(|o| o.status == "pass");
        let failed = outcomes
            .iter()
            .any(|o| o.status == "fail" || o.status == "not measured");
        GateVerdict {
            gate: self.id(),
            gate_hash: self.hash(),
            accepted,
            inconclusive: !accepted && !failed,
            outcomes,
        }
    }

    /// Whether a candidate perplexity passes this gate against a baseline perplexity
    /// (other criteria count as not measured).
    pub fn accepts_perplexity(&self, baseline: f64, candidate: f64) -> bool {
        self.judge(&[Measure::new("perplexity", baseline, candidate)])
            .accepted
    }

    /// Fails early when the gate names a metric the calling tool cannot measure.
    pub fn require_metrics(&self, available: &[&str], tool: &str) -> Result<()> {
        for c in &self.criteria {
            if !available.contains(&c.metric.as_str()) {
                bail!(
                    "Gate {} needs metric '{}', which {tool} does not measure (it measures {})",
                    self.id(),
                    c.metric,
                    available.join(", ")
                );
            }
        }
        Ok(())
    }

    /// The gate as recorded in a report: identity, hash and criteria.
    pub fn to_report(&self) -> serde_json::Value {
        serde_json::json!({
            "name": self.name,
            "version": self.version,
            "id": self.id(),
            "hash": self.hash(),
            "criteria": self.criteria,
        })
    }

    /// The absolute perplexity margin, when the gate has one (kept in reports for older tools).
    pub fn max_ppl_delta(&self) -> Option<f64> {
        self.criteria
            .iter()
            .find(|c| c.metric == "perplexity")
            .and_then(|c| c.max_abs)
    }
}

/// Resolves a command's gate: a gate file when given, otherwise the perplexity margin.
pub fn resolve(gate_file: Option<&Path>, max_ppl_delta: f64) -> Result<GateSpec> {
    match gate_file {
        Some(path) => GateSpec::load(path),
        None => {
            let spec = GateSpec::perplexity(max_ppl_delta);
            spec.validate()?;
            Ok(spec)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Earlier interface, now a thin layer over `GateSpec::judge`.

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum GateDecision {
    Accept,
    Reject,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkScore {
    pub task_name: String,
    pub baseline_score: f64,
    pub candidate_score: f64,
    pub allowed_degradation: f64,
    #[serde(default)]
    pub lower_is_better: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GateResult {
    pub decision: GateDecision,
    pub degradation: f64,
    pub max_allowed_degradation: f64,
    pub task_evaluations: Vec<(String, bool)>,
    pub summary: String,
}

pub struct QualityGate;

impl QualityGate {
    /// Higher-is-better metric with an absolute margin.
    pub fn evaluate_candidate(
        baseline_score: f64,
        candidate_score: f64,
        max_allowed_degradation: f64,
    ) -> GateResult {
        Self::evaluate_candidate_directional(
            baseline_score,
            candidate_score,
            max_allowed_degradation,
            false,
        )
    }

    /// One metric with an explicit direction and an absolute margin.
    pub fn evaluate_candidate_directional(
        baseline_score: f64,
        candidate_score: f64,
        max_allowed_degradation: f64,
        lower_is_better: bool,
    ) -> GateResult {
        let result = Self::evaluate_suite(&[BenchmarkScore {
            task_name: "primary_benchmark".into(),
            baseline_score,
            candidate_score,
            allowed_degradation: max_allowed_degradation,
            lower_is_better,
        }]);
        let degradation = result.degradation;
        let summary = if result.decision == GateDecision::Accept {
            format!(
                "PASSED: Observed degradation ({degradation:.2} pts) is within allowed threshold ({max_allowed_degradation:.2} pts). Model accepted."
            )
        } else {
            format!(
                "REJECTED: Observed degradation ({degradation:.2} pts) exceeds allowed threshold ({max_allowed_degradation:.2} pts). Transformation rejected."
            )
        };
        GateResult {
            max_allowed_degradation,
            summary,
            ..result
        }
    }

    /// Several tasks, each with its own direction and absolute margin; all must pass.
    pub fn evaluate_suite(scores: &[BenchmarkScore]) -> GateResult {
        let spec = GateSpec {
            name: "suite".into(),
            version: 1,
            criteria: scores
                .iter()
                .map(|s| Criterion {
                    metric: s.task_name.clone(),
                    lower_is_better: s.lower_is_better,
                    max_abs: Some(s.allowed_degradation),
                    max_rel: None,
                    switch_at: None,
                })
                .collect(),
        };
        let measures: Vec<Measure> = scores
            .iter()
            .map(|s| Measure::new(&s.task_name, s.baseline_score, s.candidate_score))
            .collect();
        let verdict = spec.judge(&measures);
        let task_evaluations: Vec<(String, bool)> = verdict
            .outcomes
            .iter()
            .map(|o| (o.metric.clone(), o.status == "pass"))
            .collect();
        let degradations: Vec<f64> = verdict
            .outcomes
            .iter()
            .filter_map(|o| o.degradation)
            .collect();
        let average = if degradations.is_empty() {
            0.0
        } else {
            degradations.iter().sum::<f64>() / degradations.len() as f64
        };
        let accepted = verdict.accepted && !scores.is_empty();
        let summary = if accepted || scores.is_empty() {
            format!(
                "PASSED: All {} benchmark tasks passed their individual quality gates.",
                scores.len()
            )
        } else {
            let failed: Vec<&str> = task_evaluations
                .iter()
                .filter(|(_, p)| !*p)
                .map(|(n, _)| n.as_str())
                .collect();
            format!(
                "REJECTED: Quality degradation in tasks [{}]. Transformation must be rolled back or tuned.",
                failed.join(", ")
            )
        };
        GateResult {
            decision: if accepted || scores.is_empty() {
                GateDecision::Accept
            } else {
                GateDecision::Reject
            },
            degradation: average,
            max_allowed_degradation: 0.0,
            task_evaluations,
            summary,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn criterion(metric: &str, lower: bool, abs: Option<f64>, rel: Option<f64>) -> Criterion {
        Criterion {
            metric: metric.into(),
            lower_is_better: lower,
            max_abs: abs,
            max_rel: rel,
            switch_at: None,
        }
    }

    #[test]
    fn absolute_and_relative_margins_both_hold() {
        let gate = GateSpec {
            name: "demo".into(),
            version: 1,
            criteria: vec![criterion("perplexity", true, Some(0.5), Some(0.02))],
        };
        gate.validate().unwrap();
        // +0.3 on 20.0 is 1.5%: passes both.
        assert!(
            gate.judge(&[Measure::new("perplexity", 20.0, 20.3)])
                .accepted
        );
        // +0.3 on 10.0 is 3%: passes absolute, fails relative.
        let v = gate.judge(&[Measure::new("perplexity", 10.0, 10.3)]);
        assert!(!v.accepted);
        assert!((v.outcomes[0].relative_degradation.unwrap() - 0.03).abs() < 1e-12);
        // +0.6 on 100.0 is 0.6%: fails absolute.
        assert!(
            !gate
                .judge(&[Measure::new("perplexity", 100.0, 100.6)])
                .accepted
        );
        // An improvement always passes.
        assert!(
            gate.judge(&[Measure::new("perplexity", 10.0, 9.0)])
                .accepted
        );
    }

    #[test]
    fn direction_missing_metrics_and_non_finite_values() {
        let gate = GateSpec {
            name: "multi".into(),
            version: 2,
            criteria: vec![
                criterion("accuracy", false, Some(1.0), None),
                criterion("cross_entropy_nats", true, Some(0.01), None),
            ],
        };
        let v = gate.judge(&[
            Measure::new("accuracy", 70.0, 69.5),
            Measure::new("cross_entropy_nats", 3.0, 3.005),
        ]);
        assert!(v.accepted);
        assert_eq!(v.gate, "multi@v2");
        // Accuracy falling by more than a point fails (higher is better).
        assert!(
            !gate
                .judge(&[
                    Measure::new("accuracy", 70.0, 68.5),
                    Measure::new("cross_entropy_nats", 3.0, 3.0)
                ])
                .accepted
        );
        // A criterion that was not measured never passes.
        let v = gate.judge(&[Measure::new("accuracy", 70.0, 70.0)]);
        assert!(!v.accepted);
        assert_eq!(v.outcomes[1].status, "not measured");
        // NaN never passes.
        assert!(
            !gate
                .judge(&[
                    Measure::new("accuracy", 70.0, f64::NAN),
                    Measure::new("cross_entropy_nats", 3.0, 3.0)
                ])
                .accepted
        );
    }

    fn v2() -> GateSpec {
        GateSpec::load(Path::new("configs/gates/thme-perplexity-v2.json")).unwrap()
    }

    fn passes(gate: &GateSpec, baseline: f64, candidate: f64) -> bool {
        gate.judge(&[Measure::new("perplexity", baseline, candidate)])
            .accepted
    }

    /// Below the switch the margin is absolute: a perplexity-19.8 model may lose 0.45, not 0.5.
    #[test]
    fn v2_uses_an_absolute_margin_below_the_switch() {
        let gate = v2();
        assert!(passes(&gate, 19.8, 20.2));
        assert!(!passes(&gate, 19.8, 20.3));
    }

    /// At and above the switch the margin is relative: Pythia-14M (baseline 114.29) loses 0.73
    /// percent to a Q8_0 export, which v1 refused and v2 accepts; 2.6 percent is still refused.
    #[test]
    fn v2_uses_a_relative_margin_at_and_above_the_switch() {
        let gate = v2();
        assert!(passes(&gate, 114.286, 115.120));
        assert!(!passes(&gate, 114.286, 117.3));
        let v1 = GateSpec::load(Path::new("configs/gates/thme-perplexity-v1.json")).unwrap();
        assert!(!passes(&v1, 114.286, 115.120), "v1 keeps its verdict");
    }

    /// The two regimes allow the same degradation (0.45) exactly at the switch, so the rule has no
    /// jump there.
    #[test]
    fn v2_regimes_agree_at_the_switch() {
        let gate = v2();
        let c = &gate.criteria[0];
        let switch = c.switch_at.unwrap();
        let rel_allowed = c.max_rel.unwrap() * switch;
        assert!((rel_allowed - c.max_abs.unwrap()).abs() < 1e-12);
        assert!(passes(&gate, switch, switch + 0.449));
        assert!(!passes(&gate, switch, switch + 0.451));
    }

    /// Adding the switch must not change the identity of an existing gate or its verdicts.
    #[test]
    fn v1_hash_and_verdicts_do_not_change() {
        let v1 = GateSpec::load(Path::new("configs/gates/thme-perplexity-v1.json")).unwrap();
        assert_eq!(v1.hash(), GateSpec::perplexity(0.45).hash());
        assert!(!serde_json::to_string(&v1).unwrap().contains("switch_at"));
    }

    #[test]
    fn a_switch_needs_both_margins_and_a_positive_threshold() {
        let mut gate = v2();
        gate.criteria[0].max_rel = None;
        assert!(gate.validate().is_err());
        let mut gate = v2();
        gate.criteria[0].switch_at = Some(0.0);
        assert!(gate.validate().is_err());
        assert!(v2().validate().is_ok());
    }

    /// Dossier R.5: pass only if the high end is within the margin, fail if the low end is
    /// beyond it, otherwise inconclusive.
    #[test]
    fn three_state_rule() {
        let gate = GateSpec {
            name: "acc".into(),
            version: 1,
            criteria: vec![criterion("accuracy", false, Some(0.01), None)],
        };
        let judge = |lo: f64, hi: f64| {
            gate.judge(&[Measure::with_interval(
                "accuracy",
                0.70,
                0.70 - (lo + hi) / 2.0,
                lo,
                hi,
            )])
            .decision()
        };
        assert_eq!(judge(-0.004, 0.008), Decision::Pass);
        assert_eq!(judge(0.012, 0.03), Decision::Fail);
        assert_eq!(
            judge(-0.002, 0.03),
            Decision::Inconclusive,
            "small set straddles the margin"
        );
        // The same point estimate passes without an interval: the old point gate.
        let point = gate.judge(&[Measure::new("accuracy", 0.70, 0.686 + 0.0)]);
        assert_eq!(point.decision(), Decision::Fail);
        let point = gate.judge(&[Measure::new("accuracy", 0.70, 0.695)]);
        assert_eq!(point.decision(), Decision::Pass);
        // A missing metric is a failure, never inconclusive.
        let two = GateSpec {
            criteria: vec![
                criterion("accuracy", false, Some(0.01), None),
                criterion("perplexity", true, Some(0.45), None),
            ],
            ..gate.clone()
        };
        let v = two.judge(&[Measure::with_interval("accuracy", 0.7, 0.7, -0.002, 0.03)]);
        assert_eq!(v.decision(), Decision::Fail);
        // A reversed interval is refused as a failure.
        assert_eq!(judge(0.01, -0.01), Decision::Fail);
        // Point verdicts serialise exactly as before.
        let json = serde_json::to_value(gate.judge(&[Measure::new("accuracy", 0.7, 0.7)])).unwrap();
        assert!(json.get("inconclusive").is_none());
        assert!(json["outcomes"][0].get("degradation_interval").is_none());
    }

    #[test]
    fn hash_and_identity_track_every_threshold() {
        let a = GateSpec::perplexity(0.45);
        let b = GateSpec::perplexity(0.25);
        assert_eq!(a.hash(), GateSpec::perplexity(0.45).hash(), "stable");
        assert_ne!(a.hash(), b.hash(), "a threshold change changes the hash");
        let mut c = a.clone();
        c.version = 2;
        assert_ne!(a.hash(), c.hash());
        assert_eq!(a.id(), "thme-perplexity@v1");
        assert_eq!(a.max_ppl_delta(), Some(0.45));
        let v = a.judge(&[Measure::new("perplexity", 10.0, 10.2)]);
        assert_eq!(v.gate_hash, a.hash());
    }

    #[test]
    fn invalid_gates_are_refused() {
        let bad = |criteria: Vec<Criterion>| {
            GateSpec {
                name: "x".into(),
                version: 1,
                criteria,
            }
            .validate()
            .is_err()
        };
        assert!(bad(vec![]));
        assert!(bad(vec![criterion("p", true, None, None)]));
        assert!(bad(vec![criterion("p", true, Some(-1.0), None)]));
        assert!(bad(vec![criterion("p", true, Some(f64::NAN), None)]));
        assert!(bad(vec![
            criterion("p", true, Some(1.0), None),
            criterion("p", true, Some(2.0), None)
        ]));
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("gate.json");
        std::fs::write(&path, r#"{"name": "g", "version": 1, "criteria": []}"#).unwrap();
        assert!(GateSpec::load(&path).is_err());
        std::fs::write(
            &path,
            r#"{"name": "g", "version": 3, "criteria": [{"metric": "perplexity", "lower_is_better": true, "max_rel": 0.01}]}"#,
        )
        .unwrap();
        assert_eq!(GateSpec::load(&path).unwrap().id(), "g@v3");
        assert!(resolve(None, 0.45).is_ok());
    }

    /// Every committed gate file loads; the default file is exactly the built-in default gate.
    #[test]
    fn committed_gate_files_are_valid() {
        let mut found = 0;
        for entry in std::fs::read_dir("configs/gates").unwrap().flatten() {
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "json") {
                GateSpec::load(&path).unwrap_or_else(|e| panic!("{path:?}: {e:#}"));
                found += 1;
            }
        }
        assert!(found >= 2);
        let default = GateSpec::load(Path::new("configs/gates/thme-perplexity-v1.json")).unwrap();
        assert_eq!(
            default.hash(),
            GateSpec::perplexity(DEFAULT_MAX_PPL_DELTA).hash()
        );
    }

    /// The older single-metric API keeps its decisions (it now delegates to `judge`).
    #[test]
    fn legacy_interface_matches_the_spec() {
        assert_eq!(
            QualityGate::evaluate_candidate(70.0, 69.5, 1.0).decision,
            GateDecision::Accept
        );
        assert_eq!(
            QualityGate::evaluate_candidate(70.0, 68.0, 1.0).decision,
            GateDecision::Reject
        );
        assert_eq!(
            QualityGate::evaluate_candidate_directional(10.0, 10.4, 0.45, true).decision,
            GateDecision::Accept
        );
        let suite = QualityGate::evaluate_suite(&[
            BenchmarkScore {
                task_name: "a".into(),
                baseline_score: 1.0,
                candidate_score: 0.5,
                allowed_degradation: 0.1,
                lower_is_better: false,
            },
            BenchmarkScore {
                task_name: "b".into(),
                baseline_score: 1.0,
                candidate_score: 1.0,
                allowed_degradation: 0.1,
                lower_is_better: false,
            },
        ]);
        assert_eq!(suite.decision, GateDecision::Reject);
        assert!(suite.summary.contains("[a]"));
    }
}
