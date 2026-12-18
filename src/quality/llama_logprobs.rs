// SPDX-License-Identifier: AGPL-3.0-only
//! Law I and Law IV on llama.cpp: asks two llama-server instances for the top-k logprobs of a
//! greedy continuation (`/completion` with `n_probs` is the primary endpoint; the OpenAI-style
//! `/v1/chat/completions` `logprobs.content` shape is parsed too but its llama-server schema is
//! unconfirmed), turns the per-position pairs into the log-epiphanes KL
//! (`calculus::kl`) and the per-prompt steps of the hedged gate (`calculus::gate`).
//!
//! Two independent greedy runs share a context only until their sampled tokens first differ, so
//! positions are compared up to and including that first divergence and no further.
//! Nothing here has run against a real server yet; the tests use recorded-format JSON and a
//! mock HTTP server.

use crate::calculus::{gate, kl, Options};
use crate::quality::gate::CriterionOutcome;
use anyhow::{anyhow, bail, Context, Result};
use serde_json::{json, Value};

/// Generated tokens requested per prompt.
pub const N_PREDICT: usize = 32;
/// Top logprobs requested per position.
pub const TOP_K: usize = 20;

/// One generated position: the sampled token and the server's top-k `(token, logprob)` list.
#[derive(Debug, Clone, PartialEq)]
pub struct Tok {
    pub token: String,
    pub top: Vec<(String, f64)>,
}

/// Posts a greedy `/completion` request and parses the per-token top logprobs.
pub fn fetch(base_url: &str, prompt: &str) -> Result<Vec<Tok>> {
    let url = format!("{}/completion", base_url.trim_end_matches('/'));
    let body = json!({"prompt": prompt, "temperature": 0, "n_predict": N_PREDICT,
        "n_probs": TOP_K, "cache_prompt": false});
    let mut resp = ureq::Agent::new_with_defaults()
        .post(&url)
        .header("Content-Type", "application/json")
        .send(body.to_string())
        .with_context(|| format!("POST {url}"))?;
    let v: Value = serde_json::from_str(&resp.body_mut().read_to_string()?)?;
    parse_response(&v)
}

fn pairs(list: &Value, key: &str, prob: bool) -> Vec<(String, f64)> {
    list.as_array()
        .into_iter()
        .flatten()
        .filter_map(|e| {
            let tok = e.get("token").or_else(|| e.get("tok_str"))?.as_str()?;
            let x = e.get(key)?.as_f64()?;
            Some((tok.to_string(), if prob { x.ln() } else { x }))
        })
        .collect()
}

/// Accepts the three shapes llama-server produces: `/completion` with `top_logprobs`, the older
/// `/completion` with `probs` (probabilities), and OpenAI `logprobs.content`.
pub fn parse_response(v: &Value) -> Result<Vec<Tok>> {
    let entries = v
        .get("completion_probabilities")
        .or_else(|| v.pointer("/choices/0/logprobs/content"))
        .and_then(Value::as_array)
        .ok_or_else(|| anyhow!("response has no completion_probabilities or logprobs.content"))?;
    let mut out = Vec::new();
    for e in entries {
        let token = e
            .get("token")
            .or_else(|| e.get("content"))
            .and_then(Value::as_str)
            .ok_or_else(|| anyhow!("logprob entry has no token"))?
            .to_string();
        let t = e
            .get("top_logprobs")
            .or_else(|| e.get("probs"))
            .unwrap_or(&Value::Null);
        let by_lp = pairs(t, "logprob", false);
        let top = if by_lp.is_empty() {
            pairs(t, "prob", true)
        } else {
            by_lp
        };
        if top.is_empty() {
            bail!("logprob entry for {token:?} lists no top candidates");
        }
        out.push(Tok { token, top });
    }
    Ok(out)
}

/// KL(base || candidate) at one position on the support both top-k lists share, both
/// renormalised there, plus the core-tail bounds on that same truncated KL.
/// shortcut: the truncation drops the probability mass outside the shared top-k, so this is the
/// KL of the shared-support conditionals, not of the full vocabulary. The core size (64) is at
/// least `TOP_K`, so the sandwich is tight around the identity value; it brackets the truncated
/// KL only, never the full-vocabulary KL. Upgrade when the server can return full distributions.
/// `None` when fewer than two tokens are shared (the conditional is trivially equal).
pub fn position_kl(
    opts: &Options,
    base: &[(String, f64)],
    cand: &[(String, f64)],
) -> Result<Option<(f64, kl::KlBounds)>> {
    let (mut p, mut q) = (Vec::new(), Vec::new());
    for (t, lb) in base {
        if let Some((_, lc)) = cand.iter().find(|(c, _)| c == t) {
            p.push(lb.exp());
            q.push(lc.exp());
        }
    }
    if p.len() < 2 {
        return Ok(None);
    }
    let (zp, zq) = (p.iter().sum::<f64>(), q.iter().sum::<f64>());
    let a0: Vec<f64> = p.iter().map(|x| x / zp).collect();
    let delta: Vec<f64> = q.iter().zip(&a0).map(|(c, a)| (c / zq / a).ln()).collect();
    let bounds = kl::core_tail_bounds(&a0, &delta, kl::CORE_SIZE).map_err(|e| anyhow!("{e}"))?;
    // Curvature switch off: the older direct softmax KL.
    let v = match kl::kl_or_none(opts, &a0, &delta).map_err(|e| anyhow!("{e}"))? {
        Some(v) => v,
        None => kl::kl_direct(&a0, &delta).map_err(|e| anyhow!("{e}"))?,
    };
    Ok(Some((v, bounds)))
}

/// Drift of one prompt: KL over the positions both runs share context for.
#[derive(Debug, Clone, PartialEq)]
pub struct PromptDrift {
    pub kl_mean: f64,
    pub kl_max: f64,
    pub kl_first: f64,
    pub positions: usize,
    /// Largest core-tail upper bound over the positions.
    pub bound_max: f64,
    /// True when the two runs sampled the same tokens over the whole compared span.
    pub same_tokens: bool,
}

/// `None` when no position had a shared support to compare.
pub fn prompt_drift(opts: &Options, base: &[Tok], cand: &[Tok]) -> Result<Option<PromptDrift>> {
    let mut kls = Vec::new();
    let (mut bound_max, mut same) = (0.0f64, true);
    for (b, c) in base.iter().zip(cand) {
        if let Some((v, bd)) = position_kl(opts, &b.top, &c.top)? {
            kls.push(v);
            bound_max = bound_max.max(bd.upper);
        }
        if b.token != c.token {
            same = false;
            break; // contexts differ from the next position on
        }
    }
    let Some(&kl_first) = kls.first() else {
        return Ok(None);
    };
    Ok(Some(PromptDrift {
        kl_mean: kls.iter().sum::<f64>() / kls.len() as f64,
        kl_max: kls.iter().copied().fold(0.0, f64::max),
        kl_first,
        positions: kls.len(),
        bound_max,
        same_tokens: same,
    }))
}

/// The hedged gate as a quality-gate channel. Each prompt is one step; the test's null is
/// "fidelity >= tau", so the values are fidelities `exp(-KL)` in (0, 1] (variance at most 1/4)
/// and `tau = exp(-max_kl)`. mean, tail and aa channels take the mean, worst-position and
/// first-position fidelity; the recall channel takes "all compared tokens identical" against
/// p0 = 0.5. shortcut: p0 is a placeholder, not calibrated on real runs. `None` when the
/// hedged gate is off.
pub fn hedged_channel(
    opts: &Options,
    drifts: &[PromptDrift],
    max_kl: f64,
) -> Option<Result<CriterionOutcome>> {
    let spec = gate::Spec {
        tau: (-max_kl).exp(),
        var: 0.25,
        recall_p0: 0.5,
        eta: 0.05,
    };
    let steps: Vec<gate::Step> = drifts
        .iter()
        .map(|d| gate::Step {
            mean: (-d.kl_mean).exp(),
            tail: (-d.kl_max).exp(),
            aa: (-d.kl_first).exp(),
            recall: d.same_tokens,
        })
        .collect();
    gate::channel_if_enabled(opts, spec, &steps, "hedged_kl").map(|r| r.map_err(|e| anyhow!("{e}")))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::{Read, Write};

    fn top(v: &[(&str, f64)]) -> Vec<(String, f64)> {
        v.iter().map(|(t, l)| (t.to_string(), *l)).collect()
    }

    #[test]
    fn parses_the_three_server_shapes() {
        let new = json!({"completion_probabilities": [{"token": "a", "logprob": -0.1,
            "top_logprobs": [{"token": "a", "logprob": -0.1}, {"token": "b", "logprob": -2.4}]}]});
        let old = json!({"completion_probabilities": [{"content": "a",
            "probs": [{"tok_str": "a", "prob": 0.5}, {"tok_str": "b", "prob": 0.25}]}]});
        let oai = json!({"choices": [{"logprobs": {"content": [{"token": "a", "logprob": -0.1,
            "top_logprobs": [{"token": "a", "logprob": -0.1}, {"token": "b", "logprob": -2.4}]}]}}]});
        let n = parse_response(&new).unwrap();
        assert_eq!(n[0].top, top(&[("a", -0.1), ("b", -2.4)]));
        assert_eq!(parse_response(&oai).unwrap(), n);
        let o = parse_response(&old).unwrap();
        assert!((o[0].top[0].1 - 0.5f64.ln()).abs() < 1e-12 && o[0].token == "a");
        let nested = json!({"completion_probabilities": [{"content": "a",
            "probs": [{"tok_str": "a", "logprob": -0.1}, {"tok_str": "b", "logprob": -2.4}]}]});
        assert_eq!(parse_response(&nested).unwrap(), n);
        assert!(parse_response(&json!({"content": "x"})).is_err());
    }

    #[test]
    fn position_kl_matches_hand_computed_value() {
        // Shared {a, b}; "c" is only in the base and is dropped. Base renormalised: 0.5, 0.5.
        // Candidate: 0.75, 0.25. KL = 0.5 ln(0.5/0.75) + 0.5 ln(0.5/0.25) = 0.5 ln(4/3).
        let base = top(&[("a", 0.4f64.ln()), ("b", 0.4f64.ln()), ("c", 0.2f64.ln())]);
        let cand = top(&[("a", 0.6f64.ln()), ("b", 0.2f64.ln()), ("z", 0.2f64.ln())]);
        let want = 0.5 * (4.0f64 / 3.0).ln();
        let on = Options::default();
        let (v, b) = position_kl(&on, &base, &cand).unwrap().unwrap();
        assert!((v - want).abs() < 1e-12);
        assert!(b.lower <= v + 1e-12 && v <= b.upper + 1e-12);
        let (d, _) = position_kl(&Options::OFF, &base, &cand).unwrap().unwrap();
        assert!((d - want).abs() < 1e-12);
        assert!(position_kl(&on, &base, &top(&[("a", -1.0)]))
            .unwrap()
            .is_none());
    }

    #[test]
    fn prompt_drift_stops_after_the_first_divergence() {
        let t = |tok: &str, p: f64| Tok {
            token: tok.into(),
            top: top(&[("a", p.ln()), ("b", (1.0 - p).ln())]),
        };
        let base = [t("a", 0.5), t("a", 0.5), t("a", 0.5)];
        let cand = [t("a", 0.75), t("b", 0.75), t("a", 0.1)];
        let d = prompt_drift(&Options::default(), &base, &cand)
            .unwrap()
            .unwrap();
        let k = 0.5 * (4.0f64 / 3.0).ln();
        assert_eq!(d.positions, 2);
        assert!(!d.same_tokens);
        assert!((d.kl_mean - k).abs() < 1e-12 && (d.kl_first - k).abs() < 1e-12);
    }

    #[test]
    fn hedged_channel_follows_the_switch_and_never_passes() {
        let d = PromptDrift {
            kl_mean: 3.0,
            kl_max: 4.0,
            kl_first: 3.0,
            positions: 4,
            bound_max: 4.0,
            same_tokens: false,
        };
        assert!(hedged_channel(&Options::OFF, std::slice::from_ref(&d), 0.05).is_none());
        let none = hedged_channel(&Options::default(), &[], 0.05)
            .unwrap()
            .unwrap();
        assert_eq!(none.status, "not measured");
        let many = vec![d; 200];
        let r = hedged_channel(&Options::default(), &many, 0.05)
            .unwrap()
            .unwrap();
        assert_eq!(r.status, "fail");
    }

    #[test]
    fn fetch_posts_to_completion_and_parses() {
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", l.local_addr().unwrap());
        let h = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            // Read the whole request (headers and body): closing with unread bytes makes Windows reset the connection and drop the reply.
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            loop {
                let n = s.read(&mut buf).unwrap();
                raw.extend_from_slice(&buf[..n]);
                let text = String::from_utf8_lossy(&raw).to_string();
                if let Some(end) = text.find("\r\n\r\n") {
                    let want = text[..end]
                        .lines()
                        .find_map(|l| {
                            l.to_ascii_lowercase()
                                .strip_prefix("content-length:")
                                .map(|v| v.trim().parse::<usize>().unwrap_or(0))
                        })
                        .unwrap_or(0);
                    if raw.len() >= end + 4 + want {
                        break;
                    }
                }
                if n == 0 {
                    break;
                }
            }
            let req = String::from_utf8_lossy(&raw).to_string();
            let body = json!({"completion_probabilities": [{"token": "a",
                "top_logprobs": [{"token": "a", "logprob": -0.5}]}]})
            .to_string();
            let _ = write!(s, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len());
            s.flush().unwrap();
            let _ = s.shutdown(std::net::Shutdown::Write);
            req
        });
        let toks = fetch(&url, "hi").unwrap();
        assert_eq!(toks[0].token, "a");
        let req = h.join().unwrap();
        assert!(req.starts_with("POST /completion"));
    }
}
