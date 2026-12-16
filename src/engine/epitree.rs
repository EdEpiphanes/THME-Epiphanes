// SPDX-License-Identifier: AGPL-3.0-only
//! 16-ary certified key tree (paper Law V): best-first branch and bound over KV keys with
//! an upper bound that can never undershoot a true score, so the top-k it returns is exact.
//!
//! Bound for every key `k` under node `v`:
//! `<q,k> <= <q,mu_v> + min(|q| * r2_v, |D^-1 q| * rell_v)` where `rell_v` bounds `|D(k-mu_v)|`
//! for a positive diagonal `D`. The paper v8.1 text writes `|D q|` in the second term; by
//! Cauchy-Schwarz the correct factor is `|D^-1 q|` (`<q,d> = <D^-1 q, D d>`), which is what
//! this module uses. The brute-force oracle test below checks zero false negatives.

use super::error::{EngineError, EngineResult};
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const ARITY: usize = 16;

struct Node {
    mu: Vec<f32>,
    r2: f32,
    rell: f32,
    children: Vec<usize>,
    /// Key index for a leaf, `usize::MAX` for an inner node.
    key: usize,
}

pub struct EpiTree {
    nodes: Vec<Node>,
    root: usize,
    inv_d: Vec<f32>,
}

/// Result of a search: exact top-k plus how many nodes were scored.
#[derive(Debug)]
pub struct SearchResult {
    /// `(key index, exact score)`, best first.
    pub top: Vec<(usize, f32)>,
    pub nodes_scored: usize,
}

#[derive(PartialEq)]
struct Ord32(f32);
impl Eq for Ord32 {}
impl PartialOrd for Ord32 {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Ord32 {
    fn cmp(&self, o: &Self) -> Ordering {
        self.0.total_cmp(&o.0)
    }
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn dist(a: &[f32], b: &[f32], w: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .zip(w)
        .map(|((x, y), s)| ((x - y) * s).powi(2))
        .sum::<f32>()
        .sqrt()
}

impl EpiTree {
    /// Builds the tree over `keys` (all the same length, finite). Consecutive keys are
    /// grouped, so feed them in an order with locality (for example page order).
    /// `d` is the positive diagonal whitening; pass all ones for plain Euclidean.
    pub fn build(keys: &[Vec<f32>], d: &[f32]) -> EngineResult<Self> {
        let dim = d.len();
        if keys.is_empty() || dim == 0 {
            return Err(EngineError::InvalidInput(
                "no keys or zero dimension".into(),
            ));
        }
        if d.iter().any(|v| !v.is_finite() || *v <= 0.0) {
            return Err(EngineError::InvalidInput(
                "whitening must be positive and finite".into(),
            ));
        }
        if keys
            .iter()
            .any(|k| k.len() != dim || k.iter().any(|v| !v.is_finite()))
        {
            return Err(EngineError::InvalidInput(
                "key length mismatch or non-finite value".into(),
            ));
        }
        let ones = vec![1.0_f32; dim];
        let mut nodes: Vec<Node> = keys
            .iter()
            .enumerate()
            .map(|(i, k)| Node {
                mu: k.clone(),
                r2: 0.0,
                rell: 0.0,
                children: vec![],
                key: i,
            })
            .collect();
        let mut level: Vec<usize> = (0..nodes.len()).collect();
        while level.len() > 1 {
            let mut next = Vec::new();
            for group in level.chunks(ARITY) {
                let mut mu = vec![0.0_f32; dim];
                for &c in group {
                    for (m, x) in mu.iter_mut().zip(&nodes[c].mu) {
                        *m += x / group.len() as f32;
                    }
                }
                let (mut r2, mut rell) = (0.0_f32, 0.0_f32);
                for &c in group {
                    r2 = r2.max(dist(&nodes[c].mu, &mu, &ones) + nodes[c].r2);
                    rell = rell.max(dist(&nodes[c].mu, &mu, d) + nodes[c].rell);
                }
                // Small slack covers f32 rounding so the bound stays a true upper bound.
                nodes.push(Node {
                    mu,
                    r2: r2 * 1.000_01,
                    rell: rell * 1.000_01,
                    children: group.to_vec(),
                    key: usize::MAX,
                });
                next.push(nodes.len() - 1);
            }
            level = next;
        }
        Ok(Self {
            root: level[0],
            nodes,
            inv_d: d.iter().map(|v| 1.0 / v).collect(),
        })
    }

    fn upper_bound(&self, n: &Node, q: &[f32], qn: f32, qd: f32) -> f32 {
        dot(q, &n.mu)
            + (qn * n.r2).min(qd * n.rell)
            + if n.key == usize::MAX {
                1e-4 * qn.max(1.0)
            } else {
                0.0
            }
    }

    /// Exact top-`k` by inner product with `q`.
    pub fn search(&self, q: &[f32], k: usize) -> EngineResult<SearchResult> {
        if q.len() != self.inv_d.len() || k == 0 || q.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput("bad query or k".into()));
        }
        let qn = dot(q, q).sqrt();
        let qd = q
            .iter()
            .zip(&self.inv_d)
            .map(|(x, s)| (x * s).powi(2))
            .sum::<f32>()
            .sqrt();
        let mut frontier = BinaryHeap::new();
        let mut best: BinaryHeap<std::cmp::Reverse<(Ord32, usize)>> = BinaryHeap::new();
        let mut scored = 1;
        frontier.push((
            Ord32(self.upper_bound(&self.nodes[self.root], q, qn, qd)),
            self.root,
        ));
        while let Some((Ord32(ub), id)) = frontier.pop() {
            if best.len() == k && best.peek().is_some_and(|r| ub < (r.0).0 .0) {
                break;
            }
            let n = &self.nodes[id];
            if n.key != usize::MAX {
                best.push(std::cmp::Reverse((Ord32(dot(q, &n.mu)), n.key)));
                if best.len() > k {
                    best.pop();
                }
            } else {
                for &c in &n.children {
                    scored += 1;
                    frontier.push((Ord32(self.upper_bound(&self.nodes[c], q, qn, qd)), c));
                }
            }
        }
        let mut top: Vec<(usize, f32)> = best.into_iter().map(|r| ((r.0).1, (r.0).0 .0)).collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        Ok(SearchResult {
            top,
            nodes_scored: scored,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(s: &mut u64) -> f32 {
        *s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((*s >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    /// Clustered keys: 64 clusters of 64 keys, ordered by cluster.
    fn clustered(dim: usize) -> Vec<Vec<f32>> {
        let mut s = 99;
        let mut keys = Vec::new();
        for _ in 0..64 {
            let c: Vec<f32> = (0..dim).map(|_| 4.0 * lcg(&mut s)).collect();
            for _ in 0..64 {
                keys.push(c.iter().map(|x| x + 0.3 * lcg(&mut s)).collect());
            }
        }
        keys
    }

    #[test]
    fn matches_brute_force_with_zero_false_negatives() {
        let dim = 16;
        let keys = clustered(dim);
        let mut s = 5;
        let d: Vec<f32> = (0..dim).map(|_| 0.5 + (lcg(&mut s) + 1.0)).collect();
        let tree = EpiTree::build(&keys, &d).unwrap();
        let mut scored_total = 0;
        for _ in 0..200 {
            let q: Vec<f32> = (0..dim).map(|_| lcg(&mut s)).collect();
            let got = tree.search(&q, 8).unwrap();
            scored_total += got.nodes_scored;
            let mut all: Vec<(usize, f32)> = keys
                .iter()
                .enumerate()
                .map(|(i, k)| (i, dot(&q, k)))
                .collect();
            all.sort_by(|a, b| b.1.total_cmp(&a.1));
            let want: Vec<f32> = all[..8].iter().map(|x| x.1).collect();
            let have: Vec<f32> = got.top.iter().map(|x| x.1).collect();
            assert_eq!(want, have);
        }
        // Pruning is real: far fewer nodes scored than the 4096 leaves per query.
        assert!(scored_total / 200 < keys.len() / 2);
    }

    #[test]
    fn rejects_bad_input() {
        assert!(EpiTree::build(&[], &[1.0]).is_err());
        assert!(EpiTree::build(&[vec![1.0]], &[0.0]).is_err());
        let t = EpiTree::build(&[vec![1.0, 2.0]], &[1.0, 1.0]).unwrap();
        assert!(t.search(&[1.0], 1).is_err());
        assert_eq!(t.search(&[1.0, 1.0], 1).unwrap().top[0].0, 0);
    }
}
