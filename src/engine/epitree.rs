// SPDX-License-Identifier: AGPL-3.0-only
//! 16-ary certified key tree (paper Law V): best-first branch and bound over KV keys with
//! an upper bound that can never undershoot a true score, so the top-k it returns is exact.
//!
//! Bound for every key `k` under node `v`:
//! `<q,k> <= <q,mu_v> + min(|q| * r2_v, |D^-1 q| * rell_v)` where `rell_v` bounds `|D(k-mu_v)|`
//! for a positive diagonal `D`. The paper v8.1 text writes `|D q|` in the second term; by
//! Cauchy-Schwarz the correct factor is `|D^-1 q|` (`<q,d> = <D^-1 q, D d>`), which is what
//! this module uses. The brute-force oracle test below checks zero false negatives.
//!
//! Ties: a key is better when its score is higher, and at equal score when its index is
//! lower. Tree search and brute force use this same order, so their top-k lists are equal.

use super::error::{EngineError, EngineResult};
use super::kvquant::{dequantize_token, quantize_token};
use crate::calculus::Options;
use std::cmp::{Ordering, Reverse};
use std::collections::BinaryHeap;

const ARITY: usize = 16;
/// Variance floor in [`whitening`]: keeps `D` finite on constant dimensions.
const VAR_FLOOR: f32 = 1e-12;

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

/// Result of a search: exact top-k plus how much work was done.
#[derive(Debug)]
pub struct SearchResult {
    /// `(key index, exact score)`, best first.
    pub top: Vec<(usize, f32)>,
    /// Nodes pushed onto the frontier (the root plus every child expanded).
    pub nodes_scored: usize,
    /// Leaves popped from the frontier, i.e. whose exact score was computed. Best-first order
    /// makes this about `k` for any data, so it does not measure pruning on its own.
    pub leaves_scored: usize,
    /// Leaves whose upper bound was computed (leaf children of expanded nodes). This is the
    /// measure of how many leaves the search had to consider.
    pub leaves_bounded: usize,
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

/// A scored key. Greater means better: higher score, then lower key index on a tie.
#[derive(Clone, Copy)]
struct Hit {
    score: f32,
    key: usize,
}
impl PartialEq for Hit {
    fn eq(&self, o: &Self) -> bool {
        self.cmp(o) == Ordering::Equal
    }
}
impl Eq for Hit {}
impl PartialOrd for Hit {
    fn partial_cmp(&self, o: &Self) -> Option<Ordering> {
        Some(self.cmp(o))
    }
}
impl Ord for Hit {
    fn cmp(&self, o: &Self) -> Ordering {
        self.score
            .total_cmp(&o.score)
            .then_with(|| o.key.cmp(&self.key))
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

/// Diagonal whitening `D_j = 1 / sqrt(var_j)` from the per-dimension variance of `keys`.
/// shortcut: the paper names `D` but does not give its formula in the Law V text; this is the
/// usual whitening choice. Any positive finite `D` keeps the bound valid, only tightness changes.
pub fn whitening(keys: &[Vec<f32>]) -> EngineResult<Vec<f32>> {
    let dim = keys
        .first()
        .map(Vec::len)
        .ok_or_else(|| EngineError::InvalidInput("no keys".into()))?;
    if dim == 0 || keys.iter().any(|k| k.len() != dim) {
        return Err(EngineError::InvalidInput(
            "zero dimension or key length mismatch".into(),
        ));
    }
    let n = keys.len() as f32;
    let mut mean = vec![0.0_f32; dim];
    for k in keys {
        for (m, x) in mean.iter_mut().zip(k) {
            *m += x / n;
        }
    }
    let mut var = vec![0.0_f32; dim];
    for k in keys {
        for ((v, x), m) in var.iter_mut().zip(k).zip(&mean) {
            *v += (x - m).powi(2) / n;
        }
    }
    Ok(var.iter().map(|v| 1.0 / v.max(VAR_FLOOR).sqrt()).collect())
}

impl EpiTree {
    /// Builds the tree over `keys` (all the same length, finite). Consecutive keys are
    /// grouped, so feed them in an order with locality (for example page order).
    /// `d` is the positive diagonal whitening; use [`whitening`] or all ones for Euclidean.
    pub fn build(keys: &[Vec<f32>], d: &[f32]) -> EngineResult<Self> {
        Self::build_inner(keys, d, None)
    }

    /// Law V repair chain: the tree stores the dequantized keys (what a quantized KV cache
    /// holds) and every leaf carries its quantization error radius, `|k - deq(k)|` and
    /// `|D (k - deq(k))|`, so every node bound also covers the original unquantized keys
    /// (zero false negatives against either). `search` ranks by the stored (dequantized) score.
    /// Returns the tree and the dequantized keys, for oracles and callers.
    pub fn build_quantized(
        keys: &[Vec<f32>],
        d: &[f32],
        block: usize,
        bits: u8,
    ) -> EngineResult<(Self, Vec<Vec<f32>>)> {
        let mut deq = Vec::with_capacity(keys.len());
        let mut err = Vec::with_capacity(keys.len());
        for k in keys {
            let x = dequantize_token(&quantize_token(k, block, bits)?, block)?;
            let e: Vec<f32> = k.iter().zip(&x).map(|(a, b)| a - b).collect();
            let ones = vec![1.0_f32; e.len()];
            let zero = vec![0.0_f32; e.len()];
            // Slack: relative for f32 rounding of the rotation, absolute for tiny errors.
            err.push((
                dist(&e, &zero, &ones) * 1.000_1 + 1e-6,
                dist(&e, &zero, d) * 1.000_1 + 1e-6,
            ));
            deq.push(x);
        }
        let tree = Self::build_inner(&deq, d, Some(&err))?;
        Ok((tree, deq))
    }

    fn build_inner(keys: &[Vec<f32>], d: &[f32], err: Option<&[(f32, f32)]>) -> EngineResult<Self> {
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
                r2: err.map_or(0.0, |e| e[i].0),
                rell: err.map_or(0.0, |e| e[i].1),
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

    fn check_query(&self, q: &[f32], k: usize) -> EngineResult<()> {
        if q.len() != self.inv_d.len() || k == 0 || q.iter().any(|v| !v.is_finite()) {
            return Err(EngineError::InvalidInput("bad query or k".into()));
        }
        Ok(())
    }

    /// Exact top-`k` by inner product with `q`, ties toward the lower key index.
    pub fn search(&self, q: &[f32], k: usize) -> EngineResult<SearchResult> {
        self.check_query(q, k)?;
        let qn = dot(q, q).sqrt();
        let qd = q
            .iter()
            .zip(&self.inv_d)
            .map(|(x, s)| (x * s).powi(2))
            .sum::<f32>()
            .sqrt();
        let mut frontier = BinaryHeap::new();
        // Min-heap: the top is the worst key currently kept.
        let mut best: BinaryHeap<Reverse<Hit>> = BinaryHeap::new();
        let mut scored = 1;
        let mut leaves = 0;
        let mut leaves_bounded = 0;
        frontier.push((
            Ord32(self.upper_bound(&self.nodes[self.root], q, qn, qd)),
            self.root,
        ));
        while let Some((Ord32(ub), id)) = frontier.pop() {
            // Strict `<`: a subtree whose bound equals the threshold may hold a tied key
            // with a lower index, so it must still be expanded.
            if best.len() == k && best.peek().is_some_and(|r| ub < r.0.score) {
                break;
            }
            let n = &self.nodes[id];
            if n.key != usize::MAX {
                leaves += 1;
                best.push(Reverse(Hit {
                    score: dot(q, &n.mu),
                    key: n.key,
                }));
                if best.len() > k {
                    best.pop();
                }
            } else {
                for &c in &n.children {
                    scored += 1;
                    if self.nodes[c].key != usize::MAX {
                        leaves_bounded += 1;
                    }
                    frontier.push((Ord32(self.upper_bound(&self.nodes[c], q, qn, qd)), c));
                }
            }
        }
        let mut hits: Vec<Hit> = best.into_iter().map(|r| r.0).collect();
        hits.sort_by(|a, b| b.cmp(a));
        Ok(SearchResult {
            top: hits.into_iter().map(|h| (h.key, h.score)).collect(),
            nodes_scored: scored,
            leaves_scored: leaves,
            leaves_bounded,
        })
    }

    /// Exact top-`k` by scanning every leaf. The oracle for [`EpiTree::search`].
    pub fn brute_force(&self, q: &[f32], k: usize) -> EngineResult<Vec<(usize, f32)>> {
        self.check_query(q, k)?;
        let mut all: Vec<Hit> = self
            .nodes
            .iter()
            .filter(|n| n.key != usize::MAX)
            .map(|n| Hit {
                score: dot(q, &n.mu),
                key: n.key,
            })
            .collect();
        all.sort_by(|a, b| b.cmp(a));
        all.truncate(k);
        Ok(all.into_iter().map(|h| (h.key, h.score)).collect())
    }
}

/// Top-`k` by inner product, switched by Law V (`opts.epi_tree`). On: tree search with the
/// zero-false-negative stop rule. Off: the brute-force scan. Both return the same list.
pub fn top_k(
    opts: Options,
    tree: &EpiTree,
    q: &[f32],
    k: usize,
) -> EngineResult<Vec<(usize, f32)>> {
    if opts.epi_tree {
        Ok(tree.search(q, k)?.top)
    } else {
        tree.brute_force(q, k)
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

    /// Uniform keys, or `n / 32` contiguous clusters (page-ordered) when `clustered_mode`.
    fn key_set(seed: u64, n: usize, dim: usize, clustered_mode: bool) -> Vec<Vec<f32>> {
        let mut s = seed;
        if !clustered_mode {
            return (0..n)
                .map(|_| (0..dim).map(|_| lcg(&mut s)).collect())
                .collect();
        }
        let centres = (n / 32).max(1);
        let c: Vec<Vec<f32>> = (0..centres)
            .map(|_| (0..dim).map(|_| 4.0 * lcg(&mut s)).collect())
            .collect();
        (0..n)
            .map(|i| {
                c[i * centres / n]
                    .iter()
                    .map(|x| x + 0.3 * lcg(&mut s))
                    .collect()
            })
            .collect()
    }

    /// Independent oracle over the raw keys (not the tree): score desc, index asc.
    fn oracle(keys: &[Vec<f32>], q: &[f32], k: usize) -> Vec<(usize, f32)> {
        let mut all: Vec<(usize, f32)> = keys
            .iter()
            .enumerate()
            .map(|(i, key)| (i, dot(q, key)))
            .collect();
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all
    }

    fn query(s: &mut u64, dim: usize) -> Vec<f32> {
        (0..dim).map(|_| lcg(s)).collect()
    }

    /// Leaf key indices under node `id`.
    fn leaves_under(t: &EpiTree, id: usize, out: &mut Vec<usize>) {
        let n = &t.nodes[id];
        if n.key != usize::MAX {
            out.push(n.key);
        } else {
            for &c in &n.children {
                leaves_under(t, c, out);
            }
        }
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

    /// Quantized-key repair chain: top_k equals the oracle over the stored (dequantized)
    /// keys, and every node bound covers the original unquantized keys too.
    #[test]
    fn quantized_keys_zero_false_negatives_uniform_and_clustered() {
        let dim = 16;
        for bits in [3u8, 4, 8] {
            for seed in 1..=6u64 {
                for clustered_mode in [false, true] {
                    let keys = key_set(seed * 31, 700, dim, clustered_mode);
                    let d = whitening(&keys).unwrap();
                    let (tree, deq) = EpiTree::build_quantized(&keys, &d, 16, bits).unwrap();
                    let mut s = seed ^ 0x55;
                    for _ in 0..8 {
                        let q = query(&mut s, dim);
                        for k in [1usize, 8] {
                            for opts in [Options::default(), Options::OFF] {
                                let got = top_k(opts, &tree, &q, k).unwrap();
                                assert_eq!(
                                    got,
                                    oracle(&deq, &q, k),
                                    "bits {bits} seed {seed} k {k}"
                                );
                            }
                        }
                        let qn = dot(&q, &q).sqrt();
                        let qd = q
                            .iter()
                            .zip(&tree.inv_d)
                            .map(|(x, w)| (x * w).powi(2))
                            .sum::<f32>()
                            .sqrt();
                        for (id, node) in tree.nodes.iter().enumerate() {
                            let ub = dot(&q, &node.mu) + (qn * node.r2).min(qd * node.rell);
                            let mut leaves = Vec::new();
                            leaves_under(&tree, id, &mut leaves);
                            for leaf in leaves {
                                assert!(dot(&q, &keys[leaf]) <= ub + 1e-4, "node {id} leaf {leaf}");
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn quantized_build_rejects_bad_bits() {
        assert!(EpiTree::build_quantized(&[vec![1.0; 4]], &[1.0; 4], 4, 1).is_err());
    }

    #[test]
    fn rejects_bad_input() {
        assert!(EpiTree::build(&[], &[1.0]).is_err());
        assert!(EpiTree::build(&[vec![1.0]], &[0.0]).is_err());
        let t = EpiTree::build(&[vec![1.0, 2.0]], &[1.0, 1.0]).unwrap();
        assert!(t.search(&[1.0], 1).is_err());
        assert_eq!(t.search(&[1.0, 1.0], 1).unwrap().top[0].0, 0);
    }

    #[test]
    fn top_k_equals_oracle_over_seeds_uniform_and_clustered() {
        let mut checked = 0;
        for seed in 1..=24u64 {
            for &(n, dim) in &[(1usize, 3usize), (2, 4), (17, 8), (256, 16), (1000, 16)] {
                for clustered_mode in [false, true] {
                    let keys = key_set(seed * 7919 + n as u64, n, dim, clustered_mode);
                    let d = whitening(&keys).unwrap();
                    let tree = EpiTree::build(&keys, &d).unwrap();
                    let mut s = seed ^ 0xABCDEF;
                    for _ in 0..8 {
                        let q = query(&mut s, dim);
                        for k in [1usize, 5, 17] {
                            let got = top_k(Options::default(), &tree, &q, k).unwrap();
                            assert_eq!(got, oracle(&keys, &q, k), "seed {seed} n {n} k {k}");
                            checked += 1;
                        }
                    }
                }
            }
        }
        assert!(checked > 0);
    }

    #[test]
    fn ties_resolve_to_lowest_key_index() {
        let base = [vec![1.0_f32, 0.0], vec![0.0, 1.0], vec![0.5, 0.5]];
        let keys: Vec<Vec<f32>> = (0..40).map(|i| base[i % 3].clone()).collect();
        let d = whitening(&keys).unwrap();
        let tree = EpiTree::build(&keys, &d).unwrap();
        let q = [1.0_f32, 0.0];
        // Keys 0,3,6,... score 1.0 (14 of them); a k that cuts through the tie group must
        // keep the lowest indices.
        for k in [1usize, 5, 14, 15, 20] {
            let got = top_k(Options::default(), &tree, &q, k).unwrap();
            assert_eq!(got, oracle(&keys, &q, k), "k {k}");
        }
        let five: Vec<usize> = top_k(Options::default(), &tree, &q, 5)
            .unwrap()
            .iter()
            .map(|x| x.0)
            .collect();
        assert_eq!(five, vec![0, 3, 6, 9, 12]);
    }

    #[test]
    fn upper_bound_covers_every_key_in_subtree() {
        let dim = 12;
        for seed in 1..=8u64 {
            for clustered_mode in [false, true] {
                let keys = key_set(seed, 600, dim, clustered_mode);
                let d = whitening(&keys).unwrap();
                let tree = EpiTree::build(&keys, &d).unwrap();
                let mut s = seed;
                for _ in 0..16 {
                    let q = query(&mut s, dim);
                    let qn: f64 = q.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                    let qd: f64 = q
                        .iter()
                        .zip(&tree.inv_d)
                        .map(|(x, w)| (f64::from(*x) * f64::from(*w)).powi(2))
                        .sum::<f64>()
                        .sqrt();
                    for (id, node) in tree.nodes.iter().enumerate() {
                        // f64 evaluation of the paper bound with the stored f32 centroid and radii.
                        let mu_q: f64 = q
                            .iter()
                            .zip(&node.mu)
                            .map(|(x, m)| f64::from(*x) * f64::from(*m))
                            .sum();
                        let ub = mu_q + (qn * f64::from(node.r2)).min(qd * f64::from(node.rell));
                        let mut leaves = Vec::new();
                        leaves_under(&tree, id, &mut leaves);
                        for leaf in leaves {
                            let exact: f64 = q
                                .iter()
                                .zip(&keys[leaf])
                                .map(|(x, k)| f64::from(*x) * f64::from(*k))
                                .sum();
                            // shortcut: centroids and radii are stored in f32, so the bound is
                            // checked with an absolute slack of 1e-4 for that rounding.
                            assert!(exact <= ub + 1e-4, "node {id} leaf {leaf}: {exact} > {ub}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn metadata_nodes_stay_under_one_fifteenth_of_leaves_for_full_pages() {
        // Counts descriptors (nodes), not bytes. A partial top level can push past 1/15,
        // so only full 16-ary pages are asserted here.
        for levels in 1..=3u32 {
            let n = 16usize.pow(levels);
            let keys = key_set(7, n, 4, false);
            let d = whitening(&keys).unwrap();
            let tree = EpiTree::build(&keys, &d).unwrap();
            let leaves = tree.nodes.iter().filter(|x| x.key != usize::MAX).count();
            let internal = tree.nodes.len() - leaves;
            assert_eq!(leaves, n);
            assert!(internal * 15 < leaves, "n {n}: {internal} internal nodes");
        }
    }

    #[test]
    fn report_leaves_visited_fraction() {
        // Report only: prints the fraction (run with --nocapture); asserts nothing numeric.
        for &n in &[4096usize, 16384] {
            for clustered_mode in [false, true] {
                let keys = key_set(3, n, 16, clustered_mode);
                let d = whitening(&keys).unwrap();
                let tree = EpiTree::build(&keys, &d).unwrap();
                let mut s = 11;
                let mut bounded = 0usize;
                let mut scored = 0usize;
                let queries = 50;
                for _ in 0..queries {
                    let q = query(&mut s, 16);
                    let r = tree.search(&q, 8).unwrap();
                    bounded += r.leaves_bounded;
                    scored += r.leaves_scored;
                }
                let denom = (queries * n) as f64;
                eprintln!(
                    "epi-tree n={n} clustered={clustered_mode} k=8 ({queries} queries): \
                     leaf bounds computed {:.2}% of leaves, exact scores {:.3}% of leaves",
                    bounded as f64 / denom * 100.0,
                    scored as f64 / denom * 100.0
                );
            }
        }
    }

    #[test]
    fn top_k_switch_off_uses_brute_force_with_the_same_answer() {
        let keys = key_set(21, 500, 8, true);
        let d = whitening(&keys).unwrap();
        let tree = EpiTree::build(&keys, &d).unwrap();
        let mut s = 21;
        let q = query(&mut s, 8);
        let on = top_k(Options::default(), &tree, &q, 8).unwrap();
        let off = top_k(Options::OFF, &tree, &q, 8).unwrap();
        assert_eq!(on, off);
        assert_eq!(off, oracle(&keys, &q, 8));
        assert!(top_k(Options::OFF, &tree, &q[..4], 8).is_err());
    }
}
