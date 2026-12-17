// SPDX-License-Identifier: AGPL-3.0-only
//! Epiphanes Calculus (THME paper v8.1): the six laws as small, oracle-tested modules.
//!
//! Every law has its own switch in [`Options`]. The default is the setting the paper
//! calls optimal; any law can be turned off and the engine then uses its older path.
//! Nothing here is a measured model result: each module is checked against a
//! deterministic oracle (a closed form or a brute-force computation), and the paper's
//! speed and memory figures stay estimates until a committed report under
//! `docs/benchmarks/` says otherwise.

pub mod cascade;
pub mod gate;
pub mod kl;
pub mod splitk;
pub mod swar;
pub mod waterfill;
pub mod zipf;

/// One switch per law. `Default` is the optimal setting for each.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Options {
    /// Law I: attention-shift KL by the log-epiphanes identity and core-tail sandwich.
    pub curvature_kl: bool,
    /// Law II: horizon-coupled depth cascade and critical bitrate.
    pub depth_cascade: bool,
    /// Law III: Pontryagin water-filling of KV bits.
    pub kv_waterfill: bool,
    /// Law IV: hedged Cantelli e-process gate.
    pub hedged_gate: bool,
    /// Law V: 16-ary ellipsoid tree routing with a zero-false-negative stop rule.
    pub epi_tree: bool,
    /// Law VI: split-K decode merge and the integer kernels.
    pub split_k_decode: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            curvature_kl: true,
            depth_cascade: true,
            kv_waterfill: true,
            hedged_gate: true,
            epi_tree: true,
            split_k_decode: true,
        }
    }
}

impl Options {
    /// Every law off: the pre-v8.1 behaviour.
    pub const OFF: Options = Options {
        curvature_kl: false,
        depth_cascade: false,
        kv_waterfill: false,
        hedged_gate: false,
        epi_tree: false,
        split_k_decode: false,
    };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_turns_every_law_on_and_off_turns_them_all_off() {
        let d = Options::default();
        assert!(d.curvature_kl && d.depth_cascade && d.kv_waterfill);
        assert!(d.hedged_gate && d.epi_tree && d.split_k_decode);
        // Const block: the check is on a constant, which clippy rejects as a plain assert.
        const { assert!(!Options::OFF.curvature_kl && !Options::OFF.epi_tree) };
    }
}
