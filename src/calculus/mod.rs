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
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(default)]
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

/// Environment variable that switches laws off, for example `THME_CALCULUS_OFF=kv_waterfill`.
pub const ENV_OFF: &str = "THME_CALCULUS_OFF";

/// Parses a comma-separated off-list: law names (`curvature_kl`, `depth_cascade`,
/// `kv_waterfill`, `hedged_gate`, `epi_tree`, `split_k_decode`) or `all`. Names are exact and
/// case-sensitive. An empty list keeps every law on; an unknown name is an error, not ignored.
pub fn options_from_off_list(list: &str) -> Result<Options, String> {
    let mut opts = Options::default();
    for name in list.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        match name {
            "all" => opts = Options::OFF,
            "curvature_kl" => opts.curvature_kl = false,
            "depth_cascade" => opts.depth_cascade = false,
            "kv_waterfill" => opts.kv_waterfill = false,
            "hedged_gate" => opts.hedged_gate = false,
            "epi_tree" => opts.epi_tree = false,
            "split_k_decode" => opts.split_k_decode = false,
            other => {
                return Err(format!(
                    "unknown calculus law `{other}` in {ENV_OFF}; use curvature_kl, depth_cascade, \
                     kv_waterfill, hedged_gate, epi_tree, split_k_decode or all"
                ))
            }
        }
    }
    Ok(opts)
}

/// Reads [`ENV_OFF`]. Unset means the defaults (every law on).
pub fn options_from_env() -> Result<Options, String> {
    match std::env::var(ENV_OFF) {
        Ok(list) => options_from_off_list(&list),
        Err(std::env::VarError::NotPresent) => Ok(Options::default()),
        Err(e) => Err(format!("{ENV_OFF} is not valid unicode: {e}")),
    }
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

    #[test]
    fn off_list_switches_named_laws_only() {
        assert_eq!(options_from_off_list("").unwrap(), Options::default());
        let o = options_from_off_list(" kv_waterfill , depth_cascade,").unwrap();
        assert!(!o.kv_waterfill && !o.depth_cascade);
        assert!(o.curvature_kl && o.hedged_gate && o.epi_tree && o.split_k_decode);
    }

    #[test]
    fn off_list_all_matches_off_and_unknown_name_is_an_error() {
        assert_eq!(options_from_off_list("all").unwrap(), Options::OFF);
        assert_eq!(
            options_from_off_list("hedged_gate,all").unwrap(),
            Options::OFF
        );
        let err = options_from_off_list("kv_waterfal").unwrap_err();
        assert!(err.contains("kv_waterfal"));
    }
}
