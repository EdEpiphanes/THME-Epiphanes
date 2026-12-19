// SPDX-License-Identifier: AGPL-3.0-only
//! `thme doctor`: say what works on this machine and what to try next.
//! Read-only: nothing is downloaded, loaded or written.

use anyhow::Result;
use clap::Args;

use crate::doctor;
use crate::inference::offload::MemoryReservePolicy;

#[derive(Args, Debug)]
pub struct DoctorArgs {
    /// Print JSON instead of text
    #[arg(long)]
    pub json: bool,
    /// MiB of VRAM kept free when sizing the offload policy (default 0: unchanged)
    #[arg(long, default_value_t = 0)]
    pub vram_reserve_mib: u64,
    /// MiB of host RAM kept free when sizing the offload policy (default 0: unchanged)
    #[arg(long, default_value_t = 0)]
    pub ram_reserve_mib: u64,
}

pub fn execute(args: DoctorArgs) -> Result<()> {
    let mut facts = doctor::collect_host_facts();
    facts.offload_reserve = MemoryReservePolicy {
        vram_reserve_bytes: args.vram_reserve_mib.saturating_mul(1024 * 1024),
        ram_reserve_bytes: args.ram_reserve_mib.saturating_mul(1024 * 1024),
    };
    if args.json {
        println!(
            "{}",
            serde_json::to_string_pretty(&doctor::render_json(&facts))?
        );
    } else {
        println!("{}", doctor::render_text(&facts));
    }
    Ok(())
}
