// SPDX-License-Identifier: AGPL-3.0-only
//! Runs the Qwen3.5 reference forward pass on token ids and prints the top logits.
//! Usage: `cargo run --release --example qwen35_run -- MODEL.gguf 760 6511 [--gen N]`

use anyhow::{bail, Result};
use std::path::PathBuf;
use thme::inference::qwen35::Qwen35Model;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next().map(PathBuf::from) else {
        bail!("usage: qwen35_run MODEL.gguf TOKEN_ID... [--gen N]");
    };
    let mut ids = Vec::new();
    let mut gen = 0_usize;
    while let Some(a) = args.next() {
        if a == "--gen" {
            gen = args.next().and_then(|v| v.parse().ok()).unwrap_or(0);
        } else {
            ids.push(a.parse::<u32>()?);
        }
    }
    let t0 = std::time::Instant::now();
    let model = Qwen35Model::load(&path)?;
    eprintln!(
        "loaded in {:.1}s: {:?}",
        t0.elapsed().as_secs_f32(),
        model.config
    );
    let mut st = model.new_state();
    let mut logits = Vec::new();
    for &t in &ids {
        let t1 = std::time::Instant::now();
        logits = model.forward(&mut st, t)?;
        eprintln!("token {t}: {:.2}s", t1.elapsed().as_secs_f32());
    }
    for step in 0..=gen {
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        println!("step {step} top5 {:?}", &top[..5]);
        if step == gen {
            break;
        }
        logits = model.forward(&mut st, u32::try_from(top[0].0)?)?;
    }
    Ok(())
}
