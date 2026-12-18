// SPDX-License-Identifier: AGPL-3.0-only
//! Runs the Qwen3.5 forward pass on token ids and prints the top logits or generated ids.
//! Usage: `cargo run --release --example qwen35_run -- MODEL.gguf 760 6511 [--gen N] [--gpu]`

#[cfg(any(target_os = "windows", target_os = "linux"))]
use anyhow::{bail, Result};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use std::path::PathBuf;
#[cfg(any(target_os = "windows", target_os = "linux"))]
use thme::inference::qwen35::gpu::{Q2Layout, Qwen35Gpu};
#[cfg(any(target_os = "windows", target_os = "linux"))]
use thme::inference::qwen35::Qwen35Model;

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(path) = args.next().map(PathBuf::from) else {
        bail!("usage: qwen35_run MODEL.gguf TOKEN_ID... [--gen N] [--gpu]");
    };
    let (mut ids, mut gen, mut gpu, mut repacked, mut batch) =
        (Vec::new(), 0_usize, false, false, false);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--gen" => gen = args.next().and_then(|v| v.parse().ok()).unwrap_or(0),
            "--gpu" => gpu = true,
            "--repacked" => repacked = true,
            "--batch" => batch = true,
            _ => ids.push(a.parse::<u32>()?),
        }
    }
    let t0 = std::time::Instant::now();
    let model = Qwen35Model::load(&path)?;
    eprintln!("loaded in {:.1}s", t0.elapsed().as_secs_f32());
    if gpu {
        let t1 = std::time::Instant::now();
        let layout = if repacked {
            Q2Layout::Repacked
        } else {
            Q2Layout::Native
        };
        let mut g = Qwen35Gpu::from_model_with(&model, layout)?;
        eprintln!("uploaded in {:.1}s", t1.elapsed().as_secs_f32());
        let t2 = std::time::Instant::now();
        if batch {
            g.prefill(&ids)?;
        } else {
            for &t in &ids {
                g.step(Some(t))?;
            }
        }
        let mut out = vec![g.greedy_token()?];
        eprintln!(
            "prompt ({} tokens): {:.2}s",
            ids.len(),
            t2.elapsed().as_secs_f32()
        );
        let top = {
            let l = g.logits()?;
            let mut v: Vec<(usize, f32)> = l.into_iter().enumerate().collect();
            v.sort_by(|a, b| b.1.total_cmp(&a.1));
            v.truncate(5);
            v
        };
        println!("top5 {top:?}");
        let t3 = std::time::Instant::now();
        for _ in 0..gen {
            g.step(None)?;
            out.push(g.greedy_token()?);
        }
        let secs = t3.elapsed().as_secs_f32();
        println!("generated {out:?}");
        if gen > 0 {
            eprintln!(
                "decode: {gen} tokens in {secs:.2}s = {:.1} tok/s",
                gen as f32 / secs
            );
        }
        return Ok(());
    }
    let mut st = model.new_state();
    let mut logits = Vec::new();
    for &t in &ids {
        logits = model.forward(&mut st, t)?;
    }
    let mut out = Vec::new();
    for step in 0..=gen {
        let mut top: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        top.sort_by(|a, b| b.1.total_cmp(&a.1));
        if step == 0 {
            println!("top5 {:?}", &top[..5]);
        }
        out.push(top[0].0);
        if step == gen {
            break;
        }
        logits = model.forward(&mut st, u32::try_from(top[0].0)?)?;
    }
    println!("generated {out:?}");
    Ok(())
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn main() {
    eprintln!("this example needs the CUDA engine (Windows or Linux)");
}
