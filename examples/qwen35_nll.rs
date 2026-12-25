// SPDX-License-Identifier: AGPL-3.0-only
//! Scores a text with the native Qwen3.5 engine: cross-entropy and perplexity, also per depth in
//! the context, for comparing cache formats.
//! Usage: `cargo run --release --example qwen35_nll -- MODEL.gguf TEXT --ctx 16384 [--windows N]
//! [--kv 8,4] [--out NLL.f32]` (bits of keys and values); `--out` keeps every token's value (little-endian f32) for paired
//! comparisons.

#[cfg(any(target_os = "windows", target_os = "linux"))]
fn main() -> anyhow::Result<()> {
    use anyhow::{bail, ensure, Context};
    use thme::inference::qwen35::gpu::{Q2Layout, Qwen35Gpu};
    use thme::inference::qwen35::Qwen35Model;

    let (mut paths, mut ctx, mut windows, mut bits, mut out) =
        (Vec::new(), 4096_usize, 1_usize, [8, 8], None);
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut value = || args.next().with_context(|| format!("{a} needs a value"));
        match a.as_str() {
            "--ctx" => ctx = value()?.parse()?,
            "--windows" => windows = value()?.parse()?,
            "--out" => out = Some(value()?),
            "--kv" => {
                let v = value()?;
                let (k, v) = v.split_once(',').context("--kv takes two numbers: 8,4")?;
                bits = [k.parse()?, v.parse()?];
            }
            _ => paths.push(a),
        }
    }
    let [model, text] = paths.as_slice() else {
        bail!("usage: qwen35_nll MODEL.gguf TEXT --ctx N [--windows N] [--kv 8,4] [--out FILE]");
    };
    let tok = thme::text::Tokenizer::from_gguf(model.as_ref())?;
    let ids = tok.encode(&std::fs::read_to_string(text)?, false)?;
    ensure!(
        ids.len() >= ctx * windows,
        "the text has {} tokens, {windows} windows of {ctx} need more",
        ids.len()
    );
    let weights = Qwen35Model::load(model.as_ref())?;
    let mut g = Qwen35Gpu::with_cache(&weights, Q2Layout::Ternary, |_| (ctx, bits))?;
    let (started, mut all) = (std::time::Instant::now(), Vec::new());
    for w in ids.chunks_exact(ctx).take(windows) {
        g.reset()?;
        all.push(g.nll(w)?);
    }
    let mean = |v: &mut dyn Iterator<Item = f32>| {
        let (n, sum) = v.fold((0_usize, 0.0_f64), |(n, s), x| (n + 1, s + f64::from(x)));
        sum / n as f64
    };
    let total = mean(&mut all.iter().flatten().copied());
    let secs = started.elapsed().as_secs_f64();
    println!(
        "kv {bits:?} bits | {windows} x {ctx} tokens | {total:.5} nats | perplexity {:.4} | {:.0} tok/s",
        total.exp(),
        (windows * ctx) as f64 / secs
    );
    // doubling depth ranges: 0..1024, ..2048, ..4096
    let mut from = 0;
    for to in std::iter::successors(Some(1024), |t| Some(t * 2)) {
        let part = |w: &Vec<f32>| w[from..to.min(w.len())].to_vec();
        println!(
            "  depth {from:>6}..{:<6} {:.5}",
            to.min(ctx),
            mean(&mut all.iter().flat_map(part))
        );
        if to >= ctx {
            break;
        }
        from = to;
    }
    if let Some(path) = out {
        let bytes: Vec<u8> = all.iter().flatten().flat_map(|x| x.to_le_bytes()).collect();
        std::fs::write(path, bytes)?;
    }
    Ok(())
}

#[cfg(not(any(target_os = "windows", target_os = "linux")))]
fn main() {
    eprintln!("the native Qwen3.5 engine needs CUDA (Windows or Linux)");
}
