// SPDX-License-Identifier: AGPL-3.0-only
//! Live terminal chat with a Qwen3.5 GGUF (Bonsai) on the CUDA path, printing speed per reply.
//!
//! Usage: `qwen35_chat MODEL.gguf [--max N] [--repacked] [--think] [--think-budget N] [--system FILE] [--once TEXT]`
//! `--system FILE` loads a system prompt; `--once TEXT` answers one prompt and exits.
//! Thinking is off unless `--think`; `--think-budget N` turns it on and closes the think block
//! after N tokens. The tokenizer is built from the GGUF's own vocabulary. Replies are greedy and the
//! conversation stays in the model state, so each turn only feeds the new tokens.

use anyhow::{bail, Result};
use std::io::{BufRead, Write};
use std::path::PathBuf;
use thme::inference::qwen35::gpu::{Q2Layout, Qwen35Gpu};
use thme::inference::qwen35::Qwen35Model;
use thme::text::Tokenizer;

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let Some(model_path) = args.next() else {
        bail!("usage: qwen35_chat MODEL.gguf [--max N] [--repacked] [--think] [--think-budget N] [--system FILE] [--once TEXT]");
    };
    let (mut max, mut layout, mut think, mut budget) =
        (256_usize, Q2Layout::Native, false, usize::MAX);
    let (mut system, mut once): (Option<String>, Option<String>) = (None, None);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--max" => max = args.next().and_then(|v| v.parse().ok()).unwrap_or(max),
            "--repacked" => layout = Q2Layout::Repacked,
            "--think" => think = true,
            "--system" => system = args.next().map(std::fs::read_to_string).transpose()?,
            "--once" => once = args.next(),
            "--think-budget" => {
                think = true;
                budget = args.next().and_then(|v| v.parse().ok()).unwrap_or(budget);
            }
            other => bail!("unknown option {other}"),
        }
    }
    let tok = Tokenizer::from_gguf(&PathBuf::from(&model_path))?;
    let Some(end) = tok.token_id("<|im_end|>") else {
        bail!("tokenizer has no <|im_end|>")
    };
    let think_end = tok.token_id("</think>");
    eprintln!("loading model...");
    let model = Qwen35Model::load(std::path::Path::new(&model_path))?;
    let mut g = Qwen35Gpu::from_model_with(&model, layout)?;
    eprintln!("ready ({layout:?} Q2_0 layout, greedy, max {max} tokens). Empty line quits.\n");

    if let Some(sys) = &system {
        for t in tok.encode(
            &format!("<|im_start|>system\n{}<|im_end|>\n", sys.trim()),
            false,
        )? {
            g.step(Some(t))?;
        }
    }
    let stdin = std::io::stdin();
    let mut once_used = false;
    loop {
        let mut line = String::new();
        if let Some(text) = &once {
            if once_used {
                break;
            }
            once_used = true;
            line = text.clone();
            println!("you> {line}");
        } else {
            print!("you> ");
            std::io::stdout().flush()?;
            if stdin.lock().read_line(&mut line)? == 0 || line.trim().is_empty() {
                break;
            }
        }
        let gen_prefix = if think {
            "<think>\n"
        } else {
            "<think>\n\n</think>\n\n"
        };
        let prompt = format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n{gen_prefix}",
            line.trim()
        );
        let ids = tok.encode(&prompt, false)?;
        let t0 = std::time::Instant::now();
        for &t in &ids {
            g.step(Some(t))?;
        }
        let mut next = g.greedy_token()?;
        let prefill = t0.elapsed().as_secs_f32();

        print!("bonsai> ");
        let (mut out, mut shown, mut n) = (Vec::new(), 0_usize, 0_usize);
        let (mut in_think, mut think_n) = (think, 0_usize);
        let t1 = std::time::Instant::now();
        while next != end && n < max {
            out.push(next);
            n += 1;
            let text = tok.decode(&out)?;
            // hold back an incomplete UTF-8 tail until the next token completes it
            if !text.ends_with('\u{FFFD}') && text.len() > shown {
                print!("{}", &text[shown..]);
                std::io::stdout().flush()?;
                shown = text.len();
            }
            g.step(None)?;
            if in_think {
                think_n += 1;
                if Some(next) == think_end {
                    in_think = false;
                } else if think_n >= budget {
                    // close the think block ourselves so the answer starts now
                    in_think = false;
                    print!("\n[think budget reached]\n");
                    for t in tok.encode("\n</think>\n\n", false)? {
                        g.step(Some(t))?;
                    }
                }
            }
            next = g.greedy_token()?;
        }
        let secs = t1.elapsed().as_secs_f32();
        println!(
            "\n[prompt {} tokens in {prefill:.2}s | {n} tokens ({think_n} thinking) in {secs:.2}s = {:.1} tok/s]\n",
            ids.len(),
            n as f32 / secs.max(1e-6)
        );
        // close the turn in the model state so the next one continues cleanly
        for t in tok.encode("<|im_end|>\n", false)? {
            g.step(Some(t))?;
        }
    }
    Ok(())
}
