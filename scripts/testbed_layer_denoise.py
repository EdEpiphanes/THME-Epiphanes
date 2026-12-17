#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Per-layer +/- : cost of quantising each layer alone (extra nats per token) with a paired block-bootstrap interval,
plus a split-half check (even vs odd windows). A layer whose interval includes 0 or whose halves disagree is noise, not signal.
Needs the GPU (run when no training job is using it).
python scripts/testbed_layer_denoise.py --model <HF folder> --tokens <u32> --json out.json [--formats p4,tern,p2] [--windows 100]"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, torch
import testbed_s0 as t
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--json")
ap.add_argument("--formats", default="p4,tern,p2"); ap.add_argument("--windows", type=int, default=100)
ap.add_argument("--block", type=int, default=10); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
FMT = {"tern": "ternary", "p2": "phase_P2_a3_r1", "s2": "scalar2_control", "p4": "phase_P4_a4_r2", "l3": "lloyd3_control"}
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to("cuda").eval()
m.config.use_cache = False
ws = t.load_windows(a.tokens, 1024)[0::2][:a.windows]


def per_window(): _, nll, cnt = t.perplexity(m, ws, "cuda"); return np.array(nll) / np.array(cnt)


def ci(d):
    rng = np.random.default_rng(1234); n = len(d); nb = -(-n // a.block)
    b = [np.concatenate([d[i:i + a.block] for i in rng.integers(0, n - a.block + 1, nb)])[:n].mean() for _ in range(a.boot)]
    return d.mean(), *np.percentile(b, [2.5, 97.5])


base = per_window()
rows = []
for l in range(1, len(m.model.layers) - 1):
    for f in a.formats.split(","):
        saved, bits, _ = t.quantise_layers(m, [l], FMT[f])
        d = per_window() - base
        t.restore(m, saved)
        mean, lo, hi = ci(d)
        h1, h2 = d[0::2].mean(), d[1::2].mean()
        rows.append({"layer": l, "format": f, "extra_nats": mean, "half_width": (hi - lo) / 2, "lo": lo, "hi": hi, "half_a": h1, "half_b": h2,
                     "noise": bool(lo <= 0 <= hi or (h1 - h2) ** 2 > ((hi - lo) / 2) ** 2)})
        print(f"layer {l:2d} {f:4s} {mean:+.4f} +/- {(hi - lo) / 2:.4f}  halves {h1:+.4f} {h2:+.4f}  {'NOISE' if rows[-1]['noise'] else ''}", flush=True)
json.dump(rows, open(a.json, "w"), indent=1)
