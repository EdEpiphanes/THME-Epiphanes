#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Tolerance of the ternary format on a real pretrained model: sweep the dead-zone factor tau and the scale factor alpha (post-hoc, no training).
Default rule (testbed_s0.ternary): weights below tau * mean|w| of their group of 1,024 become 0, the rest become sign * scale, scale = alpha * mean|kept|, tau = 0.7, alpha = 1.
Applied to all layers 1..N-2 at once and to the FFN and attention parts separately; extra nats per token on the held-out (odd) windows.
python scripts/testbed_format_tuning.py --model <HF folder> --tokens <u32> --json out.json"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import torch
import testbed_s0 as t
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
m.config.use_cache = False
L = len(m.model.layers)
ws = t.load_windows(a.tokens, 1024)[1::2]


def ternary_tau(w, tau, alpha):
    g, n = t.groups(w)
    thr = tau * g.abs().mean(dim=1, keepdim=True)
    keep = g.abs() > thr
    scale = alpha * (g.abs() * keep).sum(1, keepdim=True) / keep.sum(1, keepdim=True).clamp(min=1)
    return t.ungroup(torch.sign(g) * keep * scale, n, w.shape), math.log2(3) + 16 / t.GROUP, keep.float().mean().item()


def nats():
    return math.log(t.perplexity(m, ws, dev)[0])


base = nats()
print("baseline nats", round(base, 4), flush=True)
PARTS = {"all": t.LLAMA_WEIGHTS, "ffn": ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"), "attn": ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")}
rows = []


def run(part, tau, alpha):
    saved, kept = [], []
    for l in range(1, L - 1):
        for name in PARTS[part]:
            mod = m.model.layers[l]
            for p in name.split("."):
                mod = getattr(mod, p)
            saved.append((mod, mod.weight.data.clone()))
            q, _, k = ternary_tau(mod.weight.data.float(), tau, alpha)
            kept.append(k)
            mod.weight.data = q
    d = nats() - base
    for mod, w in saved:
        mod.weight.data = w
    rows.append({"part": part, "tau": tau, "alpha": alpha, "extra_nats": d, "nonzero_share": sum(kept) / len(kept)})
    print(f"{part:5} tau {tau:.2f} alpha {alpha:.2f} extra {d:+.3f} nonzero {sum(kept) / len(kept):.2f}", flush=True)


for tau in (0.3, 0.5, 0.7, 0.9, 1.1):
    run("all", tau, 1.0)
best = min((r for r in rows if r["part"] == "all"), key=lambda r: r["extra_nats"])
for alpha in (0.85, 0.92, 1.08, 1.16):
    run("all", best["tau"], alpha)
for part in ("ffn", "attn"):
    for tau in (0.3, 0.5, 0.7, 0.9, 1.1):
        run(part, tau, 1.0)
json.dump({"baseline_nats": base, "rows": rows}, open(a.json, "w"), indent=2)
