#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Conditional (front-to-back) allocation: for layer l = 1..N-2, try every format with the layers before it already quantised as chosen, and keep the format
minimising  loss + lambda * bits  on the cost windows. Costs are therefore measured in context, which the additive allocator (testbed_allocator.py) is not.
Each lambda gives one (mean bits, held-out loss) point, compared with the naive 'P4 on the first k layers, ternary elsewhere' split at the same mean bits and
with uniform P4. Post-hoc, no training. Held-out windows are the odd indices, cost windows the first --cost-windows even ones.
python scripts/testbed_allocator_seq.py --model <HF folder> --tokens <u32> --json out.json [--lambdas 0.15 0.35 0.8]"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import torch
import testbed_s0 as t
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--json")
ap.add_argument("--cost-windows", type=int, default=100)
ap.add_argument("--lambdas", type=float, nargs="+", default=[0.15, 0.35, 0.8])
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
m.config.use_cache = False
L = len(m.model.layers)
allw = t.load_windows(a.tokens, 1024)
cost_w, held_w = allw[0::2][:a.cost_windows], allw[1::2]
F = {"tern": "ternary", "p2": "phase_P2_a3_r1", "p4": "phase_P4_a4_r2", "l3": "lloyd3_control"}
nats = lambda ws: math.log(t.perplexity(m, ws, dev)[0])
b_cost, b_held = nats(cost_w), nats(held_w)
layers = list(range(1, L - 1))
BITS = {}


def apply(assign):
    saved, bs = {}, []
    for l, f in assign.items():
        s, b, _ = t.quantise_layers(m, [l], F[f])
        saved.update(s); bs.append(b); BITS[f] = b
    return saved, bs


rows = []
for lam in a.lambdas:
    assign = {}
    live = {}  # layers quantised so far stay quantised while the next is tried
    saved_all = {}
    for l in layers:
        best = None
        for f in F:
            s, b, _ = t.quantise_layers(m, [l], F[f])
            BITS[f] = b
            score = nats(cost_w) - b_cost + lam * b
            t.restore(m, s)
            if best is None or score < best[0]:
                best = (score, f)
        s, b, _ = t.quantise_layers(m, [l], F[best[1]])  # commit the choice (kept applied)
        saved_all.update(s)
        assign[l] = best[1]
        print(f"lam {lam} layer {l} -> {best[1]}", flush=True)
    held = nats(held_w) - b_held
    t.restore(m, saved_all)
    mean_bits = sum(BITS[f] for f in assign.values()) / len(assign)
    mix = {f: sum(1 for x in assign.values() if x == f) for f in F}
    k = int(round((mean_bits - BITS["tern"]) / (BITS["p4"] - BITS["tern"]) * len(layers)))
    k = max(0, min(len(layers), k))
    naive = {l: ("p4" if i < k else "tern") for i, l in enumerate(layers)}
    s, _ = apply(naive)
    naive_held = nats(held_w) - b_held
    t.restore(m, s)
    rows.append({"lambda": lam, "mean_bits": mean_bits, "mix": mix, "assign": {str(k_): v for k_, v in assign.items()},
                 "held_extra_nats": held, "naive_first_k": k, "naive_held_extra_nats": naive_held})
    print(f"lambda {lam}: bits {mean_bits:.2f} mix {mix} held +{held:.3f} | naive first-{k} P4 +{naive_held:.3f}", flush=True)
json.dump({"baseline_nats_held": b_held, "rows": rows}, open(a.json, "w"), indent=2)
