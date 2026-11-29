#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Static per-layer format allocation vs uniform formats at the same mean bits, on a real pretrained model (post-hoc, no training).
Costs: each layer l and format f quantised alone, extra nats per token on the COST windows (even indices, first --cost-windows of them).
Allocator: dynamic program over layers minimising the summed cost under a bit budget (damage is additive in nats, entries 5 and 8).
Judgement: the chosen assignment, uniform formats and naive splits (richer format on the first or last layers) are applied for real
and scored on the HELD-OUT windows (odd indices). Layers 0 and the last stay unquantised.
python scripts/testbed_allocator.py --model <HF folder> --tokens <u32> --json out.json"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import testbed_s0 as t
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--json")
ap.add_argument("--cost-windows", type=int, default=100)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
m.config.use_cache = False
L = len(m.model.layers)
allw = t.load_windows(a.tokens, 1024)
cost_w = allw[0::2][:a.cost_windows]
held_w = allw[1::2]
FORMATS = {"tern": "ternary", "p2": "phase_P2_a3_r1", "s2": "scalar2_control", "p4": "phase_P4_a4_r2", "l3": "lloyd3_control"}


def nats(ws):
    p, _, _ = t.perplexity(m, ws, dev)
    return math.log(p)


def apply(assign):  # assign: {layer: format key}; returns (saved, mean bits over assigned layers)
    saved, bits = {}, []
    for l, f in assign.items():
        s, b, _ = t.quantise_layers(m, [l], FORMATS[f])
        saved.update(s); bits.append(b)
    return saved, (sum(bits) / len(bits) if bits else 0.0)


b_cost, b_held = nats(cost_w), nats(held_w)
print("baseline nats cost/held", round(b_cost, 4), round(b_held, 4), flush=True)
layers = list(range(1, L - 1))
cost, bpw = {}, {}
for l in layers:
    for f in FORMATS:
        saved, b = apply({l: f})
        cost[(l, f)] = nats(cost_w) - b_cost
        bpw[f] = b
        t.restore(m, saved)
    print("layer", l, {f: round(cost[(l, f)], 3) for f in FORMATS}, flush=True)


def allocate(mean_bits):
    """Minimum total cost with total bits <= mean_bits * len(layers) (bits in hundredths)."""
    unit = {f: int(round(bpw[f] * 100)) for f in FORMATS}
    cap = int(round(mean_bits * 100 * len(layers)))
    INF = float("inf")
    dp = {0: (0.0, [])}
    for l in layers:
        nxt = {}
        for used, (c, path) in dp.items():
            for f in FORMATS:
                u = used + unit[f]
                if u > cap:
                    continue
                v = c + cost[(l, f)]
                if u not in nxt or v < nxt[u][0]:
                    nxt[u] = (v, path + [f])
        dp = nxt
    best = min(dp.values(), key=lambda x: x[0])
    return dict(zip(layers, best[1])), best[0]


def judge(assign):
    saved, b = apply(assign)
    n = nats(held_w) - b_held
    t.restore(m, saved)
    return n, b


rows = []
for f in FORMATS:  # uniform formats
    n, b = judge({l: f for l in layers})
    rows.append({"scheme": "uniform " + f, "mean_bits": b, "held_extra_nats": n})
    print("uniform", f, round(b, 2), round(n, 3), flush=True)
for budget in (2.0, 2.5, 3.0):
    assign, pred = allocate(budget)
    n, b = judge(assign)
    mix = {f: sum(1 for x in assign.values() if x == f) for f in FORMATS}
    rows.append({"scheme": f"allocator {budget}", "mean_bits": b, "held_extra_nats": n, "predicted_extra_nats": pred, "mix": mix})
    print("allocator", budget, "bits", round(b, 2), "held", round(n, 3), "predicted(cost windows)", round(pred, 3), mix, flush=True)
    # naive: richer format (p4) on the first k or last k layers, ternary elsewhere, same mean bits
    k = int(round((budget - bpw["tern"]) / (bpw["p4"] - bpw["tern"]) * len(layers)))
    for name, order in (("first", layers), ("last", layers[::-1])):
        asg = {l: ("p4" if i < k else "tern") for i, l in enumerate(order)}
        n2, b2 = judge(asg)
        rows.append({"scheme": f"naive p4-{name} {budget}", "mean_bits": b2, "held_extra_nats": n2})
        print("naive p4", name, round(b2, 2), round(n2, 3), flush=True)
json.dump({"baseline_nats_held": b_held, "formats": FORMATS, "bits": bpw, "cost": {f"{l}:{f}": v for (l, f), v in cost.items()}, "rows": rows},
          open(a.json, "w"), indent=2)
