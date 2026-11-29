#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Pawn rule test: allocator constrained so precision never increases with depth, at 2.5 mean bits, reusing the cost table of
allocator_smollm135m.json. Judged on the held-out windows against the unconstrained allocator and naive P4-first.
Pass: better than naive P4-first by >= 0.3 nats. Fail: within 0.1."""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import torch
import testbed_s0 as t
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--table"); ap.add_argument("--json")
ap.add_argument("--budget", type=float, default=2.5)
a = ap.parse_args()
tab = json.load(open(a.table))
F, bpw = tab["formats"], tab["bits"]
cost = {tuple([int(k.split(":")[0]), k.split(":")[1]]): v for k, v in tab["cost"].items()}
dev = "cuda"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
m.config.use_cache = False
L = len(m.model.layers)
layers = list(range(1, L - 1))
held = t.load_windows(a.tokens, 1024)[1::2]
unit = {f: int(round(bpw[f] * 100)) for f in F}
cap = int(round(a.budget * 100 * len(layers)))
# DP state: (bits used, last format's bits); next layer must have bits <= last
dp = {(0, 10 ** 9): (0.0, [])}
for l in layers:
    nxt = {}
    for (used, last), (c, path) in dp.items():
        for f in F:
            if unit[f] > last or used + unit[f] > cap:
                continue
            k = (used + unit[f], unit[f]); v = c + cost[(l, f)]
            if k not in nxt or v < nxt[k][0]:
                nxt[k] = (v, path + [f])
    dp = nxt
pred, path = min(dp.values(), key=lambda x: x[0])
assign = dict(zip(layers, path))
saved, bits = {}, []
for l, f in assign.items():
    s, b, _ = t.quantise_layers(m, [l], F[f]); saved.update(s); bits.append(b)
p, _, _ = t.perplexity(m, held, dev)
t.restore(m, saved)
base = tab["baseline_nats_held"]
n = math.log(p) - base
print("assignment", "".join({"tern": "T", "p2": "2", "s2": "S", "p4": "4", "l3": "L"}[f] for f in path))
print("pawn allocator", a.budget, "bits", round(sum(bits) / len(bits), 2), "held extra nats", round(n, 3), "predicted", round(pred, 3))
json.dump({"assignment": path, "bits": sum(bits) / len(bits), "held_extra_nats": n, "predicted": pred}, open(a.json, "w"), indent=2)
