#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Mixed formats across loop passes (post-hoc, no training). Layers 1..4 of an exported looped model are the four passes of one shared
layer; each copy is quantised with its own regime. Tests whether early passes tolerate a cheaper format than late ones.
python scripts/testbed_pass_schedule.py --model <folder> --tokens <u32> --json out.json"""
import argparse, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import torch
import testbed_s0 as t
from transformers import AutoModelForCausalLM

# nested phase code: the coarse read quantises the already-quantised fine weights again (angle 3 bits, radius 1 bit)
t.REGIMES["nest_coarse"] = lambda w: (t.phase(t.phase(w, 4, 2)[0], 3, 1)[0], t.phase(w, 3, 1)[1])
t.REGIMES["nest_coarser"] = lambda w: (t.phase(t.phase(w, 4, 2)[0], 2, 1)[0], t.phase(w, 2, 1)[1])
F, C, C2 = "phase_P4_a4_r2", "nest_coarse", "nest_coarser"
B, T, P, S3 = "binary_r8", "ternary", "phase_P4_a4_r2", "scalar3_control"
SCHEDULES = {
    "all_phase": [P, P, P, P], "all_ternary": [T, T, T, T], "all_binary": [B, B, B, B], "all_scalar3": [S3, S3, S3, S3],
    "bin,bin,tern,tern": [B, B, T, T], "tern,tern,bin,bin": [T, T, B, B],
    "bin,bin,bin,phase": [B, B, B, P], "phase,bin,bin,bin": [P, B, B, B],
    "tern,tern,phase,phase": [T, T, P, P], "phase,phase,tern,tern": [P, P, T, T],
    "bin,bin,phase,phase": [B, B, P, P], "phase,phase,bin,bin": [P, P, B, B],
    "nest F,F,C,C": [F, F, C, C], "nest C,C,F,F": [C, C, F, F], "nest all C": [C, C, C, C],
    "nest F,C,C,C": [F, C, C, C], "nest C,C,C,F": [C, C, C, F], "nest F,F,C2,C2": [F, F, C2, C2], "nest C2,C2,F,F": [C2, C2, F, F],
}
ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.model, torch_dtype=torch.float32, attn_implementation="eager").to(dev).eval()
w = t.load_windows(a.tokens, 1024)
base, _, _ = t.perplexity(m, w, dev)
rows = []
for name, regs in SCHEDULES.items():
    saved, bits = {}, []
    for li, r in zip((1, 2, 3, 4), regs):
        s, b, _ = t.quantise_layers(m, [li], r)
        saved.update(s); bits.append(b)
    p, _, _ = t.perplexity(m, w, dev)
    t.restore(m, saved)
    rows.append({"schedule": name, "regimes": regs, "mean_bits": sum(bits) / 4, "perplexity": p, "delta_nats": math.log(p / base)})
    print(f"{name:24} bits {sum(bits)/4:4.2f} ppl {p:8.2f} dnats {math.log(p/base):+.3f}", flush=True)
json.dump({"baseline": base, "rows": rows}, open(a.json, "w"), indent=2)
