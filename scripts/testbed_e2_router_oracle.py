#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""E2 of the Epiphanes design review: how much could a per-token choice of FFN format gain over the best static allocation? (oracle upper bound)
For every layer l and format f in {phase P4, ternary}, only layer l's FFN is quantised and the per-token loss change d[l, f, token] is measured.
Additivity of damage in nats (findings entries 5 and 8, about 1.1) lets a token's loss under any assignment be estimated as the sum of its d terms.
For a ternary share q: the static allocation makes the q*L layers with the smallest total (d_tern - d_p4) ternary for every token;
the oracle picks, per token, its own q*L layers (it sees the true loss, so this is an upper bound that a real router cannot reach).
python scripts/testbed_e2_router_oracle.py --model <HF folder> --tokens <u32> --json out.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import testbed_s0 as t
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--json")
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
m.config.use_cache = False
layers = m.model.layers
L = len(layers)
windows = t.load_windows(a.tokens, 1024)
FFN = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")


@torch.no_grad()
def token_nll(entropy=None):
    out, i = [], 0
    while i < len(windows):
        n = 1
        while i + n < len(windows) and n < 8 and len(windows[i + n]) == len(windows[i]):
            n += 1
        x = torch.from_numpy(np.stack(windows[i:i + n])).to(dev)
        lg = m(x[:, :-1]).logits.float()
        out.append(torch.nn.functional.cross_entropy(lg.transpose(1, 2), x[:, 1:], reduction="none").reshape(-1).cpu().numpy())
        if entropy is not None:  # entropy of the model's own prediction: a signal a router can see before the token
            lp = torch.log_softmax(lg, -1)
            entropy.append((-(lp.exp() * lp).sum(-1)).reshape(-1).cpu().numpy())
            wid.append(np.repeat(np.arange(i, i + n), lg.shape[1]))
        i += n
    return np.concatenate(out)


ent, wid = [], []
base = token_nll(ent)
ent = np.concatenate(ent)
wid = np.concatenate(wid)
print("baseline nats/token", round(float(base.mean()), 4), "tokens", len(base), flush=True)
FORMATS = {"p4": "phase_P4_a4_r2", "tern": "ternary"}
d = {f: np.zeros((L, len(base)), np.float32) for f in FORMATS}
bits = {}
for f, reg in FORMATS.items():
    for l in range(1, L - 1):  # layers 0 and the last stay unquantised
        saved = {}
        for name in FFN:
            mod = layers[l]
            for part in name.split("."):
                mod = getattr(mod, part)
            saved[name] = mod.weight.data.clone()
            q, b = t.REGIMES[reg](mod.weight.data.float())
            bits[f] = b
            mod.weight.data = q
        d[f][l] = token_nll() - base
        for name, w in saved.items():
            mod = layers[l]
            for part in name.split("."):
                mod = getattr(mod, part)
            mod.weight.data = w
        print(f, "layer", l, "mean dnats", round(float(d[f][l].mean()), 4), flush=True)

use = list(range(1, L - 1))
dp, dt = d["p4"][use], d["tern"][use]  # [n_layers, tokens]
res = {"baseline_nats": float(base.mean()), "bits": bits, "rows": []}
for q in (0.25, 0.5, 0.75):
    k = int(round(q * len(use)))
    extra = dt - dp
    static_pick = np.argsort(extra.sum(1))[:k]
    static = float(dp.sum(0).mean() + extra[static_pick].sum(0).mean())
    srt = np.sort(extra, axis=0)
    oracle = float(dp.sum(0).mean() + srt[:k].sum(0).mean())
    allp4, allt = float(dp.sum(0).mean()), float(dt.sum(0).mean())
    mean_bits = bits["p4"] - (bits["p4"] - bits["tern"]) * k / len(use)
    res["rows"].append({"ternary_share": q, "ternary_layers": k, "mean_bits": mean_bits, "static_extra_nats": static,
                        "oracle_extra_nats": oracle, "gap_nats": static - oracle, "all_p4": allp4, "all_ternary": allt})
    print(f"ternary share {q}: mean bits {mean_bits:.2f} static +{static:.3f} oracle +{oracle:.3f} gap {static - oracle:.3f} nats/token", flush=True)
np.savez_compressed(a.json.replace(".json", "_arrays.npz"), base=base, entropy=ent, window=wid, d_p4=d["p4"], d_tern=d["tern"])
res["pass"] = any(r["gap_nats"] >= 0.10 for r in res["rows"])
json.dump(res, open(a.json, "w"), indent=2)
print("pass (oracle gap >= 0.10 nats at some budget):", res["pass"])
