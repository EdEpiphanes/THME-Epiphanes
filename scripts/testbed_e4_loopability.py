#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""E4 of the Epiphanes design review: which adjacent layer triples tolerate being replaced by three uses of one layer's weights
(a looped core on a pretrained model), post-hoc, no training. Also ranks layers by block influence (1 minus the cosine between a layer's
input and output hidden states) and compares sharing with deleting two of the three layers.

python scripts/testbed_e4_loopability.py --model <HF folder> --tokens <u32 file> --json out.json
Layers 0 and the last two stay unique: triples start at layer 1 and end at most at layer N-2."""
import argparse, copy, json, math, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import testbed_s0 as t
import testbed_s0_stats as st
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--model"); ap.add_argument("--tokens"); ap.add_argument("--json")
ap.add_argument("--calib-windows", type=int, default=16)
a = ap.parse_args()
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
m.config.use_cache = False
layers = m.model.layers
n = len(layers)
windows = t.load_windows(a.tokens, 1024)
base, base_w, tok = t.perplexity(m, windows, dev)
tok_a, base_a = np.asarray(tok, float), np.asarray(base_w, float)
print("baseline ppl", round(base, 3), "windows", len(windows), flush=True)

# block influence on the first calibration windows
cos = np.zeros(n)
with torch.no_grad():
    cnt = 0
    for w in windows[:a.calib_windows]:
        hs = m(torch.from_numpy(w).to(dev)[None, :-1], output_hidden_states=True).hidden_states
        for l in range(n - 1):  # the last hidden state is after the final norm, so the last layer is not scored
            c = torch.nn.functional.cosine_similarity(hs[l][0].float(), hs[l + 1][0].float(), dim=-1).mean().item()
            cos[l] += c
        cnt += 1
bi = 1 - cos / cnt
bi[n - 1] = float("nan")
print("block influence", [round(float(x), 3) for x in bi[:n - 1]], flush=True)

rng = np.random.default_rng(1234)
idx = st.resample_indices(len(tok_a), 10, 2000, rng)
full = np.arange(len(tok_a))[None, :]


def delta(w):
    w = np.asarray(w, float)
    return float(((w - base_a).sum() / tok_a.sum())), (w[idx].sum(1) - base_a[idx].sum(1)) / tok_a[idx].sum(1)


rows = []
with torch.no_grad():
    for i in range(1, n - 3):  # triples (i, i+1, i+2) with i+2 <= n-2
        trip = (i, i + 1, i + 2)
        score = float(sum(bi[j] for j in trip))
        saved = [copy.deepcopy(layers[j].state_dict()) for j in (i, i + 2)]
        for j in (i, i + 2):
            layers[j].load_state_dict(layers[i + 1].state_dict())
        p, w, _ = t.perplexity(m, windows, dev)
        for j, sd in zip((i, i + 2), saved):
            layers[j].load_state_dict(sd)
        d_share, boot = delta(w)
        lo, hi = st.ci(boot)
        keep = [l for k, l in enumerate(layers) if k not in (i, i + 2)]
        m.model.layers = torch.nn.ModuleList(keep)
        p2, w2, _ = t.perplexity(m, windows, dev)
        m.model.layers = layers
        d_del, _ = delta(w2)
        rows.append({"first": i, "influence_sum": score, "share_nats": d_share, "share_ci95": [lo, hi], "delete2_nats": d_del,
                     "share_ppl": p, "delete2_ppl": p2})
        print(f"triple {trip} influence {score:.3f} share {d_share:+.3f} [{lo:+.3f},{hi:+.3f}] delete2 {d_del:+.3f}", flush=True)

ranked = min(rows, key=lambda r: r["influence_sum"])
best = min(rows, key=lambda r: r["share_nats"])
verdict = {
    "ranked_pick": ranked["first"], "ranked_share_nats": ranked["share_nats"], "ranked_ci_upper": ranked["share_ci95"][1],
    "best_triple": best["first"], "best_share_nats": best["share_nats"],
    "pass": ranked["share_nats"] <= 0.15 and ranked["share_ci95"][1] <= 0.20,
    "ranking_within_0.03_of_best": ranked["share_nats"] - best["share_nats"] <= 0.03,
}
print(json.dumps(verdict, indent=1))
json.dump({"baseline_ppl": base, "windows": len(windows), "block_influence": [None if math.isnan(x) else float(x) for x in bi],
           "rows": rows, "verdict": verdict}, open(a.json, "w"), indent=2)
