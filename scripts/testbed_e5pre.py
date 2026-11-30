#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""E5-pre of the Epiphanes design review: does extra training help mid-difficulty windows more than random windows?
Windows are banded by the starting model's per-window loss; the gain is (start loss - later loss) per token on the same windows.
Pass: mid band (33rd to 67th percentile) gains at least 0.03 nats more than the mean of all windows, paired block-bootstrap 95% interval excluding 0.
python scripts/testbed_e5pre.py --start-json s0_d1.json --later <HF folder> --tokens <u32> --json out.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import torch
import testbed_s0 as t
import testbed_s0_stats as st
from transformers import AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("--start-json"); ap.add_argument("--later"); ap.add_argument("--tokens"); ap.add_argument("--json")
a = ap.parse_args()
s = json.load(open(a.start_json, encoding="utf-8"))
tok = np.asarray(s["window_tokens"], float)
w0 = np.asarray(s["baseline_window_nll"], float)
dev = "cuda" if torch.cuda.is_available() else "cpu"
m = AutoModelForCausalLM.from_pretrained(a.later, dtype=torch.float32, attn_implementation="eager").to(dev).eval()
_, w1, tok1 = t.perplexity(m, t.load_windows(a.tokens, 1024), dev)
assert list(tok1) == list(s["window_tokens"]), "window layout differs"
w1 = np.asarray(w1, float)
per0 = w0 / tok
lo, hi = np.percentile(per0, [33.3, 66.7])
mid = (per0 >= lo) & (per0 <= hi)
rng = np.random.default_rng(1234)
idx = st.resample_indices(len(tok), 10, 2000, rng)


def gain(rows, sel):
    return ((w0[rows] - w1[rows]) * sel[rows]).sum(1) / (tok[rows] * sel[rows]).sum(1)


full = np.arange(len(tok))[None, :]
allsel = np.ones(len(tok))
d = lambda rows: gain(rows, mid.astype(float)) - gain(rows, allsel)
point, boot = float(d(full)[0]), d(idx)
ci = st.ci(boot)
res = {"windows": int(len(tok)), "mid_band_windows": int(mid.sum()), "band_loss_range": [float(lo), float(hi)],
       "gain_mid": float(gain(full, mid.astype(float))[0]), "gain_all": float(gain(full, allsel)[0]),
       "mid_minus_all": point, "ci95": list(ci), "pass": bool(point >= 0.03 and ci[0] > 0)}
for name, sel in (("low", per0 < lo), ("high", per0 > hi)):
    res["gain_" + name] = float(gain(full, sel.astype(float))[0])
print(json.dumps(res, indent=1))
json.dump(res, open(a.json, "w"), indent=2)
