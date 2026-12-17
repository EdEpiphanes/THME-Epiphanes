#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""E2b: a fair version of the router test. The unrestricted oracle of E2 sees the true next-token loss and so picks the noise (its extra loss goes below zero).
Here a router may only use a signal it can see before the token: the entropy of the model's own prediction, or the position in the window. Tokens are
binned by that signal; the layer allocation is chosen per bin on the even windows and judged on the odd windows, against a single static allocation chosen
on the even windows. Damage is taken as additive in nats (findings entries 5 and 8).
Pass (set before running): routed beats static by at least 0.05 nats per token on the held-out windows, block-bootstrap 95% interval above 0, at some budget.
python scripts/testbed_e2b_feature_router.py --arrays e2b_smollm135m_arrays.npz --json out.json"""
import argparse, json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
import testbed_s0_stats as st

ap = argparse.ArgumentParser()
ap.add_argument("--arrays"); ap.add_argument("--json"); ap.add_argument("--bins", type=int, default=4)
a = ap.parse_args()
z = np.load(a.arrays)
dp, dt = z["d_p4"][1:-1], z["d_tern"][1:-1]
win, ent = z["window"], z["entropy"]
T = dp.shape[1]
pos = np.concatenate([np.arange((win == w).sum()) for w in np.unique(win)])
fit = (win % 2 == 0)
ev = ~fit
extra = dt - dp  # cost of making a layer ternary instead of P4, per token
base_p4 = dp.sum(0)


def pick(cols, k):
    return np.argsort(extra[:, cols].sum(1))[:k]


def loss_static(k):
    sel = pick(fit, k)
    return base_p4 + extra[sel].sum(0)  # per-token loss under the global static allocation


def loss_routed(feature, k, nb):
    edges = np.quantile(feature[fit], np.linspace(0, 1, nb + 1)[1:-1])
    b = np.digitize(feature, edges)
    out = np.zeros(T)
    for g in range(nb):
        cols_fit, cols_all = fit & (b == g), (b == g)
        sel = pick(cols_fit, k)
        out[cols_all] = base_p4[cols_all] + extra[sel][:, cols_all].sum(0)
    return out


rng = np.random.default_rng(1234)
wins = np.unique(win[ev])
idx = st.resample_indices(len(wins), 10, 2000, rng)
res = {"rows": [], "bins": a.bins}
for q in (0.25, 0.5, 0.75):
    k = int(round(q * dp.shape[0]))
    s = loss_static(k)
    for name, feat in (("entropy", ent), ("position", pos.astype(float))):
        r = loss_routed(feat, k, a.bins)
        # per-window sums over eval windows
        ws = np.array([(s[win == w] - r[win == w]).sum() for w in wins])
        wn = np.array([(win == w).sum() for w in wins], float)
        gap = ws.sum() / wn.sum()
        boot = (ws[idx].sum(1)) / wn[idx].sum(1)
        lo, hi = st.ci(boot)
        res["rows"].append({"ternary_share": q, "ternary_layers": k, "feature": name, "static_extra_heldout": float((s[ev]).mean()),
                            "routed_extra_heldout": float(r[ev].mean()), "gap_nats": float(gap), "ci95": [lo, hi]})
        print(f"share {q} {name:9} static {s[ev].mean():+.3f} routed {r[ev].mean():+.3f} gap {gap:+.4f} [{lo:+.4f}, {hi:+.4f}]")
res["pass"] = any(r["gap_nats"] >= 0.05 and r["ci95"][0] > 0 for r in res["rows"])
print("pass:", res["pass"])
json.dump(res, open(a.json, "w"), indent=2)
