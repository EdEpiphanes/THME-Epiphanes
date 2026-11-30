#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""How compressible is a ternary model? Reads an unpacked (fp16 safetensors) ternary model and reports, per tensor family and overall:
whether the weights really are {-1, 0, +1} times one scale per group, the share of zeros, the information content of the trits
(global and per group), and what cheaper scales would cost. Nothing is changed; this only measures.
python scripts/ternary_structure.py <model folder> [--group 128] [--json out.json]"""
import argparse, glob, json, math, os
import numpy as np
import torch
from safetensors import safe_open

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--group", type=int, default=128); ap.add_argument("--json")
a = ap.parse_args()


def entropy(counts):
    p = counts / counts.sum()
    p = p[p > 0]
    return float(-(p * np.log2(p)).sum())


rows, tot = [], {"n": 0, "zeros": 0, "ent_global_bits": 0.0, "ent_group_bits": 0.0, "n_groups": 0, "exact_groups": 0}
for f in sorted(glob.glob(os.path.join(a.model, "*.safetensors"))):
    with safe_open(f, framework="pt", device="cpu") as sf:
        for name in sf.keys():
            w = sf.get_tensor(name)
            if w.dim() != 2 or w.shape[-1] % a.group:
                continue
            fam = "embed/head" if ("embed" in name or "lm_head" in name) else name.split(".")[-2]
            g = w.float().cuda().reshape(-1, a.group)
            s = g.abs().amax(1, keepdim=True).clamp(min=1e-12)
            q = g / s
            err = (q - q.round()).abs().amax(1)
            exact = (err < 2e-3)
            qi = q.round().clamp(-1, 1).to(torch.int8)
            n = qi.numel()
            c = np.array([(qi == -1).sum().item(), (qi == 0).sum().item(), (qi == 1).sum().item()], dtype=np.float64)
            # per-group adaptive entropy (ideal coder that knows each group's own trit statistics, cost of that side information ignored)
            gc = torch.stack([(qi == -1).sum(1), (qi == 0).sum(1), (qi == 1).sum(1)], 1).float().cpu().numpy() / a.group
            with np.errstate(divide="ignore", invalid="ignore"):
                ge = np.where(gc > 0, -gc * np.log2(gc), 0.0).sum(1)
            rows.append({"name": name, "family": fam, "weights": n, "exact_groups": float(exact.float().mean()), "zeros": float(c[1] / n),
                         "entropy_global": entropy(c), "entropy_per_group": float(ge.mean())})
            tot["n"] += n; tot["zeros"] += c[1]; tot["ent_global_bits"] += entropy(c) * n; tot["ent_group_bits"] += float(ge.mean()) * n
            tot["n_groups"] += g.shape[0]; tot["exact_groups"] += int(exact.sum().item())
fams = {}
for r in rows:
    d = fams.setdefault(r["family"], {"w": 0, "z": 0.0, "eg": 0.0, "ep": 0.0, "ex": 0.0})
    d["w"] += r["weights"]; d["z"] += r["zeros"] * r["weights"]; d["eg"] += r["entropy_global"] * r["weights"]
    d["ep"] += r["entropy_per_group"] * r["weights"]; d["ex"] += r["exact_groups"] * r["weights"]
print(f"{'family':12s} {'weights':>12s} {'zeros':>6s} {'exact':>6s} {'H(trit)':>8s} {'H/group':>8s}")
for k, d in sorted(fams.items(), key=lambda x: -x[1]["w"]):
    print(f"{k:12s} {d['w']:12,d} {d['z'] / d['w']:6.1%} {d['ex'] / d['w']:6.1%} {d['eg'] / d['w']:8.3f} {d['ep'] / d['w']:8.3f}")
n = tot["n"]
print(f"\nall ternary-shaped tensors: {n:,} weights, {tot['zeros'] / n:.1%} zeros, exact ternary groups {tot['exact_groups'] / tot['n_groups']:.1%}")
print(f"information per trit: {tot['ent_global_bits'] / n:.3f} bits (one distribution per tensor), {tot['ent_group_bits'] / n:.3f} bits (per group)")
scale_bits = 16 / a.group
print(f"base-3 packing today: {math.log2(3):.3f} bits (5 trits in 8 bits = 1.600) + scales {scale_bits:.3f} = {1.6 + scale_bits:.3f} bits per weight")
print(f"ideal entropy coding: {tot['ent_global_bits'] / n + scale_bits:.3f} bits per weight (saves {(1.6 - tot['ent_global_bits'] / n) / (1.6 + scale_bits):.1%} of the file)")
print(f"scales to 8 bits instead of 16: saves {scale_bits / 2:.3f} bits per weight ({scale_bits / 2 / (1.6 + scale_bits):.1%} of the file)")
if a.json:
    json.dump({"rows": rows, "total": tot}, open(a.json, "w"), indent=1)
