#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Weight-error sweep for the outlier problem (findings entry 22): relative error ||W - Q(W)|| / ||W|| of several 2-3 bit
quantisers on real SmolLM2-1.7B tensors, with and without a random-sign block Hadamard rotation on the input dimension
(the rotation is orthogonal, so the error norm in the rotated basis equals the error in the original basis).
Weight error is a proxy: it does not weigh input channels by how large their activations are.
python scripts/testbed_outlier_sweep.py <HF folder> --json out.json"""
import argparse, json, math, os, sys
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(__file__))
import testbed_s0 as t

ap = argparse.ArgumentParser()
ap.add_argument("model"); ap.add_argument("--json")
a = ap.parse_args()
dev = "cuda"
TENSORS = ["model.layers.0.self_attn.q_proj.weight", "model.layers.0.mlp.down_proj.weight",
           "model.layers.10.self_attn.o_proj.weight", "model.layers.10.mlp.down_proj.weight",
           "model.layers.23.mlp.up_proj.weight", "model.layers.23.mlp.down_proj.weight"]


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def rotate(w, block, seed=0):
    """Random signs then an orthogonal Hadamard on each `block` of the input dimension."""
    g = torch.Generator().manual_seed(seed)
    s = (torch.randint(0, 2, (w.shape[1],), generator=g) * 2 - 1).float().to(w.device)
    h = hadamard(block).to(w.device)
    x = (w * s).reshape(w.shape[0], -1, block)
    return (x @ h).reshape(w.shape)


def phase_v(w, group, levels, rescale):
    """Phase P4 variant: 16 uniform angles, `levels` Lloyd radii per `group` weights; optional second-moment rescale."""
    g = w.reshape(-1, group)
    x, y = g[:, 0::2], g[:, 1::2]
    r, th = torch.sqrt(x * x + y * y), torch.atan2(y, x)
    thq = (torch.round((th + math.pi) / (2 * math.pi) * 16) % 16) / 16 * 2 * math.pi - math.pi
    c = t.lloyd_batched(r, levels)
    rq = torch.gather(c, 1, (r[:, :, None] - c[:, None, :]).abs().argmin(2))
    if rescale:
        rq = rq * torch.sqrt((r ** 2).mean(1, keepdim=True) / ((rq ** 2).mean(1, keepdim=True) + 1e-20))
    out = torch.empty_like(g)
    out[:, 0::2], out[:, 1::2] = rq * torch.cos(thq), rq * torch.sin(thq)
    return out.reshape(w.shape), 3 + 16 * levels / group


def ternary_g(w, group=128):
    g = w.reshape(-1, group)
    thr = 0.7 * g.abs().mean(1, keepdim=True)
    mask = (g.abs() > thr).float()
    scale = (g.abs() * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
    return (torch.sign(g) * mask * scale).reshape(w.shape), math.log2(3) + 16 / group


def scalar_g(w, bits, group=128):
    g = w.reshape(-1, group)
    q = 2 ** (bits - 1) - 1
    s = g.abs().amax(1, keepdim=True).clamp(min=1e-12) / q
    return (torch.round(g / s).clamp(-q - 1, q) * s).reshape(w.shape), bits + 16 / group


SCHEMES = {
    "P4 as shipped (1024, 4 radii, rescale)": lambda w: phase_v(w, 1024, 4, True),
    "P4 no rescale": lambda w: phase_v(w, 1024, 4, False),
    "P4 group 256, 4 radii, no rescale": lambda w: phase_v(w, 256, 4, False),
    "P4 group 128, 4 radii, no rescale": lambda w: phase_v(w, 128, 4, False),
    "P4 1024 + 8 radii, no rescale": lambda w: phase_v(w, 1024, 8, False),
    "scalar 3-bit group 128": lambda w: scalar_g(w, 3),
    "ternary group 128": lambda w: ternary_g(w),
    "scalar 2-bit group 128": lambda w: scalar_g(w, 2),
}
rows = []
with safe_open(os.path.join(a.model, "model.safetensors"), framework="pt", device="cpu") as f:
    for name in TENSORS:
        w = f.get_tensor(name).float().to(dev)
        for rot in (None, 128, 1024):
            wr = w if rot is None else rotate(w, rot)
            for sname, fn in SCHEMES.items():
                if rot == 1024 and "128" in sname.split("group")[-1][:5] and "P4" not in sname:
                    pass
                q, bits = fn(wr)
                err = ((wr - q).norm() / wr.norm()).item()
                rows.append({"tensor": name, "rotation": rot, "scheme": sname, "bits": bits, "rel_err": err})
        del w
print(f"{'scheme':42s} {'rot':>5s} {'bits':>6s}  mean rel err over {len(TENSORS)} tensors")
for rot in (None, 128, 1024):
    for sname in SCHEMES:
        r = [x["rel_err"] for x in rows if x["scheme"] == sname and x["rotation"] == rot]
        b = [x["bits"] for x in rows if x["scheme"] == sname][0]
        print(f"{sname:42s} {str(rot):>5s} {b:6.3f}  {sum(r) / len(r):.4f}")
if a.json:
    json.dump(rows, open(a.json, "w"), indent=1)
