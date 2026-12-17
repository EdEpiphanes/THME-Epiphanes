#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Write a copy of a HF model whose decoder projections are replaced by dequantised weights from one quantiser arm
(optionally through a random-sign block Hadamard rotation of the input dimension: W' = dequant(Q(W S H)) H^T S), so any engine
can score it as plain f16 weights. Embeddings, norms and the lm head are untouched. Speed and quality tests only.
python scripts/testbed_variant_model.py <HF folder> <out folder> --arm p4_r8"""
import argparse, math, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
import testbed_s0 as t

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("--arm", required=True)
a = ap.parse_args()


def hadamard(n):
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def phase_v(w, group, levels, abits, rescale):
    g = w.reshape(-1, group)
    x, y = g[:, 0::2], g[:, 1::2]
    r, th = torch.sqrt(x * x + y * y), torch.atan2(y, x)
    k = 2 ** abits
    thq = (torch.round((th + math.pi) / (2 * math.pi) * k) % k) / k * 2 * math.pi - math.pi
    c = t.lloyd_batched(r, levels)
    rq = torch.gather(c, 1, (r[:, :, None] - c[:, None, :]).abs().argmin(2))
    if rescale:
        rq = rq * torch.sqrt((r ** 2).mean(1, keepdim=True) / ((rq ** 2).mean(1, keepdim=True) + 1e-20))
    out = torch.empty_like(g)
    out[:, 0::2], out[:, 1::2] = rq * torch.cos(thq), rq * torch.sin(thq)
    return out.reshape(w.shape)


def scalar_g(w, bits, group=128):
    g = w.reshape(-1, group)
    q = 2 ** (bits - 1) - 1
    s = g.abs().amax(1, keepdim=True).clamp(min=1e-12) / q
    return (torch.round(g / s).clamp(-q - 1, q) * s).reshape(w.shape)


def ternary_g(w, group=128):
    g = w.reshape(-1, group)
    thr = 0.7 * g.abs().mean(1, keepdim=True)
    mask = (g.abs() > thr).float()
    scale = (g.abs() * mask).sum(1, keepdim=True) / mask.sum(1, keepdim=True).clamp(min=1)
    return (torch.sign(g) * mask * scale).reshape(w.shape)


# arm -> (quantiser, rotation block or None)
ARMS = {
    "p4": (lambda w: phase_v(w, 1024, 4, 4, True), None),
    "p4_r8": (lambda w: phase_v(w, 1024, 8, 4, False), None),
    "p4_a5": (lambda w: phase_v(w, 1024, 4, 5, False), None),
    "p4_rot": (lambda w: phase_v(w, 1024, 4, 4, False), 1024),
    "p4_r8_rot": (lambda w: phase_v(w, 1024, 8, 4, False), 1024),
    "p4_g512_rot512": (lambda w: phase_v(w, 512, 4, 4, False), 512),
    "p4_g1024_rot1024": (lambda w: phase_v(w, 1024, 4, 4, False), 1024),
    "p2_rot": (lambda w: phase_v(w, 1024, 2, 3, False), 1024),
    "tern_rot": (lambda w: ternary_g(w, 128), 1024),
    "s3g128": (lambda w: scalar_g(w, 3), None),
    "s3g128_rot": (lambda w: scalar_g(w, 3), 1024),
}
quant, rot = ARMS[a.arm]
os.makedirs(a.out, exist_ok=True)
for f in os.listdir(a.src):
    if f.endswith(".json") or f.startswith("tokenizer") or f == "merges.txt":
        shutil.copy(os.path.join(a.src, f), a.out)
targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
tensors = {}
with safe_open(os.path.join(a.src, "model.safetensors"), framework="pt", device="cpu") as f:
    for k in f.keys():
        w = f.get_tensor(k)
        if k.startswith("model.layers.") and k.endswith(".weight") and any(x in k for x in targets):
            w = w.float().cuda()
            if rot:
                g = torch.Generator().manual_seed(0)
                s = (torch.randint(0, 2, (w.shape[1],), generator=g) * 2 - 1).float().cuda()
                h = hadamard(rot).cuda()
                wr = ((w * s).reshape(w.shape[0], -1, rot) @ h).reshape(w.shape)
                q = quant(wr)
                w = ((q.reshape(w.shape[0], -1, rot) @ h.T).reshape(w.shape)) * s
            else:
                w = quant(w)
            w = w.half().cpu()
        tensors[k] = w.half().contiguous() if w.dtype == torch.float32 else w.contiguous()
save_file(tensors, os.path.join(a.out, "model.safetensors"), metadata={"format": "pt"})
print("wrote", a.arm, "to", a.out)
