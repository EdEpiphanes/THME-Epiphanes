#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Does grouping weights into 2D or 4D points help at the same bits per weight? Gaussian weights, relative RMS error.
Codebooks are trained by k-means (Lloyd) on one sample and scored on a fresh sample. CPU only."""
import math, sys
import torch
torch.manual_seed(0)
BITS = 3.0
N_TRAIN, N_TEST = 400_000, 200_000


def kmeans(x, k, iters=25, chunk=40_000):
    c = x[torch.randperm(len(x))[:k]].clone()
    for _ in range(iters):
        idx = torch.cat([torch.cdist(x[i:i + chunk], c).argmin(1) for i in range(0, len(x), chunk)])
        for j in range(k):
            m = idx == j
            if m.any():
                c[j] = x[m].mean(0)
    return c


def err(x, c, chunk=40_000):
    idx = torch.cat([torch.cdist(x[i:i + chunk], c).argmin(1) for i in range(0, len(x), chunk)])
    return float(((x - c[idx]) ** 2).mean().sqrt())


def vq(dim, bits_per_weight):
    k = int(round(2 ** (bits_per_weight * dim)))
    tr = torch.randn(N_TRAIN // dim, dim); te = torch.randn(N_TEST // dim, dim)
    return err(te, kmeans(tr, k)), k


res = []
e, k = vq(1, BITS); res.append(("scalar Lloyd, 1D", 8, e))
e, k = vq(2, BITS); res.append(("free 2D codebook (64 points)", 64, e))
# polar 2D like P4: 16 uniform angles x 4 radii (3.0 bits per weight before group codebook costs)
tr = torch.randn(N_TRAIN // 2, 2); te = torch.randn(N_TEST // 2, 2)
r_tr = tr.norm(dim=1); radii = kmeans(r_tr[:, None], 4)[:, 0].sort().values
def polar(x):
    r, th = x.norm(dim=1), torch.atan2(x[:, 1], x[:, 0])
    thq = (torch.round((th + math.pi) / (2 * math.pi) * 16) % 16) / 16 * 2 * math.pi - math.pi
    rq = radii[(r[:, None] - radii[None]).abs().argmin(1)]
    return torch.stack([rq * thq.cos(), rq * thq.sin()], 1)
res.append(("polar 2D (16 angles x 4 radii, like P4)", 64, float(((te - polar(te)) ** 2).mean().sqrt())))
e, k = vq(4, BITS); res.append(("free 4D codebook (4096 points)", 4096, e))
# shape-gain 4D: 4 gain levels x 1024 directions on the 3-sphere
tr = torch.randn(N_TRAIN // 4, 4); te = torch.randn(N_TEST // 4, 4)
g_tr = tr.norm(dim=1); gains = kmeans(g_tr[:, None], 4)[:, 0].sort().values
dirs = kmeans(tr / g_tr[:, None], 1024); dirs = dirs / dirs.norm(dim=1, keepdim=True)
g = te.norm(dim=1); d = te / g[:, None]
dq = dirs[torch.cat([(d[i:i + 40_000] @ dirs.T).argmax(1) for i in range(0, len(d), 40_000)])]
gq = gains[(g[:, None] - gains[None]).abs().argmin(1)]
res.append(("shape-gain 4D (4 gains x 1024 directions)", 4096, float(((te - gq[:, None] * dq) ** 2).mean().sqrt())))
print(f"At {BITS} bits per weight on Gaussian weights (relative RMS error, lower is better)")
for n, k, e in res:
    print(f"  {n:46s} {e:.4f}")
print(f"  {'Shannon limit (nothing can beat this)':46s} {2 ** -BITS:.4f}")
