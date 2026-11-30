#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Numerical checks of claims in a pasted 'Epiphanes Calculus v7' draft: Law I sandwich, the peaked-softmax eigenvalue bound, and arithmetic of Laws II and V
against our measurements. Pure numpy."""
import numpy as np, math
rng = np.random.default_rng(0)
lse = lambda z: np.log(np.exp(z - z.max()).sum()) + z.max()


def E(alpha, u):
    if abs(u) < 1e-9:
        return alpha / 2
    if alpha == 1.0:
        return (math.exp(u) - 1 - u) / u ** 2
    return (alpha + (1 - alpha) * math.exp(u) - math.exp((1 - alpha) * u)) / ((1 - alpha) * u ** 2)


def renyi(z0, d, a):
    if a == 1.0:
        p = np.exp(z0 - lse(z0)); return lse(z0 + d) - lse(z0) - (p * d).sum()
    return (lse(z0 + (1 - a) * d) - a * lse(z0) - (1 - a) * lse(z0 + d)) / (a - 1)


def trial(kind):
    V = int(rng.integers(8, 400))
    z0 = rng.normal(0, rng.choice([0.5, 2, 6]), V)
    if kind == "adv":
        z0[0] += rng.uniform(4, 12)  # peaked
    d = rng.normal(0, rng.choice([0.05, 0.3, 1.0]), V)
    if kind == "adv":
        d[rng.integers(V)] += rng.normal(0, 3)  # a big shift on one token
    return z0, d


print("Law I: Var*E_a(-D-) <= D_alpha <= Var*E_a(+D+)")
for a in (1.0, 0.5, 0.25):
    viol_lo = viol_hi = 0; up = []; lo = []; n = 6000
    for i in range(n):
        z0, d = trial("adv" if i % 2 else "real")
        p0 = np.exp(z0 - lse(z0)); th = np.exp(z0 + d - lse(z0 + d))
        var = (p0 * d * d).sum() - (p0 * d).sum() ** 2
        dp = max(d.max() - (p0 * d).sum(), 0); dm = max((th * d).sum() - d.min(), 0)
        D = renyi(z0, d, a)
        ub, lb = var * E(a, dp), var * E(a, -dm)
        if D > ub * (1 + 1e-9) + 1e-15: viol_hi += 1
        if D < lb * (1 - 1e-9) - 1e-15: viol_lo += 1
        if D > 1e-9 and var > 1e-12: up.append(ub / D); lo.append(D / max(lb, 1e-300))
    print(f"  alpha={a}: {n} trials, upper violations {viol_hi}, lower violations {viol_lo}; median UB/D {np.median(up):.3f}, median D/LB {np.median(lo):.3f}")

print("\nPeaked-softmax bound: lambda_max(diag(p) - p p^T) <= 2 p1 (1-p1) if p1 >= 1/2 else min(1/2, 1-|p|^2, p1)")
viol = 0; worst = 0
for i in range(20000):
    V = int(rng.integers(2, 60)); p = rng.dirichlet(np.ones(V) * rng.choice([0.05, 0.3, 1.0])); 
    if i % 3 == 0:
        p = np.zeros(V); p[0] = rng.uniform(0.3, 0.999); p[1:] = (1 - p[0]) / (V - 1)
    p1 = p.max(); lam = np.linalg.eigvalsh(np.diag(p) - np.outer(p, p)).max()
    b = 2 * p1 * (1 - p1) if p1 >= .5 else min(.5, 1 - (p ** 2).sum(), p1)
    worst = max(worst, lam / b); viol += lam > b + 1e-12
print(f"  20000 distributions: violations {viol}, max ratio {worst:.6f}")

print("\nLaw II (R_crit(L) = 0.5*log2(L*0.3165)) against what we measured")
for L, what in ((24, "SmolLM2-1.7B"), (28, "Bonsai/Qwen3-1.7B"), (30, "SmolLM-135M"), (64, "Qwen3.8-27B")):
    print(f"  L={L:2d} {what:20s} R_crit = {0.5 * math.log2(L * 0.3165):.2f} bpw")
print("  measured: SmolLM2-1.7B (L=24, R_crit 1.46) post-hoc IQ2_XXS at 2.06 bpw ppl 10,666 (destroyed), P4 at 3.06 bpw +7.64 nats (destroyed),")
print("            but IQ3_XXS at 3.06 bpw +0.28 nats; Bonsai 27B (L=64, R_crit 2.17) ternary at 1.75 bpw works (trained).")

print("\nLaw V roofline: tok/s = eta * 288 GB/s / bytes read per token")
for name, gb, meas in (("27B ternary PTQ1_0 (5.98 GB)", 5.98, 38.4), ("SmolLM2-1.7B f16 (3.42 GB)", 3.42, 1000 / 14.96), ("SmolLM2-1.7B P4 (0.65 GB)", 0.65, 1000 / 6.13)):
    print(f"  {name:32s} predicted {0.78 * 288 / gb:7.1f} tok/s, measured {meas:6.1f}")
