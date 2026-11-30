#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Granular gain of lattice quantisers by Monte Carlo. G = (mean squared error per dimension) / (cell volume)^(2/n), uniform input.
At a fixed entropy rate R bits per weight, a Gaussian source quantised by lattice L has relative RMS error sqrt(2*pi*e * G * 2^(-2R))
(high-resolution formula; the Shannon limit corresponds to G = 1/(2*pi*e)). CPU only."""
import math
import numpy as np
rng = np.random.default_rng(0)


def d_decode(x):  # nearest point of D_n: integer vectors with even coordinate sum
    f = np.round(x)
    odd = (f.sum(1) % 2) != 0
    if odd.any():
        r = x[odd] - f[odd]
        j = np.abs(r).argmax(1)
        step = np.where(r[np.arange(len(r)), j] > 0, 1.0, -1.0)
        fo = f[odd]; fo[np.arange(len(fo)), j] += step; f[odd] = fo
    return f


def e8_decode(x):
    a = d_decode(x)
    b = d_decode(x - 0.5) + 0.5
    ea = ((x - a) ** 2).sum(1); eb = ((x - b) ** 2).sum(1)
    return np.where((ea <= eb)[:, None], a, b)


def a2_decode(x):  # hexagonal lattice, basis (1,0), (1/2, sqrt3/2)
    B = np.array([[1, 0], [0.5, math.sqrt(3) / 2]])
    c = x @ np.linalg.inv(B)
    best = None
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            cand = (np.floor(c) + np.array([di, dj]) + 0) @ B
            e = ((x - cand) ** 2).sum(1)
            if best is None:
                best, be = cand, e
            else:
                m = e < be
                best = np.where(m[:, None], cand, best); be = np.where(m, e, be)
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            cand = (np.ceil(c) + np.array([di, dj])) @ B
            e = ((x - cand) ** 2).sum(1); m = e < be
            best = np.where(m[:, None], cand, best); be = np.where(m, e, be)
    return best


N = 400_000
lat = [("Z1 (scalar)", 1, lambda x: np.round(x), 1.0),
       ("A2 (hexagonal)", 2, a2_decode, math.sqrt(3) / 2),
       ("D3 (face-centred cubic)", 3, d_decode, 2.0),
       ("D4", 4, d_decode, 2.0), ("D5", 5, d_decode, 2.0), ("D6", 6, d_decode, 2.0), ("D8", 8, d_decode, 2.0),
       ("E8", 8, e8_decode, 1.0)]
GZ = None
print(f"{'lattice':26s} {'dim':>3s} {'G':>8s} {'gain dB':>8s} {'bits saved/weight':>18s} {'rel error at 3 bits':>20s}")
rows = []
for name, n, dec, vol in lat:
    x = rng.uniform(-8, 8, (N, n))
    q = dec(x)
    mse = ((x - q) ** 2).sum(1).mean() / n
    G = mse / vol ** (2 / n)
    if GZ is None:
        GZ = G
    err3 = math.sqrt(2 * math.pi * math.e * G * 2 ** (-6))
    rows.append((name, n, G, 10 * math.log10(GZ / G), 0.5 * math.log2(GZ / G), err3))
    print(f"{name:26s} {n:3d} {G:8.5f} {10 * math.log10(GZ / G):8.2f} {0.5 * math.log2(GZ / G):18.3f} {err3:20.4f}")
G_lim = 1 / (2 * math.pi * math.e)
print(f"{'sphere / Shannon limit':26s} {'inf':>3s} {G_lim:8.5f} {10 * math.log10(GZ / G_lim):8.2f} {0.5 * math.log2(GZ / G_lim):18.3f} {2 ** -3:20.4f}")
