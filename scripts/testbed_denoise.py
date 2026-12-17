#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Standalone +/- tool: mean extra nats per token of each run against a control, with a paired moving-block bootstrap interval.
Input: *_windows.json files written by testbed_eval_ppl.py (key -> {window_nll, window_tokens}).
python scripts/testbed_denoise.py --control <windows.json>:<key> [--block 10 --boot 2000 --seed 1234] <windows.json>[:<key substring>] ...
Prints one line per run: ppl, mean extra nats, +/- half-width, 95% interval, and whether the interval excludes 0."""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--control", required=True); ap.add_argument("--block", type=int, default=10)
ap.add_argument("--boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=1234)
ap.add_argument("files", nargs="+")
a = ap.parse_args()


def load(spec):
    path, _, sub = spec.partition(":")
    d = json.load(open(path))
    return {k: np.array(v["window_nll"]) / np.array(v["window_tokens"]) for k, v in d.items() if sub in k}


def interval(d):
    rng = np.random.default_rng(a.seed)
    n = len(d); nb = -(-n // a.block)
    m = [np.concatenate([d[i:i + a.block] for i in rng.integers(0, n - a.block + 1, nb)])[:n].mean() for _ in range(a.boot)]
    return d.mean(), *np.percentile(m, [2.5, 97.5])


ctl = list(load(a.control).values())
assert len(ctl) == 1, "control spec must match exactly one run"
ctl = ctl[0]
for spec in a.files:
    for k, x in load(spec).items():
        mean, lo, hi = interval(x - ctl)
        print(f"{k:45s} ppl {np.exp(x.mean()):9.2f}  extra {mean:+.3f} +/- {(hi - lo) / 2:.3f}  [{lo:+.3f}, {hi:+.3f}]  {'differs from control' if lo > 0 or hi < 0 else 'within noise'}")
