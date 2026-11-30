#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Ranked table of heal_lab results: excess nats over the original model on prose and code, with a paired bootstrap interval
against a reference experiment.
python lab_report.py results.jsonl [--ref c00-control-r32-lr2e-4-wiki]"""
import argparse, json
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("results"); ap.add_argument("--ref"); ap.add_argument("--block", type=int, default=4); ap.add_argument("--boot", type=int, default=2000)
a = ap.parse_args()
rows = [json.loads(l) for l in open(a.results, encoding="utf-8") if l.strip()]
teacher = next(r for r in rows if r["name"] == "teacher")["final_windows"]
t = {k: np.array(v) for k, v in teacher.items()}
rng = np.random.default_rng(1234)


def ci(d):
    n = len(d)
    b = max(1, min(a.block, n))
    nb = -(-n // b)
    m = [np.concatenate([d[i:i + b] for i in rng.integers(0, n - b + 1, nb)])[:n].mean() for _ in range(a.boot)]
    return np.percentile(m, [2.5, 97.5])


ref = next((r for r in rows if r["name"] == a.ref), None)
out = []
for r in rows:
    if r["name"] == "teacher":
        continue
    w = {k: np.array(v) for k, v in r["final_windows"].items()}
    ex = {k: float((w[k] - t[k]).mean()) for k in w}
    row = {"name": r["name"], "wiki": ex["wiki"], "code": ex["code"], "avg": (ex["wiki"] + ex["code"]) / 2, "sec": r.get("seconds", ""), "kl": r.get("kl_last")}
    if ref and r["name"] != a.ref:
        for k in ("wiki", "code"):
            lo, hi = ci(w[k] - np.array(ref["final_windows"][k]))
            row[k + "_vs_ref"] = f"{(w[k] - np.array(ref['final_windows'][k])).mean():+.3f} [{lo:+.3f},{hi:+.3f}]"
    out.append(row)
out.sort(key=lambda x: x["avg"])
print(f"{'experiment':34s} {'wiki':>7s} {'code':>7s} {'avg':>7s} {'sec':>6s}" + ("   vs ref: wiki | code" if ref else ""))
for r in out:
    extra = f"   {r.get('wiki_vs_ref', '')} | {r.get('code_vs_ref', '')}" if ref else ""
    print(f"{r['name']:34s} {r['wiki']:+7.3f} {r['code']:+7.3f} {r['avg']:+7.3f} {str(r['sec']):>6s}{extra}")
print("(excess nats per token over the original model; smaller is better; intervals are paired block bootstrap over eval windows)")
