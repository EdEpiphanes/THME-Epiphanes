#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Data for healing experiments: a code evaluation text (our own repo's Python and Rust, never trained on) and a mixed training
token file (WikiText-103 tokens plus Python standard-library source). Tokenised with the model's own tokenizer, uint16.
python scripts/train/prepare_heal_data.py --model-dir <HF> --wiki-u16 <train.u16> --repo <thme repo root> --out <dir>"""
import argparse, glob, os, sys
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model-dir", required=True); ap.add_argument("--wiki-u16", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--code-share", type=float, default=0.3)
ap.add_argument("--train-tokens", type=int, default=6_000_000)
a = ap.parse_args()
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(a.model_dir)
os.makedirs(a.out, exist_ok=True)

# evaluation text: our repo (held out of training)
files = sorted(glob.glob(os.path.join(a.repo, "scripts", "**", "*.py"), recursive=True) + glob.glob(os.path.join(a.repo, "src", "**", "*.rs"), recursive=True))
text, size = [], 0
for f in files:
    try:
        t = open(f, encoding="utf-8").read()
    except Exception:
        continue
    text.append(t); size += len(t)
    if size > 1_500_000:
        break
open(os.path.join(a.out, "code_eval.txt"), "w", encoding="utf-8").write("\n\n".join(text))
print("code eval text:", size, "characters from", len(text), "files")

# training code: Python standard library (disjoint from the eval repo)
import sysconfig
lib = sysconfig.get_paths()["stdlib"]
code_ids = []
for f in sorted(glob.glob(os.path.join(lib, "**", "*.py"), recursive=True)):
    if "test" in f.lower() or "site-packages" in f:
        continue
    try:
        code_ids.extend(tok(open(f, encoding="utf-8").read(), add_special_tokens=False)["input_ids"] + [tok.eos_token_id or 0])
    except Exception:
        continue
    if len(code_ids) > a.train_tokens:
        break
n_code = int(a.train_tokens * a.code_share)
code = np.array(code_ids[:n_code], dtype=np.uint16)
wiki = np.memmap(a.wiki_u16, dtype=np.uint16, mode="r")[: a.train_tokens - len(code)]
# interleave in 512-token windows so every batch sees both domains
w = 512
wk, ck = len(wiki) // w, len(code) // w
rng = np.random.default_rng(1234)
order = rng.permutation(wk + ck)
chunks = [wiki[i * w:(i + 1) * w] if i < wk else code[(i - wk) * w:(i - wk + 1) * w] for i in order]
np.concatenate(chunks).astype(np.uint16).tofile(os.path.join(a.out, "train_mixed.u16"))
print("train_mixed.u16:", wk * w, "wiki tokens +", ck * w, "code tokens")
