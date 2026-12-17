#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Round a model's decoder linear weights onto the phase P4 grid (post-hoc, no healing) and save a folder with float32
weights. Quality is poor without healing; this is for engine speed and correctness tests only.
python scripts/make_p4_grid_model.py <HF folder> <out folder>"""
import json, os, shutil, sys
import torch
from safetensors import safe_open
from safetensors.torch import save_file

sys.path.insert(0, os.path.dirname(__file__))
import testbed_s0 as t

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
for f in os.listdir(src):
    if f.endswith(".json") or f.startswith("tokenizer") or f == "merges.txt":
        shutil.copy(os.path.join(src, f), out)
targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")
tensors = {}
for name in sorted(f for f in os.listdir(src) if f.endswith(".safetensors")):
    with safe_open(os.path.join(src, name), framework="pt", device="cpu") as f:
        for k in f.keys():
            w = f.get_tensor(k)
            if k.startswith("model.layers.") and k.endswith(".weight") and any(x in k for x in targets):
                w = t.phase(w.float().cuda(), 4, 2)[0].cpu()
            tensors[k] = w.float().contiguous()
save_file(tensors, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
print("wrote", len(tensors), "tensors to", out)
