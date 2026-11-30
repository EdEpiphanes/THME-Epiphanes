#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Golden fixture for the P4 codec: 4,096 seeded weights passed through the Python phase P4 fake-quantiser (the healed-weight grid).
Holds the on-grid weights and the expected packed fields (angle nibbles, 2-bit radius codes, f16 codebook sorted ascending per group).
python scripts/gen_p4_fixture.py tests/fixtures/p4_roundtrip.json"""
import json, math, os, sys
import numpy as np, torch
sys.path.insert(0, os.path.dirname(__file__))
import testbed_s0 as t

g = torch.Generator().manual_seed(7)
w = (torch.randn(4096, generator=g) * 0.04).view(4, 1024)  # 4 groups of 1,024
q = t.phase(w, 4, 2)[0].reshape(-1)
a, b = q[0::2].numpy().astype(np.float64), q[1::2].numpy().astype(np.float64)
ang = (np.round((np.arctan2(b, a) + math.pi) * 16 / (2 * math.pi)).astype(np.int64)) % 16
r = np.sqrt(a * a + b * b)
cb, codes = [], np.zeros(len(r), dtype=np.int64)
for gi in range(4):  # 512 pairs per group
    seg = r[gi * 512:(gi + 1) * 512]
    lv = np.unique(np.float16(seg))  # f16 levels actually present
    assert len(lv) <= 4, len(lv)
    lv = list(lv) + [lv[-1]] * (4 - len(lv))
    cb += [int(np.float16(v).view(np.uint16)) for v in lv]
    codes[gi * 512:(gi + 1) * 512] = [min(range(4), key=lambda k: abs(float(lv[k]) - x)) for x in seg]
angles = [int(sum(int(ang[c * 8 + p]) << (4 * p) for p in range(8))) for c in range(len(ang) // 8)]
radii = [int(sum(int(codes[c * 8 + p]) << (2 * p) for p in range(8))) for c in range(len(ang) // 8)]
json.dump({"weights": [float(v) for v in q], "angles": angles, "radius_codes": radii, "codebook": cb}, open(sys.argv[1], "w"))
