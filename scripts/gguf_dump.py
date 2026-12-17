#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""Print a GGUF file's metadata keys and a histogram of tensor types, without loading any weights.
python scripts/gguf_dump.py <file.gguf> [--tensors N]"""
import struct, sys
from collections import Counter

SCALAR = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


def read_value(f, t):
    if t in SCALAR:
        fmt = SCALAR[t]
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    if t == 8:
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8", "replace")
    if t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        vals = [read_value(f, et) for _ in range(n)]
        return vals
    raise ValueError(f"unknown value type {t}")


path = sys.argv[1]
show = int(sys.argv[sys.argv.index("--tensors") + 1]) if "--tensors" in sys.argv else 0
with open(path, "rb") as f:
    assert f.read(4) == b"GGUF"
    version, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
    print("version", version, "tensors", n_tensors, "kv", n_kv)
    for _ in range(n_kv):
        n = struct.unpack("<Q", f.read(8))[0]
        key = f.read(n).decode()
        t = struct.unpack("<I", f.read(4))[0]
        v = read_value(f, t)
        if isinstance(v, list):
            v = f"[{len(v)} items] {str(v[:6])[:80]}"
        elif isinstance(v, str) and len(v) > 100:
            v = v[:100] + "..."
        print(f"{key} = {v}")
    types, rows = Counter(), []
    for _ in range(n_tensors):
        n = struct.unpack("<Q", f.read(8))[0]
        name = f.read(n).decode()
        nd = struct.unpack("<I", f.read(4))[0]
        dims = struct.unpack(f"<{nd}Q", f.read(8 * nd))
        ty, off = struct.unpack("<IQ", f.read(12))
        types[ty] += 1
        rows.append((name, dims, ty, off))
print("tensor type ids:", dict(types))
for r in rows[:show]:
    print(r)
