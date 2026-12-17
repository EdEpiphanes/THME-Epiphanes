#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Render the Epiphanes looped model as an isometric figure in the Epiphanes manga-panel style
(docs/brand-guidelines.md, docs/figures.md): animated GIFs (light and dark) and still PNGs.

The model is the arm-D shape from the research testbed (THME-3110): an embedding, one prelude layer, one
shared layer run four times, one coda layer, and the output head, so three stored layers run as six. The
shared layer's weights are drawn as binary, ternary and phase slices; slice height follows bits per weight.

Where the numbers come from (nothing else is shown as measured):
  - bits per weight of the three slices and the test perplexities: the committed S0 and branch reports in
    docs/benchmarks/epiph-testbed/data/ (s0_d1.json, s0_llama.json);
  - tensor sizes: the testbed model config (hidden 128, intermediate 352, vocabulary 50,304);
  - the share of each slice in the shared layer and the 8-bit pinning of the prelude and coda are the
    registered design, not a measurement; the figure says so on its last frame.

Brand art for explanation. Needs Pillow (developer tool, not a runtime dependency).

  python scripts/generate_epiph_figure.py [--out docs/figures] [--frames DIR]
"""

import argparse
import json
import math
import os
import random
import sys

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("error: needs Pillow (pip install pillow)")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "docs", "benchmarks", "epiph-testbed", "data")
BOLD = os.path.join(ROOT, "assets", "fonts", "ChakraPetch-Bold.ttf")
MEDIUM = os.path.join(ROOT, "assets", "fonts", "ChakraPetch-Medium.ttf")

W, H, S = 960, 580, 2
FRAME_MS = 90
C30, S30 = 0.93, 0.38  # a flatter view than true isometric so the long bench fills the panel
K = 4.1 * S  # pixels per world unit (set by fit())
OX, OY = 0.0, 0.0
RU, RV = 21.0, 26.0  # loop rail radii in world units
HID, INTER, VOCAB = 128, 352, 50304

THEMES = {
    "light": dict(ground=(246, 246, 244), paper=(255, 255, 255), ink=(11, 11, 11), top=(255, 255, 255),
                  left=(228, 228, 226), right=(190, 190, 188), calm=(150, 150, 148), rail=(11, 11, 11),
                  shadow=(11, 11, 11), splash=(11, 11, 11), lit_face=(11, 11, 11), lit_edge=(255, 255, 255),
                  tone=(11, 11, 11), caption=(90, 90, 88)),
    "dark": dict(ground=(18, 18, 18), paper=(11, 11, 11), ink=(242, 242, 240), top=(46, 46, 46),
                 left=(30, 30, 30), right=(20, 20, 20), calm=(120, 120, 118), rail=(242, 242, 240),
                 shadow=(122, 12, 30), splash=(200, 16, 46), lit_face=(242, 242, 240), lit_edge=(11, 11, 11),
                 tone=(242, 242, 240), caption=(150, 150, 148)),
}


def load_numbers():
    s0 = json.load(open(os.path.join(DATA, "s0_d1.json"), encoding="utf-8"))
    ll = json.load(open(os.path.join(DATA, "s0_llama.json"), encoding="utf-8"))
    bits = {}
    for r in s0["rows"]:
        if r["scope"] == "middle_1_to_4":
            bits[r["regime"]] = r["bits_per_weight"]
    return {
        "binary": bits["binary_r8"], "ternary": bits["ternary"], "phase": bits["phase_P4_a4_r2"],
        "ppl_d1": s0["baseline_perplexity"], "ppl_llama": ll["baseline_perplexity"],
    }


# ---------------------------------------------------------------- scene description
def build_scene(nums):
    """Boxes in world units: u runs along the bench (screen right and up), v across it (right and down)."""
    hs = 0.7  # height units per bit per weight
    boxes = []  # dict(id, group, u0,u1,v0,v1,h, kind)

    def tray(group, u0, widths, depth, hbits, kind, slices=None):
        """One layer: seven weight blocks in a row along v; widths in world units."""
        v = 18.0 - (len(widths) * (depth + 0.9) - 0.9) / 2  # every part is centred on the bench
        out = []
        for i, w in enumerate(widths):
            if slices is None:
                out.append(dict(group=group, u0=u0, u1=u0 + w, v0=v, v1=v + depth, h=hbits * hs, kind=kind))
            else:
                share = [0.30, 0.40, 0.30]  # illustrative allocator mix: binary, ternary, phase
                a = u0
                for (k, sh) in zip(("binary", "ternary", "phase"), share):
                    out.append(dict(group=group, u0=a, u1=a + w * sh, v0=v, v1=v + depth,
                                    h=nums[k] * hs, kind=k))
                    a += w * sh
            v += depth + 0.9
        return out

    # block footprint side follows sqrt(weights): 128x128 projections and 128x352 mlp matrices
    side_attn, side_mlp = 4.0, 6.0
    row = [side_attn] * 4 + [side_mlp] * 3
    embed = dict(group="embed", u0=-54, u1=-43, v0=12, v1=24, h=16 * hs, kind="float")
    head = dict(group="head", u0=84, u1=95, v0=12, v1=24, h=16 * hs, kind="float")
    boxes.append(embed)
    boxes += tray("prelude", -32, [w * 0.7 for w in row], 2.2, 8, "pinned")
    boxes += tray("shared", 10, [w * 3.0 for w in row], 4.4, 0, "mixed", slices=True)
    boxes += tray("coda", 62, [w * 0.7 for w in row], 2.2, 8, "pinned")
    boxes.append(head)
    return boxes


def center_of(boxes, group):
    bs = [b for b in boxes if b["group"] == group]
    return (sum(b["u0"] + b["u1"] for b in bs) / (2 * len(bs)), sum(b["v0"] + b["v1"] for b in bs) / (2 * len(bs)))


def project(u, v, z, ox=None, oy=None):
    return ((OX if ox is None else ox) + (u + v) * C30 * K, (OY if oy is None else oy) + (v - u) * S30 * K - z * K)


def fit(boxes):
    """Scale and place the scene so its projection fills the panel between the header and the legend."""
    global K, OX, OY
    pts = []
    for b in boxes:
        for u in (b["u0"], b["u1"]):
            for v in (b["v0"], b["v1"]):
                pts += [(u, v, 0), (u, v, b["h"])]
    cu, cv = center_of(boxes, "shared")
    pts += [(u, v, 0) for u, v in ground_ellipse(cu, cv, RU, RV)]
    pts += [(-58, -4, 0), (100, 42, 0)]
    K, OX, OY = 1.0, 0.0, 0.0
    xs = [project(*p)[0] for p in pts]
    ys = [project(*p)[1] for p in pts]
    bw, bh = max(xs) - min(xs), max(ys) - min(ys)
    k = min(880 * S / bw, 300 * S / bh)
    K = k
    xs = [project(*p)[0] for p in pts]
    ys = [project(*p)[1] for p in pts]
    OX = (W * S) / 2 - (max(xs) + min(xs)) / 2
    OY = 262 * S - (max(ys) + min(ys)) / 2


# ---------------------------------------------------------------- drawing helpers
def font(path, size):
    return ImageFont.truetype(path, int(size * S))


def pattern_fill(img, poly, kind, color, density=1.0):
    """Hatch ('ternary') or dot ('phase') tone clipped to a polygon."""
    xs, ys = [p[0] for p in poly], [p[1] for p in poly]
    x0, y0, x1, y1 = int(min(xs)) - 1, int(min(ys)) - 1, int(max(xs)) + 2, int(max(ys)) + 2
    w, h = x1 - x0, y1 - y0
    if w < 2 or h < 2:
        return
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).polygon([(x - x0, y - y0) for x, y in poly], fill=255)
    tone = Image.new("L", (w, h), 0)
    d = ImageDraw.Draw(tone)
    step = 5 * S
    if kind == "ternary":
        for k in range(-h, w + h, step):
            d.line([(k, 0), (k + h, h)], fill=255, width=max(1, S))
    else:
        r = max(1, int(1.15 * S * density))
        for j in range(0, h + step, step):
            for i in range(-step, w + step, step):
                o = (step // 2) if (j // step) % 2 else 0
                d.ellipse([i + o - r, j - r, i + o + r, j + r], fill=255)
    from PIL import ImageChops
    layer = Image.new("RGB", (w, h), color)
    img.paste(layer, (x0, y0), ImageChops.multiply(mask, tone))


def draw_box(img, d, b, th, ox, oy, state):
    """state: 'calm' | 'lit' | 'dim'"""
    u0, u1, v0, v1, h = b["u0"], b["u1"], b["v0"], b["v1"], b["h"]
    P = lambda u, v, z: project(u, v, z, ox, oy)
    top = [P(u0, v0, h), P(u1, v0, h), P(u1, v1, h), P(u0, v1, h)]
    left = [P(u0, v0, 0), P(u0, v1, 0), P(u0, v1, h), P(u0, v0, h)]
    right = [P(u0, v1, 0), P(u1, v1, 0), P(u1, v1, h), P(u0, v1, h)]
    lit = state == "lit" and b["group"] != "shared"
    edge = th["lit_edge"] if lit else th["ink"]
    if lit:
        faces = [(top, th["lit_face"]), (left, th["lit_face"]), (right, th["lit_face"])]
    elif state == "dim":
        faces = [(top, th["top"]), (left, th["left"]), (right, th["right"])]
    else:
        faces = [(top, th["top"]), (left, th["left"]), (right, th["right"])]
    for poly, fill in faces:
        d.polygon(poly, fill=fill)
    if not lit:
        kind = b["kind"]
        tone = th["tone"]
        if kind == "ternary":
            for poly in (top, left, right):
                pattern_fill(img, poly, "ternary", tone)
        elif kind == "phase":
            for poly in (top, left, right):
                pattern_fill(img, poly, "phase", tone, 1.6)
        elif kind == "pinned":
            pattern_fill(img, right, "phase", tone, 0.7)
    w = max(2, int((2.0 if state == "lit" else 1.25) * S))
    for poly in (top, left, right):
        d.line(poly + [poly[0]], fill=edge, width=w, joint="curve")


def ground_ellipse(cu, cv, ru, rv, n=72):
    return [(cu + ru * math.cos(2 * math.pi * i / n), cv + rv * math.sin(2 * math.pi * i / n)) for i in range(n)]


def splash(d, cx, cy, size, th, seed):
    rng = random.Random(seed)
    pts = []
    n = 22
    for i in range(n):
        a = 2 * math.pi * i / n
        r = size * (0.55 if i % 2 else 1.0) * (0.75 + 0.5 * rng.random())
        pts.append((cx + r * math.cos(a), cy + r * 0.55 * math.sin(a)))
    d.polygon(pts, fill=th["splash"])
    for _ in range(9):
        a = rng.random() * 2 * math.pi
        r = size * (1.15 + 0.7 * rng.random())
        rr = (1.0 + 2.2 * rng.random()) * S
        x, y = cx + r * math.cos(a), cy + r * 0.55 * math.sin(a)
        d.ellipse([x - rr, y - rr * 0.7, x + rr, y + rr * 0.7], fill=th["splash"])


def screentone(img, th, x0, y0, x1, y1):
    d = ImageDraw.Draw(img)
    step = 10 * S
    for j in range(0, (y1 - y0) // step + 1):
        for i in range(0, (x1 - x0) // step + 1):
            fx = i / max(1, (x1 - x0) // step)
            fy = 1 - j / max(1, (y1 - y0) // step)
            t = max(0.0, fx * 0.9 + fy * 0.9 - 0.95)
            r = t * 2.6 * S
            if r > 0.4:
                cx, cy = x0 + i * step, y0 + j * step
                col = th["ink"] if th is THEMES["light"] else (60, 60, 58)
                d.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col)


# ---------------------------------------------------------------- frame
def frame(th_name, boxes, nums, lit_group, rail_t, heads_on, readout, caption_last=False):
    th = THEMES[th_name]
    img = Image.new("RGB", (W * S, H * S), th["ground"])
    d = ImageDraw.Draw(img)
    px0, py0, px1, py1 = 22 * S, 22 * S, (W - 22) * S, (H - 74) * S
    d.rectangle([px0 + 4 * S, py0 + 4 * S, px1 + 4 * S, py1 + 4 * S], fill=th["shadow"])
    d.rectangle([px0, py0, px1, py1], fill=th["paper"])
    screentone(img, th, int(px1 - 330 * S), py0 + 70 * S, px1 - 8 * S, int(py0 + 270 * S))
    d = ImageDraw.Draw(img)
    d.rectangle([px0, py0, px1, py1], outline=th["ink"], width=int(2.5 * S))
    # header tag and model name
    tag = "EPIPHANES / THME"
    f = font(BOLD, 15)
    tw = d.textlength(tag, font=f)
    d.rectangle([px0 + 22 * S, py0 + 18 * S, px0 + 22 * S + tw + 28 * S, py0 + 44 * S], fill=th["ink"])
    d.text((px0 + 36 * S, py0 + 31 * S), tag, font=f, fill=th["paper"], anchor="lm")
    name = "LOOPED MODEL: 3 STORED LAYERS, 6 PASSES"
    d.text((px1 - 22 * S, py0 + 31 * S), name, font=f, fill=th["ink"], anchor="rm")
    d.line([(px0 + 22 * S, py0 + 54 * S), (px1 - 22 * S, py0 + 54 * S)], fill=th["calm"], width=S)

    ox, oy = OX, OY
    # bench plate
    P = lambda u, v, z=0: project(u, v, z, ox, oy)
    bench = [P(-58, -4), P(100, -4), P(100, 42), P(-58, 42)]
    d.polygon(bench, fill=th["left"] if th_name == "dark" else (240, 240, 238), outline=th["ink"])
    d.line(bench + [bench[0]], fill=th["ink"], width=int(1.4 * S))

    # loop rail around the shared tray
    cu, cv = center_of(boxes, "shared")
    ru, rv = RU, RV
    ring = [P(u, v) for u, v in ground_ellipse(cu, cv, ru, rv)]
    d.line(ring + [ring[0]], fill=th["rail"], width=int(1.6 * S), joint="curve")
    # flow arrows along the bench
    for a, b in ((-17, -14.5), (44, 46), (91, 93.5)):
        pass

    # lit splash underneath
    if lit_group:
        gcu, gcv = center_of(boxes, lit_group)
        sx, sy = P(gcu, gcv)
        size = 34 * S if lit_group != "shared" else 62 * S
        splash(d, sx, sy + 4 * S, size, th, hash(lit_group) & 0xFFFF)

    # boxes, back to front
    order = sorted(boxes, key=lambda b: ((b["v0"] + b["v1"]) / 2 - (b["u0"] + b["u1"]) / 2, b["h"]))
    for b in order:
        state = "lit" if b["group"] == lit_group else "calm"
        draw_box(img, d, b, th, ox, oy, state)
        d = ImageDraw.Draw(img)

    # exit heads: one pillar per pass, on the rail
    for k in range(4):
        a = math.radians(-90 + 90 * k)
        nu, nv = cu + ru * math.cos(a), cv + rv * math.sin(a)
        on = k < heads_on
        h = (4.5 if k < 3 else 7.5) if on else 1.2
        eb = dict(group="head%d" % k, u0=nu - 1.2, u1=nu + 1.2, v0=nv - 1.2, v1=nv + 1.2, h=h, kind="head")
        draw_box(img, d, eb, th, ox, oy, "lit" if on and k == heads_on - 1 and rail_t is None else "calm")
        d = ImageDraw.Draw(img)

    # pulse travelling the rail
    if rail_t is not None:
        a = math.radians(-90 + 360 * rail_t)
        x, y = P(cu + ru * math.cos(a), cv + rv * math.sin(a), 2.2)
        r = 7 * S
        d.ellipse([x - r, y - r * 0.8, x + r, y + r * 0.8], fill=th["splash"] if th_name == "dark" else th["ink"],
                  outline=th["paper"], width=int(1.6 * S))

    # labels
    fm = font(MEDIUM, 12.5)
    ink = th["ink"]
    def lab(u, v, text, dy=0, anchor="mm"):
        x, y = P(u, v)
        d.text((x, y + dy * S), text, font=fm, fill=ink, anchor=anchor)
    def group_label(group, text, dv=3.5):
        bs = [x for x in boxes if x["group"] == group]
        lab((min(x["u0"] for x in bs) + max(x["u1"] for x in bs)) / 2, max(x["v1"] for x in bs) + dv, text, 12)
    group_label("embed", "Embedding")
    group_label("prelude", "Prelude (8-bit)")
    group_label("coda", "Coda (8-bit)")
    group_label("head", "Output head")
    lab(cu, cv + rv + 4.5, "Shared layer, run four times", 14)
    ex, ey = P(cu - ru, cv, 8.5)
    d.text((ex - 10 * S, ey - 6 * S), "Exit heads", font=fm, fill=ink, anchor="rm")

    # legend: slice tones and bits per weight
    lx, ly = px0 + 30 * S, py1 - 64 * S
    for i, (k, nm) in enumerate((("binary", "Binary + rank 8"), ("ternary", "Ternary"), ("phase", "Phase"))):
        bx = lx + [0, 215, 365][i] * S
        poly = [(bx, ly), (bx + 22 * S, ly), (bx + 22 * S, ly + 14 * S), (bx, ly + 14 * S)]
        d.polygon(poly, fill=th["top"])
        if k != "binary":
            pattern_fill(img, poly, k, th["tone"], 1.6)
            d = ImageDraw.Draw(img)
        d.line(poly + [poly[0]], fill=th["ink"], width=int(1.3 * S))
        d.text((bx + 30 * S, ly + 7 * S), f"{nm}  {nums[k]:.2f} bits", font=fm, fill=ink, anchor="lm")
    d.text((lx + 520 * S, ly + 7 * S), "Height follows bits per weight", font=fm, fill=th["calm"], anchor="lm")


    # run order: layer 0, layer 1 four times, layer 5 (the schedule of the testbed model)
    step = None
    if lit_group == "prelude":
        step = 0
    elif lit_group == "shared":
        step = 1 + (heads_on if rail_t is not None else heads_on - 1)
    elif lit_group == "coda":
        step = 5
    sx0, sy0, bs, gp = px0 + 34 * S, py0 + 76 * S, 26 * S, 7 * S
    fr = font(BOLD, 13)
    for i, name in enumerate(("0", "1", "1", "1", "1", "5")):
        x = sx0 + i * (bs + gp) + (gp if i > 0 else 0) * 0
        on = step == i
        d.rectangle([x, sy0, x + bs, sy0 + bs], fill=th["lit_face"] if on else th["paper"], outline=th["ink"], width=int(1.5 * S))
        d.text((x + bs / 2, sy0 + bs / 2), name, font=fr, fill=th["lit_edge"] if on else th["ink"], anchor="mm")
    x1 = sx0 + 4 * (bs + gp) + bs
    d.line([(sx0 + (bs + gp), sy0 + bs + 7 * S), (sx0 + (bs + gp), sy0 + bs + 11 * S), (x1, sy0 + bs + 11 * S), (x1, sy0 + bs + 7 * S)],
           fill=th["ink"], width=int(1.3 * S))
    d.text((sx0 + (bs + gp) + (x1 - sx0 - (bs + gp)) / 2, sy0 + bs + 24 * S), "same weights, four passes", font=font(MEDIUM, 12.5),
           fill=th["calm"], anchor="mm")
    d.text((sx0, sy0 - 12 * S), "Run order", font=font(MEDIUM, 12.5), fill=th["ink"], anchor="lm")

    # live readout
    ff = font(BOLD, 14)
    d.text((px0 + 22 * S, py1 - 22 * S), readout[0], font=ff, fill=ink, anchor="lm")
    if readout[1]:
        d.text((px1 - 22 * S, py1 - 22 * S), readout[1], font=ff, fill=ink, anchor="rm")
    d.line([(px0 + 22 * S, py1 - 40 * S), (px1 - 22 * S, py1 - 40 * S)], fill=th["calm"], width=S)

    # caption under the panel
    fc = font(MEDIUM, 12.5)
    cap = ("Shape and bits per weight from the testbed reports; the share of each slice and the 8-bit pinning are the registered design, not measured."
           if caption_last else
           "One forward pass. The shared layer is stored once and read four times; each pass ends in an exit head.")
    d.text((px0, py1 + 22 * S), cap, font=fc, fill=th["caption"], anchor="lm")
    return img.resize((W, H), Image.LANCZOS)


def script(nums):
    """Frames: (lit group, rail_t, heads_on, readout, last)"""
    wl = lambda n: f"{n/1e6:.1f}M"
    embed_w = VOCAB * HID
    seq = []
    for _ in range(4):
        seq.append(("embed", None, 0, ("FORWARD PASS", f"Embedding · {wl(embed_w)} weights · kept float"), False))
    for _ in range(4):
        seq.append(("prelude", None, 0, ("FORWARD PASS", "Layer 0 · prelude · stored once"), False))
    for p in range(4):
        for i in range(10):
            seq.append(("shared", i / 10, p, ("FORWARD PASS", f"Layer 1 · pass {p + 1} of 4 · same stored weights"), False))
        seq.append(("shared", None, p + 1, ("FORWARD PASS", f"Pass {p + 1} ends in exit head {p + 1}"), False))
    for _ in range(4):
        seq.append(("coda", None, 4, ("FORWARD PASS", "Layer 5 · coda · stored once"), False))
    for _ in range(4):
        seq.append(("head", None, 4, ("FORWARD PASS", f"Output head · {wl(embed_w)} weights · kept float"), False))
    for _ in range(8):
        seq.append((None, None, 4, ("3 STORED LAYERS RUN AS 6",
                                    f"Test perplexity {nums['ppl_d1']:.1f} vs {nums['ppl_llama']:.1f} with 6 stored layers"), True))
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "docs", "figures"))
    ap.add_argument("--frames", default=None, help="also write every frame as PNG here")
    a = ap.parse_args()
    nums = load_numbers()
    boxes = build_scene(nums)
    fit(boxes)
    os.makedirs(a.out, exist_ok=True)
    seq = script(nums)
    for th in ("light", "dark"):
        frames = [frame(th, boxes, nums, *s) for s in seq]
        stem = "epiphanes-looped" + ("" if th == "light" else "-dark")
        frames[-1].save(os.path.join(a.out, stem + ".png"))
        pal = [f.convert("P", palette=Image.ADAPTIVE, colors=64) for f in frames]
        pal[0].save(os.path.join(a.out, stem + "-forward.gif"), save_all=True, append_images=pal[1:], duration=FRAME_MS,
                    loop=0, optimize=True, disposal=1)
        if a.frames:
            os.makedirs(a.frames, exist_ok=True)
            for i, f in enumerate(frames):
                f.save(os.path.join(a.frames, f"{th}-{i:03d}.png"))
        print("wrote", stem)


if __name__ == "__main__":
    main()
