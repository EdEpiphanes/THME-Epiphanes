#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Design drawing of the Epiphanes model on the SmolLM2-1.7B frame (24 layers, hidden 2048, feed-forward 8192, vocabulary 49,152,
tied embeddings), as an animated isometric figure in the Epiphanes manga-panel style (docs/brand-guidelines.md).

This is a DESIGN drawing, not a measurement: it shows the roles proposed in docs/research/epiph-model-design-review.md
(encoder, decision maker, looped core, experts, advisor, decoder) and a forward pass through four rounds of the loop.
What is computed (and printed on the last frame): parameter counts from the SmolLM2-1.7B configuration and the stored size
of the design at the bits per weight the testbed measured (8-bit pinned ends, 3.02-bit phase core, 1.60-bit ternary
experts). Which expert the router picks and the advisor's confidence are illustrative and labelled so.

  python scripts/generate_epiph_design.py [--out DIR] [--frames DIR]
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_epiph_figure as v1  # noqa: E402  (shared panel helpers)
from generate_epiph_figure import (BOLD, MEDIUM, S, W, H, THEMES, Image, ImageDraw, draw_box, font, pattern_fill,  # noqa: E402
                                   screentone, splash)

# SmolLM2-1.7B configuration (HuggingFaceTB/SmolLM2-1.7B config.json)
D, FF, KV, LAYERS, VOCAB = 2048, 8192, 2048, 24, 49152
LAYER_P = 2 * D * D + 2 * D * KV + 3 * D * FF
EMB_P = VOCAB * D
# the design: 4 encoder + 3 shared core + 4 experts + 4 decoder stored layers; 4 rounds of (3 core passes + 1 expert) = 16 + 8 = 24
BITS = {"pinned": 8.0, "core": 3.02, "expert": 1.60}
STORED = 8 * LAYER_P * BITS["pinned"] + 3 * LAYER_P * BITS["core"] + 4 * LAYER_P * BITS["expert"] + EMB_P * 8
DENSE = (LAYERS * LAYER_P + EMB_P) * 16
SHRINK = DENSE / STORED

CU, CV, R = 36.0, 28.0, 21.0  # loop ring centre and radius (world units)
HS = 0.7  # height units per bit per weight
CONF = [0.31, 0.52, 0.74, 0.93]  # illustrative advisor confidence per round
PICK = [2, 0, 3, 1]  # illustrative router choice per round


def ring(theta_deg, rad=R):
    t = math.radians(theta_deg)
    return CU + rad * math.cos(t), CV + rad * math.sin(t)


def P(u, v, z=0.0):
    return v1.project(u, v, z)


def fit():
    pts = [(-62, 14, 0), (118, 14, 0), (118, 60, 0), (-62, 60, 0), (CU, CV, 14)]
    pts += [(u, v, 0) for u, v in v1.ground_ellipse(CU, CV, R + 8, R + 8)]
    v1.K, v1.OX, v1.OY = 1.0, 0.0, 0.0
    xs = [v1.project(*p)[0] for p in pts]
    ys = [v1.project(*p)[1] for p in pts]
    v1.K = min(880 * S / (max(xs) - min(xs)), 300 * S / (max(ys) - min(ys)))
    xs = [v1.project(*p)[0] for p in pts]
    ys = [v1.project(*p)[1] for p in pts]
    v1.OX = (W * S) / 2 - (max(xs) + min(xs)) / 2
    v1.OY = 262 * S - (max(ys) + min(ys)) / 2


def cylinder(img, d, cu, cv, rad, z0, z1, th, kind, lit):
    n = 48
    segs = []
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        am = (a0 + a1) / 2
        # visible when the outward normal faces the viewer: toward +v and -u
        facing = math.sin(am) - math.cos(am)
        if facing > -0.35:
            segs.append((a0, a1, facing))
    for a0, a1, facing in sorted(segs, key=lambda s: s[2]):
        pa = (cu + rad * math.cos(a0), cv + rad * math.sin(a0))
        pb = (cu + rad * math.cos(a1), cv + rad * math.sin(a1))
        quad = [P(*pa, z0), P(*pb, z0), P(*pb, z1), P(*pa, z1)]
        shade = th["left"] if facing < 0.4 else th["right"]
        d.polygon(quad, fill=th["lit_face"] if lit else shade)
        d.line([quad[3], quad[0]], fill=th["lit_edge"] if lit else th["ink"], width=max(1, int(0.8 * S)))
    top = [P(cu + rad * math.cos(2 * math.pi * i / 64), cv + rad * math.sin(2 * math.pi * i / 64), z1) for i in range(64)]
    d.polygon(top, fill=th["lit_face"] if lit else th["top"])
    if not lit and kind:
        pattern_fill(img, top, kind, th["tone"], 1.6)
    d.line(top + [top[0]], fill=th["lit_edge"] if lit else th["ink"], width=int(1.5 * S))


def pipe(d, pts, th, width=2.2):
    d.line([P(u, v, 0.3) for u, v in pts], fill=th["rail"], width=int(width * S), joint="curve")


def chevron(d, u, v, th, direction=(1, 0)):
    x, y = P(u, v, 0.3)
    dx, dy = (P(u + direction[0], v + direction[1], 0.3)[i] - (x, y)[i] for i in range(2))
    n = math.hypot(dx, dy) or 1
    dx, dy = dx / n, dy / n
    s = 5 * S
    d.polygon([(x + dx * s, y + dy * s), (x - dx * s - dy * s * 0.8, y - dy * s + dx * s * 0.8),
               (x - dx * s + dy * s * 0.8, y - dy * s - dx * s * 0.8)], fill=th["rail"])


def build_boxes():
    boxes = []
    boxes.append(dict(group="embed", u0=-58, u1=-47, v0=CV - 6, v1=CV + 6, h=16 * HS, kind="float"))
    for i in range(4):
        boxes.append(dict(group="enc%d" % i, u0=-40 + i * 8, u1=-40 + i * 8 + 5.5, v0=CV - 4.5, v1=CV + 4.5, h=BITS["pinned"] * HS, kind="pinned"))
    for i in range(4):
        boxes.append(dict(group="dec%d" % i, u0=62 + i * 8, u1=62 + i * 8 + 5.5, v0=CV + R + 4 - 4.5, v1=CV + R + 4 + 4.5, h=BITS["pinned"] * HS, kind="pinned"))
    boxes.append(dict(group="head", u0=98, u1=109, v0=CV + R + 4 - 6, v1=CV + R + 4 + 6, h=16 * HS, kind="float"))
    # four experts around their pad (angle 0 station is on the ring at +u)
    eu, ev = ring(0)
    for i, (du, dv) in enumerate(((-4.2, -4.2), (4.2, -4.2), (-4.2, 4.2), (4.2, 4.2))):
        boxes.append(dict(group="exp%d" % i, u0=eu + du - 3.4, u1=eu + du + 3.4, v0=ev + dv - 3.4, v1=ev + dv + 3.4,
                          h=BITS["expert"] * HS, kind="ternary"))
    ru_, rv_ = ring(180)
    boxes.append(dict(group="router", u0=ru_ - 2.6, u1=ru_ + 2.6, v0=rv_ - 2.6, v1=rv_ + 2.6, h=5.5, kind="router"))
    return boxes


def draw_scene(th_name, state):
    th = THEMES[th_name]
    img = Image.new("RGB", (W * S, H * S), th["ground"])
    d = ImageDraw.Draw(img)
    px0, py0, px1, py1 = 22 * S, 22 * S, (W - 22) * S, (H - 74) * S
    d.rectangle([px0 + 4 * S, py0 + 4 * S, px1 + 4 * S, py1 + 4 * S], fill=th["shadow"])
    d.rectangle([px0, py0, px1, py1], fill=th["paper"])
    screentone(img, th, int(px1 - 330 * S), py0 + 70 * S, px1 - 8 * S, int(py0 + 270 * S))
    d = ImageDraw.Draw(img)
    d.rectangle([px0, py0, px1, py1], outline=th["ink"], width=int(2.5 * S))
    f = font(BOLD, 15)
    tag = "EPIPHANES / THME"
    tw = d.textlength(tag, font=f)
    d.rectangle([px0 + 22 * S, py0 + 18 * S, px0 + 22 * S + tw + 28 * S, py0 + 44 * S], fill=th["ink"])
    d.text((px0 + 36 * S, py0 + 31 * S), tag, font=f, fill=th["paper"], anchor="lm")
    d.text((px1 - 22 * S, py0 + 31 * S), "DESIGN DRAWING · SMOLLM2-1.7B FRAME", font=f, fill=th["ink"], anchor="rm")
    d.line([(px0 + 22 * S, py0 + 54 * S), (px1 - 22 * S, py0 + 54 * S)], fill=th["calm"], width=S)

    bench = [P(-62, 14), P(118, 14), P(118, 60), P(-62, 60)]
    d.polygon(bench, fill=th["left"] if th_name == "dark" else (240, 240, 238), outline=th["ink"])
    d.line(bench + [bench[0]], fill=th["ink"], width=int(1.4 * S))

    # residual stream: embedding -> encoder -> ring entry; advisor -> decoder -> head
    pipe(d, [(-47, CV), (CU - R, CV)], th)
    pipe(d, [(CU, CV + R), (CU, CV + R + 4), (62, CV + R + 4)], th)
    pipe(d, [(95, CV + R + 4), (98, CV + R + 4)], th)
    for u in (-45, 8):
        chevron(d, u, CV, th)
    chevron(d, 52, CV + R + 4, th)
    ring_pts = [P(u, v, 0.3) for u, v in v1.ground_ellipse(CU, CV, R, R)]
    d.line(ring_pts + [ring_pts[0]], fill=th["rail"], width=int(1.6 * S), joint="curve")
    for ang in (225, 315, 45, 135):  # direction of travel, one chevron per quarter
        u, v = ring(ang)
        t = math.radians(ang + 90)
        chevron(d, u, v, th, (math.cos(t), math.sin(t)))

    lit = state["lit"]
    if lit:
        gu, gv = state["lit_at"]
        sx, sy = P(gu, gv, 0)
        splash(d, sx, sy + 4 * S, state.get("splash", 40) * S, th, hash(lit) & 0xFFFF)

    boxes = build_boxes()
    # core drum: three shared layers stacked
    cu_, cv_ = ring(270)
    parts = [("box", b) for b in boxes] + [("drum", None)]

    def depth(p):
        if p[0] == "drum":
            return (cv_ - cu_, 0)
        b = p[1]
        return ((b["v0"] + b["v1"]) / 2 - (b["u0"] + b["u1"]) / 2, b["h"])

    for kind, b in sorted(parts, key=depth):
        if kind == "drum":
            z = 0.0
            for i in range(3):
                cylinder(img, d, cu_, cv_, 6.2, z, z + BITS["core"] * HS, th, "phase", lit == "core")
                d = ImageDraw.Draw(img)
                z += BITS["core"] * HS
            continue
        g = b["group"]
        on = (g == lit) or (lit == "enc" and g.startswith("enc") and int(g[3:]) <= state["idx"]) \
            or (lit == "dec" and g.startswith("dec") and int(g[3:]) <= state["idx"])
        bb = dict(b)
        if g.startswith("exp") and state.get("expert") == int(g[3:]):
            on, bb["h"] = True, bb["h"] + 3.2
        if g == "router":
            bb["kind"] = "pinned"
        draw_box(img, d, bb, th, v1.OX, v1.OY, "lit" if on else "calm")
        d = ImageDraw.Draw(img)

    # advisor dial on the ground at the front of the ring
    au, av = ring(90)
    dial = [P(au + 5.2 * math.cos(2 * math.pi * i / 48), av + 5.2 * math.sin(2 * math.pi * i / 48), 0.4) for i in range(48)]
    d.polygon(dial, fill=th["lit_face"] if lit == "advisor" else th["top"])
    d.line(dial + [dial[0]], fill=th["lit_edge"] if lit == "advisor" else th["ink"], width=int(1.5 * S))
    fg = th["lit_edge"] if lit == "advisor" else th["ink"]
    for k in range(7):
        a = math.radians(200 + k * 23.3)
        d.line([P(au + 4.2 * math.cos(a), av + 4.2 * math.sin(a), 0.5), P(au + 5.0 * math.cos(a), av + 5.0 * math.sin(a), 0.5)],
               fill=fg, width=int(1.2 * S))
    conf = state["conf"]
    a = math.radians(200 + 140 * conf)
    d.line([P(au, av, 0.5), P(au + 4.4 * math.cos(a), av + 4.4 * math.sin(a), 0.5)], fill=fg, width=int(2.2 * S))

    # pulse along the ring
    if state.get("pulse") is not None:
        pu, pv = ring(state["pulse"])
        x, y = P(pu, pv, 1.6)
        r = 7 * S
        d.ellipse([x - r, y - r * 0.8, x + r, y + r * 0.8], fill=th["splash"] if th_name == "dark" else th["ink"],
                  outline=th["paper"], width=int(1.6 * S))

    fm = font(MEDIUM, 12.5)
    ink = th["ink"]

    def lab(u, v, text, dy=0, dx=0, anchor="mm"):
        x, y = P(u, v)
        d.text((x + dx * S, y + dy * S), text, font=fm, fill=ink, anchor=anchor)
    lab(-52.5, CV + 6, "Embedding", 14)
    lab(-24, CV + 5, "Encoder, 4 layers", 18)
    ru_, rv_ = ring(180)
    lab(ru_, rv_, "Decision maker", 2, -22, anchor="rm")
    cx, cy = P(cu_, cv_, 7)
    d.text((cx - 36 * S, cy - 4 * S), "Looped core, 3 shared layers", font=fm, fill=ink, anchor="rm")
    ex, ey = P(*ring(0), 0)
    d.text((ex + 4 * S, ey - 30 * S), "Experts, 4 layers", font=fm, fill=ink, anchor="mm")
    lab(au, av + 7, "Advisor", 12)
    lab(78, CV + R + 4 + 5.5, "Decoder, 4 layers", 18)
    hx, hy = P(103.5, CV + R + 4, 12)
    d.text((hx, hy - 12 * S), "Output head", font=fm, fill=ink, anchor="mm")

    # legend
    lx, ly = px0 + 30 * S, py1 - 64 * S
    for i, (k, nm, bits) in enumerate((("phase", "Core, phase", BITS["core"]), ("ternary", "Experts, ternary", BITS["expert"]),
                                       ("pinned", "Ends, pinned", BITS["pinned"]))):
        bx = lx + [0, 190, 400][i] * S
        poly = [(bx, ly), (bx + 22 * S, ly), (bx + 22 * S, ly + 14 * S), (bx, ly + 14 * S)]
        d.polygon(poly, fill=th["top"])
        pattern_fill(img, poly, "ternary" if k == "ternary" else "phase", th["tone"], 1.6 if k == "phase" else 0.7)
        d = ImageDraw.Draw(img)
        d.line(poly + [poly[0]], fill=th["ink"], width=int(1.3 * S))
        d.text((bx + 30 * S, ly + 7 * S), f"{nm}  {bits:.2f} bits", font=fm, fill=ink, anchor="lm")
    d.text((lx + 590 * S, ly + 7 * S), "Height follows bits", font=fm, fill=th["calm"], anchor="lm")

    ff = font(BOLD, 14)
    d.text((px0 + 22 * S, py1 - 22 * S), state["left"], font=ff, fill=ink, anchor="lm")
    d.text((px1 - 22 * S, py1 - 22 * S), state["right"], font=ff, fill=ink, anchor="rm")
    d.line([(px0 + 22 * S, py1 - 40 * S), (px1 - 22 * S, py1 - 40 * S)], fill=th["calm"], width=S)
    fc = font(MEDIUM, 12.5)
    d.text((px0, py1 + 22 * S), state["caption"], font=fc, fill=th["caption"], anchor="lm")
    return img.resize((W, H), Image.LANCZOS)


def script():
    mb = lambda x: f"{x / 8 / 1e6:,.0f} MB"
    base = dict(conf=0.0, pulse=None, expert=None, lit=None, lit_at=(0, 0), idx=0, left="FORWARD PASS", right="",
                caption="Design drawing. Routing and confidence are illustrative; sizes are arithmetic on the SmolLM2-1.7B configuration.")
    seq = []

    def add(n, **kw):
        for _ in range(n):
            seq.append({**base, **kw})
    add(3, lit="embed", lit_at=(-52.5, CV), right=f"Embedding · {EMB_P / 1e6:.0f}M weights · 8-bit, shared with the head")
    for i in range(4):
        add(2, lit="enc", idx=i, lit_at=(-40 + i * 8 + 2.7, CV), right=f"Encoder layer {i + 1} of 4 · pinned 8-bit", splash=22)
    conf = 0.0
    for r in range(4):
        add(2, lit="router", lit_at=ring(180), pulse=180, conf=conf, splash=22,
            right=f"Round {r + 1} of 4 · decision maker routes (illustrative: expert {PICK[r] + 1})")
        for t in range(6):
            add(1, lit="core", lit_at=ring(270), pulse=180 + 90 * (t + 1) / 6, conf=conf, splash=34,
                right=f"Round {r + 1} of 4 · looped core, same three stored layers")
        add(3, lit="expert", expert=PICK[r], lit_at=ring(0), pulse=360, conf=conf, splash=30,
            right=f"Round {r + 1} of 4 · expert {PICK[r] + 1}, ternary")
        for t in range(3):
            c = conf + (CONF[r] - conf) * (t + 1) / 3
            add(1, lit="advisor", lit_at=ring(90), pulse=360 + 90 * (t + 1) / 3, conf=c, splash=26,
                right=f"Round {r + 1} of 4 · advisor confidence {c:.2f} (illustrative)")
        conf = CONF[r]
    for i in range(4):
        add(2, lit="dec", idx=i, conf=conf, lit_at=(62 + i * 8 + 2.7, CV + R + 4), right=f"Decoder layer {i + 1} of 4 · pinned 8-bit", splash=22)
    add(3, lit="head", conf=conf, lit_at=(103.5, CV + R + 4), right="Output head · next-token distribution")
    add(10, conf=conf, left="15 STORED LAYERS RUN AS 24", right=f"{mb(STORED)} stored vs {mb(DENSE)} at 16-bit: {SHRINK:.1f}x smaller (arithmetic)")
    return seq


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(v1.ROOT, "docs", "figures"))
    a = ap.parse_args()
    fit()
    os.makedirs(a.out, exist_ok=True)
    seq = script()
    # stills only: one frame mid-loop (round 3, core lit) and the closing frame, per theme
    pick = [next(i for i, st in enumerate(seq) if st["lit"] == "core" and "Round 3" in st["right"]), len(seq) - 1]
    for th in ("light", "dark"):
        for name, i in zip(("loop", "summary"), pick):
            stem = "epiphanes-design-%s%s" % (name, "" if th == "light" else "-dark")
            draw_scene(th, seq[i]).save(os.path.join(a.out, stem + ".png"))
            print("wrote", stem)



if __name__ == "__main__":
    main()
