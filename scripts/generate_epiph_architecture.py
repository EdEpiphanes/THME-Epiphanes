#!/usr/bin/env python3
# SPDX-License-Identifier: AGPL-3.0-only
"""
Architecture drawing of the Epiphanes model (design review of 28 November 2026, docs/research/epiph-model-design-review.md), as a still
isometric figure in the Epiphanes manga-panel style (docs/brand-guidelines.md). Two PNGs, one per website palette.

Two floors and a ghost plane, on the SmolLM2-1.7B frame (24 layers, hidden 2048):
  - lower floor, compute: embedding, encoder (4 pinned 8-bit layers), the mega router tower, the looped core (3 shared layers in a nested
    phase code, drawn as tesseracts, with a sign plane under it), four FFN-only experts on a shared attention plate (pyramids = ternary,
    tesseract = phase), the advisor dial, decoder (4 pinned layers), output head;
  - upper floor, control: sliding-window KV cache with sink tokens, an empty retrieval port, an empty transition-mask port, linked to the
    lower floor by shafts;
  - training plane (dashed, deferred): teacher, student and pass-rate gauge from the Dr. Zero mapping.

A DESIGN drawing: shapes are metaphors for formats, the routing is not drawn as measured, and the only computed numbers are sizes from the
SmolLM2-1.7B configuration at the bits per weight the testbed measured. The ruled decisions (FFN-only experts, cuts) are in the review.

Style: the Epiphanes website rooms (epiphanes-site/assets/site.css): R&D "Charcoal Electric" and Software "Rainy Night" palettes, glass card,
colour mesh, grain, neon outline tag, DM Serif titles, JetBrains Mono text. The fonts are the site's OFL woff2 files converted to TTF once
(fontTools plus brotli) into a folder passed as --fonts.

  python scripts/generate_epiph_architecture.py --fonts DIR [--out DIR]
"""

import argparse
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import generate_epiph_figure as v1  # noqa: E402
from generate_epiph_figure import Image, ImageDraw, draw_box, pattern_fill  # noqa: E402
from PIL import ImageFilter  # noqa: E402

# Palettes of the Epiphanes website rooms (epiphanes-site/assets/site.css): R&D "Charcoal Electric" and Software "Rainy Night".
THEMES = {
    "rnd": dict(bg=(24, 24, 27), fg=(244, 244, 245), mu=(161, 161, 170), ac=(64, 224, 255), ac2=(138, 138, 148),
                ground=(24, 24, 27), paper=(33, 33, 37), ink=(176, 182, 192), top=(62, 62, 70), left=(42, 42, 48), right=(31, 31, 36),
                calm=(161, 161, 170), rail=(64, 224, 255), shadow=(64, 224, 255), splash=(64, 224, 255), lit_face=(64, 224, 255),
                lit_edge=(8, 14, 16), tone=(205, 210, 218), caption=(161, 161, 170)),
    "software": dict(bg=(5, 8, 22), fg=(242, 237, 233), mu=(159, 180, 199), ac=(159, 180, 199), ac2=(79, 109, 122),
                     ground=(5, 8, 22), paper=(15, 20, 36), ink=(172, 188, 204), top=(44, 56, 78), left=(27, 36, 56), right=(18, 25, 42),
                     calm=(159, 180, 199), rail=(159, 180, 199), shadow=(159, 180, 199), splash=(159, 180, 199), lit_face=(159, 180, 199),
                     lit_edge=(5, 8, 22), tone=(205, 216, 228), caption=(159, 180, 199)),
}
FONTS = {}  # filled from --fonts: unbounded.ttf (display), dmserif.ttf (titles), jbmono.ttf (text)

W, H, S = 1120, 780, 2
D, FF, KV, LAYERS, VOCAB = 2048, 8192, 2048, 24, 49152
LAYER_P, EMB_P = 2 * D * D + 2 * D * KV + 3 * D * FF, VOCAB * D
BITS = {"pinned": 8.0, "core": 3.02, "expert": 1.60}
STORED = 8 * LAYER_P * 8 + 3 * LAYER_P * 3.02 + 4 * (3 * D * FF) * 1.60 + 4 * (2 * D * D + 2 * D * KV) * 3.02 + EMB_P * 8
DENSE = (LAYERS * LAYER_P + EMB_P) * 16
CU, CV, R, HS, ZF = 36.0, 30.0, 21.0, 0.7, 44.0
EV, DV = 15.0, 57.0  # bench lines of the encoder side and the decoder side


def P(u, v, z=0.0):
    return v1.project(u, v, z)


def fnt(name, size):
    from PIL import ImageFont
    return ImageFont.truetype(FONTS[name], int(size * S))


def ring(deg, rad=R):
    a = math.radians(deg)
    return CU + rad * math.cos(a), CV + rad * math.sin(a)


def fit():
    pts = [(-62, 8, 0), (118, 8, 0), (118, 62, 0), (-62, 62, 0), (CU, CV, ZF + 8), (-62, 4, ZF), (84, 58, ZF)]
    v1.K, v1.OX, v1.OY = 1.0, 0.0, 0.0
    xs = [v1.project(*p)[0] for p in pts]
    ys = [v1.project(*p)[1] for p in pts]
    v1.K = min(1000 * S / (max(xs) - min(xs)), 470 * S / (max(ys) - min(ys)))
    xs = [v1.project(*p)[0] for p in pts]
    ys = [v1.project(*p)[1] for p in pts]
    v1.OX = (W * S) / 2 - (max(xs) + min(xs)) / 2
    v1.OY = 392 * S - (max(ys) + min(ys)) / 2


# ------------------------------------------------------------------ glyphs
def wire(d, a, b, col, w=1.3):
    d.line([P(*a), P(*b)], fill=col, width=max(1, int(w * S)))


def tesseract(d, u, v, z, s, col, w=1.3):
    """Cube inside a cube with the eight connecting edges."""
    def cube(sc, dz):
        c = [(u + sx * sc, v + sy * sc, z + dz + (0 if sz < 0 else 2 * sc)) for sx, sy, sz in
             ((-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1))]
        return c
    o, i = cube(s, 0), cube(s * 0.5, s * 0.5)
    for c in (o, i):
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)):
            wire(d, c[a], c[b], col, w)
    for a, b in zip(o, i):
        wire(d, a, b, col, w * 0.7)


def pyramid(d, u, v, z, s, h, th):
    a, b, c, e = (u - s, v - s), (u + s, v - s), (u + s, v + s), (u - s, v + s)
    apex = (u, v, z + h)
    d.polygon([P(*a, z), P(*e, z), P(*apex)], fill=th["left"])
    d.polygon([P(*e, z), P(*c, z), P(*apex)], fill=th["right"])
    for p in ([P(*a, z), P(*e, z), P(*apex)], [P(*e, z), P(*c, z), P(*apex)]):
        d.line(p + [p[0]], fill=th["ink"], width=int(1.3 * S))


def gate_tile(d, u, v, z, th):
    """A flat tile with an AND-gate symbol: the sign plane (binary), where the stream is read by XNOR-style logic."""
    s = 3.0
    d.polygon([P(u - s, v - s, z), P(u + s, v - s, z), P(u + s, v + s, z), P(u - s, v + s, z)], fill=th["top"])
    pts = [(u - s, v - s), (u + s, v - s), (u + s, v + s), (u - s, v + s)]
    d.line([P(*p, z) for p in pts + [pts[0]]], fill=th["ink"], width=int(1.3 * S))
    g = [(u - 1.2, v - 1.3), (u - 0.1, v - 1.3)] + [(u - 0.1 + 1.3 * math.sin(t / 8 * math.pi), v - 1.3 * math.cos(t / 8 * math.pi))
                                                   for t in range(0, 9)] + [(u - 0.1, v + 1.3), (u - 1.2, v + 1.3)]
    d.line([P(*p, z) for p in g + [g[0]]], fill=th["ink"], width=int(1.2 * S))
    for dv in (-0.7, 0.7):
        d.line([P(u - 2.6, v + dv, z), P(u - 1.2, v + dv, z)], fill=th["ink"], width=int(1.1 * S))
    d.line([P(u + 1.2, v, z), P(u + 2.7, v, z)], fill=th["ink"], width=int(1.1 * S))


def cylinder(img, d, cu, cv, rad, z0, z1, th):
    n = 48
    segs = []
    for i in range(n):
        a0, a1 = 2 * math.pi * i / n, 2 * math.pi * (i + 1) / n
        facing = math.sin((a0 + a1) / 2) - math.cos((a0 + a1) / 2)
        if facing > -0.35:
            segs.append((a0, a1, facing))
    for a0, a1, f in sorted(segs, key=lambda s_: s_[2]):
        pa, pb = (cu + rad * math.cos(a0), cv + rad * math.sin(a0)), (cu + rad * math.cos(a1), cv + rad * math.sin(a1))
        quad = [P(*pa, z0), P(*pb, z0), P(*pb, z1), P(*pa, z1)]
        d.polygon(quad, fill=th["left"] if f < 0.4 else th["right"])
        d.line([quad[3], quad[0]], fill=th["ink"], width=max(1, int(0.8 * S)))
    top = [P(cu + rad * math.cos(2 * math.pi * i / 64), cv + rad * math.sin(2 * math.pi * i / 64), z1) for i in range(64)]
    d.polygon(top, fill=th["top"])
    d.line(top + [top[0]], fill=th["ink"], width=int(1.5 * S))


def pipe(d, pts, th, width=2.2):
    d.line([P(u, v, 0.3) for u, v in pts], fill=th["rail"], width=int(width * S), joint="curve")


def chevron(d, u, v, th, direction=(1, 0)):
    x, y = P(u, v, 0.3)
    x2, y2 = P(u + direction[0], v + direction[1], 0.3)
    n = math.hypot(x2 - x, y2 - y) or 1
    dx, dy = (x2 - x) / n, (y2 - y) / n
    s = 5 * S
    d.polygon([(x + dx * s, y + dy * s), (x - dx * s - dy * s * .8, y - dy * s + dx * s * .8),
               (x - dx * s + dy * s * .8, y - dy * s - dx * s * .8)], fill=th["rail"])


def dashed(d, pts, col, w=1.3, on=7, off=5):
    for a, b in zip(pts, pts[1:] + pts[:1]):
        dx, dy = b[0] - a[0], b[1] - a[1]
        n = math.hypot(dx, dy)
        t = 0.0
        while t < n:
            e = min(n, t + on * S)
            d.line([(a[0] + dx * t / n, a[1] + dy * t / n), (a[0] + dx * e / n, a[1] + dy * e / n)], fill=col, width=int(w * S))
            t += (on + off) * S


# ------------------------------------------------------------------ scene
def glass_poly(img, poly, fill_alpha, edge, edge_alpha=150, w=1.4, tint=(255, 255, 255)):
    """Translucent floor slab: a faint white wash over what is under it and a thin edge."""
    ov = Image.new("RGBA", img.size, (0, 0, 0, 0))
    od = ImageDraw.Draw(ov)
    od.polygon(poly, fill=(*tint, fill_alpha))
    od.line(poly + [poly[0]], fill=(*edge, edge_alpha), width=int(w * S))
    return Image.alpha_composite(img.convert("RGBA"), ov).convert("RGB")


def render(theme):
    th = THEMES[theme]
    img = Image.new("RGB", (W * S, H * S), th["ground"])
    # background: drifting colour mesh and orbs (site G9, G1) and film grain (G4), drawn once, still
    mesh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    md = ImageDraw.Draw(mesh)
    for (cx, cy, r, col, al) in ((0.16, 0.22, 0.34, th["ac"], 70), (0.86, 0.14, 0.30, th["ac2"], 60), (0.62, 0.92, 0.38, th["ac"], 40)):
        x, y, rr = cx * W * S, cy * H * S, r * W * S
        md.ellipse([x - rr, y - rr, x + rr, y + rr], fill=(*col, al))
    mesh = mesh.filter(ImageFilter.GaussianBlur(120 * S))
    img = Image.alpha_composite(img.convert("RGBA"), mesh).convert("RGB")
    noise = Image.effect_noise(img.size, 60).convert("RGB")
    img = Image.blend(img, noise, 0.05)
    px0, py0, px1, py1 = 24 * S, 24 * S, (W - 24) * S, (H - 76) * S
    # glass card: translucent white gradient, 1 px edge, soft drop shadow (site C1)
    sh = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(sh).rounded_rectangle([px0, py0 + 10 * S, px1, py1 + 10 * S], radius=26 * S, fill=(0, 0, 0, 150))
    img = Image.alpha_composite(img.convert("RGBA"), sh.filter(ImageFilter.GaussianBlur(18 * S))).convert("RGB")
    gl = Image.new("RGBA", img.size, (0, 0, 0, 0))
    gd = ImageDraw.Draw(gl)
    gd.rounded_rectangle([px0, py0, px1, py1], radius=26 * S, fill=(255, 255, 255, 14), outline=(255, 255, 255, 46), width=int(1.5 * S))
    gd.line([(px0 + 30 * S, py0 + 1.5 * S), (px1 - 30 * S, py0 + 1.5 * S)], fill=(255, 255, 255, 60), width=S)
    img = Image.alpha_composite(img.convert("RGBA"), gl).convert("RGB")
    d = ImageDraw.Draw(img)
    # header: DM Serif title, mono caption, neon outline tag with a hard offset shadow (site B11)
    d.text((px0 + 30 * S, py0 + 38 * S), "Epiphanes model, architecture drawing", font=fnt("dmserif", 27), fill=th["fg"], anchor="lm")
    d.text((px0 + 30 * S, py0 + 70 * S), "R&D design review, 28 November 2026 · SmolLM2-1.7B frame", font=fnt("jbmono", 12), fill=th["mu"], anchor="lm")
    tagf = fnt("jbmono", 12.5)
    tag = "DESIGN DRAWING"
    tw = d.textlength(tag, font=tagf)
    tx1, ty0 = px1 - 30 * S, py0 + 24 * S
    tx0 = tx1 - tw - 30 * S
    glow = Image.new("RGBA", img.size, (0, 0, 0, 0))
    ImageDraw.Draw(glow).rounded_rectangle([tx0, ty0, tx1, ty0 + 30 * S], radius=15 * S, outline=(*th["ac"], 255), width=int(2 * S))
    img = Image.alpha_composite(img.convert("RGBA"), glow.filter(ImageFilter.GaussianBlur(7 * S))).convert("RGB")
    d = ImageDraw.Draw(img)
    d.rounded_rectangle([tx0 + 4 * S, ty0 + 4 * S, tx1 + 4 * S, ty0 + 34 * S], radius=15 * S, outline=tuple(int(c * 0.45 + th["ground"][i] * 0.55) for i, c in enumerate(th["ac"])), width=int(1.5 * S))
    d.rounded_rectangle([tx0, ty0, tx1, ty0 + 30 * S], radius=15 * S, fill=th["paper"], outline=th["ac"], width=int(1.6 * S))
    d.text(((tx0 + tx1) / 2, ty0 + 15 * S), tag, font=tagf, fill=th["ac"], anchor="mm")
    d.line([(px0 + 30 * S, py0 + 92 * S), (px1 - 30 * S, py0 + 92 * S)], fill=(255, 255, 255, 40) if False else tuple(int(c * 0.2 + th["paper"][i] * 0.8) for i, c in enumerate(th["fg"])), width=S)

    fm = fnt("jbmono", 12)
    ink = th["ink"]

    def text(xy, s, anchor="mm", fill=None, font=None):
        d.text(xy, s, font=font or fm, fill=fill or ink, anchor=anchor, stroke_width=int(2.2 * S), stroke_fill=th["paper"])

    # lower floor bench
    bench = [P(-62, 8), P(118, 8), P(118, 62), P(-62, 62)]
    img = glass_poly(img, bench, 16, th["ink"], 130)
    d = ImageDraw.Draw(img)
    ru, rv = ring(225)
    pipe(d, [(-47, EV), (ru, EV), (ru, rv)], th)
    pipe(d, [ring(135), (ring(135)[0], DV), (62, DV)], th)
    pipe(d, [(95, DV), (98, DV)], th)
    for u in (-45, 10):
        chevron(d, u, EV, th)
    chevron(d, 44, DV, th)
    rp = [P(u, v, 0.3) for u, v in v1.ground_ellipse(CU, CV, R, R)]
    d.line(rp + [rp[0]], fill=th["rail"], width=int(1.6 * S), joint="curve")
    for ang in (270, 0, 90, 180):
        u, v = ring(ang)
        t = math.radians(ang + 90)
        chevron(d, u, v, th, (math.cos(t), math.sin(t)))
    ru, rv = ring(225)
    for ang in (315, 45, 135):  # router spokes to the three stations
        tu, tv = ring(ang)
        dashed(d, [P(ru, rv, 0.3), P(tu, tv, 0.3)], th["calm"], 1.2, 5, 5)

    # boxes: embedding, encoder, decoder, head, shared attention plate
    boxes = [dict(group="embed", u0=-58, u1=-47, v0=EV - 6, v1=EV + 6, h=16 * HS, kind="float"),
             dict(group="head", u0=98, u1=109, v0=DV - 6, v1=DV + 6, h=16 * HS, kind="float")]
    for i in range(4):
        boxes.append(dict(group="enc%d" % i, u0=-40 + i * 8, u1=-34.5 + i * 8, v0=EV - 4.5, v1=EV + 4.5, h=8 * HS, kind="pinned"))
        boxes.append(dict(group="dec%d" % i, u0=62 + i * 8, u1=67.5 + i * 8, v0=DV - 4.5, v1=DV + 4.5, h=8 * HS, kind="pinned"))
    eu, ev = ring(45)
    boxes.append(dict(group="attn", u0=eu - 9.5, u1=eu + 9.5, v0=ev - 9.5, v1=ev + 9.5, h=0.9, kind="phase"))
    experts = []
    for i, (du, dv, kind) in enumerate(((-4.6, -4.6, "ternary"), (4.6, -4.6, "ternary"), (-4.6, 4.6, "phase"), (4.6, 4.6, "ternary"))):
        hh = (BITS["expert"] if kind == "ternary" else BITS["core"]) * HS
        boxes.append(dict(group="exp%d" % i, u0=eu + du - 3.4, u1=eu + du + 3.4, v0=ev + dv - 3.4, v1=ev + dv + 3.4, h=0.9 + hh, kind="plain",
                          z0=0.9))
        experts.append((eu + du, ev + dv, 0.9 + hh, kind))
    cu_, cv_ = ring(315)
    tower = dict(group="router", u0=ru - 1.7, u1=ru + 1.7, v0=rv - 1.7, v1=rv + 1.7, h=ZF + 1, kind="plain")
    boxes.append(tower)

    def depth(b):
        if b == "drum":
            return (cv_ - cu_, 0)
        return ((b["v0"] + b["v1"]) / 2 - (b["u0"] + b["u1"]) / 2, b["h"])

    for b in sorted(boxes + ["drum"], key=depth):
        if b == "drum":
            z = 0.0
            for _ in range(3):
                cylinder(img, d, cu_, cv_, 6.0, z, z + BITS["core"] * HS, th)
                d = ImageDraw.Draw(img)
                tesseract(d, cu_, cv_, z + BITS["core"] * HS, 1.5, th["ink"], 1.1)
                z += BITS["core"] * HS
            continue
        bb = dict(b)
        kind = bb["kind"]
        bb["kind"] = {"pinned": "pinned", "float": "float", "phase": "phase"}.get(kind, "float")
        if kind == "plain":
            bb["kind"] = "float"
        draw_box(img, d, bb, th, v1.OX, v1.OY, "calm")
        d = ImageDraw.Draw(img)
    # glyphs on experts
    for (u, v, z, kind) in experts:
        if kind == "ternary":
            pyramid(d, u, v, z, 2.4, 3.4, th)
        else:
            tesseract(d, u, v, z, 1.5, th["ink"], 1.1)
    gate_tile(d, cu_ - 11, cv_ + 2, 0.4, th)

    # advisor dial
    au, av = ring(135)
    dial = [P(au + 5.2 * math.cos(2 * math.pi * i / 48), av + 5.2 * math.sin(2 * math.pi * i / 48), 0.4) for i in range(48)]
    d.polygon(dial, fill=th["top"])
    d.line(dial + [dial[0]], fill=th["ink"], width=int(1.5 * S))
    for k in range(7):
        a = math.radians(200 + k * 23.3)
        d.line([P(au + 4.2 * math.cos(a), av + 4.2 * math.sin(a), 0.5), P(au + 5 * math.cos(a), av + 5 * math.sin(a), 0.5)], fill=ink, width=int(1.2 * S))
    a = math.radians(200 + 140 * 0.62)
    d.line([P(au, av, 0.5), P(au + 4.4 * math.cos(a), av + 4.4 * math.sin(a), 0.5)], fill=ink, width=int(2.2 * S))

    # shafts from the lower floor to the upper floor (router tower, advisor, core)
    for (u, v) in ((au, av), (cu_, cv_)):
        d.line([P(u, v, 0.4), P(u, v, ZF)], fill=th["ink"], width=int(1.6 * S))
        d.line([P(u + 0.8, v, 0.4), P(u + 0.8, v, ZF)], fill=th["calm"], width=S)

    # upper floor: translucent slab
    slab = [P(-6, 6, ZF), P(84, 6, ZF), P(84, 58, ZF), P(-6, 58, ZF)]
    img = glass_poly(img, slab, 30, th["ac"], 255, 1.8, tint=th["ac"])
    d = ImageDraw.Draw(img)
    for p, q in ((slab[2], (slab[2][0], slab[2][1] + 4 * S)), (slab[3], (slab[3][0], slab[3][1] + 4 * S))):
        d.line([p, q], fill=ink, width=int(1.6 * S))
    # KV strip: 2 sink tokens, 3 evicted, 8 window tokens, along u at v=18
    ku = -2.0
    for i in range(13):
        kind = "sink" if i < 2 else "gone" if i < 5 else "win"
        x0 = ku + i * 4.6
        poly = [P(x0, 15, ZF), P(x0 + 3.8, 15, ZF), P(x0 + 3.8, 21, ZF), P(x0, 21, ZF)]
        if kind == "gone":
            dashed(d, poly, th["calm"], 1.2, 3, 3)
        else:
            d.polygon(poly, fill=th["lit_face"] if kind == "sink" else th["top"])
            d.line(poly + [poly[0]], fill=ink, width=int(1.4 * S))
    arrow = [P(ku + 13 * 4.6, 18, ZF), P(ku + 13 * 4.6 + 4, 18, ZF)]
    d.line(arrow, fill=ink, width=int(2 * S))
    # ports
    port = [P(8, 40, ZF), P(26, 40, ZF), P(26, 53, ZF), P(8, 53, ZF)]
    dashed(d, port, ink, 1.4)
    g = [P(44 + i * 4.0, 41.5 + j * 3.8, ZF) for j in range(3) for i in range(3)]
    for p in g:
        d.ellipse([p[0] - 2.4 * S, p[1] - 2.4 * S, p[0] + 2.4 * S, p[1] + 2.4 * S], outline=th["calm"], width=int(1.2 * S))
    dashed(d, [P(41, 39, ZF), P(58, 39, ZF), P(58, 54, ZF), P(41, 54, ZF)], th["calm"], 1.2)
    # training plane (ghost, dashed) above the encoder side
    tz = ZF
    tp = [P(-60, 8, tz), P(-14, 8, tz), P(-14, 52, tz), P(-60, 52, tz)]
    dashed(d, tp, th["calm"], 1.5, 8, 6)
    nodes = [(-50, 20, "Teacher"), (-24, 20, "Student"), (-37, 40, "Pass-rate gauge")]
    for u, v, name in nodes:
        x, y = P(u, v, tz)
        d.ellipse([x - 7 * S, y - 5 * S, x + 7 * S, y + 5 * S], outline=th["calm"], width=int(1.5 * S))
        text((x, y - 13 * S), name, fill=th["calm"])
    for (a_, b_) in ((0, 1), (1, 2), (2, 0)):
        pa, pb = P(nodes[a_][0], nodes[a_][1], tz), P(nodes[b_][0], nodes[b_][1], tz)
        d.line([pa, pb], fill=th["calm"], width=S)

    # labels
    text(P(-52.5, EV + 6)[0:2] if False else (P(-52.5, EV + 6)[0], P(-52.5, EV + 6)[1] + 14 * S), "Embedding")
    text((P(-24, EV + 5)[0], P(-24, EV + 5)[1] + 18 * S), "Encoder, 4 layers")
    text((P(ru, rv)[0] - 18 * S, P(ru, rv)[1] + 8 * S), "Mega router", anchor="rm")
    text((P(cu_ + 9, cv_ - 2, 3)[0], P(cu_ + 9, cv_ - 2, 3)[1]), "Looped core, 3 layers", anchor="lm")
    text((P(cu_ - 11, cv_ + 2)[0], P(cu_ - 11, cv_ + 2)[1] + 16 * S), "Sign plane")
    text((P(eu, ev - 11, 8)[0] + 26 * S, P(eu, ev - 11, 8)[1] - 6 * S), "FFN experts", anchor="lm")
    text((P(eu - 4, ev + 12, 0)[0] + 70 * S, P(eu - 4, ev + 12, 0)[1] + 12 * S), "Shared attention plate", fill=th["calm"])
    text((P(au, av)[0] - 8 * S, P(au, av)[1] + 16 * S), "Advisor")
    text((P(78, DV + 5.5)[0], P(78, DV + 5.5)[1] + 18 * S), "Decoder, 4 layers")
    text((P(103.5, DV, 12)[0], P(103.5, DV, 12)[1] - 12 * S), "Output head")
    text((P(84, 38, ZF)[0] + 12 * S, P(84, 38, ZF)[1]), "Control floor", anchor="lm")
    text((P(34, 8, ZF)[0] + 120 * S, P(34, 8, ZF)[1] - 16 * S), "Sliding KV window, 2 sink tokens", anchor="lm")
    text((P(17, 53, ZF)[0], P(17, 53, ZF)[1] + 14 * S), "Retrieval port", fill=th["calm"])
    text((P(50, 54, ZF)[0], P(50, 54, ZF)[1] + 14 * S), "Transition mask", fill=th["calm"])
    text((P(-37, 52, tz)[0], P(-37, 52, tz)[1] + 14 * S), "Training plane, deferred", fill=th["calm"])

    # legend
    lx, ly = px0 + 30 * S, py1 - 64 * S
    items = [("gate", "Binary: sign plane"), ("pyr", "Ternary expert"), ("tess", "Phase: core and expert")]
    for i, (k, name) in enumerate(items):
        bx = lx + [0, 230, 430][i] * S
        x, y = bx, ly + 14 * S
        d.rectangle([x - 4 * S, ly - 6 * S, x + 30 * S, ly + 22 * S], fill=th["paper"])
        if k == "gate":
            gate_tile(d, 0, 0, 0, th) if False else None
            d.rectangle([x, ly, x + 24 * S, ly + 16 * S], outline=ink, width=int(1.3 * S))
            d.arc([x + 8 * S, ly + 3 * S, x + 20 * S, ly + 13 * S], -90, 90, fill=ink, width=int(1.3 * S))
            d.line([(x + 14 * S, ly + 3 * S), (x + 8 * S, ly + 3 * S), (x + 8 * S, ly + 13 * S), (x + 14 * S, ly + 13 * S)], fill=ink, width=int(1.3 * S))
        elif k == "pyr":
            d.polygon([(x + 12 * S, ly), (x, ly + 16 * S), (x + 24 * S, ly + 16 * S)], fill=th["left"], outline=ink)
        else:
            d.rectangle([x, ly, x + 22 * S, ly + 16 * S], outline=ink, width=int(1.3 * S))
            d.rectangle([x + 6 * S, ly + 4 * S, x + 16 * S, ly + 12 * S], outline=ink, width=int(1.1 * S))
            for (a, b) in ((0, 4), (22, 4), (0, 16), (22, 16)):
                d.line([(x + a * S, ly + (0 if b == 4 else 16) * S), (x + (6 if a == 0 else 16) * S, ly + b * S * (1 if b == 4 else 0.75))], fill=ink, width=S)
        d.text((x + 34 * S, ly + 8 * S), name, font=fm, fill=ink, anchor="lm")
    d.text((lx + 660 * S, ly + 8 * S), "Shapes are format metaphors, not measurements", font=fm, fill=th["calm"], anchor="lm")

    fb = fnt("jbmono", 12.5)
    d.text((px0 + 22 * S, py1 - 22 * S), "COMPUTE FLOOR · CONTROL FLOOR · TRAINING PLANE (DEFERRED)", font=fb, fill=ink, anchor="lm")
    d.text((px1 - 22 * S, py1 - 22 * S), f"15 stored layers run as 24 · {STORED / 8e6:,.0f} MB vs {DENSE / 8e6:,.0f} MB at 16-bit", font=fb, fill=ink, anchor="rm")
    d.line([(px0 + 22 * S, py1 - 40 * S), (px1 - 22 * S, py1 - 40 * S)], fill=th["calm"], width=S)
    cf = fnt("jbmono", 11.5)
    d.text((px0, py1 + 22 * S), "Design drawing. Sizes are arithmetic on the SmolLM2-1.7B configuration at the testbed's measured bits per weight.", font=cf, fill=th["caption"], anchor="lm")
    d.text((px0, py1 + 42 * S), "The routing, the advisor reading and the KV window are illustrative.", font=cf, fill=th["caption"], anchor="lm")
    return img.resize((W, H), Image.LANCZOS)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(v1.ROOT, "docs", "figures"))
    ap.add_argument("--fonts", required=True, help="folder with unbounded.ttf, dmserif.ttf, jbmono.ttf (converted from the site's woff2, OFL)")
    a = ap.parse_args()
    for k in ("unbounded", "dmserif", "jbmono"):
        FONTS[k] = os.path.join(a.fonts, k + ".ttf")
    fit()
    os.makedirs(a.out, exist_ok=True)
    for th in THEMES:
        render(th).save(os.path.join(a.out, "epiphanes-architecture-%s.png" % th))
        print("wrote", th)


if __name__ == "__main__":
    main()
