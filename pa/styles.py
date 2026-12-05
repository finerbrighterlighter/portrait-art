"""Exploration styles that build the face from tone planes instead of drawn features.
Usage: python -m pa.styles src/photo [style ...]   styles: poster, station, lineart, planes"""
import sys
from pathlib import Path
import numpy as np, cv2
from pa.measure import measure, ROOT
from pa.trace import layer
from pa.method_a import absorb, xdog, hexc
from pa.strokes import stroke_group

RAMPS = {"poster": ["#14304a", "#c4342d", "#7aa2ab", "#f3e4c4"],
         "station": ["#00205b", "#3d5a9e", "#ffdc00", "#fff6c8"]}

def _unused_smooth_L(rgb, person, iod):
    r = max(4, int(iod * 0.12))
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 255
    for _ in range(2):
        g = cv2.ximgproc.guidedFilter(g, g, r, 2e-3)
    return g

def _unused_levels(L, mask, n, area):
    qs = np.quantile(L[mask], np.linspace(0, 1, n + 1)[1:-1])
    lbl = np.full(L.shape, 255, np.uint8); lbl[mask] = np.digitize(L[mask], qs).astype(np.uint8)
    lbl = cv2.medianBlur(lbl, 5); lbl[mask & (lbl == 255)] = 0
    return absorb(lbl, mask & (lbl != 255), area)

def region_levels(rgb, cat, iod, area):
    """Tone level per pixel (0 darkest .. 3 lightest), decided per region."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32) / 255
    def sm(r):
        g = lab
        for _ in range(2):
            g = cv2.ximgproc.guidedFilter(g, g, max(3, int(r)), 2e-3)
        return g
    Lf, Lc = sm(iod * 0.10), sm(iod * 0.5)
    lvl = np.full(cat.shape, 255, np.uint8)
    skin = np.isin(cat, [2, 3]); cloth = cat == 4; hair = cat == 1; oth = cat == 5
    if skin.any():
        q = np.quantile(Lf[skin], [0.12, 0.45, 0.92]); lvl[skin] = np.digitize(Lf[skin], q)
    if cloth.any():
        q = np.quantile(Lc[cloth], [0.15, 0.55]); lvl[cloth] = 1 + np.digitize(Lc[cloth], q)
    if hair.any():
        q = np.quantile(Lf[hair], [0.9]); lvl[hair] = np.digitize(Lf[hair], q)
    if oth.any():
        lvl[oth] = np.digitize(Lc[oth], [0.35, 0.6, 0.85])
    person = cat != 0
    lvl = cv2.medianBlur(lvl, 7); lvl[person & (lvl == 255)] = 0
    lvl = absorb(lvl, person & (lvl != 255), area)
    big = cloth | (cat == 5)  # clothes: merge larger islands so edges stop looking ragged
    return absorb(lvl, big & (lvl != 255), area * 4)

def svg_head(W, H, bg):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">', f'<rect width="{W}" height="{H}" fill="{bg}"/>']

def tone_layers(lvl, person, ramp, area, extra=""):
    o = []
    for i in range(len(ramp)):
        lev = len(ramp) - 1 - i
        m = cv2.dilate(person.astype(np.uint8), np.ones((3, 3), np.uint8)) if i == 0 else (person & (lvl <= lev)).astype(np.uint8)
        o.append(layer(m, ramp[lev], smooth=1.25, turd=int(area * 0.2), extra=extra))
    return o

def bg_shape(rgb, cat, iod, area, colour, op):
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    Lb = cv2.GaussianBlur(L, (0, 0), iod * 0.25); bgm = cat == 0
    m = (bgm & (Lb < np.median(Lb[bgm]))).astype(np.uint8)
    return layer(m, colour, smooth=1.3, turd=int(area * 5), extra=f'opacity="{op}"')

def bg_lines(rgb, cat, iod, H, W, colour, op):
    g = cv2.cvtColor(cv2.bilateralFilter(rgb, 9, 30, 7), cv2.COLOR_RGB2GRAY)
    sg = float(np.clip(1.4 * np.sqrt(iod / 146), 1.3, 3.5))
    bgm = cv2.erode((cat == 0).astype(np.uint8), np.ones((9, 9), np.uint8))
    bl = xdog(cv2.GaussianBlur(g, (0, 0), 2.5), sg * 2.6, eps=0.01) & bgm
    L = max(1.2 * iod, 0.06 * max(H, W))
    return stroke_group(bl, cat, {0: L}, 1.6 * np.sqrt(H * W) / 1250, colour, eps=2.5, opacity=op, piece_min=0.5 * iod)

def setup(src):
    rgb, pts, conf, cat = measure(src); H, W = rgb.shape[:2]
    iod = np.linalg.norm(pts[33] - pts[263]) if pts is not None else 0.03 * max(H, W)
    fa = (cat == 3).sum()
    if fa > 100:  # side views shrink the eye distance; frontal faces have iod ~ 0.63 * sqrt(face area)
        iod = max(iod, 0.63 * np.sqrt(fa))
    return rgb, pts, cat, H, W, iod, iod * iod * 0.02

def poster(src, ramp):
    rgb, pts, cat, H, W, iod, area = setup(src); person = cat != 0
    lvl = region_levels(rgb, cat, iod, area)
    o = svg_head(W, H, ramp[-1]) + [bg_lines(rgb, cat, iod, H, W, ramp[1], 0.45)] + tone_layers(lvl, person, ramp, area)
    return "\n".join(o + ["</svg>"])

def ink_strokes(rgb, cat, iod, H, W, colour, scale=1.0, pts=None):
    g = cv2.cvtColor(cv2.bilateralFilter(rgb, 9, 30, 7), cv2.COLOR_RGB2GRAY)
    sg = float(np.clip(1.4 * np.sqrt(iod / 146), 1.3, 3.5))
    w = np.sqrt(H * W) / 1250 * float(np.clip(iod / 146, 0.45, 1.6)) ** 0.5 * scale
    near = cv2.dilate((cat != 0).astype(np.uint8), np.ones((5, 5), np.uint8))
    fine = xdog(g, sg, eps=0.01) & near
    coarse = xdog(cv2.GaussianBlur(g, (0, 0), 1.5), sg * 2.0, eps=0.01) & near
    mid = xdog(cv2.GaussianBlur(g, (0, 0), 1.0), sg * 1.5, eps=0.01) & near
    if pts is not None:  # face: keep only lines near the features; the silhouette draws the outline
        from pa.method_a import EYE, BROW, LIP_OUT
        allow = np.zeros(cat.shape, np.uint8)
        for poly in (EYE["a"], EYE["b"], BROW["a"], BROW["b"], LIP_OUT, [48, 64, 98, 97, 2, 326, 327, 294, 278, 6]):
            cv2.fillPoly(allow, [pts[poly].astype(np.int32)], 1)
        allow = cv2.dilate(allow, np.ones((int(iod * 0.1) | 1,) * 2, np.uint8))
        fine = (fine & ~((cat == 3) & (allow == 0))).astype(np.uint8)
        bm = np.zeros(cat.shape, np.uint8)
        for poly in (BROW["a"], BROW["b"]):
            cv2.fillPoly(bm, [pts[poly].astype(np.int32)], 1)
        fine = (fine & (cv2.dilate(bm, np.ones((int(iod * 0.06) | 1,) * 2, np.uint8)) == 0)).astype(np.uint8)
    o = []
    # region-specific lines: hair fine+thin, face fine, clothes coarse+long
    for cls, src_l, wmul, lmin, eps in ((1, mid, 0.75, 0.25, 2.0), (3, fine, 1.0, 0.07, 1.2), (2, fine, 1.0, 0.1, 1.2),
                                        (4, coarse, 1.1, 0.6, 1.8), (5, coarse, 1.1, 0.3, 1.5)):
        reg = cv2.dilate((cat == cls).astype(np.uint8), np.ones((3, 3), np.uint8))
        pm = 0.12 * iod if cls == 1 else 0.05 * iod if cls == 3 else 0.1 * iod if cls == 2 else 0.0
        o.append(stroke_group(src_l & reg, cat, {c: lmin * iod for c in range(6)}, 2.4 * w * wmul, colour, eps=eps, piece_min=pm))
    # silhouette
    person = cv2.morphologyEx((cat != 0).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    cs, _ = cv2.findContours(person, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    from pa.strokes import rdp, smooth_d
    ds = [smooth_d(rdp(c[:, 0, :].astype(float), 2.0)) for c in cs if len(c) > iod]
    o.append(f'<path fill="none" stroke="{colour}" stroke-width="{3.6 * w:.1f}" stroke-linejoin="round" stroke-linecap="round" d="{"".join(ds)}"/>')
    if pts is not None:
        o += face_marks(pts, cat, iod, w, colour)
    return o, w

JAW = [172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397]

def face_marks(pts, cat, iod, w, colour):
    """Clean brows (filled, thinned) and a jaw line, drawn from landmarks. Skips parts hidden in a side view."""
    from pa.method_a import BROW, curve
    o = []
    wa, wb = np.linalg.norm(pts[33] - pts[133]), np.linalg.norm(pts[263] - pts[362])
    show = {"a": wa > 0.45 * wb, "b": wb > 0.45 * wa}
    for s in "ab":
        if not show[s]:
            continue
        b = pts[BROW[s]]; up, lo = b[:5], b[5:][::-1]
        lo = up + (lo - up) * 0.4
        o.append(f'<path d="{curve(np.vstack([up, lo[::-1]]), True)}" fill="{colour}" opacity="0.92"/>')
    jaw = pts[JAW]
    if not show["a"]:
        jaw = pts[JAW[5:]]
    elif not show["b"]:
        jaw = pts[JAW[:-5]]
    # keep only jaw points that sit on skin or its edge (no line drawn across hair or background)
    H, W = cat.shape; near = cv2.dilate(np.isin(cat, [2, 3]).astype(np.uint8), np.ones((5, 5), np.uint8))
    ok = [near[min(H - 1, int(y)), min(W - 1, int(x))] > 0 for x, y in jaw]
    if sum(ok) >= 4:
        jaw = jaw[np.array(ok)]
        o.append(f'<path d="{curve(jaw)}" fill="none" stroke="{colour}" stroke-width="{2.6 * w:.1f}" stroke-linecap="round" opacity="0.9"/>')
    return o

def lineart(src):
    rgb, pts, cat, H, W, iod, area = setup(src)
    o = svg_head(W, H, "#fbf7ee")
    g = cv2.cvtColor(cv2.bilateralFilter(rgb, 9, 30, 7), cv2.COLOR_RGB2GRAY)
    sg = float(np.clip(1.4 * np.sqrt(iod / 146), 1.3, 3.5))
    o.append(bg_lines(rgb, cat, iod, H, W, "#8b95a3", 0.8))
    lines, _ = ink_strokes(rgb, cat, iod, H, W, "#1b2230", pts=pts)
    return "\n".join(o + lines + ["</svg>"])

def mix(src, ramp=("#9db0d6", "#c7d3ec", "#ffe680", "#fff8d6")):
    rgb, pts, cat, H, W, iod, area = setup(src); person = cat != 0
    lvl = region_levels(rgb, cat, iod, area)
    o = svg_head(W, H, "#fffbe8") + [bg_lines(rgb, cat, iod, H, W, "#7d8fb8", 0.6)] + tone_layers(lvl, person, list(ramp), area)
    lines, _ = ink_strokes(rgb, cat, iod, H, W, "#00205b", pts=pts)
    return "\n".join(o + lines + ["</svg>"])

def planes(src):
    from pa.method_a import build
    return build(src, ink=0, feat=0, bg_ink=0, k_face=3, shadow_d=10, band_sigma=0.015)

if __name__ == "__main__":
    src = Path(sys.argv[1]); styles = sys.argv[2:] or ["poster", "station", "lineart", "mix"]
    for s in styles:
        svg = poster(src, RAMPS[s]) if s in RAMPS else lineart(src) if s == "lineart" else mix(src) if s == "mix" else planes(src)
        f = ROOT / "out/explore" / f"{src.stem}_{s}.svg"; f.parent.mkdir(exist_ok=True); f.write_text(svg); print(f.name, len(svg) // 1024, "KB")
