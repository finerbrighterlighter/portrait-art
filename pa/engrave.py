"""Engraving v2: lines = level sets of a field, width = darkness, unbroken inside the figure.
modes: wave (horizontal, bent by tone), wrap (bulge over the figure: 3D banknote feel), rings (around the nose).
python -m pa.engrave src/<crop>.png [mode ...]"""
import sys
from pathlib import Path
import numpy as np, cv2
from pa.measure import measure, ROOT
from pa.midway import prep, head, INK

def sample(a, x, y):
    H, W = a.shape; return a[np.clip(y.astype(int), 0, H - 1), np.clip(x.astype(int), 0, W - 1)]

Q = 4  # path coordinates are stored x4 (quarter-pixel precision); the path carries scale(0.25)

def _rel(pts):
    pts = np.rint(pts * Q).astype(int); d = np.diff(pts, axis=0); d = d[(d != 0).any(1)]
    return f"M{pts[0,0]} {pts[0,1]}" + ("l" + " ".join(f"{a} {b}" for a, b in d) if len(d) else "")

def ribbon(xs, ys, hw, eps=0.12):
    """Closed outline of a variable-width line; edges simplified (RDP), integer relative path."""
    from pa.strokes import rdp
    dx, dy = np.gradient(xs), np.gradient(ys); n = np.hypot(dx, dy) + 1e-9; nx, ny = -dy / n, dx / n
    a = rdp(np.c_[xs + nx * hw, ys + ny * hw], eps); b = rdp(np.c_[(xs - nx * hw)[::-1], (ys - ny * hw)[::-1]], eps)
    return _rel(np.vstack([a, b])) + "z"

def runs(mask):
    """Index ranges where mask is True."""
    m = np.r_[False, mask, False].astype(int); d = np.diff(m); return list(zip(np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]))

def engrave(src, mode="wrap", n_face=40, minw=0.08, maxw=0.95, step=3, bulge=3.0, gamma=1.0, bg=0.0, min_gap=3.5, width=600, bg_minw=0.05, invert=False, strands=False):
    d, person, W, H = prep(src, W=width, bg=bg, invert=invert)
    d = np.clip(d, 0, 1) ** gamma
    rgb, pts, conf, cat = measure(src)
    s = W / rgb.shape[1]
    face_h = (np.ptp(pts[:, 1]) * s) if pts is not None else H * 0.3
    gap = max(min_gap, face_h / n_face)                     # ~n_face lines across the face
    centre = (pts[4] * s) if pts is not None else (W / 2, H / 3)
    o = head(W, H) + [f'<path transform="scale({1/Q})" fill="{INK}" d="{"".join(lines(d, person, gap, mode, minw, maxw, step, bulge, bg, bg_minw, centre))}"/>']
    if strands:
        o.append(stray_strands(src, W, H, gap))
    o.append("</svg>")
    return "\n".join(o)

def lines(d, person, gap, mode="wrap", minw=0.08, maxw=0.95, step=3, bulge=3.0, bg=0.0, bg_minw=0.05, centre=None, bend=1.0):
    """Engraved line paths (x4 coordinates) for an ink map d and a figure matte person, both HxW in 0..1.
    bend scales how far tone and the dome push the lines (0 = straight lines, for flat planes)."""
    H, W = d.shape
    ds = cv2.GaussianBlur(d, (0, 0), max(0.8, gap * 0.12))
    inside = person > 0.5
    wt = person + bg * (1 - person); mw = minw * person + (bg_minw if bg > 0 else 0) * (1 - person)
    dome = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5); dome = cv2.GaussianBlur(dome, (0, 0), gap * 2)
    dome = dome / (dome.max() + 1e-6)
    tone = cv2.GaussianBlur(d, (0, 0), gap * 1.5)
    paths = []
    if mode in ("wave", "wrap"):
        g = (tone - 0.3) * gap * 1.6 if mode == "wave" else -dome * gap * bulge + (tone - 0.3) * gap * 0.8
        g = g * bend
        xs = np.arange(0, W + step, step).astype(float)
        for li, c in enumerate(np.arange(-gap * 4, H + gap * 4, gap)):
            ys = np.full_like(xs, c)
            for _ in range(4): ys = c - sample(g, xs, ys)  # level set of F = y + g
            hw = 0.5 * gap * (sample(mw, xs, ys) + (maxw - minw) * sample(ds, xs, ys)) * np.minimum(1, sample(wt, xs, ys) * 2)
            if bg > 0 and li % 2:
                hw = hw * np.clip(sample(person, xs, ys) * 2, 0, 1)
            for a, b in runs(hw > 0.2):
                if b - a >= 2: paths.append(ribbon(xs[a:b], ys[a:b], hw[a:b]))
    else:  # rings around the nose tip
        cx, cy = centre if centre is not None else (W / 2, H / 3)
        th = np.linspace(0, 2 * np.pi, int(2 * np.pi * np.hypot(W, H) / step))
        for c in np.arange(gap * 0.5, np.hypot(W, H), gap):
            r = np.full_like(th, c)
            for _ in range(4): r = c - (sample(tone, cx + r * np.cos(th), cy + r * np.sin(th)) - 0.3) * gap * 1.2
            xs, ys = cx + r * np.cos(th), cy + r * np.sin(th)
            ok = (xs >= -gap) & (xs <= W + gap) & (ys >= -gap) & (ys <= H + gap)
            hw = 0.5 * gap * (sample(mw, xs, ys) + (maxw - minw) * sample(ds, xs, ys)) * np.minimum(1, sample(wt, xs, ys) * 2) * ok
            for a, b in runs(hw > 0.2):
                if b - a >= 2: paths.append(ribbon(xs[a:b], ys[a:b], hw[a:b]))
    return paths

if __name__ == "__main__":
    src = Path(sys.argv[1]); modes = sys.argv[2:] or ["wave", "wrap", "rings"]
    for m in modes:
        f = ROOT / "out/engrave" / f"{src.stem}_{m}.svg"; f.parent.mkdir(exist_ok=True); f.write_text(engrave(src, m)); print(f.name, f.stat().st_size // 1024, "KB", flush=True)


def stray_strands(src, W, H, gap, colour=None):
    """Flyaway hair as hairline strokes: soft BiRefNet matte outside the solid figure, skeletonised."""
    from PIL import Image as _I
    from pa.strokes import stroke_group
    src = Path(src); mf = src.with_name(src.stem + ".mask.png")
    if not mf.exists():
        return ""
    rgb, pts, conf, cat = measure(src)
    matte = cv2.resize(np.array(_I.open(mf).convert("L")), (W, H), interpolation=cv2.INTER_AREA)
    catr = cv2.resize(cat, (W, H), interpolation=cv2.INTER_NEAREST)
    solid = cv2.dilate(((matte > 200) | (catr != 0)).astype(np.uint8), np.ones((5, 5), np.uint8))
    hair = cv2.dilate((catr == 1).astype(np.uint8), np.ones((int(gap * 12) | 1,) * 2, np.uint8))   # strands live near the hair
    g = cv2.cvtColor(cv2.resize(rgb, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY)
    ridge = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7)))  # thin dark lines
    away = cv2.dilate(solid, np.ones((7, 7), np.uint8)) == 0
    fine = ((ridge > 18) & (matte > 25) & away & (hair > 0)).astype(np.uint8)
    region = np.zeros((H, W), np.uint8)
    return stroke_group(fine, region, {0: gap * 2.5}, max(0.6, gap * 0.14), colour or INK, eps=0.8, opacity=0.9)
