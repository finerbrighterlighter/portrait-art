"""Midway styles on the tile crop: engraving lines, halftone dots, weighted stippling. Two colours (ink on paper).
python -m pa.midway src/tile_closeup.png"""
import sys
from pathlib import Path
import numpy as np, cv2
from scipy.spatial import cKDTree
from pa.measure import measure, ROOT

INK, PAPER = "#00205b", "#fff6c8"

def grow_hair(rgb, pts, conf, cat, reach=0.35, dL=55, max_chroma=14):
    """The segmenter misses hair that falls over dark backgrounds. Add dark pixels that connect to the
    detected hair, within a ring around it, to the hair class."""
    hm = (conf[..., 1].astype(np.float32) > 0.3) | (cat == 1)
    if hm.sum() < 100:
        return cat
    fs = np.ptp(pts[:, 1]) if pts is not None else np.sqrt(hm.sum())
    k = int(fs * reach) | 1
    weak = (conf[..., 1].astype(np.float32) > 0.05).astype(np.uint8)   # some hair evidence; windows and walls score ~0.02
    k2 = int(fs * 0.12) | 1
    ring = (cv2.dilate(hm.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))) > 0) & \
           (cv2.dilate(weak, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k2, k2))) > 0)
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32); L = lab[..., 0]
    chroma = np.hypot(lab[..., 1] - 128, lab[..., 2] - 128)
    dark = (L < np.median(L[hm]) + dL) & (chroma < max_chroma) & ring & ~np.isin(cat, [2, 3])
    dark = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(dark | hm.astype(np.uint8))
    touch = np.unique(cc[hm]); touch = touch[touch > 0]
    grown = np.isin(cc, touch) & ~hm & (cat == 0)
    cat = cat.copy(); cat[grown] = 1
    return cat

def close_crown(d, person, cat):
    """If the hair touches the top edge, add paper above and close the hair with a low, wide dome
    in the hair's own tone. The photo has no pixels there; the dome follows the hair width just below the edge."""
    H, W = d.shape
    if (cat[:3] == 1).sum() < 3:
        return d, person
    r = max(4, int(0.04 * H)); xs = np.nonzero(cat[r] == 1)[0]
    if len(xs) < 4:
        return d, person
    x0, x1 = xs.min(), xs.max(); cx, a = (x0 + x1) / 2, (x1 - x0) / 2
    extra = int(0.22 * a); P = extra + 4
    hair_tone = float(np.median(d[:r][cat[:r] == 1]))
    d2 = np.zeros((H + P, W), np.float32); p2 = np.zeros((H + P, W), np.float32); d2[P:], p2[P:] = d, person
    yy, xx = np.mgrid[0:P + r, 0:W]
    inside = (((xx - cx) / max(a, 1)) ** 2 + ((yy - (P + r)) / (r + extra)) ** 2 <= 1.0).astype(np.float32)
    soft = cv2.GaussianBlur(inside, (0, 0), 1.5)
    d2[:P + r] = np.maximum(d2[:P + r], soft * hair_tone); p2[:P + r] = np.maximum(p2[:P + r], soft)
    return d2, p2

def prep(src, W=600, bg=0.0, invert=False, soft_matte=True):
    rgb, pts, conf, cat = measure(src)
    # grow_hair is off: on the corridor photo, dark windows are as dark and neutral as the hair (owner marked them)
    s = W / rgb.shape[1]; rgb = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    cat = cv2.resize(cat, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    g = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0]
    g = cv2.createCLAHE(2.0, (8, 8)).apply(g).astype(np.float32) / 255
    person = cv2.GaussianBlur((cat != 0).astype(np.float32), (0, 0), 2)
    mf = Path(src).with_name(Path(src).stem + ".mask.png")
    if mf.exists() and soft_matte:  # soft BiRefNet matte: stray hair strands fade in instead of being cut
        from PIL import Image as _I
        matte = cv2.resize(np.array(_I.open(mf).convert("L")), (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        near = cv2.dilate((cat != 0).astype(np.uint8), np.ones((7, 7), np.uint8)).astype(np.float32)
        person = np.maximum(person, matte * near) * near   # soft edge only around the measured person
    d = np.clip(g, 0, 1) ** 1.3 if invert else np.clip(1 - g, 0, 1) ** 1.6   # ink amount (darkness, or lightness on dark paper)
    d = d * person + bg * d * (1 - person)                  # background: removed (bg=0) or faint
    d, person = close_crown(d, person, cat)
    return d, person, d.shape[1], d.shape[0]

def head(W, H):
    return [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">', f'<rect width="{W}" height="{H}" fill="{PAPER}"/>']

def engraving(d, W, H, n=120):
    """Horizontal lines bent by the blurred tone (banknote feel); width = darkness."""
    ds = cv2.GaussianBlur(d, (0, 0), 1.2); bend = cv2.GaussianBlur(d, (0, 0), 18)
    gap = H / n; o = head(W, H); paths = []
    for i in range(n + 2):
        y0 = (i - 0.5) * gap; xs = np.arange(0, W + 1, 5)
        yc = y0 + (bend[np.clip(int(y0), 0, H - 1), np.clip(xs, 0, W - 1)] - 0.3) * gap * 2.2
        yi = np.clip(yc.astype(int), 0, H - 1)
        hw = 0.5 * gap * ds[yi, np.clip(xs, 0, W - 1)] * 0.9
        if hw.max() < 0.05: continue
        top = [f"{x:.0f},{y - h:.0f}" for x, y, h in zip(xs, yc, hw)]; bot = [f"{x:.0f},{y + h:.0f}" for x, y, h in zip(xs[::-1], yc[::-1], hw[::-1])]
        paths.append("M" + " L".join(top + bot) + "Z")
    o.append(f'<path fill="{INK}" d="{"".join(paths)}"/>'); return "\n".join(o + ["</svg>"])

def halftone(d, W, H, cell=9, angle=45):
    """Dots on a rotated grid; area = darkness."""
    ds = cv2.GaussianBlur(d, (0, 0), cell / 3); o = head(W, H); c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle))
    R = int(np.hypot(W, H)); cs = []
    for u in np.arange(-R, R, cell):
        for v in np.arange(-R, R, cell):
            x, y = W / 2 + u * c - v * s, H / 2 + u * s + v * c
            if 0 <= x < W and 0 <= y < H:
                r = cell * 0.62 * np.sqrt(ds[int(y), int(x)])
                if r > 0.35: cs.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:.2f}"/>')
    o.append(f'<g fill="{INK}">' + "".join(cs) + "</g>"); return "\n".join(o + ["</svg>"])

def stipple(d, W, H, n=9000, iters=25, seed=0):
    """Weighted Voronoi stippling (Secord 2002) by pixel assignment: Lloyd steps toward dark-weighted centroids."""
    rng = np.random.default_rng(seed); w = cv2.GaussianBlur(d, (0, 0), 1.0) ** 1.6 + 1e-4
    p = w.ravel() / w.sum(); idx = rng.choice(W * H, n, p=p)
    P = np.c_[idx % W, idx // W].astype(float) + rng.random((n, 2))
    ys, xs = np.mgrid[0:H, 0:W]; px = np.c_[xs.ravel(), ys.ravel()].astype(float); wf = w.ravel()
    for _ in range(iters):
        lab = cKDTree(P).query(px, workers=8)[1]
        m = np.bincount(lab, wf, n); mx = np.bincount(lab, wf * px[:, 0], n); my = np.bincount(lab, wf * px[:, 1], n)
        ok = m > 0; P[ok] = np.c_[mx[ok] / m[ok], my[ok] / m[ok]]
    lab = cKDTree(P).query(px, workers=8)[1]; dark = np.bincount(lab, d.ravel(), n) / np.maximum(np.bincount(lab, None, n), 1)
    o = head(W, H); cs = [f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{0.5 + 1.6 * k:.2f}"/>' for (x, y), k in zip(P, dark) if k > 0.06]
    o.append(f'<g fill="{INK}">' + "".join(cs) + "</g>"); return "\n".join(o + ["</svg>"])

if __name__ == "__main__":
    src = Path(sys.argv[1]); d, person, W, H = prep(src); out = ROOT / "out/midway"; out.mkdir(exist_ok=True)
    for name, fn in (("engraving", engraving), ("halftone", halftone), ("stipple", stipple)):
        f = out / f"{src.stem}_{name}.svg"; f.write_text(fn(d, W, H)); print(f.name, f.stat().st_size // 1024, "KB", flush=True)
