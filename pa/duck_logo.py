"""Project logo: the duck-mascot master duck, drawn with the portrait engraving (pa.engrave.lines).
The duck SVG gives the figure (alpha) and the ink map (darkness of each facet). Output: kit/logo/duck_engraving.svg + PNGs.
python -m pa.duck_logo [path/to/duck.svg]"""
import re, sys
from pathlib import Path
import numpy as np, cv2, cairosvg
from pa.engrave import lines, Q
from pa.measure import ROOT
from pa.midway import INK, PAPER

DUCK = Path.home() / "Sandbox/duck_mascot/out/svg/duck.svg"
W = 640           # working raster; the SVG keeps this viewBox
GAP = 6.0         # line spacing in px: about 85 lines over the duck

TOP, LEFT, RIGHT, SOLID = 1, 2, 3, 4
ANGLE = {TOP: 0, LEFT: 30, RIGHT: -30}   # hatch direction per isometric plane, degrees clockwise

def plane(pts, fill):
    """Isometric plane of one facet from its edge slopes: top has both 30-degree slopes, a side has one."""
    if fill in ("#070606", "#333232"):
        return SOLID
    d = np.diff(np.vstack([pts, pts[:1]]), axis=0); d = d[np.hypot(*d.T) > 1]
    sl = d[:, 1] / np.where(np.abs(d[:, 0]) < 1e-6, 1e-6, d[:, 0])
    up, down = np.any(np.abs(sl + 0.577) < 0.08), np.any(np.abs(sl - 0.577) < 0.08)
    return TOP if (up and down) or not (up or down) else (LEFT if down else RIGHT)

def facets(svg):
    k = W / 512
    for pts, fill in re.findall(r'<polygon points="([^"]+)" fill="(#[0-9a-f]+)"', svg.read_text()):
        pts = np.array([[float(v) for v in xy.split(",")] for xy in pts.split()]) * k
        yield pts, fill

def maps(svg, invert=False):
    """Ink map (darkness of each facet, or lightness when invert) and a label image of planes, painted in SVG order."""
    png = cairosvg.svg2png(bytestring=svg.read_bytes(), output_width=W, output_height=W)
    rgba = cv2.imdecode(np.frombuffer(png, np.uint8), cv2.IMREAD_UNCHANGED).astype(np.float32) / 255
    fig = rgba[..., 3]
    ink = 1 - cv2.cvtColor(rgba[..., :3], cv2.COLOR_BGR2LAB)[..., 0] / 100
    lo, hi = np.percentile(ink[fig > 0.5], [2, 98])
    t = np.clip((ink - lo) / (hi - lo + 1e-6), 0, 1); t = 1 - t if invert else t
    d = (t * 0.85 + 0.1) * fig               # every face keeps a thin line
    lab = np.zeros((W, W), np.uint8); solid = []
    for pts, fill in facets(svg):
        c = plane(pts, fill); cv2.fillPoly(lab, [np.rint(pts * 4).astype(np.int32)], int(c), lineType=cv2.LINE_8, shift=2)
        if c == SOLID: solid.append(pts)
    return d, lab, solid

def rot(a, deg, P):
    """Pad a to PxP (centred) and turn it by deg anticlockwise, so horizontal lines come out at deg clockwise."""
    o = (P - W) // 2; b = np.zeros((P, P), np.float32); b[o:o + W, o:o + W] = a
    return cv2.warpAffine(b, cv2.getRotationMatrix2D((P / 2, P / 2), deg, 1), (P, P), flags=cv2.INTER_LINEAR)

def duck_svg(src=DUCK, ink=INK, paper=PAPER, invert=False):
    """invert: light lines on dark ground; line width follows lightness and the eyes stay empty."""
    d, lab, solid = maps(src, invert); P = int(W * 1.42); o = (P - W) // 2; parts = []
    for c, deg in ANGLE.items():
        m = cv2.GaussianBlur((lab == c).astype(np.float32), (0, 0), 0.7)
        p = "".join(lines(rot(d * m, deg, P), rot(m, deg, P), GAP, "wave", minw=0.12, maxw=0.95, step=2, bend=0))
        parts.append(f'<path transform="translate({-o} {-o}) rotate({deg} {P / 2} {P / 2}) scale({1/Q})" d="{p}"/>')
    parts += [] if invert else [f'<polygon points="{" ".join(f"{x:.1f},{y:.1f}" for x, y in pts)}"/>' for pts in solid]
    bgr = "" if paper is None else f'<rect width="{W}" height="{W}" fill="{paper}"/>'
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {W}" width="{W}" height="{W}">{bgr}'
            f'<g fill="{ink}">{"".join(parts)}</g></svg>')

if __name__ == "__main__":
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DUCK
    out = ROOT / "kit/logo"
    # cream card (kit palette); transparent navy; README pair: GitHub text colours for light and dark mode
    for tag, ink, paper in (("", INK, PAPER), ("_transparent", INK, None), ("_light", "#1f2328", None), ("_dark", "#f0f6fc", None)):
        svg = duck_svg(src, ink=ink, paper=paper, invert=tag == "_dark"); f = out / f"duck_engraving{tag}.svg"; f.write_text(svg)
        for px in (128, 256, 512):
            (out / f"duck_engraving{tag}_{px}.png").write_bytes(cairosvg.svg2png(bytestring=svg.encode(), output_width=px))
        print(f.name, f.stat().st_size // 1024, "KB", flush=True)
