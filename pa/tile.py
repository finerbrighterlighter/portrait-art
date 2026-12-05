"""Tile helpers: head-and-shoulders crop from landmarks, and a preview of SVGs at real duck_station tile sizes.
python -m pa.tile crop src/selfie_closeup.jpg            -> src/tile_closeup.png (portrait 4:5)
python -m pa.tile preview out.png a.svg b.svg ...         -> one row per file at 190, 228, 240 px + gzip size"""
import gzip, io, sys
from pathlib import Path
import numpy as np, cairosvg
from PIL import Image, ImageDraw
from pa.measure import measure, ROOT

def crop(src, aspect=0.8, head_frac=0.42):
    rgb, pts, conf, cat = measure(src); H, W = rgb.shape[:2]
    hair = np.nonzero(cat == 1); top = hair[0].min() if len(hair[0]) else pts[:, 1].min()
    chin = pts[152, 1]; head = chin - top; cx = pts[:, 0].mean()
    h = head / head_frac; w = h * aspect
    y0 = max(0, top - 0.12 * h); x0 = max(0, cx - w / 2)
    y1, x1 = min(H, y0 + h), min(W, x0 + w)
    im = Image.fromarray(rgb[int(y0):int(y1), int(x0):int(x1)])
    out = ROOT / "src" / ("tile_" + Path(src).stem.replace("selfie_", "") + ".png"); im.save(out); print(out, im.size)

def figure(src, pad=0.06):
    rgb, pts, conf, cat = measure(src); H, W = rgb.shape[:2]
    ys, xs = np.nonzero(cat != 0); y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    py, px = int((y1 - y0) * pad), int((x1 - x0) * pad)
    im = Image.fromarray(rgb[max(0, y0 - py):min(H, y1 + py), max(0, x0 - px):min(W, x1 + px)])
    out = ROOT / "src" / ("fig_" + Path(src).stem.replace("selfie_", "") + ".png"); im.save(out); print(out, im.size)

def preview(out, svgs, sizes=(190, 228, 240)):
    rows = []
    for s in svgs:
        b = Path(s).read_bytes(); gz = len(gzip.compress(b, 9)) // 1024
        tiles = []
        for w in sizes:
            png = cairosvg.svg2png(bytestring=b, output_width=w)
            im = Image.open(io.BytesIO(png)).convert("RGB"); tiles.append(im)
        hmax = max(t.height for t in tiles) + 18
        row = Image.new("RGB", (sum(t.width for t in tiles) + 20 * len(tiles), hmax), "white"); x = 0
        for t in tiles: row.paste(t, (x, 18)); x += t.width + 20
        ImageDraw.Draw(row).text((2, 2), f"{Path(s).stem}  {gz} KB gz", fill="black"); rows.append(row)
    sh = Image.new("RGB", (max(r.width for r in rows), sum(r.height for r in rows)), "white"); y = 0
    for r in rows: sh.paste(r, (0, y)); y += r.height
    sh.save(out)

if __name__ == "__main__":
    if sys.argv[1] == "crop": crop(sys.argv[2])
    elif sys.argv[1] == "figure": figure(sys.argv[2])
    else: preview(sys.argv[2], sys.argv[3:])
