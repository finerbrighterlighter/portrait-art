"""Side-by-side: photo + SVGs, optional zoom on the face. Usage: python -m pa.sheet out.png src/photo a.svg b.svg ... [--face]"""
import sys
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from pa.measure import measure
from pa.score import render, face_box
args = [a for a in sys.argv[1:] if not a.startswith("--")]; face = "--face" in sys.argv
out, photo, svgs = args[0], args[1], args[2:]
rgb, pts, _, _ = measure(photo); H, W = rgb.shape[:2]
ims = [rgb] + [render(s, W, H) for s in svgs]; names = ["photo"] + [Path(s).stem for s in svgs]
if face and pts is not None:
    x0, y0, x1, y1 = face_box(pts, W, H, pad=0.6); ims = [a[y0:y1, x0:x1] for a in ims]
tw = 520 if face else 400
tiles = []
for a, n in zip(ims, names):
    im = Image.fromarray(np.ascontiguousarray(a)); im = im.resize((tw, round(tw * im.height / im.width))); ImageDraw.Draw(im).text((6, 6), n, fill="red"); tiles.append(im)
sheet = Image.new("RGB", (tw * len(tiles), max(t.height for t in tiles)), "white")
for i, t in enumerate(tiles): sheet.paste(t, (i * tw, 0))
sheet.save(out)
