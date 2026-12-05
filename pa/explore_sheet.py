from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from pa.measure import load, ROOT
from pa.score import render
TH = 360; rows = []
for photo in ["selfie.webp", "selfie_closeup.jpg", "bench_edinburgh.jpg", "calton_hill.jpg"]:
    rgb = load(ROOT / "src" / photo); H, W = rgb.shape[:2]; st = Path(photo).stem; tiles = [("photo", rgb)]
    for s in ["poster", "station", "lineart", "mix"]:
        f = ROOT / "out/explore" / f"{st}_{s}.svg"; tiles.append((s, render(f, W, H)))
        Image.fromarray(render(f, 1200, round(1200 * H / W))).save(ROOT / "out/explore" / f"{st}_{s}.png")
    r = []
    for n, a in tiles:
        im = Image.fromarray(np.ascontiguousarray(a)); im = im.resize((round(TH * im.width / im.height), TH)); ImageDraw.Draw(im).text((6, 6), n, fill="red"); r.append(im)
    rows.append(r)
sheet = Image.new("RGB", (max(sum(i.width for i in r) for r in rows), TH * len(rows)), "white")
for y, r in enumerate(rows):
    x = 0
    for im in r: sheet.paste(im, (x, y * TH)); x += im.width
sheet.save(ROOT / "out/explore/contact_sheet.png"); print(sheet.size)
