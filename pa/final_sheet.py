"""Contact sheet of all photos with their final SVGs, plus PNG previews in out/final/."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from pa.measure import load, ROOT
from pa.score import render
rows = [("selfie.webp", ["hero_selfie_ink", "hero_selfie_flat", "selfie_ink", "selfie_flat"]),
        ("bench_edinburgh.jpg", ["bench_edinburgh_ink", "bench_edinburgh_flat"]),
        ("calton_hill.jpg", ["calton_hill_ink", "calton_hill_flat"]),
        ("selfie_closeup.jpg", ["selfie_closeup_ink", "selfie_closeup_flat"])]
TH = 420; lines = []
for photo, svgs in rows:
    rgb = load(ROOT / "src" / photo); H, W = rgb.shape[:2]; tiles = [("photo", rgb)]
    for s in svgs:
        f = ROOT / "out" / f"{s}.svg"; a = render(f, W, H); tiles.append((s, a))
        (ROOT / "out/final" / f"{s}.svg").write_bytes(f.read_bytes())
        Image.fromarray(render(f, 1200, round(1200 * H / W))).save(ROOT / "out/final" / f"{s}.png")
    row = []
    for n, a in tiles:
        im = Image.fromarray(np.ascontiguousarray(a)); im = im.resize((round(TH * im.width / im.height), TH)); ImageDraw.Draw(im).text((6, 6), n, fill="red"); row.append(im)
    lines.append(row)
Wmax = max(sum(i.width for i in r) for r in lines)
sheet = Image.new("RGB", (Wmax, TH * len(lines)), "white")
for y, r in enumerate(lines):
    x = 0
    for im in r: sheet.paste(im, (x, y * TH)); x += im.width
sheet.save(ROOT / "out/final/contact_sheet.png"); print(sheet.size)
