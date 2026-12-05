"""Engraving (cutout + scene) for the test photos -> out/testset/ + sheet."""
import io, gzip
from pathlib import Path
import cairosvg
from PIL import Image, ImageDraw
from pa.engrave import engrave
from pa.measure import ROOT
names = ["pout", "eyes", "hood", "labcoat", "shrine_outpaint", "boat", "egg", "scrubs", "steps"]
out = ROOT / "out/testset"; out.mkdir(parents=True, exist_ok=True); tiles = []
for n in names:
    src = ROOT / "src" / f"t_{n}.jpg"
    for tag, bg in (("cutout", 0.0), ("scene", 0.4)):
        svg = engrave(src, "wrap", n_face=36, bg=bg, min_gap=3.8, width=1000); f = out / f"{n}_{tag}.svg"; f.write_text(svg)
        im = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_height=360))).convert("RGB")
        ImageDraw.Draw(im).rectangle([0, 0, 190, 15], fill="white"); ImageDraw.Draw(im).text((3, 2), f"{n} {tag} {len(gzip.compress(svg.encode(), 9))//1024}KB", fill="red"); tiles.append(im)
    print(n, flush=True)
rows = [tiles[i:i + 6] for i in range(0, len(tiles), 6)]
sh = Image.new("RGB", (max(sum(t.width for t in r) for r in rows), 360 * len(rows)), "white")
for y, r in enumerate(rows):
    x = 0
    for t in r: sh.paste(t, (x, y * 360)); x += t.width
sh.save(out / "sheet.png")
