import io, gzip
from pathlib import Path
import cairosvg
from PIL import Image, ImageDraw
from pa.measure import ROOT
for photo in ["selfie", "bench_edinburgh", "calton_hill", "closeup"]:
    tiles = []
    for crop in ["tile", "fig"]:
        for st in ["halftone", "stipple", "engraving"]:
            f = ROOT / "out/midway" / f"{crop}_{photo}_{st}.svg"
            if not f.exists(): continue
            b = f.read_bytes(); im = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=b, output_height=420))).convert("RGB")
            ImageDraw.Draw(im).text((4, 4), f"{crop} {st} {len(gzip.compress(b, 9))//1024}KB", fill="red"); tiles.append(im)
    W = sum(t.width for t in tiles[:3]) ; rows = [tiles[:3], tiles[3:]]
    sh = Image.new("RGB", (max(sum(t.width for t in r) for r in rows if r), 420 * len([r for r in rows if r])), "white")
    for y, r in enumerate(rows):
        x = 0
        for t in r: sh.paste(t, (x, y * 420)); x += t.width
    sh.save(ROOT / "out/midway" / f"sheet_{photo}.png"); print(photo)
