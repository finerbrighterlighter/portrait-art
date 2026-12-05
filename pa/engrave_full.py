import io, gzip
from pathlib import Path
import cairosvg
from PIL import Image, ImageDraw
from pa.engrave import engrave
from pa.measure import ROOT
out = ROOT / "out/engrave/full"; out.mkdir(parents=True, exist_ok=True)
for photo in ["selfie_closeup.jpg", "selfie.webp", "bench_edinburgh.jpg", "calton_hill.jpg"]:
    src = ROOT / "src" / photo; tiles = []
    for tag, bg in (("scene", 0.4), ("cutout", 0.0)):
        svg = engrave(src, "wrap", n_face=36, bg=bg, min_gap=3.8, width=1000); f = out / f"{src.stem}_{tag}.svg"; f.write_text(svg)
        png = cairosvg.svg2png(bytestring=svg.encode(), output_width=900); Path(f.with_suffix(".png")).write_bytes(png)
        im = Image.open(io.BytesIO(png)).convert("RGB"); im.thumbnail((520, 520))
        ImageDraw.Draw(im).rectangle([0, 0, 170, 16], fill="white"); ImageDraw.Draw(im).text((4, 3), f"{tag} {len(gzip.compress(svg.encode(), 9))//1024}KB", fill="red"); tiles.append(im)
    sh = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)), "white"); x = 0
    for t in tiles: sh.paste(t, (x, 0)); x += t.width
    sh.save(out / f"pair_{src.stem}.png"); print(src.stem, flush=True)
