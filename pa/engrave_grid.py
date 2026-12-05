import io, gzip, sys
from pathlib import Path
import cairosvg
from PIL import Image, ImageDraw
from pa.engrave import engrave
from pa.measure import ROOT
V = {"A dens28": dict(n_face=28), "B dens36": dict(n_face=36), "C dens46": dict(n_face=46),
     "D flat": dict(n_face=36, bulge=1.2), "E bulge+": dict(n_face=36, bulge=5.5),
     "F contrast+": dict(n_face=36, gamma=1.5, minw=0.04), "G contrast-": dict(n_face=36, gamma=0.75, minw=0.14), "H thin": dict(n_face=36, maxw=0.7)}
src = Path(sys.argv[1]); out = ROOT / "out/engrave/grid"; out.mkdir(parents=True, exist_ok=True); tiles = []
for name, kw in V.items():
    svg = engrave(src, "wrap", **kw); f = out / f"{src.stem}_{name.split()[0]}.svg"; f.write_text(svg)
    im = Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_height=430))).convert("RGB")
    ImageDraw.Draw(im).rectangle([0, 0, 150, 16], fill="white"); ImageDraw.Draw(im).text((4, 3), f"{name} {len(gzip.compress(svg.encode(), 9))//1024}KB", fill="red"); tiles.append(im)
w = tiles[0].width; sh = Image.new("RGB", (w * 4, 430 * 2), "white")
for i, t in enumerate(tiles): sh.paste(t, ((i % 4) * w, (i // 4) * 430))
sh.save(out / f"grid_{src.stem}.png"); print("ok")
