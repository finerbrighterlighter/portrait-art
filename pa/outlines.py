"""Outline check sheets: every photo with the current person outline (cyan) and its name."""
import numpy as np, cv2
from PIL import Image, ImageDraw, ImageFont
from pa.measure import measure, ROOT
P = [("closeup", "selfie_closeup.jpg"), ("grass", "selfie.webp"), ("bench", "bench_edinburgh.jpg"), ("calton", "calton_hill.jpg"),
     ("laugh", "laugh_corridor_outpaint.jpg"), ("pout", "t_pout.jpg"), ("eyes", "t_eyes.jpg"), ("hood", "t_hood.jpg"),
     ("labcoat", "t_labcoat.jpg"), ("shrine", "t_shrine_outpaint.jpg"), ("boat", "t_boat.jpg"), ("egg", "t_egg.jpg"),
     ("scrubs", "t_scrubs.jpg"), ("steps", "t_steps.jpg"), ("ayutthaya", "t_ayutthaya.jpg")]
try: font = ImageFont.truetype("/usr/share/fonts/TTF/DejaVuSans-Bold.ttf", 34)
except Exception: font = ImageFont.load_default()
tiles = []
import sys
sel = sys.argv[1:]
for name, f in [x for x in P if not sel or x[0] in sel]:
    rgb, pts, conf, cat = measure(ROOT / "src" / f); o = rgb.copy()
    cs, _ = cv2.findContours((cat != 0).astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(o, cs, -1, (0, 255, 255), max(3, rgb.shape[1] // 300))
    im = Image.fromarray(o); im.thumbnail((620, 620)); c = Image.new("RGB", (620, 660), "white"); c.paste(im, ((620 - im.width) // 2, 40))
    ImageDraw.Draw(c).text((10, 2), name, fill="black", font=font); tiles.append(c); print(name, flush=True)
for k, chunk in enumerate([tiles[i:i+8] for i in range(0, len(tiles), 8)]):
    sh = Image.new("RGB", (4 * 620, 660 * ((len(chunk) + 3) // 4)), "white")
    for i, t in enumerate(chunk): sh.paste(t, ((i % 4) * 620, (i // 4) * 660))
    sh.save(ROOT / "work" / f"outlines_{k+1}.png")
