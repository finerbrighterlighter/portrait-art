import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image
from pa.measure import measure, ROOT
pal = np.array([[150, 150, 150], [30, 20, 20], [230, 160, 120], [250, 200, 160], [120, 160, 230], [200, 60, 200]], np.uint8)
tiles = []
for p in sys.argv[1:]:
    rgb, pts, conf, cat = measure(p, cache=False)
    prev = (pal[cat] * .7 + rgb * .3).astype(np.uint8)
    if pts is not None:
        for x, y in pts.astype(int): cv2.circle(prev, (x, y), max(1, rgb.shape[1] // 800), (255, 255, 0), -1)
    im = Image.fromarray(prev); im.thumbnail((500, 500)); tiles.append(im)
    print(Path(p).name, rgb.shape, "face" if pts is not None else "NO FACE", {i: int((cat == i).sum()) for i in range(6)})
sheet = Image.new("RGB", (sum(t.width for t in tiles), max(t.height for t in tiles)), "white"); x = 0
for t in tiles: sheet.paste(t, (x, 0)); x += t.width
sheet.save(ROOT / "work/measure_all.png")
