"""Per-class tone palettes (k-means in Lab inside each segment class). Writes work/palette.json and a swatch image."""
import json
from pathlib import Path
import numpy as np, cv2
from sklearn.cluster import KMeans
from PIL import Image, ImageDraw
ROOT = Path(__file__).parent
rgb = np.array(Image.open(ROOT / "src/selfie.webp").convert("RGB")); cat = np.load(ROOT / "work/measure.npz")["cat"]
lab = cv2.cvtColor(cv2.bilateralFilter(rgb, 9, 30, 9), cv2.COLOR_RGB2LAB)
out = {}
for name, c, k in (("bg", 0, 8), ("hair", 1, 3), ("body_skin", 2, 4), ("face_skin", 3, 4), ("clothes", 4, 5), ("others", 5, 3)):
    px = lab[cat == c].reshape(-1, 3).astype(float)
    km = KMeans(k, n_init=4, random_state=0).fit(px[::max(1, len(px) // 40000)])
    cen = km.cluster_centers_[np.argsort(km.cluster_centers_[:, 0])]
    out[name] = ["#%02x%02x%02x" % tuple(cv2.cvtColor(np.uint8([[c_]]), cv2.COLOR_LAB2RGB)[0, 0]) for c_ in cen]
(ROOT / "work/palette.json").write_text(json.dumps(out, indent=1))
im = Image.new("RGB", (8 * 60, len(out) * 40), "white"); d = ImageDraw.Draw(im)
for r, (n, cs) in enumerate(out.items()):
    for i, h in enumerate(cs): d.rectangle([i * 60, r * 40, i * 60 + 58, r * 40 + 38], fill=h)
im.save(ROOT / "work/palette.png"); print(json.dumps(out))
