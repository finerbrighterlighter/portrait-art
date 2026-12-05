"""Method C (baseline): posterise the smoothed photo with k-means in Lab, trace each colour with potrace.
Usage: python -m pa.method_c src/photo [k]"""
import sys
from pathlib import Path
import numpy as np, cv2
from sklearn.cluster import KMeans
from pa.measure import load, ROOT
from pa.trace import layer
src = Path(sys.argv[1]); K = int(sys.argv[2]) if len(sys.argv) > 2 else 16
rgb = load(src); H, W = rgb.shape[:2]
sm = cv2.edgePreservingFilter(rgb, flags=1, sigma_s=40, sigma_r=0.3)
lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
km = KMeans(K, n_init=3, random_state=0).fit(lab[::9]); lbl = km.predict(lab).reshape(H, W).astype(np.uint8)
lbl = cv2.medianBlur(lbl, 5)
cols = cv2.cvtColor(km.cluster_centers_.astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
order = np.argsort([-(lbl == k).sum() for k in range(K)])
out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
       f'<rect width="{W}" height="{H}" fill="#%02x%02x%02x"/>' % tuple(cols[order[0]])]
for k in order[1:]:
    m = cv2.dilate((lbl == k).astype(np.uint8), np.ones((3, 3), np.uint8))
    out.append(layer(m, "#%02x%02x%02x" % tuple(cols[k]), turd=30, smooth=1.1))
out.append("</svg>")
p = ROOT / "out" / f"{src.stem}_C.svg"; p.write_text("\n".join(out)); print(p, p.stat().st_size // 1024, "KB")
