"""Pass 1: posterise the selfie and trace each colour region with potrace into one layered SVG."""
import subprocess, sys, re
from pathlib import Path
import numpy as np, cv2
from sklearn.cluster import KMeans
from PIL import Image
ROOT = Path(__file__).parent
K = int(sys.argv[1]) if len(sys.argv) > 1 else 14
img = np.array(Image.open(ROOT / "src/selfie.webp").convert("RGB"))
H, W = img.shape[:2]
sm = img.copy()
for _ in range(3):
    sm = cv2.bilateralFilter(sm, 9, 40, 9)
lab = cv2.cvtColor(sm, cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(np.float32)
km = KMeans(K, n_init=4, random_state=1).fit(lab[::7])
lbl = km.predict(lab).reshape(H, W)
lbl = cv2.medianBlur(lbl.astype(np.uint8), 7)
cols = cv2.cvtColor(km.cluster_centers_.astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
order = np.argsort([-(lbl == k).sum() for k in range(K)])
parts = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">']
for k in order:
    m = ((lbl == k) * 255).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))
    pbm = ROOT / "work/m.pbm"
    Image.fromarray(255 - m).convert("1").save(pbm)
    svg = subprocess.run(["potrace", str(pbm), "-s", "-o", "-", "-t", "12", "-a", "1.1", "-O", "0.6"],
                         capture_output=True, text=True, check=True).stdout
    g = re.search(r"(<g transform.*</g>)", svg, re.S).group(1)
    hexc = "#%02x%02x%02x" % tuple(int(c) for c in cols[k])
    parts.append(re.sub(r'fill="#000000"', f'fill="{hexc}"', g))
parts.append("</svg>")
(ROOT / f"work/trace_k{K}.svg").write_text("\n".join(parts))
print("layers", K, "bytes", sum(len(p) for p in parts))
