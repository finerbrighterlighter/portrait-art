"""Cut the person out (GrabCut) and split the cut-out into parts by colour. Writes work/parts.npz + a preview."""
from pathlib import Path
import numpy as np, cv2
from PIL import Image
ROOT = Path(__file__).parent
img = np.array(Image.open(ROOT / "src/selfie.webp").convert("RGB")); H, W = img.shape[:2]
bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
mask = np.zeros((H, W), np.uint8); bg = np.zeros((1, 65), np.float64); fg = np.zeros((1, 65), np.float64)
cv2.grabCut(bgr, mask, (30, 500, 740, 948), bg, fg, 6, cv2.GC_INIT_WITH_RECT)
person = np.where((mask == 1) | (mask == 3), 1, 0).astype(np.uint8)
person = cv2.morphologyEx(person, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
n, cc, st, _ = cv2.connectedComponentsWithStats(person); person = (cc == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(int); h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB).astype(int)
sm = cv2.GaussianBlur(img, (0, 0), 3); hs = cv2.cvtColor(sm, cv2.COLOR_RGB2HSV).astype(int)
H_, S_, V_ = hs[..., 0], hs[..., 1], hs[..., 2]
parts = {}
parts["dark"] = person & (V_ < 70)
parts["blue"] = person & (H_ >= 95) & (H_ <= 125) & (S_ > 35) & (V_ >= 70)
parts["white"] = person & (S_ < 35) & (V_ > 170)
parts["skin"] = person & ((H_ < 25) | (H_ > 165)) & (S_ > 35) & (V_ >= 70)
yy = np.arange(H)[:, None] * np.ones((1, W), int)
parts["hair"] = parts["dark"] & (yy < 800); parts["dark"] = parts["dark"] & (yy >= 800)
for k in parts:
    m = parts[k].astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)); m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    parts[k] = m
np.savez_compressed(ROOT / "work/parts.npz", person=person, **parts)
pal = {"hair": (30, 25, 25), "skin": (230, 170, 130), "blue": (130, 170, 230), "dark": (40, 45, 60), "white": (250, 250, 250)}
prev = np.full((H, W, 3), 200, np.uint8); prev[person == 1] = (255, 0, 255)
for k, c in pal.items(): prev[parts[k] == 1] = c
Image.fromarray(prev).resize((W // 2, H // 2)).save(ROOT / "work/parts.png")
print({k: int(v.sum()) for k, v in parts.items()}, "unclassified", int((person & ~np.any([parts[k] for k in parts], axis=0)).sum()))
