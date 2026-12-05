"""Find faces that are not the owner's (YuNet) in the source photos; write an overlay for review, or blur them.
python scripts/blur_others.py review|apply"""
import sys
from pathlib import Path
import numpy as np, cv2
from PIL import Image, ImageOps
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from pa.measure import measure, ROOT
SRC = ROOT / "src"; MODEL = str(ROOT / "models/yunet.onnx")
EXTRA = {  # manual boxes for faces the detector misses (original-photo pixels)
    "t_egg.jpg": [(1150, 230, 1470, 600)],                                 # person behind, out of focus
}
ONLY_EXTRA = {"t_ayutthaya.jpg"}   # auto hit there is a Buddha statue; the poster is a public tourism campaign (Lisa), left as is
# the egg box: the person behind is a private bystander
_unused = {}  # manual boxes (x0, y0, x1, y1) in original-photo pixels for faces the detector misses

def faces(bgr):
    H, W = bgr.shape[:2]; s = min(1.0, 2000 / max(H, W)); im = cv2.resize(bgr, None, fx=s, fy=s) if s < 1 else bgr
    d = cv2.FaceDetectorYN.create(MODEL, "", (im.shape[1], im.shape[0]), 0.55); _, f = d.detect(im)
    return [] if f is None else [(f_[:4] / s).astype(int) for f_ in f]

def others(path):
    """Face boxes in ORIGINAL photo pixels that do not overlap the owner's landmarks."""
    orig = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB")); H, W = orig.shape[:2]
    rgb, pts, conf, cat = measure(path); k = W / rgb.shape[1]
    owner = None if pts is None else (pts * k)
    out = []
    for x, y, w, h in faces(cv2.cvtColor(orig, cv2.COLOR_RGB2BGR)):
        if owner is not None and ((owner[:, 0] > x) & (owner[:, 0] < x + w) & (owner[:, 1] > y) & (owner[:, 1] < y + h)).mean() > 0.2:
            continue
        out.append((x, y, x + w, y + h))
    if path.name in ONLY_EXTRA: out = []
    return orig, out + EXTRA.get(path.name, [])

if __name__ == "__main__":
    mode = sys.argv[1]
    photos = [p for p in sorted(SRC.iterdir()) if p.suffix.lower() in (".jpg", ".webp", ".png") and ".mask" not in p.name]
    for p in photos:
        orig, boxes = others(p)
        print(p.name, len(boxes), boxes)
        if mode == "review" and boxes:
            o = orig.copy()
            for x0, y0, x1, y1 in boxes: cv2.rectangle(o, (x0, y0), (x1, y1), (255, 0, 0), max(4, o.shape[1] // 300))
            im = Image.fromarray(o); im.thumbnail((900, 900)); im.save(ROOT / "work" / f"blur_review_{p.stem}.png")
        if mode == "apply" and boxes:
            keep = ROOT / "work/originals" / p.name; keep.parent.mkdir(parents=True, exist_ok=True)
            if not keep.exists(): keep.write_bytes(p.read_bytes())
            o = orig.copy(); H, W = o.shape[:2]
            for x0, y0, x1, y1 in boxes:
                px, py = int((x1 - x0) * 0.35), int((y1 - y0) * 0.35)
                a, b, c, d = max(0, x0 - px), max(0, y0 - py), min(W, x1 + px), min(H, y1 + py)
                reg = o[b:d, a:c]; s = max(1, (c - a) // 8)
                reg = cv2.resize(cv2.resize(reg, ((c - a) // s or 1, (d - b) // s or 1)), (c - a, d - b), interpolation=cv2.INTER_NEAREST)
                o[b:d, a:c] = cv2.GaussianBlur(reg, (0, 0), max(3, (c - a) / 12))
            Image.fromarray(o).save(p, quality=95) if p.suffix.lower() in (".jpg", ".jpeg") else Image.fromarray(o).save(p)
            print("  blurred", p.name)
