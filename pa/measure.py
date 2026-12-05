"""Measure a photo: EXIF-upright RGB, 478 face landmarks, 6 class masks upsampled with a guided filter.
Classes: 0 background, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 others (accessories, shoes, strap)."""
from functools import lru_cache
from pathlib import Path
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image, ImageOps
ROOT = Path(__file__).resolve().parent.parent
MAX_SIDE = 1600
CLASSES = ["bg", "hair", "body_skin", "face_skin", "clothes", "others"]

def load(path):
    im = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    s = MAX_SIDE / max(im.size)
    if s < 1:
        im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)
    return np.array(im)

@lru_cache(None)
def _landmarker():
    return vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models/face_landmarker.task")), num_faces=1))

@lru_cache(None)
def _segmenter():
    return vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
        base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models/selfie_multiclass_256x256.tflite")),
        output_confidence_masks=True, output_category_mask=False))

def landmarks(rgb):
    H, W = rgb.shape[:2]
    r = _landmarker().detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))).face_landmarks
    return np.array([[p.x * W, p.y * H] for p in r[0]]) if r else None

def classes(rgb):
    """Per-class confidence at full size, edges snapped to the photo with a guided filter; returns (conf HxWx6, cat HxW)."""
    H, W = rgb.shape[:2]
    r = _segmenter().segment(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb)))
    conf = np.stack([np.squeeze(m.numpy_view()) for m in r.confidence_masks], -1).astype(np.float32)
    conf = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
    guide = rgb.astype(np.float32) / 255
    rad = max(4, round(max(H, W) / 250))
    out = np.stack([cv2.ximgproc.guidedFilter(guide, conf[..., i], rad, 1e-3) for i in range(conf.shape[-1])], -1)
    return out, out.argmax(-1).astype(np.uint8)

def landmarks_crop(rgb, cat):
    """Detect on the full image; if that fails, crop around the face-skin mask, upscale, detect, map back."""
    pts = landmarks(rgb)
    if pts is not None:
        return pts
    ys, xs = np.nonzero(cat == 3)
    if len(xs) < 50:
        return None
    cx, cy = xs.mean(), ys.mean(); r = 1.6 * max(np.ptp(xs), np.ptp(ys)) + 20
    H, W = rgb.shape[:2]
    x0, y0 = int(max(0, cx - r)), int(max(0, cy - r)); x1, y1 = int(min(W, cx + r)), int(min(H, cy + r))
    crop = rgb[y0:y1, x0:x1]; s = 640 / max(crop.shape[:2])
    big = cv2.resize(crop, None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    p = landmarks(big)
    return None if p is None else p / s + [x0, y0]

def drop_bright_in_dark_clothes(rgb, cat, dL=70):
    """Dark clothes on a dark background: bright objects (hangers, lamps) get counted as clothes. Remove them."""
    cl = cat == 4
    if cl.sum() < 1000:
        return cat
    L = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0].astype(np.float32)
    med = np.median(L[cl])
    if med > 70:
        return cat
    bright = (cl & (L > med + dL)).astype(np.uint8)
    bright = cv2.dilate(bright, np.ones((9, 9), np.uint8)) & cl
    # only objects on the figure's outer edge (hangers, lamps); prints inside the shirt stay
    person = (cat != 0).astype(np.uint8)
    edge = person - cv2.erode(person, np.ones((7, 7), np.uint8))
    n, cc, st, _ = cv2.connectedComponentsWithStats(bright)
    touch = np.unique(cc[(edge > 0) & (bright > 0)]); touch = touch[touch > 0]
    out = cat.copy(); out[np.isin(cc, touch)] = 0
    return out

def apply_mask_override(path, cat):
    """If src/<stem>.mask.png exists (e.g. from gen/birefnet_mask.py), it defines the person outline.
    Classes inside it come from the segmenter; new person pixels default to clothes."""
    mp_ = Path(path).with_name(Path(path).stem + ".mask.png")
    if not mp_.exists():
        return cat
    m = np.array(Image.open(mp_).convert("L"))
    if m.shape != cat.shape:
        m = cv2.resize(m, (cat.shape[1], cat.shape[0]), interpolation=cv2.INTER_LINEAR)
    m = m > 127
    # fill small enclosed holes (false gaps such as a strap loop); real gaps (arm vs body) are larger
    bg = (~m).astype(np.uint8); n, cc, st, _ = cv2.connectedComponentsWithStats(bg, connectivity=4)
    H, W = m.shape; A = m.sum()
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if x > 0 and y > 0 and x + w < W and y + h < H and a < 0.01 * A:
            m[cc == i] = True
    out = cat.copy(); out[~m] = 0; out[m & (cat == 0)] = 4
    return out

def main_person(cat, pts):
    """Keep only the person region connected to the detected face (drops passers-by)."""
    if pts is None:
        return cat
    person = (cat != 0).astype(np.uint8)
    n, cc, st, _ = cv2.connectedComponentsWithStats(cv2.morphologyEx(person, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8)))
    H, W = cat.shape
    ids = cc[np.clip(pts[:, 1].astype(int), 0, H - 1), np.clip(pts[:, 0].astype(int), 0, W - 1)]
    ids = ids[ids > 0]
    if not len(ids):
        return cat
    keep = np.bincount(ids).argmax()
    out = cat.copy(); out[(cc != keep) & (person > 0)] = 0
    return out

def measure(path, cache=True):
    path = Path(path); c = ROOT / "work" / f"{path.stem}.measure.npz"
    rgb = load(path)
    if cache and c.exists() and c.stat().st_mtime > path.stat().st_mtime:
        d = np.load(c); pts = d["pts"] if d["pts"].size else None
        return rgb, pts, d["conf"], main_person(drop_bright_in_dark_clothes(rgb, apply_mask_override(path, d["cat"])), pts)
    conf, cat = classes(rgb); pts = landmarks_crop(rgb, cat)
    np.savez_compressed(c, pts=pts if pts is not None else np.zeros(0), conf=conf.astype(np.float16), cat=cat)
    return rgb, pts, conf, main_person(drop_bright_in_dark_clothes(rgb, apply_mask_override(path, cat)), pts)
