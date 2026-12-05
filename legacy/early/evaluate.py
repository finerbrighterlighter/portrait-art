"""Score an SVG illustration against the photo.
- ssim_full: structural similarity, greyscale, 362x483 (whole picture)
- ssim_face: same, on the face crop (from photo landmarks), 256 px
- lm_nme: MediaPipe face landmarks found on the illustration vs. the photo, mean error / inter-ocular distance (likeness of geometry)
- colour_de: mean CIE76 colour error per segment class (hair, face, body skin, clothes)
- size_kb, n_paths: simplicity
Usage: python evaluate.py out/x.svg [...]   -> prints one row per file, appends to work/scores.tsv"""
import io, re, sys, time
from pathlib import Path
import numpy as np, cv2, cairosvg, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image
from skimage.metrics import structural_similarity as ssim
ROOT = Path(__file__).parent
photo = np.array(Image.open(ROOT / "src/selfie.webp").convert("RGB")); H, W = photo.shape[:2]
M = np.load(ROOT / "work/measure.npz"); P0, cat = M["pts"], M["cat"]
fl = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models/face_landmarker.task")), num_faces=1))

def render(svg):
    png = cairosvg.svg2png(bytestring=Path(svg).read_bytes(), output_width=W, output_height=H)
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))

def score(svg):
    ill = render(svg)
    g = lambda a, s: cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), s, interpolation=cv2.INTER_AREA)
    s_full = ssim(g(photo, (362, 483)), g(ill, (362, 483)))
    x0, y0 = P0.min(0).astype(int) - 40; x1, y1 = P0.max(0).astype(int) + 40
    crop = lambda a: cv2.resize(cv2.cvtColor(a[y0:y1, x0:x1], cv2.COLOR_RGB2GRAY), (256, 256), interpolation=cv2.INTER_AREA)
    s_face = ssim(crop(photo), crop(ill))
    r = fl.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(ill))).face_landmarks
    if r:
        P1 = np.array([[p.x * W, p.y * H] for p in r[0]])
        iod = np.linalg.norm(P0[33] - P0[263])
        nme = float(np.linalg.norm(P1 - P0, axis=1).mean() / iod)
    else:
        nme = float("nan")
    lab0, lab1 = (cv2.cvtColor(a, cv2.COLOR_RGB2LAB).astype(float) for a in (photo, ill))
    de = {k: float(np.linalg.norm((lab0 - lab1)[cat == c].mean(0))) for k, c in (("hair", 1), ("face", 3), ("skin", 2), ("clothes", 4))}
    txt = Path(svg).read_text()
    return dict(file=Path(svg).name, ssim_full=round(s_full, 3), ssim_face=round(s_face, 3), lm_nme=round(nme, 3),
                de_mean=round(np.mean(list(de.values())), 1), size_kb=round(len(txt) / 1024), n_paths=len(re.findall(r"<(path|ellipse|circle|rect|polygon)", txt)))

rows = [score(s) for s in sys.argv[1:]]
with open(ROOT / "work/scores.tsv", "a") as f:
    for r in rows:
        print("\t".join(f"{k}={v}" for k, v in r.items()))
        f.write(time.strftime("%H:%M") + "\t" + "\t".join(str(v) for v in r.values()) + "\n")
