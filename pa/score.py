"""Score an SVG against its photo. Usage: python -m pa.score src/photo out/x.svg [...]
id_cos     SFace cosine similarity of photo face vs render face (>0.363 = same person by OpenCV's threshold)
lm_nme     mean landmark distance render vs photo / eye distance (lower better)
lpips_face LPIPS AlexNet on the face crop (lower better)
ssim_s     SSIM vs an edge-preserving smoothed photo, greyscale, 480 px (structure; same-method comparisons only)
n_shapes, size_kb"""
import io, re, sys, time, warnings
from functools import lru_cache
from pathlib import Path
import numpy as np, cv2, cairosvg
from PIL import Image
from skimage.metrics import structural_similarity as ssim
from pa.measure import measure, landmarks_crop, ROOT
warnings.filterwarnings("ignore")

@lru_cache(None)
def _det():
    return cv2.FaceDetectorYN.create(str(ROOT / "models/yunet.onnx"), "", (320, 320), 0.6)

@lru_cache(None)
def _rec():
    return cv2.FaceRecognizerSF.create(str(ROOT / "models/sface.onnx"), "")

@lru_cache(None)
def _lpips():
    import lpips, torch
    torch.set_num_threads(4)
    return lpips.LPIPS(net="alex", verbose=False)

def face_feat(rgb):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR); H, W = bgr.shape[:2]
    d = _det(); d.setInputSize((W, H)); _, faces = d.detect(bgr)
    if faces is None:
        return None
    f = faces[np.argmax(faces[:, -1])]
    return _rec().feature(_rec().alignCrop(bgr, f))

def render(svg, W, H):
    png = cairosvg.svg2png(bytestring=Path(svg).read_bytes(), output_width=W, output_height=H)
    return np.array(Image.open(io.BytesIO(png)).convert("RGB"))

def face_box(pts, W, H, pad=0.35):
    x0, y0 = pts.min(0); x1, y1 = pts.max(0); w, h = x1 - x0, y1 - y0
    return (int(max(0, x0 - pad * w)), int(max(0, y0 - pad * h)), int(min(W, x1 + pad * w)), int(min(H, y1 + pad * h)))

def score(photo_path, svg):
    rgb, pts, conf, cat = measure(photo_path); H, W = rgb.shape[:2]
    ill = render(svg, W, H); row = {"file": Path(svg).name}
    f0, f1 = face_feat(rgb), face_feat(ill)
    row["id_cos"] = round(float(_rec().match(f0, f1, cv2.FaceRecognizerSF_FR_COSINE)), 3) if f0 is not None and f1 is not None else float("nan")
    p1 = landmarks_crop(ill, cat)
    if pts is not None and p1 is not None:
        row["lm_nme"] = round(float(np.linalg.norm(p1 - pts, axis=1).mean() / np.linalg.norm(pts[33] - pts[263])), 3)
    else:
        row["lm_nme"] = float("nan")
    if pts is not None:
        import torch
        x0, y0, x1, y1 = face_box(pts, W, H)
        t = lambda a: torch.tensor(cv2.resize(a[y0:y1, x0:x1], (224, 224), interpolation=cv2.INTER_AREA)).permute(2, 0, 1)[None].float() / 127.5 - 1
        with torch.no_grad():
            row["lpips_face"] = round(float(_lpips()(t(rgb), t(ill))), 3)
    sm = cv2.edgePreservingFilter(rgb, flags=1, sigma_s=40, sigma_r=0.3)
    g = lambda a: cv2.resize(cv2.cvtColor(a, cv2.COLOR_RGB2GRAY), (480, round(480 * H / W)), interpolation=cv2.INTER_AREA)
    row["ssim_s"] = round(float(ssim(g(sm), g(ill))), 3)
    txt = Path(svg).read_text()
    row["n_shapes"] = len(re.findall(r"<(path|ellipse|circle|rect|polygon)", txt)); row["size_kb"] = round(len(txt) / 1024)
    return row

if __name__ == "__main__":
    photo = sys.argv[1]
    with open(ROOT / "work/scores.tsv", "a") as f:
        for s in sys.argv[2:]:
            r = score(photo, s)
            print("  ".join(f"{k}={v}" for k, v in r.items()))
            f.write(time.strftime("%m-%d %H:%M") + "\t" + Path(photo).name + "\t" + "\t".join(f"{k}={v}" for k, v in r.items()) + "\n")
