"""Measurement pass: face landmarks (478 points) and multiclass segmentation masks. Writes work/measure.npz + previews."""
from pathlib import Path
import numpy as np, cv2, mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
from PIL import Image
ROOT = Path(__file__).parent
rgb = np.array(Image.open(ROOT / "src/selfie.webp").convert("RGB")); H, W = rgb.shape[:2]
img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
fl = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
    base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models/face_landmarker.task")), num_faces=1))
lm = fl.detect(img).face_landmarks[0]
pts = np.array([[p.x * W, p.y * H] for p in lm])
seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
    base_options=mpt.BaseOptions(model_asset_path=str(ROOT / "models/selfie_multiclass_256x256.tflite")),
    output_confidence_masks=True, output_category_mask=True))
r = seg.segment(img)
conf = np.stack([np.squeeze(m.numpy_view()) for m in r.confidence_masks], -1)  # 0 bg,1 hair,2 body-skin,3 face-skin,4 clothes,5 others
cat = np.squeeze(r.category_mask.numpy_view())
np.savez_compressed(ROOT / "work/measure.npz", pts=pts, conf=conf, cat=cat)
pal = np.array([[150, 150, 150], [30, 20, 20], [230, 160, 120], [250, 200, 160], [120, 160, 230], [200, 60, 200]], np.uint8)
prev = (pal[cat] * .7 + rgb * .3).astype(np.uint8)
for x, y in pts.astype(int): cv2.circle(prev, (x, y), 1, (255, 255, 0), -1)
Image.fromarray(prev).resize((W // 2, H // 2)).save(ROOT / "work/measure.png")
print("landmarks", pts.shape, "classes", {i: int((cat == i).sum()) for i in range(6)})
