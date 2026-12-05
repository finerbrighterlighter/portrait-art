"""High-resolution person mask with BiRefNet (segmentation, not generative). Writes src/<stem>.mask.png.
Note: trust_remote_code downloads the model code + weights from the ZhengPeng7/BiRefNet repo and runs them locally on the GPU; owner approved 2026-12-05.
python gen/birefnet_mask.py src/<photo>"""
import sys
from pathlib import Path
import numpy as np, torch
from PIL import Image, ImageOps
from torchvision import transforms
from transformers import AutoModelForImageSegmentation
src = Path(sys.argv[1])
im = ImageOps.exif_transpose(Image.open(src)).convert("RGB")
s = 1600 / max(im.size)
if s < 1: im = im.resize((round(im.width * s), round(im.height * s)), Image.LANCZOS)   # same size as pa.measure.load
m = AutoModelForImageSegmentation.from_pretrained("ZhengPeng7/BiRefNet", trust_remote_code=True).to("cuda").eval().half()
tf = transforms.Compose([transforms.Resize((1024, 1024)), transforms.ToTensor(), transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])
with torch.no_grad():
    pred = m(tf(im).unsqueeze(0).to("cuda").half())[-1].sigmoid().float().cpu()[0, 0]
mask = Image.fromarray((pred.numpy() * 255).astype(np.uint8)).resize(im.size, Image.BILINEAR)
out = src.with_name(src.stem + ".mask.png"); mask.save(out); print(out, im.size)
