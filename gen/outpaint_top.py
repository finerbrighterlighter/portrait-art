"""Estimate hair cut off by the top edge: pad the photo upward and outpaint ONLY the new strip around the head
with Stable Diffusion 1.5 inpainting (local GPU). Visible pixels are kept exactly. Writes 4 candidates.
python gen/outpaint_top.py src/laugh_corridor.jpg 0.12"""
import sys
from pathlib import Path
import numpy as np, cv2, torch
from PIL import Image, ImageOps
from diffusers import StableDiffusionInpaintPipeline
src = Path(sys.argv[1]); pad_frac = float(sys.argv[2]) if len(sys.argv) > 2 else 0.12
im = np.array(ImageOps.exif_transpose(Image.open(src)).convert("RGB")); H, W = im.shape[:2]
# hair columns at the top edge: dark pixels in the first rows
L = cv2.cvtColor(im, cv2.COLOR_RGB2LAB)[..., 0]
cols = np.nonzero((L[:int(H * 0.02)] < 90).mean(0) > 0.5)[0]
cx = int(np.median(cols)) if len(cols) else W // 2
P = int(H * pad_frac)
big = np.zeros((H + P, W, 3), np.uint8); big[P:] = im
big[:P] = cv2.flip(im[:P], 0)  # rough fill outside the head window (background only)
# square window around the head: pad strip + photo below it
S = int(min(W, (H + P) * 0.5)); x0 = int(np.clip(cx - S // 2, 0, W - S)); y0 = 0
win = big[y0:y0 + S, x0:x0 + S].copy()
mask = np.zeros((S, S), np.uint8); mask[:P + 6] = 255  # new strip + small overlap for blending
pipe = StableDiffusionInpaintPipeline.from_pretrained("stable-diffusion-v1-5/stable-diffusion-inpainting", torch_dtype=torch.float16, safety_checker=None).to("cuda")
pipe.enable_attention_slicing()
prompt = sys.argv[3] if len(sys.argv) > 3 else "photo, young man with thick black wavy hair, the top of his head and hair crown, natural hair volume, soft daylight"
neg = "hat, cap, text, watermark, extra head, second face, frame, border, blurry"
out = Path("gen/out"); out.mkdir(exist_ok=True)
for seed in range(4):
    g = torch.Generator("cuda").manual_seed(seed)
    r = pipe(prompt=prompt, negative_prompt=neg, image=Image.fromarray(win).resize((512, 512), Image.LANCZOS),
             mask_image=Image.fromarray(mask).resize((512, 512), Image.NEAREST), num_inference_steps=40, guidance_scale=7.0, generator=g).images[0]
    r = np.array(r.resize((S, S), Image.LANCZOS))
    res = big.copy(); patch = res[y0:y0 + S, x0:x0 + S]
    a = cv2.GaussianBlur((mask > 0).astype(np.float32), (0, 0), 3)[..., None]; a[P:] = 0  # keep every real pixel exactly
    patch[:] = (r * a + patch * (1 - a)).astype(np.uint8)
    Image.fromarray(res).save(out / f"{src.stem}_outpaint_s{seed}.jpg", quality=95)
    Image.fromarray(res[:min(H + P, P + int(H * 0.4)), x0:x0 + S]).save(out / f"{src.stem}_outpaint_s{seed}_head.jpg", quality=90)
    print("seed", seed, flush=True)
