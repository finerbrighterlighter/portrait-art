import sys
from PIL import Image, ImageDraw
x0, y0, x1, y1, step = map(int, sys.argv[1:6]); out = sys.argv[6]
im = Image.open("src/selfie.webp").convert("RGB").crop((x0, y0, x1, y1))
s = 800 / max(im.size); im = im.resize((int(im.width * s), int(im.height * s))); d = ImageDraw.Draw(im)
for x in range((x0 // step + 1) * step, x1, step):
    X = (x - x0) * s; d.line([(X, 0), (X, im.height)], fill=(255, 0, 0) if x % (step * 5) == 0 else (255, 255, 0), width=1); d.text((X + 2, 2), str(x), fill="red")
for y in range((y0 // step + 1) * step, y1, step):
    Y = (y - y0) * s; d.line([(0, Y), (im.width, Y)], fill=(255, 0, 0) if y % (step * 5) == 0 else (255, 255, 0), width=1); d.text((2, Y + 2), str(y), fill="red")
im.save(out)
