import subprocess, sys, io
from PIL import Image
w = 543; a = Image.open("src/selfie.webp").convert("RGB").resize((w, 724))
b = Image.open(io.BytesIO(subprocess.run(["rsvg-convert", "-w", str(w), "out/portrait.svg"], capture_output=True, check=True).stdout)).convert("RGB")
c = Image.new("RGB", (w * 2, 724)); c.paste(a, (0, 0)); c.paste(b, (w, 0)); c.save(sys.argv[1])
if len(sys.argv) > 2:  # zoom crop x0 y0 x1 y1 in src px
    x0, y0, x1, y1 = map(int, sys.argv[2:6])
    a = Image.open("src/selfie.webp").convert("RGB").crop((x0, y0, x1, y1))
    b = Image.open(io.BytesIO(subprocess.run(["rsvg-convert", "-w", "1086", "out/portrait.svg"], capture_output=True, check=True).stdout)).convert("RGB").crop((x0, y0, x1, y1))
    c = Image.new("RGB", (a.width * 2, a.height)); c.paste(a, (0, 0)); c.paste(b, (a.width, 0)); c.save(sys.argv[1].replace(".png", "_zoom.png"))
