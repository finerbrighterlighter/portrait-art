"""Build the illustration: hand-placed background shapes, traced+smoothed person parts, hand-drawn face and details.
Coordinates are pixels of src/selfie.webp (1086 x 1448)."""
import random, re, subprocess
from pathlib import Path
import numpy as np, cv2
from PIL import Image
ROOT = Path(__file__).resolve().parent.parent / "legacy" / "v0"  # needs legacy/v0/work/parts.npz: run legacy/v0/segment.py first
W, H = 1086, 1448
P = np.load(ROOT / "work/parts.npz")
C = dict(sky0="#7fb3ea", sky1="#cfe3f6", sea0="#1f5aa6", sea1="#3f7fc4", rock="#d9c7a3", rockg="#8fae5a", rockd="#a68b62",
         marina="#f4f6f8", road="#b9b4ac", hedge0="#3f6b2a", hedge1="#58863a", grass0="#98ad52", grass1="#84a046", grassd="#6e8a37",
         shadow="#5d7f33", hair="#1d1a1c", hair1="#3a3236", skin="#e9b48f", skin1="#d39a74", skin2="#c4865f", lip="#c97a68",
         shirt="#9cc0ee", shirt1="#7fa7dc", shirt2="#6c95cf", check="#ffffff", tee="#f6f4ef", strap="#22242b", pants="#2b2f3a",
         shoe="#f2f2ef", shoe1="#cfcfcb", eye="#1b1515", white="#fbf7f2")

def trace(mask, smooth=1.3, turd=40, scale=1):
    pbm = ROOT / "work/t.pbm"
    Image.fromarray(((1 - mask) * 255).astype(np.uint8)).convert("1").save(pbm)
    svg = subprocess.run(["potrace", str(pbm), "-s", "-o", "-", "-t", str(turd), "-a", str(smooth), "-O", "1.5"],
                         capture_output=True, text=True, check=True).stdout
    return re.search(r"<g transform=\"([^\"]+)\"[^>]*>(.*)</g>", svg, re.S).groups()

def layer(mask, fill, **kw):
    tf, body = trace(mask, **kw)
    body = re.sub(r"<path ", f'<path fill="{fill}" ', body)
    return f'<g transform="{tf}">{body}</g>'

def path(d, fill, extra=""):
    return f'<path d="{d}" fill="{fill}" {extra}/>'

def smooth(pts, closed=True):
    """Catmull-Rom through points -> cubic bezier path."""
    p = pts + pts[:3] if closed else [pts[0]] + pts + [pts[-1]]
    d = f"M{p[1][0]:.0f},{p[1][1]:.0f}"
    n = len(pts) if closed else len(pts) - 1
    for i in range(1, n + 1):
        p0, p1, p2, p3 = p[i - 1], p[i], p[i + 1], p[i + 2]
        c1 = (p1[0] + (p2[0] - p0[0]) / 6, p1[1] + (p2[1] - p0[1]) / 6)
        c2 = (p2[0] - (p3[0] - p1[0]) / 6, p2[1] - (p3[1] - p1[1]) / 6)
        d += f" C{c1[0]:.0f},{c1[1]:.0f} {c2[0]:.0f},{c2[1]:.0f} {p2[0]:.0f},{p2[1]:.0f}"
    return d + (" Z" if closed else "")

out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">',
       '<defs><linearGradient id="sky" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient>'
       '<linearGradient id="sea" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient>'
       '<pattern id="check" width="13" height="13" patternUnits="userSpaceOnUse" patternTransform="rotate(-18)"><path d="M0,0.5H13M0.5,0V13" stroke="#ffffff" stroke-opacity=".45" stroke-width="1.4"/><path d="M0,6.5H13M6.5,0V13" stroke="#4f78b8" stroke-opacity=".25" stroke-width="1"/></pattern>'
       '<linearGradient id="grass" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="%s"/><stop offset="1" stop-color="%s"/></linearGradient></defs>'
       % (C["sky0"], C["sky1"], C["sea0"], C["sea1"], C["grass1"], C["grass0"])]
# ---- background
out.append(f'<rect width="{W}" height="{H}" fill="url(#grass)"/>')
out.append(path("M0,0 H1086 V122 Q543,96 0,140 Z", "url(#sky)"))
for cx, cy, rx in ((180, 22, 90), (420, 14, 60), (690, 30, 110), (930, 18, 70)):
    out.append(f'<ellipse cx="{cx}" cy="{cy}" rx="{rx}" ry="7" fill="#ffffff" opacity=".55"/>')
out.append(path("M0,140 Q543,96 1086,122 V330 H0 Z", "url(#sea)"))
for i in range(14):
    y = 150 + i * 10; out.append(f'<path d="M{60+i*67 % 900},{y} h{40+i*9 % 50}" stroke="#ffffff" stroke-opacity=".25" stroke-width="2"/>')
out.append(path(smooth([(0, 150), (54, 152), (122, 172), (176, 200), (212, 224), (190, 246), (109, 254), (0, 250)]), C["rock"]))
out.append(path(smooth([(0, 150), (54, 152), (122, 170), (160, 192), (100, 190), (0, 178)]), C["rockg"]))
out.append(path(smooth([(1086, 146), (1010, 166), (980, 200), (972, 236), (955, 254), (1086, 262)]), C["rockd"]))
out.append(path(smooth([(1086, 146), (1010, 166), (990, 186), (1040, 180), (1086, 176)]), C["rockg"]))
out.append(path("M922,142 H1000 V146 H922 Z", "#e8e4dc") + path("M934,124 h7 v18 h-7 Z", "#ffffff") + path("M934,124 h7 v5 h-7 Z", "#d8443b"))
out.append(path("M330,276 Q650,284 980,270 L990,300 Q650,316 330,306 Z", "#b9cde0"))
rng = random.Random(3)
for i in range(70):
    x = 340 + i * 9 + rng.randint(-3, 3); top = 215 + rng.randint(0, 40)
    out.append(f'<path d="M{x},{top} V{285 + rng.randint(0, 8)}" stroke="#ffffff" stroke-opacity=".7" stroke-width="1.1"/>')
for i in range(40):
    x = 345 + i * 16 + rng.randint(-4, 4); out.append(f'<rect x="{x}" y="{288 + rng.randint(-6, 6)}" width="{10 + rng.randint(0,6)}" height="5" rx="2" fill="#ffffff"/>')
out.append(path(smooth([(0, 244), (120, 250), (300, 262), (330, 300), (560, 334), (820, 366), (1086, 392), (1086, 420), (0, 420)]), C["grass1"]))
out.append(path("M54,250 Q300,286 543,334 T1086,410 L1086,424 Q800,384 543,346 T40,262 Z", C["road"]))
for x, y, r in ((150, 240, 26), (230, 238, 22), (280, 232, 18), (420, 226, 20), (470, 260, 16), (700, 248, 24), (980, 300, 30), (1050, 290, 26)):
    out.append(f'<ellipse cx="{x}" cy="{y}" rx="{r*.6:.0f}" ry="{r}" fill="{C["hedge1"]}"/>')
hedge_top = [(0, 292), (204, 305), (407, 319), (611, 340), (815, 362), (1086, 396)]
hedge_bot = [(1086, 600), (1018, 572), (882, 530), (747, 476), (611, 434), (407, 400), (204, 367), (0, 340)]
out.append(path(smooth(hedge_top + hedge_bot, closed=True), C["hedge0"]))
for i in range(60):
    t = i / 59; x = t * 1086; y = 292 + t * 104 + rng.randint(-6, 4)
    out.append(f'<ellipse cx="{x:.0f}" cy="{y + 8:.0f}" rx="{20 + rng.randint(0, 14)}" ry="{11 + rng.randint(0, 6)}" fill="{C["hedge1"]}"/>')
def hedge_y(x, pts):
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if min(x0, x1) <= x <= max(x0, x1):
            return y0 + (y1 - y0) * (x - x0) / ((x1 - x0) or 1)
    return pts[-1][1]
for i in range(420):
    x = rng.uniform(0, W); a, b = hedge_y(x, hedge_top), hedge_y(x, hedge_bot[::-1])
    y = rng.uniform(a + 6, b - 4); c = rng.choice([C["hedge1"], "#33591f", "#6a9845"])
    out.append(f'<ellipse cx="{x:.0f}" cy="{y:.0f}" rx="{8 + rng.randint(0, 10)}" ry="{5 + rng.randint(0, 5)}" fill="{c}" opacity=".8"/>')
# grass strokes, skipping the person
person = P["person"]
for i in range(900):
    x, y = rng.randint(0, W - 1), rng.randint(420, H - 1)
    if y < 340 + x * 0.24 or person[min(y + 10, H - 1), x]:
        continue
    l = 6 + (y - 400) / 90
    out.append(f'<path d="M{x},{y} l{rng.uniform(-2,2):.1f},{-l:.1f}" stroke="{C["grassd"]}" stroke-width="{1.2 + (y-400)/700:.1f}" stroke-linecap="round" opacity=".7"/>')
# shadow of the person on the grass
out.append(path(smooth([(0, 1090), (90, 1060), (215, 1080), (240, 1180), (190, 1290), (90, 1330), (0, 1320)]), C["shadow"], 'opacity=".35"'))
out.append(path(smooth([(470, 1300), (640, 1310), (760, 1350), (700, 1380), (520, 1370)]), C["shadow"], 'opacity=".45"'))
out.append("</svg>")
Path(__file__).with_name("bg_selfie.svg").write_text("\n".join(out))
print("bytes", sum(map(len, out)))
