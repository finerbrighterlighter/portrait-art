"""Build the illustration: hand-placed background shapes, traced+smoothed person parts, hand-drawn face and details.
Coordinates are pixels of src/selfie.webp (1086 x 1448)."""
import random, re, subprocess
from pathlib import Path
import numpy as np, cv2
from PIL import Image
ROOT = Path(__file__).parent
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
# ---- legs and shoes (not in the cut-out)
out.append(path(smooth([(430, 1190), (690, 1180), (700, 1260), (650, 1290), (610, 1280), (560, 1310), (500, 1320), (470, 1290), (440, 1240)]), C["pants"]))
out.append(path(smooth([(490, 1305), (540, 1300), (548, 1350), (538, 1380), (500, 1384), (486, 1350)]), C["shoe"]))
out.append(path(smooth([(486, 1352), (548, 1348), (540, 1382), (500, 1386)]), C["shoe1"]))
out.append(path(smooth([(615, 1265), (660, 1250), (690, 1300), (688, 1340), (650, 1346), (622, 1310)]), C["shoe"]))
out.append(path(smooth([(624, 1312), (688, 1306), (686, 1342), (648, 1348)]), C["shoe1"]))
# ---- person (traced)
out.append(layer(cv2.erode(P["person"], np.ones((15, 15), np.uint8)) & (1 - P["hair"]), C["skin1"]))
shirt = P["blue"] | P["dark"]
out.append(layer(shirt, C["shirt"]))
tf, body = trace(shirt)
out.append(f'<clipPath id="shirtclip"><path transform="{tf}" d="{" ".join(re.findall(r'd="([^"]+)"', body))}"/></clipPath>')
out.append(f'<rect x="0" y="800" width="{W}" height="{H-800}" fill="url(#check)" clip-path="url(#shirtclip)"/>')
for d in ("M300,1040 Q330,1120 310,1190", "M560,1100 Q600,1150 640,1170", "M650,960 Q680,1000 690,1060", "M380,980 Q350,1010 340,1060"):
    out.append(path(d, "none", f'stroke="{C["shirt2"]}" stroke-width="5" stroke-linecap="round" opacity=".6"'))
out.append(path(smooth([(560, 935), (594, 925), (588, 1000), (570, 1030)]), C["tee"]))
out.append(path("M404,872 Q470,945 560,1030", "none", f'stroke="{C["shirt2"]}" stroke-width="6" stroke-linecap="round"'))
out.append(path("M598,852 Q612,950 572,1032", "none", f'stroke="{C["shirt2"]}" stroke-width="6" stroke-linecap="round"'))
out.append(path("M420,880 Q450,930 470,925", "none", f'stroke="{C["shirt2"]}" stroke-width="4" stroke-linecap="round" opacity=".7"'))
out.append(layer(P["dark"], C["strap"], smooth=1.1))
out.append(layer(P["skin"], C["skin"]))
img = np.array(Image.open(ROOT / "src/selfie.webp").convert("RGB"))
v = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)[..., 2]
hairm = np.zeros((H, W), np.uint8); box = (slice(500, 810), slice(270, 700))
hairm[box] = (v[box] < 75).astype(np.uint8)
hairm = cv2.morphologyEx(hairm, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
hairm = (hairm | P["hair"]) & (1 - cv2.erode(P["skin"], np.ones((7, 7), np.uint8)))
n, cc, st, _ = cv2.connectedComponentsWithStats(hairm)
main = (cc == 1 + np.argmax(st[1:, 4])).astype(np.uint8)
near = cv2.dilate(main, np.ones((21, 21), np.uint8))
keep = [i for i in range(1, n) if st[i, 4] > 25 and near[cc == i].any()]
hairm = np.isin(cc, keep).astype(np.uint8)
out.append(layer(hairm, C["hair"], smooth=1.0, turd=20))
for d in ("M440,575 Q478,592 500,622", "M520,568 Q556,584 572,612", "M392,622 Q410,638 414,664"):
    out.append(path(d, "none", f'stroke="{C["hair1"]}" stroke-width="3" stroke-linecap="round" opacity=".7"'))
# ---- face details (hand-placed)
out.append(path(smooth([(372, 762), (384, 760), (388, 800), (382, 838), (368, 822), (362, 790)]), C["skin1"]))  # left ear
out.append(path(smooth([(622, 728), (640, 720), (646, 760), (634, 794), (622, 792)]), C["skin1"]))  # right ear
out.append(path(smooth([(440, 900), (520, 926), (592, 888), (602, 940), (566, 1000), (480, 960)]), C["skin2"], 'opacity=".4"'))
out.append(path("M412,872 Q470,928 528,924 Q582,914 602,862", "none", f'stroke="{C["skin2"]}" stroke-width="3" stroke-linecap="round" opacity=".5"'))  # under-chin shade
out.append(path(smooth([(402, 722), (430, 712), (468, 716), (476, 724), (440, 722), (408, 730)]), C["hair"]))  # brow L
out.append(path(smooth([(520, 708), (556, 696), (586, 700), (592, 710), (560, 706), (524, 716)]), C["hair"]))  # brow R
for i, (cx, cy, w, h) in enumerate(((444, 750, 46, 15), (551, 733, 50, 16))):
    eye = f"M{cx-w/2},{cy+2} Q{cx-2},{cy-h-2} {cx+w/2},{cy-3} Q{cx+2},{cy+h*0.75} {cx-w/2},{cy+2} Z"
    out.append(f'<clipPath id="e{i}"><path d="{eye}"/></clipPath>')
    out.append(path(eye, C["white"]))
    out.append(f'<g clip-path="url(#e{i})"><circle cx="{cx+2}" cy="{cy-1}" r="{h*0.78:.1f}" fill="#4a3026"/><circle cx="{cx+2}" cy="{cy-1}" r="{h*0.45:.1f}" fill="{C["eye"]}"/></g>')
    out.append(f'<circle cx="{cx+6}" cy="{cy-5}" r="2.6" fill="#ffffff"/>')
    out.append(path(f"M{cx-w/2-1},{cy+2} Q{cx-2},{cy-h-3} {cx+w/2+1},{cy-3}", "none", f'stroke="{C["eye"]}" stroke-width="3.6" stroke-linecap="round"'))
    out.append(path(f"M{cx-w/2+6},{cy-h+1} Q{cx},{cy-h-9} {cx+w/2-2},{cy-h+0}", "none", f'stroke="{C["skin2"]}" stroke-width="2" stroke-linecap="round" opacity=".7"'))
for cx, cy in ((430, 790), (590, 770)):
    out.append(f'<ellipse cx="{cx}" cy="{cy}" rx="26" ry="14" fill="#e58f86" opacity=".18"/>')
out.append(path("M496,740 Q492,780 486,795", "none", f'stroke="{C["skin2"]}" stroke-width="3" stroke-linecap="round"'))
out.append(path(smooth([(470, 808), (488, 796), (502, 804), (516, 796), (536, 806), (520, 816), (502, 820), (484, 816)]), C["skin2"]))  # nose base
out.append(path("M456,842 Q505,858 560,836", "none", f'stroke="{C["lip"]}" stroke-width="6" stroke-linecap="round"'))
out.append(path("M470,852 Q505,866 545,850", "none", f'stroke="{C["skin2"]}" stroke-width="3" stroke-linecap="round" opacity=".6"'))
out.append(path(smooth([(330, 1268), (384, 1282), (376, 1448), (318, 1448), (340, 1360)]), C["skin2"], 'opacity=".45"'))
out.append(path("M150,1300 Q230,1250 330,1262", "none", f'stroke="{C["skin1"]}" stroke-width="5" stroke-linecap="round" opacity=".6"'))
out.append("</svg>")
(ROOT / "out/portrait.svg").write_text("\n".join(out))
print("bytes", sum(map(len, out)))
