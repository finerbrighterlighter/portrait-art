"""Build the README images in docs/img/. Run: conda run -n portrait_art python docs/make_readme_images.py"""
import io
from pathlib import Path
import numpy as np, cv2, cairosvg
from PIL import Image, ImageDraw, ImageOps
from pa.measure import measure, load, ROOT
K, OUT = ROOT / "kit", ROOT / "docs/img"; OUT.mkdir(parents=True, exist_ok=True)

def svg(path, h):
    return Image.open(io.BytesIO(cairosvg.svg2png(url=str(path), output_height=h))).convert("RGB")

def row(ims, h, labels=None, gap=8):
    ims = [i.resize((round(h * i.width / i.height), h)) for i in ims]
    top = 26 if labels else 0
    sh = Image.new("RGB", (sum(i.width for i in ims) + gap * (len(ims) - 1), h + top), "white"); x = 0
    for k, i in enumerate(ims):
        sh.paste(i, (x, top))
        if labels: ImageDraw.Draw(sh).text((x + 4, 6), labels[k], fill=(0, 32, 91))
        x += i.width + gap
    return sh

def save(im, name, w=1400):
    if im.width > w: im = im.resize((w, round(im.height * w / im.width)), Image.LANCZOS)
    im.save(OUT / name, quality=85, optimize=True)

# 1 hero: engraving across photos
names = ["closeup", "hood", "boat", "calton", "laugh", "scrubs"]
save(row([svg(K / n / "engraving" / f"{n}_engraving_station.svg", 420) for n in names], 420), "hero.jpg")
# 2 styles on one photo
st = ["engraving", "engraving_bold", "engraving_scene", "halftone", "stipple"]
save(row([svg(K / "closeup" / s / f"closeup_{s}_station.svg", 380) for s in st], 380, st), "styles.jpg")
# 3 palettes
pal = ["station", "yellow", "ink", "red", "sepia", "night", "chalk"]
save(row([svg(K / "eyes" / "engraving" / f"eyes_engraving_{p}.svg", 300) for p in pal], 300, pal), "palettes.jpg")
# 4 photo -> engraving pairs
pairs = []
for n, f in (("closeup", "selfie_closeup.jpg"), ("boat", "t_boat.jpg"), ("calton", "calton_hill.jpg")):
    pairs += [Image.fromarray(load(ROOT / "src" / f)), svg(K / n / "engraving" / f"{n}_engraving_station.svg", 400)]
save(row(pairs, 400), "photo_to_engraving.jpg")
# 5 gen: outpaint before / after / engraving
for stem, n, f in (("laugh_corridor", "laugh", "laugh_corridor_outpaint.jpg"), ("t_shrine", "shrine", "t_shrine_outpaint.jpg")):
    orig = load(ROOT / "src" / (stem + ".jpg")); outp = load(ROOT / "src" / f); P = outp.shape[0] - orig.shape[0]
    _, pts, _, cat = measure(ROOT / "src" / (stem + ".jpg")); xs = np.nonzero(cat != 0)[1]; cx = int(np.median(xs))
    w = int(orig.shape[1] * 0.42); x0 = int(np.clip(cx - w // 2, 0, orig.shape[1] - w)); h = int(orig.shape[0] * 0.45)
    a = np.full((h + P, w, 3), 255, np.uint8); a[P:] = orig[:h, x0:x0 + w]
    b = outp[:h + P, x0:x0 + w].copy(); cv2.line(b, (0, P), (w, P), (255, 0, 0), 2)
    eng = svg(K / n / "engraving" / f"{n}_engraving_station.svg", outp.shape[0])
    c = np.array(eng)[:h + P, x0:x0 + w]
    save(row([Image.fromarray(a), Image.fromarray(b), Image.fromarray(c)], 420,
             ["photo (cut at top)", "outpaint (strip above red line)", "engraving"]), f"gen_outpaint_{n}.jpg")
# 6 gen: cut-out masks (segmenter outline red, BiRefNet outline cyan)
from pa.measure import classes
tiles = []
for n, f in (("pout", "t_pout.jpg"), ("scrubs", "t_scrubs.jpg"), ("shrine", "t_shrine_outpaint.jpg")):
    rgb = load(ROOT / "src" / f); _, seg = classes(rgb); _, _, _, cat = measure(ROOT / "src" / f); o = rgb.copy()
    for m_, col in ((seg != 0, (255, 40, 40)), (cat != 0, (0, 230, 255))):
        cs, _ = cv2.findContours(m_.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE); cv2.drawContours(o, cs, -1, col, max(3, rgb.shape[1] // 250))
    tiles.append(Image.fromarray(o))
save(row(tiles, 460, ["pout: dark shirt on dark room", "scrubs: colleague + arm gap", "shrine: passers-by"]), "gen_cutout.jpg")
# 7 logo + wallpaper
lg = Image.open(K / "logo" / "logo_badge_station_256.png").convert("RGBA"); ln = Image.open(K / "logo" / "logo_badge_night_256.png").convert("RGBA")
wp = Image.open(K / "wallpapers" / "wallpaper_desktop_2560x1440_night.png").convert("RGB")
canvas = Image.new("RGB", (256 * 2 + 30, 256), "white"); canvas.paste(lg, (0, 0), lg); canvas.paste(ln, (286, 0), ln)
save(row([canvas, wp], 300), "logo_wallpaper.jpg")
print(sorted(p.name for p in OUT.iterdir()))
