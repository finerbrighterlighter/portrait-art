"""Portrait kit builder: python -m pa.kit  ->  kit/
Masters per photo: engraving, engraving_scene, engraving_bold, halftone, stipple (two colours: ink on paper).
Each master is written themable (CSS variables --pk-ink / --pk-paper with defaults), transparent, and in fixed palettes."""
import gzip, io, json, re, time
from pathlib import Path
import numpy as np, cv2, cairosvg
from scipy.spatial import cKDTree
from PIL import Image, ImageDraw
from pa.measure import measure, ROOT
from pa.midway import prep, INK, PAPER
from pa.engrave import engrave

KIT = ROOT / "kit"
PALETTES = {"station": ("#00205b", "#fff6c8"), "ink": ("#111111", "#ffffff"), "red": ("#ba0c2f", "#ffffff"),
            "yellow": ("#00205b", "#ffdc00"), "sepia": ("#3b2a1d", "#f3e9d6")}
DARK = {"night": ("#fff6c8", "#00205b"), "chalk": ("#f2f2f2", "#111111")}   # light ink on dark paper: built from an inverted master
PHOTOS = {"closeup": "selfie_closeup.jpg", "grass": "selfie.webp", "bench": "bench_edinburgh.jpg", "calton": "calton_hill.jpg",
          "laugh": "laugh_corridor_outpaint.jpg", "pout": "t_pout.jpg", "eyes": "t_eyes.jpg", "hood": "t_hood.jpg",
          "labcoat": "t_labcoat.jpg", "shrine": "t_shrine_outpaint.jpg", "boat": "t_boat.jpg", "egg": "t_egg.jpg",
          "scrubs": "t_scrubs.jpg", "steps": "t_steps.jpg", "ayutthaya": "t_ayutthaya.jpg"}
Q = 4

def face_h(src, W):
    rgb, pts, conf, cat = measure(src); s = W / rgb.shape[1]
    return np.ptp(pts[:, 1]) * s if pts is not None else W * 0.25

def dots_svg(W, H, dots):
    """dots: list of (x, y, r). Grouped by radius bucket into round-cap zero-length strokes (compact)."""
    buckets = {}
    for x, y, r in dots:
        k = round(r * 4) / 4
        if k > 0: buckets.setdefault(k, []).append((x, y))
    o = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}">', f'<rect width="{W}" height="{H}" fill="{PAPER}"/>',
         f'<g transform="scale({1/Q})" fill="none" stroke="{INK}" stroke-linecap="round">']
    for k, pts in sorted(buckets.items()):
        d = "".join(f"M{int(x*Q)} {int(y*Q)}h0" for x, y in pts)
        o.append(f'<path stroke-width="{2*k*Q:g}" d="{d}"/>')
    return "\n".join(o + ["</g>", "</svg>"])

def halftone(src, W=1000, angle=45, invert=False):
    d, person, W, H = prep(src, W=W, invert=invert); cell = float(np.clip(face_h(src, W) / 24, 5, 14))
    ds = cv2.GaussianBlur(d, (0, 0), cell / 3); c, s = np.cos(np.radians(angle)), np.sin(np.radians(angle)); R = int(np.hypot(W, H)); dots = []
    for u in np.arange(-R, R, cell):
        for v in np.arange(-R, R, cell):
            x, y = W / 2 + u * c - v * s, H / 2 + u * s + v * c
            if 0 <= x < W and 0 <= y < H:
                r = cell * 0.62 * np.sqrt(ds[int(y), int(x)])
                if r > 0.4: dots.append((x, y, r))
    return dots_svg(W, H, dots)

def stipple(src, W=800, n=9000, iters=22, seed=0, invert=False):
    d, person, W, H = prep(src, W=W, invert=invert); rng = np.random.default_rng(seed); w = cv2.GaussianBlur(d, (0, 0), 1.0) ** 1.6 + 1e-4
    idx = rng.choice(W * H, n, p=w.ravel() / w.sum()); P = np.c_[idx % W, idx // W].astype(float) + rng.random((n, 2))
    ys, xs = np.mgrid[0:H, 0:W]; px = np.c_[xs.ravel(), ys.ravel()].astype(float); wf = w.ravel()
    for _ in range(iters):
        lab = cKDTree(P).query(px, workers=8)[1]; m = np.bincount(lab, wf, n)
        ok = m > 0; P[ok] = np.c_[np.bincount(lab, wf * px[:, 0], n)[ok] / m[ok], np.bincount(lab, wf * px[:, 1], n)[ok] / m[ok]]
    lab = cKDTree(P).query(px, workers=8)[1]; dark = np.bincount(lab, d.ravel(), n) / np.maximum(np.bincount(lab, None, n), 1)
    sc = W / 600
    return dots_svg(W, H, [(x, y, (0.5 + 1.6 * k) * sc) for (x, y), k in zip(P, dark) if k > 0.06])

def variants(svg, dark_svg=None):
    """themable, transparent and fixed palettes from a master that uses INK / PAPER."""
    out = {"themable": svg.replace(INK, "var(--pk-ink, #00205b)").replace(f'fill="{PAPER}"', 'fill="var(--pk-paper, #fff6c8)"')}
    out["transparent"] = re.sub(r'<rect width="[\d.]+" height="[\d.]+" fill="' + PAPER + '"/>\n', "", svg).replace(INK, "var(--pk-ink, #00205b)")
    for name, (ink, paper) in PALETTES.items():
        out[name] = svg.replace(INK, ink).replace(f'fill="{PAPER}"', f'fill="{paper}"')
    if dark_svg:
        out["transparent_dark"] = re.sub(r'<rect width="[\d.]+" height="[\d.]+" fill="' + PAPER + '"/>\n', "", dark_svg).replace(INK, "var(--pk-ink, #fff6c8)")
        for name, (ink, paper) in DARK.items():
            out[name] = dark_svg.replace(INK, ink).replace(f'fill="{PAPER}"', f'fill="{paper}"')
    return out

def inner(svg):
    """Strip the outer <svg> and the paper rect: content only."""
    body = re.sub(r"^<svg[^>]*>\n?|</svg>\s*$", "", svg.strip())
    return re.sub(r'<rect width="[\d.]+" height="[\d.]+" fill="[^"]+"/>\n?', "", body, count=1)

def viewbox(svg):
    return tuple(float(v) for v in re.search(r'viewBox="0 0 ([\d.]+) ([\d.]+)"', svg).groups())

def wallpaper(master, W, H, fit, ink, paper, align="right"):
    w0, h0 = viewbox(master); s = (H / h0) if fit == "height" else (W / w0); w, h = w0 * s, h0 * s
    x = (W - w - W * 0.06) if align == "right" else (W - w) / 2; y = H - h
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" width="{W}" height="{H}"><rect width="{W}" height="{H}" fill="{paper}"/>'
            f'<svg x="{x:.0f}" y="{y:.0f}" width="{w:.0f}" height="{h:.0f}" viewBox="0 0 {w0:g} {h0:g}">{inner(master).replace(INK, ink)}</svg></svg>')

def png(svg, w):
    return Image.open(io.BytesIO(cairosvg.svg2png(bytestring=svg.encode(), output_width=w))).convert("RGBA")

def main():
    t0 = time.time()
    manifest = {"version": 1, "default": {"photo": "closeup", "style": "engraving", "variant": "transparent",
                                         "why": "one face tile on duck_station; recolour with a CSS mask (kit/README.md)"},
                "palettes": {k: {"ink": a, "paper": b, "master": "inverted" if k in DARK else "normal"} for k, (a, b) in {**PALETTES, **DARK}.items()},
                "styles": {"engraving": "main; tiles and pages", "engraving_bold": "small tiles 190-240 px", "engraving_scene": "with the place, wide images",
                           "halftone": "bold graphic alternative", "stipple": "print-like detail"},
                "variants": {"themable": "inline SVG, --pk-ink / --pk-paper", "transparent": "CSS mask, light themes",
                             "transparent_dark": "CSS mask, light ink on dark paper", "<palette>": "fixed colours"},
                "portraits": {}, "logo": {}, "wallpapers": {}}
    for key, photo in PHOTOS.items():
        src = ROOT / "src" / photo
        build = {"engraving": lambda inv: engrave(src, "wrap", n_face=36, min_gap=3.8, width=1000, invert=inv),
                 "engraving_scene": lambda inv: engrave(src, "wrap", n_face=36, bg=0.4, min_gap=3.8, width=1000, invert=inv),
                 "engraving_bold": lambda inv: engrave(src, "wrap", n_face=26, min_gap=4.5, width=1000, invert=inv),
                 "halftone": lambda inv: halftone(src, invert=inv), "stipple": lambda inv: stipple(src, invert=inv)}
        masters = {k: (f(False), f(True)) for k, f in build.items()}
        mk = src.with_name(src.stem + ".mask.png")
        manifest["portraits"][key] = {"_source": {"photo": photo, "mask": mk.name if mk.exists() else None,
                                                  "outpaint": "outpaint" in photo}}
        for style, (svg, dsvg) in masters.items():
            d = KIT / key / style; d.mkdir(parents=True, exist_ok=True); entry = {}
            for v, s in variants(svg, dsvg).items():
                f = d / f"{key}_{style}_{v}.svg"; f.write_text(s); entry[v] = {"file": str(f.relative_to(KIT)), "gzip_kb": round(len(gzip.compress(s.encode(), 9)) / 1024, 1)}
            png(variants(svg)["station"], 1200).convert("RGB").save(d / f"{key}_{style}_preview.png")
            w0, h0 = viewbox(svg); entry["_viewbox"] = [w0, h0]
            manifest["portraits"][key][style] = entry; print(key, style, entry["themable"]["gzip_kb"], "KB gz", f"{time.time()-t0:.0f}s", flush=True)
    # logo: round badge from the close-up head (avatars, 128 px and up)
    L = KIT / "logo"; L.mkdir(exist_ok=True)
    for inv, pal in ((False, PALETTES["station"]), (True, DARK["night"])):
        head = engrave(ROOT / "src" / "tile_closeup.png", "wrap", n_face=20, min_gap=4, width=600, maxw=1.0, minw=0.12, invert=inv)
        w0, h0 = viewbox(head); rgb_, pts_, _, cat_ = measure(ROOT / "src" / "tile_closeup.png"); s_ = w0 / rgb_.shape[1]
        cx, cy = pts_[:, 0].mean() * s_, pts_[:, 1].mean() * s_ - 0.05 * h0; r = min(w0 * 0.5, np.ptp(pts_[:, 1]) * s_ * 1.15)
        body = inner(head).replace(INK, pal[0])
        badge = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{cx-r:.0f} {cy-r:.0f} {2*r:.0f} {2*r:.0f}" width="512" height="512">'
                 f'<defs><clipPath id="c"><circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r*0.96:.0f}"/></clipPath></defs>'
                 f'<circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r:.0f}" fill="{pal[0]}"/><circle cx="{cx:.0f}" cy="{cy:.0f}" r="{r*0.96:.0f}" fill="{pal[1]}"/>'
                 f'<g clip-path="url(#c)">{body}</g></svg>')
        tag = "night" if inv else "station"; (L / f"logo_badge_{tag}.svg").write_text(badge)
        for size in (64, 128, 256, 512): png(badge, size).save(L / f"logo_badge_{tag}_{size}.png")
    # wallpapers: desktop = Calton Hill full figure (no cut edges), phone = close-up (cuts fall on the screen edges)
    Wp = KIT / "wallpapers"; Wp.mkdir(exist_ok=True)
    srcs = {"desktop_2560x1440": ("calton_hill.jpg", 2560, 1440, "height", "right"), "phone_1170x2532": ("selfie_closeup.jpg", 1170, 2532, "width", "center")}
    for tag, (photo, W, H, fit, al) in srcs.items():
        for name, (ink, paper), inv in (("station", PALETTES["station"], False), ("ink", PALETTES["ink"], False), ("night", DARK["night"], True)):
            mm = engrave(ROOT / "src" / photo, "wrap", n_face=36, min_gap=3.8, width=1000, invert=inv)
            s2 = wallpaper(mm, W, H, fit, ink, paper, al); (Wp / f"wallpaper_{tag}_{name}.svg").write_text(s2)
            png(s2, W).convert("RGB").save(Wp / f"wallpaper_{tag}_{name}.png")
    manifest["logo"] = {p.stem: str(p.relative_to(KIT)) for p in sorted((KIT / "logo").glob("logo_badge_*.svg"))}
    manifest["wallpapers"] = {p.stem: str(p.relative_to(KIT)) for p in sorted((KIT / "wallpapers").glob("*.svg"))}
    (KIT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    contact_sheet(); readme_sizes(manifest); print("done", f"{time.time()-t0:.0f}s")

STYLES = ["engraving", "engraving_bold", "engraving_scene", "halftone", "stipple"]

def contact_sheet(th=260):
    rows = []
    for key in PHOTOS:
        r = []
        for s in STYLES:
            im = Image.open(KIT / key / s / f"{key}_{s}_preview.png").convert("RGB"); im = im.resize((round(th * im.width / im.height), th))
            ImageDraw.Draw(im).text((4, 4), f"{key} {s}", fill="red"); r.append(im)
        rows.append(r)
    sh = Image.new("RGB", (max(sum(i.width for i in r) for r in rows), th * len(rows)), "white")
    for y, r in enumerate(rows):
        x = 0
        for im in r: sh.paste(im, (x, y * th)); x += im.width
    sh.save(KIT / "contact_sheet.png")

def readme_sizes(manifest):
    p = KIT / "README.md"; t = p.read_text()
    lines = ["| Photo | engraving | bold | scene | halftone | stipple |", "|---|---|---|---|---|---|"]
    for key, st in manifest["portraits"].items():
        lines.append(f"| {key} | " + " | ".join(f"{st[s]['themable']['gzip_kb']} KB" for s in STYLES) + " |")
    s0 = t.index("## Sizes"); s1 = t.index("## Palettes")
    t = t[:s0] + "## Sizes (themable SVG, gzip)\n\n" + "\n".join(lines) + "\n\n" + t[s1:]
    p.write_text(t)

if __name__ == "__main__":
    main()
