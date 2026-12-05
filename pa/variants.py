"""Colour variants: poster tones with several ramps, mix with several fill ramps. Sheets in out/variants/."""
from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from pa.measure import load, ROOT
from pa.score import render
from pa import styles as S
POSTER = {"natural": ["#2b1d1a", "#8a5a44", "#d9a07e", "#f6e6d6"],
          "mono": ["#1b1f2a", "#5c6475", "#aab2c0", "#f4f4f2"],
          "teal_coral": ["#12343b", "#e0644c", "#6fb3b0", "#f4ecdf"],
          "navy_red": ["#00205b", "#ba0c2f", "#9fb4d8", "#ffffff"],
          "forest": ["#1e3328", "#4f7a5a", "#c9b37a", "#f3ecd9"],
          "fairey": S.RAMPS["poster"]}
MIX = {"natural": (("#c9a08a", "#e3bfa6", "#f2dccb", "#fbf1e8"), "#3a2620", "#fbf6f0"),
       "mono": (("#b9c0cc", "#d5dae2", "#e8ebf0", "#f8f9fb"), "#1b2230", "#ffffff"),
       "sage": (("#a9bfae", "#c9d8c8", "#e3ebdf", "#f6f8f2"), "#1f3a2e", "#fbfaf5"),
       "blush": (("#d9a3a0", "#ecc4bd", "#f6e0d8", "#fdf3ee"), "#4a2230", "#fffaf7")}

def mix_variant(src, ramp, line, bg):
    rgb, pts, cat, H, W, iod, area = S.setup(src); person = cat != 0
    lvl = S.region_levels(rgb, cat, iod, area)
    o = S.svg_head(W, H, bg) + [S.bg_lines(rgb, cat, iod, H, W, line, 0.3)] + S.tone_layers(lvl, person, list(ramp), area)
    lines, _ = S.ink_strokes(rgb, cat, iod, H, W, line)
    return "\n".join(o + lines + ["</svg>"])

def sheet(name, tiles, cols=3, tw=380):
    ims = []
    for n, a in tiles:
        im = Image.fromarray(np.ascontiguousarray(a)); im = im.resize((tw, round(tw * im.height / im.width))); ImageDraw.Draw(im).text((6, 6), n, fill="red"); ims.append(im)
    th = ims[0].height; rows = (len(ims) + cols - 1) // cols
    sh = Image.new("RGB", (cols * tw, rows * th), "white")
    for i, im in enumerate(ims): sh.paste(im, ((i % cols) * tw, (i // cols) * th))
    sh.save(ROOT / "out/variants" / f"{name}.png")

out = ROOT / "out/variants"; out.mkdir(exist_ok=True)
for photo in ["selfie_closeup.jpg", "selfie.webp", "calton_hill.jpg"]:
    src = ROOT / "src" / photo; rgb = load(src); H, W = rgb.shape[:2]; tiles = []
    for n, r in POSTER.items():
        f = out / f"{src.stem}_poster_{n}.svg"; f.write_text(S.poster(src, r)); tiles.append((n, render(f, W, H)))
    sheet(f"{src.stem}_poster", tiles); print(src.stem, "poster", flush=True)
for photo in ["selfie_closeup.jpg", "bench_edinburgh.jpg"]:
    src = ROOT / "src" / photo; rgb = load(src); H, W = rgb.shape[:2]; tiles = []
    for n, (r, l, b) in MIX.items():
        f = out / f"{src.stem}_mix_{n}.svg"; f.write_text(mix_variant(src, r, l, b)); tiles.append((n, render(f, W, H)))
    sheet(f"{src.stem}_mix", tiles, cols=2 if H > W else 2, tw=460 if H > W else 560); print(src.stem, "mix", flush=True)
