"""Two chosen styles per photo -> out/polished/ (SVG + PNG preview)."""
from pathlib import Path
from PIL import Image
from pa.measure import load, ROOT
from pa.score import render
from pa import styles as S
PICK = {"selfie_closeup.jpg": ["station", "mix"], "selfie.webp": ["station", "mix"],
        "bench_edinburgh.jpg": ["lineart", "mix"], "calton_hill.jpg": ["station", "lineart"]}
out = ROOT / "out/polished"; out.mkdir(exist_ok=True)
for photo, sts in PICK.items():
    src = ROOT / "src" / photo; H, W = load(src).shape[:2]
    for s in sts:
        svg = S.poster(src, S.RAMPS[s]) if s in S.RAMPS else S.lineart(src) if s == "lineart" else S.mix(src)
        f = out / f"{src.stem}_{s}.svg"; f.write_text(svg)
        Image.fromarray(render(f, 1200, round(1200 * H / W))).save(f.with_suffix(".png")); print(f.name, len(svg) // 1024, "KB", flush=True)
