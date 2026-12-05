"""Build both presets for every photo, score them, write sheets. Usage: python -m pa.run_all [photo ...]"""
import sys, time
from pathlib import Path
from pa.method_a import build, ROOT
from pa.score import score
PRESETS = {"ink": {}, "flat": {"ink": 0, "bg_ink": 0, "brow_thin": 0.7}}
photos = sys.argv[1:] or ["src/selfie.webp", "src/bench_edinburgh.jpg", "src/calton_hill.jpg", "src/selfie_closeup.jpg"]
for ph in photos:
    ph = Path(ph); outs = []
    for name, over in PRESETS.items():
        t0 = time.time(); f = ROOT / "out" / f"{ph.stem}_{name}.svg"; f.write_text(build(ph, **over)); outs.append(f)
        r = score(ph, f); print(ph.stem, name, {k: r[k] for k in ("id_cos", "lm_nme", "lpips_face", "n_shapes", "size_kb")}, f"{time.time()-t0:.0f}s", flush=True)
