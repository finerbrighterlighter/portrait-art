"""Grid sweep of method A params, scored. Usage: python -m pa.sweep src/photo key=v1,v2 key=v1,v2 ..."""
import itertools, sys, time
from pathlib import Path
from pa.method_a import build, P, ROOT
from pa.score import score
src = Path(sys.argv[1]); grid = {}
for a in sys.argv[2:]:
    k, vs = a.split("="); grid[k] = [type(P[k])(v) for v in vs.split(",")]
rows = []
for combo in itertools.product(*grid.values()):
    over = dict(zip(grid, combo)); tag = "sw_" + "_".join(f"{k}{v}" for k, v in over.items())
    f = ROOT / "work/sweep" / f"{src.stem}_{tag}.svg"; f.parent.mkdir(exist_ok=True)
    t0 = time.time(); f.write_text(build(src, **over)); r = score(src, f); r["sec"] = round(time.time() - t0)
    rows.append((over, r)); print(over, {k: r[k] for k in ("id_cos", "lm_nme", "lpips_face", "n_shapes", "sec")}, flush=True)
rows.sort(key=lambda x: -(x[1]["id_cos"] if x[1]["id_cos"] == x[1]["id_cos"] else -1))
print("BEST", rows[0][0], rows[0][1])
