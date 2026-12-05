"""potrace helpers: binary mask -> SVG path data in pixel coordinates."""
import re, subprocess, tempfile
import numpy as np
from PIL import Image

def mask_paths(mask, smooth=1.2, turd=20, opt=1.0):
    """Return a list of path 'd' strings (pixel coords, y down) for the white areas of mask."""
    with tempfile.NamedTemporaryFile(suffix=".pbm") as f:
        Image.fromarray(((1 - (mask > 0)) * 255).astype(np.uint8)).convert("1").save(f.name)
        svg = subprocess.run(["potrace", f.name, "-b", "svg", "-o", "-", "-t", str(turd), "-a", str(smooth), "-O", str(opt), "--flat"],
                             capture_output=True, text=True, check=True).stdout
    m = re.search(r'<g transform="translate\(([-\d.]+),([-\d.]+)\) scale\(([-\d.]+),([-\d.]+)\)"', svg)
    tx, ty, sx, sy = map(float, m.groups())
    ds = re.findall(r' d="([^"]+)"', svg)
    return [d for d in ds], f"translate({tx},{ty}) scale({sx},{sy})"

def layer(mask, fill, extra="", **kw):
    ds, tf = mask_paths(mask, **kw)
    if not ds:
        return ""
    return f'<path transform="{tf}" fill="{fill}" fill-rule="evenodd" {extra} d="{" ".join(ds)}"/>'
