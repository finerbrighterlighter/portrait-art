"""Hero image for the grass selfie: hand-drawn background (from the first attempt) + method A ink person."""
import re
from pathlib import Path
from pa.method_a import build, ROOT
inner = lambda s: re.sub(r"^.*?<svg[^>]*>|</svg>\s*$", "", s, flags=re.S)
bg = (ROOT / "hero/bg_selfie.svg").read_text()
person = build(ROOT / "src/selfie.webp", bg=0)
head = re.match(r"<svg[^>]*>", bg).group(0)
for name, extra in (("hero_selfie_ink", ""),):
    (ROOT / "out" / f"{name}.svg").write_text(head + "\n" + inner(bg) + "\n" + inner(person) + "\n</svg>\n")
flat = build(ROOT / "src/selfie.webp", bg=0, ink=0, bg_ink=0, brow_thin=0.7)
(ROOT / "out/hero_selfie_flat.svg").write_text(head + "\n" + inner(bg) + "\n" + inner(flat) + "\n</svg>\n")
print("ok")
