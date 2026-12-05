# Portrait illustration: overnight report (2026-12-05)

The pipeline turns a photo into a flat vector illustration with code only. It uses no generative model. Measurement models locate the face and the body parts; every shape in the SVG comes from tracing or from drawing code.

Results: `out/final/` (SVG + 1200 px PNG for each image, and `contact_sheet.png`).

## Pipeline (method A)

```mermaid
flowchart LR
  P[Photo] --> M[measure.py: EXIF-upright load, 478 face landmarks, 6 class masks, guided-filter edges]
  M --> R[Regions: hair, face skin, body skin, clothes, accessories, background]
  R --> T[Per region: colour materials, then cel-shade bands, potrace]
  P --> X[XDoG ink lines, scaled to face size]
  X --> S[Skeleton to smooth vector strokes]
  M --> F[Face features from landmarks: eye whites, irises, brows, mouth]
  T --> O[SVG]
  S --> O
  F --> O
```

## Presets

| Preset | Look | Use |
|---|---|---|
| `ink` | Flat colour, hand-drawn-looking ink lines, clean brows | Best likeness |
| `flat` | Flat colour, all face features drawn from landmarks, no lines | Cleanest, more stylised |
| `hero_selfie_*` | The grass selfie only: hand-drawn landscape from the first attempt + the preset's person | The best-looking single image |

## Scores

`id_cos` is the SFace identity similarity between photo and illustration. OpenCV's "same person" threshold is 0.363. `nan` means the face detector found no face in the illustration.

| Image | ink | flat | hero ink | hero flat |
|---|---|---|---|---|
| Grass selfie | 0.309 | 0.253 | 0.317 | 0.252 |
| Bench | 0.315 | 0.178 | – | – |
| Calton Hill (side view) | 0.207 | nan | – | – |
| Close-up selfie | nan | nan | – | – |

Reference points on the grass selfie:

| Version | id_cos |
|---|---|
| First attempt (v0) | 0.084 |
| Posterised photo trace (method C, 1 MB) | 0.342 |
| Raw ink lines on the face, no cleanup | 0.41 at best |

## What changed the result most

| Change | Effect |
|---|---|
| Ink lines from XDoG on hair, face, clothes | Identity 0.24 to 0.41; hair gets real texture |
| Nose drawn (nostrils) | Identity 0.10 to 0.19 in the flat style |
| Shadows only where skin is clearly darker | Face stops looking older and blotchy |
| Colour materials before shading | Strap, trousers, white tee and cap keep their own colours |
| Small islands merged into neighbours | No holes or spots of wrong colour |
| Line detail and line length scaled to the eye distance | One setting works for small and large faces |

## Rulings (decisions made while the owner was away)

| Ruling | Why | Cost if wrong |
|---|---|---|
| Face landmarks, segmentation and face-identity models are allowed | They measure the photo; they draw nothing | Owner may want a stricter rule; method C works without them |
| vtracer dropped as the baseline | vtracer 1.0 dropped the person from the grass selfie in both modes | A tuned vtracer might do better |
| diffvg not built | CPU build is risky; a parameter search gave the same "optimisation" role in seconds | Gradient refinement could add likeness |
| Clean brows, ink mouth in the `ink` preset | Best balance: clean brows look younger; the ink mouth keeps the smirk (identity 0.31 against 0.27 with both clean) | Owner may prefer raw ink (0.34) or fully clean |
| Two methods for the other photos = the `ink` and `flat` presets | Both beat method C on looks; C is a posterised photo, not an illustration | Owner may count presets as one method |

## Known limits

- The close-up illustrations do not register as a face for the identity detector, so that score is missing.
- Shirt check patterns become loose stripes in the `ink` preset.
- Background text and very small details (sign text, marina boats) are lost.
- Side views draw only one eye; the far side of the face is not drawn.
- One `pa.sheet` run hung at 0 % CPU once; a rerun worked. Cause not found.

## How to run

1. Activate nothing; use `conda run`: `~/miniconda3/bin/conda run -n portrait_art --cwd ~/Sandbox/portrait_art python -m pa.run_all`.
2. For one photo and custom settings: `python -m pa.method_a src/<photo> --tag=NAME key=value ...`.
3. Score: `python -m pa.score src/<photo> out/<file>.svg`.
4. Compare: `python -m pa.sheet work/x.png src/<photo> a.svg b.svg [--face]`.
5. Hero image: `python -m hero.make_hero`, then `python -m pa.final_sheet`.

## Exploration round 2 (2026-12-05): tone-plane styles

Owner feedback: only the side view (Calton Hill) was acceptable. Finding: big, clean tone planes and real lines from the photo look like the owner; drawn features do not. Code: `pa/styles.py`. Results: `out/explore/` (SVG + PNG, `contact_sheet.png`).

| Style | Build |
|---|---|
| `poster` | Person posterised into 4 tones (Fairey ramp: navy, red, blue-grey, cream). Levels per region: hair darkest, face 4 levels, clothes smoothed 3 levels. Flat background with faint context lines |
| `station` | Same as `poster` with the duck_station ramp (navy, blue, yellow, cream) |
| `lineart` | Vector strokes only: fine lines on face, coarser on hair and clothes, a heavy silhouette, faint background lines |
| `mix` | `lineart` strokes in navy over a light station-colour poster |
| `planes` | Method A without drawn features. Rejected: the face turns to mush |

## Polish round (2026-12-05)

Two styles per photo, in `out/polished/` (SVG + PNG preview). Built by `python -m pa.polish`.

| Photo | Styles |
|---|---|
| Close-up | station, mix |
| Grass selfie | station, mix |
| Bench | lineart, mix |
| Calton Hill | station, lineart |

Changes: background lines keep only long pieces; hair and face lines drop short pieces (no loops, no crackle); stricter face highlight; clothes merge larger islands; accessories (caps, shoes) take tones by brightness. Known limit: in the side view the eye distance is small, so the face-line filter is weak and the face keeps some crackle.

## Midway styles and the portrait kit (2026-12-05)

Owner goal: one duck_station CV tile, "midway" between photo and illustration, later reused for wallpapers, logo, themes and clipart. Web research: `research/styles_catalogue.md` (20 styles, refs in `research/refs/`). Prototypes: halftone, stipple, engraving (`pa/midway.py`, `pa/engrave.py`). Owner ranking: engraving, then halftone, then stipple. Owner note: tight face crops lost the composition, so the kit uses the full photos.

The kit is in `kit/` (see `kit/README.md`), built by `python -m pa.kit`.

| Decision | Choice |
|---|---|
| Main style | Engraving, wrap mode, 36 lines across the face |
| Size control | Quarter-pixel integer relative paths + RDP: 98 KB -> 22 KB gzip on the close-up |
| Dark palettes | Built from inverted masters (ink = lightness) |
| Logo | Round badge for avatars, 128 px and up; favicons stay the duck |
| Wallpapers | Desktop from Calton Hill (full figure), phone from the close-up |

Fixes for the corridor photo (`laugh`): (1) `grow_hair` adds dark, near-neutral pixels that connect to the detected hair (segmenter missed hair over dark windows); growth stays where the hair model gives at least weak evidence. (2) `close_crown`: when the hair touches the top edge, the canvas gets paper above and a low dome in the hair tone closes the head. The dome follows the hair width just below the edge; the real crown is not in the photo.
Update: `grow_hair` is switched off. On the corridor photo the dark windows have the same lightness and colour as the hair (L 27-57, chroma < 6), and the owner marked the window pieces as wrong. The segmenter's own hair mask plus `close_crown` is the final setting.
Update: the owner allowed a generative model only to estimate the hair hidden by the top edge. `gen/outpaint_top.py` (conda env `portrait_gen`, Stable Diffusion 1.5 inpainting, local RTX 4050, fp16) pads the photo by 12 % and outpaints only the new strip around the head; every real pixel is kept. Seed 0 of 4 is used: `src/laugh_corridor_outpaint.jpg`. The kit's `laugh` portraits now build from it; `close_crown` no longer triggers.
