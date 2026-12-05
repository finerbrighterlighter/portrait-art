# Portrait illustration from photos: plan

Status: owner is away overnight (2026-12-05). Owner brief: "explore options and how others do it; plan, grill, evaluate; then look for paths to improvement until satisfactory." After the grass selfie, run the two best methods on three more photos.

## Constraints

| Constraint | Source |
|---|---|
| No generative or diffusion models. Code and iterative correction only | Owner |
| Measurement models are allowed: face landmarks, segmentation, face-identity check | Ruling (below) |
| Work in `~/Sandbox/portrait_art`, conda env `portrait_art` | Owner |
| Heavy jobs run under a systemd memory cap, 4 threads | Resource budget |
| Photos are personal. Nothing leaves the machine | Privacy |

## Inputs

| File | Scene |
|---|---|
| `src/selfie.webp` | Top-down selfie on grass above a harbour (main target) |
| `src/bench_edinburgh.jpg` | Sitting on a bench, cap, Edinburgh Law School sign |
| `src/calton_hill.jpg` | Side view, cap backwards, National Monument behind |
| `src/selfie_closeup.jpg` | Close selfie, wind in the hair, harbour behind (EXIF rotation) |

## Candidate methods (from `research/methods.md`)

| ID | Method | Expected look | Likeness | Cost |
|---|---|---|---|---|
| A | Semantic flat: MediaPipe class masks + guided-filter upsampling, 2-4 tones per region, potrace, landmark-drawn face features | Flat vector illustration | High | Low |
| B | A + optimisation: tune region tones, feature shapes and positions against the photo with a scored search | Same, more accurate | Highest | Medium |
| C | vtracer on a smoothed, palette-snapped photo | Posterised photo | Medium | Very low |
| D | primitive-style shape fitting (triangles, ellipses) | Low-poly art | Low | Medium |

LIVE, Im2Vec, SAMVG and painterly rendering are out (see the research report).

## Evaluation

| Metric | Measures | Note |
|---|---|---|
| `id_cos`: SFace cosine similarity, photo face vs. rendered face | Identity (does it look like the owner) | OpenCV zoo SFace; above 0.363 = same person |
| `lm_nme`: MediaPipe landmarks on the render vs. the photo, divided by the eye distance | Face geometry | NaN when no face is found on the render |
| `lpips_face`: LPIPS (AlexNet) on the face crop | Perceptual distance | Lower is better |
| `ssim_*` against the smoothed photo | Structure | Only to compare versions of one method |
| `n_paths`, `size_kb` | Simplicity | |
| My own visual check at 2x, side by side | Taste, artefacts | Final judge |

## Grill

| # | Question | Decision |
|---|---|---|
| 1 | Are face landmarks and segmentation "generation"? | No. They measure the photo; every pixel of the output is a shape that code places. Recorded as a ruling |
| 2 | The segmenter runs at 256 px; edges will be soft and ragged | Upsample the class confidences with a guided filter on the photo, then threshold and smooth the contours |
| 3 | Flat skin with creases traced makes the face look older | Use 3 skin tones from a smoothed face, drop small islands, draw only key features from landmarks |
| 4 | Metrics reward photo-likeness, which pushes back to a posterised photo | Use identity and landmark metrics for likeness, path count for simplicity, and the visual check for style |
| 5 | Detectors may not find the face on a flat render | Report NaN and treat it as a failure for likeness |
| 6 | The pipeline must work on four different photos | Write it as one parameterised pipeline (`pa/`), no per-photo hand coordinates except optional overrides |
| 7 | diffvg on CPU needs a source build, Python 3.7 docs | Skip diffvg. B uses a black-box search (coordinate descent) over a few dozen parameters, scored with the metrics above |
| 8 | Backgrounds are large and busy | Same quantise-and-trace route with stronger smoothing and fewer tones; the person stays the focus |

## Steps

1. Measurement module: EXIF-aware load, landmarks, class masks with guided upsampling.
2. Method C baseline and method A on the grass selfie; score both and the old v0.
3. Iterate A on the grass selfie until the visual check passes and the metrics stop improving.
4. Method B: parameter search on top of A.
5. Run the two best methods on the three other photos; fix what breaks.
6. Write `docs/report.md` with a comparison sheet and scores.
