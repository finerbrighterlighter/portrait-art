# Photo-to-vector portrait: methods research

As of 2026-12-05. Scope: make a flat SVG illustration of one selfie (1086x1448) with code and iterative correction. Generative models (diffusion, text-to-image, img2img, CLIPDraw, VectorFusion) are out of scope. Measurement models (landmarks, segmentation, edges) and shape fitting against the photo are in scope.

Runtime values marked "est." are my estimates for a 16-core CPU. The sources do not give them.

## 1. Classic tracers

| Tool | Colour | Licence | Python install | Settings that matter | Fit for portraits |
|---|---|---|---|---|---|
| potrace | 1-bit only; colour needs one pass per tone | GPL-2.0+ ([man page](https://potrace.sourceforge.net/potrace.1.html)) | `pip install potracer` (pure Python, about 500x slower than C) ([PyPI](https://pypi.org/project/potracer)); `pypotrace` needs `libpotrace-dev` ([PyPI](https://pypi.org/project/pypotrace/0.2)) | `turdsize` (speckle px), `alphamax` (default 1; 0 = polygon, >4/3 = all smooth), `opttolerance` (default 0.2; higher = fewer segments), `turnpolicy` ([man page](https://potrace.sourceforge.net/potrace.1.html)) | Best edge smoothness per mask. Quality depends on the mask: a jagged mask gives a jagged path. |
| vtracer | Colour, stacked or cutout layers | MIT ([GitHub](https://github.com/visioncortex/vtracer)) | `pip install vtracer` (1.0.0, Python >=3.8) ([PyPI](https://pypi.org/pypi/vtracer/json)) | `filter_speckle`=4, `color_precision`=6, `layer_difference`=16, `corner_threshold`=60, `splice_threshold`=45, `mode`=spline, new `palette=[...]`, `max_colors`, `simplify` (1-2.5 px) ([PyPI](https://pypi.org/pypi/vtracer/json)) | Best visual quality among tools in a 2023 review, but many paths ([review](https://arxiv.org/html/2306.06441)). On a raw photo it gives hundreds of small paths. The fixed `palette` option lets you force a flat illustration palette. |
| AutoTrace | Colour + centreline | LGPL-2.1 ([GitHub](https://github.com/autotrace/autotrace)) | `pip install pyautotrace` (Python >=3.9) ([PyPI](https://pypi.org/project/pyautotrace)) | colour count, despeckle, `-centerline` | Centreline mode is useful for single-stroke line art (brows, mouth). |
| Inkscape Trace Bitmap | Colours/Grays multi-scan (octree quantise, one potrace pass per colour) | GPL | CLI only | Scans, Smooth (Gaussian pre-blur), Stack scans, Remove background ([guide](https://docs.huihoo.com/inkscape/guide-2nd/html/Trace-Multi.html), [EMSL](https://wiki.evilmadscientist.com/Post_process_trace_bitmap)) | Same engine as potrace. Octree colours ignore semantics, so skin and shirt share tones. |
| Adobe Image Trace | Presets: High/Low Fidelity Photo, 6/16 Colors; 29.3 adds gradients and shapes | Proprietary | none | Paths, Corners, Noise (20-50 px for high-res) ([Adobe](https://helpx.adobe.com/illustrator/desktop/manage-objects/traces-mockups-symbols/image-trace-presets.html), [panel](https://helpx.adobe.com/lv/illustrator/using/tracing-artwork-live-trace-or.html)) | Not scriptable from Python. Reference only. |

Finding: all tracers copy pixel structure. They do not know "hair" or "face". Portrait quality comes from what you feed them: clean, smoothed, per-region masks with few tones.

## 2. Optimisation approaches

| Method | What it does | CPU OK? | Install pain | Licence | Verdict |
|---|---|---|---|---|---|
| primitive (Fogleman) | Hill-climb adds one shape (triangle, ellipse, bezier, polygon) per step; SVG output | Yes, Go, multi-core; input resized to 256 px by default | `go install`; single binary | MIT ([GitHub](https://github.com/fogleman/primitive)) | Low-poly look. Likeness needs about 500+ shapes (est.). Good for the background. |
| Geometrize | Same idea, Qt GUI + libs (C++, Haxe) | Yes | GUI app | open source ([site](https://www.geometrize.co.uk/), [GitHub](https://github.com/Tw1ddle/geometrize)) | Same as primitive; less scriptable. |
| diffvg (Li et al. 2020) | Differentiable rasteriser: gradient descent on bezier points and colours against the photo; `apps/refine_svg.py`, `painterly_rendering.py` | CMake option `DIFFVG_CUDA` (default ON) can be OFF; falls back to CPU ([CMakeLists](https://huggingface.co/spaces/CVPR/LIVE/blob/28958dc11741f0ef27f7e884e5a9421d79824ffd/CMakeLists.txt), [setup.py](https://huggingface.co/spaces/CVPR/LIVE/blob/main/setup.py)) | High: build from source, submodules, docs say Python 3.7; no PyPI wheel found | Apache-2.0 ([GitHub](https://github.com/BachiLi/diffvg)) | The key refinement tool. Needs many paths alone; artefacts remain at 1024 shapes ([review](https://arxiv.org/html/2306.06441)). Use it to refine a good start, not from random. |
| LIVE (CVPR 2022) | Adds paths layer by layer; component-wise init; new losses ([arXiv](https://arxiv.org/abs/2206.04655)) | No: needs nvcc >10, GCC 5-6, Python 3.7 ([GitHub](https://github.com/Picsart-AI-Research/LIVE-Layerwise-Image-Vectorization)) | Very high | Apache-2.0 | About 30 min per 64-shape image on an RTX A5000 ([O&R](https://arxiv.org/html/2312.11334v1)); 7150 s for 1080x1920 at 256 shapes ([review](https://arxiv.org/html/2306.06441)). Skip on CPU. |
| Optimize & Reduce (AAAI 2024) | DBSCAN colour clusters -> init shapes -> diffvg optimise -> halve shape count by importance, repeat; metrics MSE + LPIPS ([arXiv](https://arxiv.org/html/2312.11334v1)) | Built on diffvg; GPU timings only | Docker-based ([GitHub](https://github.com/ajevnisek/optimize-and-reduce)) | MIT | Best idea to copy: init from clusters, optimise, prune. About 10x faster than LIVE. |
| SAMVG (ICASSP 2024) | SAM masks -> filter -> trace -> diffvg optimise ([arXiv](https://arxiv.org/abs/2311.05276)) | n/a | No public code found | n/a | Copy the idea only: segment, trace, then optimise. |
| Im2Vec (CVPR 2021) | Trains a VAE that outputs vector shapes ([project](https://geometry.cs.ucl.ac.uk/projects/2021/im2vec)) | Training needed | High | see project | A learned generator. Outside the constraint. Skip. |
| StrokeStyles (TOG 2022) | Stroke segmentation of font glyphs ([Goldsmiths](https://research.gold.ac.uk/id/eprint/31944)) | n/a | n/a | n/a | Fonts only. Not relevant. |
| Hertzmann painterly (1998) | Curved spline strokes along gradient normals, coarse-to-fine brush sizes ([NYU](https://mrl.cs.nyu.edu/publications/painterly98/)) | Yes | No reference Python code; diffvg has `painterly_rendering.py` | paper | Painterly, not flat. Skip for this style. |

## 3. How flat vector portraits are built from photos

```mermaid
flowchart LR
  P[Photo] --> S[Segment: hair / face skin / body skin / clothes / bg]
  P --> L[Face landmarks 478 pts]
  P --> F[Edge-preserving smooth per region]
  S --> Q[Quantise 2-5 tones per region, fixed palette]
  F --> Q
  Q --> T[Trace each tone mask: potrace / vtracer]
  L --> D[Draw eyes, brows, nose, lips from landmark polylines]
  P --> X[XDoG line art, masked to clothes and hair]
  T --> Y[Simplify RDP + Schneider bezier fit]
  D --> Y
  X --> Y
  Y --> SVG
```

| Step | Common technique | Python package | Source |
|---|---|---|---|
| Person / class masks | MediaPipe multiclass selfie: 0 bg, 1 hair, 2 body-skin, 3 face-skin, 4 clothes, 5 accessories (fits the strap); dedicated hair model at 512x512 | `pip install mediapipe` (1.3.0, Py 3.9-3.14, Apache-2.0) | [MediaPipe segmenter](https://ai.google.dev/mediapipe/solutions/vision/image_segmenter), [PyPI](https://pypi.org/pypi/mediapipe/json) |
| Background cut-out | rembg with BiRefNet-lite | `pip install "rembg[cpu]"` (Py >=3.11, MIT code; check weight licences) | [PyPI](https://pypi.org/project/rembg/) |
| Generic regions | SAM; automatic mode samples 1024 points, so it is slow on CPU | `segment-anything` | [TinySAM](https://arxiv.org/pdf/2312.13789), [SAM](https://arxiv.org/pdf/2304.02643) |
| Face landmarks | MediaPipe Face Landmarker: 478 3D points + 52 blendshapes | `mediapipe` | [docs](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) |
| Face landmarks (alt) | dlib 68-point; trained on iBUG 300-W, non-commercial | `dlib` (conda-forge) | [dlib-models](https://github.com/davisking/dlib-models) |
| Skin smoothing | Guided filter (better near edges than bilateral) with skin mask | `opencv-contrib-python` (`cv2.ximgproc.guidedFilter`) | [OpenCV](https://docs.opencv.org/4.13.0/da/d17/group__ximgproc__filters.html), [He et al.](https://people.csail.mit.edu/kaiming/eccv10/index.html) |
| Cartoon flattening | Repeated small bilateral filters + median blur | `opencv-python` | [Packt recipe](https://www.packtpub.com/en-EC/product/python-image-processing-cookbook-9781789537147/chapter/image-manipulation-and-transformation-1/section/creating-cartoonish-images-ch01lvl1sec07) |
| Posterise | k-means in L\*a\*b\* (Euclidean distance is perceptual there); MiniBatchKMeans | `scikit-learn` | [PyImageSearch](https://pyimagesearch.com/2014/07/07/color-quantization-opencv-using-k-means-clustering/) |
| Line art | XDoG: two Gaussians, tanh ramp; e.g. sigma=1, k=1.6, gamma=0.5, eps=-0.5, phi=10 | numpy/opencv (30 lines) | [Winnemöller 2012](https://users.cs.northwestern.edu/~sco590/winnemoeller-cag2012.pdf), [heitorrapela/xdog](https://github.com/heitorrapela/xdog) |
| Path simplify | Douglas-Peucker with `preserve_topology=True` | `shapely` | [Shapely](https://shapely.readthedocs.io/en/latest/reference/shapely.simplify.html) |
| Bezier fit | Schneider "Automatically Fitting Digitized Curves" (Graphics Gems) | `fitCurves` (copy file, MIT) | [volkerp/fitCurves](https://github.com/volkerp/fitCurves) |
| Abstraction pipeline (academic) | Bilateral + k-means / mean-shift + edges + luminance quantisation, then vectorise | n/a | [TU Delft thesis](https://repository.tudelft.nl/file/File_01de7ee1-af09-41a0-8a1f-4a5067fbec8b?preview=1) |

### Fixes for the weaknesses of attempt 1

| Weakness | Cause (likely) | Fix |
|---|---|---|
| Face looks older / angular | Hand-drawn lines on nasolabial folds and under-eyes; sharp `alphamax` | Draw only eyes, brows, nostrils, lip line from landmarks. Do not trace skin creases. Smooth skin with guided filter before quantising. Use 2-3 skin tones. Use `alphamax` about 1.2. |
| Ragged hair edge | Low-res mask (multiclass model is 256x256) traced directly | Upsample the hair-mask probability with a guided filter guided by the photo. Threshold, then open/close. Simplify with RDP, then Schneider fit. Add 3-6 hand-placed "tuft" spikes along the outer contour. |
| Crude collar | Collar is a low-contrast white/blue boundary | Segment clothes, then k-means inside the clothes mask only (white tee vs blue shirt). Trace each tone separately. Use XDoG lines only inside the clothes mask. |
| Invented legs | Drawing outside the evidence | Draw only pixels that a mask covers. Crop or fade where the photo ends. |

## 4. Objective evaluation

| Metric | Measures | Direction | Package | Source |
|---|---|---|---|---|
| MSE / PSNR | Pixel fidelity | MSE lower, PSNR higher | `scikit-image` | used by O&R ([arXiv](https://arxiv.org/html/2312.11334v1)) |
| SSIM | Structure fidelity | higher | `scikit-image` | standard |
| LPIPS | Perceptual distance (AlexNet default; VGG for loss) | lower | `pip install lpips` (BSD-2) | [GitHub](https://github.com/richzhang/PerceptualSimilarity) |
| Path count, node count, file bytes | Simplicity | lower | count `<path>` and commands | review uses path counts ([arXiv](https://arxiv.org/html/2306.06441)) |
| Landmark NME | Shape of face features | lower | `mediapipe` on both photo and rendered SVG; mean distance / inter-ocular distance | [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) |
| Face embedding distance (dlib ResNet, 128-d) | Identity | lower; <0.6 = same person (99.38% on LFW) | `face_recognition` | [README](https://github.com/ageitgey/face_recognition) |
| ArcFace cosine (insightface buffalo_l) | Identity | higher | `insightface` (weights non-commercial; OK for personal use) | [insightface](https://raw.githubusercontent.com/deepinsight/insightface/HEAD/README.md) |
| SFace (OpenCV zoo, Apache-2.0) | Identity | higher | `opencv-python` `FaceRecognizerSF` | [opencv_zoo](https://github.com/opencv/opencv_zoo), [licence note](https://huggingface.co/mudler/face-detect-gguf) |

Rasterise the SVG for scoring with `resvg-py` or `cairosvg` ([resvg-py](https://resvg-py.readthedocs.io/en/latest/installation.html)).

Notes:
- A flat illustration will score poorly on PSNR/SSIM by design. Compare the photo after the same smoothing and posterisation, not the raw photo. Use LPIPS and identity metrics as the main gates.
- Identity models are trained on photos. On flat art they may fail to detect a face. Run the detector on the SVG render; detection failure is itself a signal.
- Track a score sheet per iteration: LPIPS (face crop), landmark NME, embedding distance, path count. Accept a change only if identity improves or holds and path count does not grow.

## 5. Recommended pipelines (ranked)

| Rank | Pipeline | Likeness | Flat style | CPU time (est.) | Install pain |
|---|---|---|---|---|---|
| 1 | Semantic flat: masks + landmarks + per-region posterise + trace | High | High | 10-60 s per run | Low |
| 2 | Rank 1 + diffvg refinement (O&R-style) | Highest | High | 5-30 min at 256-512 px | High |
| 3 | vtracer on pre-smoothed photo with fixed palette | Medium | Medium | 2-10 s | Very low |
| 4 | primitive / Geometrize | Low-medium | Low-poly | 1-5 min for 500 shapes | Low |

### Pipeline 1: semantic flat (recommended start)

1. Run MediaPipe multiclass selfie segmentation and the hair segmenter. Upsample each probability map with a guided filter on the photo.
2. Run MediaPipe Face Landmarker. Keep the 478 points as JSON.
3. Smooth skin with a guided filter inside the face-skin mask. Flatten clothes with bilateral filters.
4. Run k-means in L\*a\*b\* per region: hair 2, skin 3, shirt 3 (blue, check shadow, dark), tee 2, strap 1, background 4-6.
5. Snap each cluster to a curated palette. Clean masks with open/close and remove specks below about 0.05% of image area.
6. Trace each tone mask with potrace (`alphamax` 1.0-1.2, `opttolerance` 0.4) or with vtracer `palette=`.
7. Draw eyes, brows, nostrils, lip line as filled shapes from landmark polylines. Fit Schneider beziers.
8. Add XDoG lines masked to clothes folds and the check pattern edge. Simplify with Shapely, then fit beziers.
9. Score with section 4 metrics. Adjust tone counts and the landmark-shape offsets. Repeat.

Packages: `mediapipe`, `opencv-contrib-python`, `scikit-learn`, `scikit-image`, `shapely`, `vtracer`, `potracer` (or system `potrace` CLI), `lxml`, `resvg-py`, `lpips`, `face_recognition`. Most are on conda-forge; `mediapipe` and `vtracer` are pip only (est.).

Risks: the multiclass model is low resolution, so the hair edge needs the guided upsample. Landmarks can drift on a top-down camera angle; check them on an overlay. The check pattern may posterise into noise; prefer a flat blue with a few drawn check lines.

### Pipeline 2: pipeline 1 + differentiable refinement

1. Produce the SVG from pipeline 1.
2. Build diffvg from source with `DIFFVG_CUDA=0` in a separate conda env (Python 3.8-3.10, CPU PyTorch).
3. Load the paths with `pydiffvg.svg_to_scene`. Optimise control points and fill colours against the smoothed photo at 384-512 px. Use MSE + LPIPS(VGG) loss.
4. Add a penalty that keeps landmark-derived feature shapes near their landmarks. Freeze the palette if you want exact flat colours.
5. Prune paths with low importance, as O&R does. Optimise again.

Risks: build failures on a modern GCC/Python; no CPU timings in the sources. Free optimisation can re-introduce photo detail and make the face look older again. Keep the face features constrained.

### Pipeline 3: vtracer fast baseline

1. Smooth the photo (bilateral + guided filter).
2. Run `vtracer.Config(mode="spline", filter_speckle=8-16, palette=[...12 colours], simplify=1.5, hierarchical="stacked")`.
3. Score. Use as the comparison baseline for pipeline 1.

Risks: no semantics. Skin and shirt can share tones. The face gets many small patches.

### Pipeline 4: primitive / Geometrize

1. Run `primitive -i photo.png -o out.svg -n 300 -m 8 -r 256` for the background (sea, masts, hedge).
2. Composite the pipeline 1 figure on top.

Risks: the figure becomes abstract at low shape counts. Use it for the background only.

## Not recommended

| Method | Reason |
|---|---|
| LIVE | Needs CUDA and GCC 5; about 30 min per image on GPU |
| SAMVG | No public code |
| Im2Vec, CLIPDraw, VectorFusion, diffusion | Learned generators; outside the constraint |
| StrokeStyles | Fonts only |
| Hertzmann painterly | Painterly look, not flat |
| SAM automatic masks on CPU | 1024 prompts per image; MediaPipe classes fit this photo better |
