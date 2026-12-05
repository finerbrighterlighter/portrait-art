<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="kit/logo/duck_engraving_dark.svg">
    <img src="kit/logo/duck_engraving_light.svg" width="180" alt="The project duck, drawn as a line engraving">
  </picture>
</p>

<h1 align="center">portrait_art</h1>

<p align="center">Code-made vector portraits. The main output is a banknote-type line engraving.</p>

<p align="center">
  <img src="https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <a href="LICENSE"><img src="https://img.shields.io/badge/code-MIT-00205b" alt="Code licence: MIT"></a>
  <a href="LICENSE-CONTENT"><img src="https://img.shields.io/badge/images-all%20rights%20reserved-00205b" alt="Images: all rights reserved"></a>
  <img src="https://img.shields.io/badge/output-SVG-FFB13B?logo=svg&logoColor=black" alt="Output: SVG">
  <a href="https://github.com/finerbrighterlighter/portrait-art/commits"><img src="https://img.shields.io/github/last-commit/finerbrighterlighter/portrait-art" alt="Last commit"></a>
  <img src="https://img.shields.io/github/repo-size/finerbrighterlighter/portrait-art" alt="Repository size">
</p>

This project turns the owner's photos into vector portraits (SVG). The main style is a banknote-type engraving. Halftone and stipple are alternatives. Every line and dot in a portrait comes from code that reads the real photo.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/hero_dark.png">
  <img src="docs/img/hero_light.png" alt="Engraved portraits from six photos">
</picture>

The work has two parts:

| Part | Folder | Conda env | What it does |
|---|---|---|---|
| Pipeline | `pa/` | `portrait_art` (CPU) | Measures the photo, then draws the portrait as vector lines or dots |
| Gen | `gen/` | `portrait_gen` (CUDA GPU) | Prepares hard photos: estimates hair that the frame cut off, and makes exact cut-out masks |

- Plan and decisions: `docs/plan.md`, `docs/report.md`
- Method research: `research/methods.md`, `research/styles_catalogue.md`
- Portrait kit (styles, palettes, logo, wallpapers): `kit/`, see `kit/README.md`
- Contributing, security and citation: `CONTRIBUTING.md`, `SECURITY.md`, `CITATION.cff`

## Results

Photo and engraving, side by side:

![Photos and their engravings](docs/img/photo_to_engraving.jpg)

The five styles in the kit, on one photo:

![Engraving, bold engraving, engraving with scene, halftone, stipple](docs/img/styles.jpg)

Palettes. `night` and `chalk` (light ink on dark paper) come from an inverted master, so they are not photo negatives:

![Seven palettes](docs/img/palettes.jpg)

One transparent SVG, coloured only by CSS (see `kit/README.md`, "Recolouring"):

![CSS mask recolouring](docs/img/recolour.png)

Logo badges and a wallpaper:

![Logo badges and a desktop wallpaper](docs/img/logo_wallpaper.jpg)

## How the parts connect

```mermaid
flowchart LR
  P[Photo in src/] --> Q{Hair cut by<br/>the top edge?}
  Q -- yes --> O[gen/outpaint_top.py<br/>Stable Diffusion inpainting] --> P2[src/*_outpaint.jpg]
  Q -- no --> M
  P2 --> M
  M{Outline wrong?} -- yes --> B[gen/birefnet_mask.py<br/>BiRefNet] --> K[src/*.mask.png]
  M -- no --> A
  K --> A[pa/ pipeline<br/>measure, engrave, halftone, stipple]
  A --> KIT[kit/]
```

## Models

| Model | Where | Type | Job | Changes pixels? |
|---|---|---|---|---|
| MediaPipe Face Landmarker | `pa/measure.py` | Measurement | 478 face points | No |
| MediaPipe Selfie Multiclass | `pa/measure.py` | Measurement | Hair, skin, clothes and background classes | No |
| OpenCV YuNet + SFace | `pa/score.py` | Measurement | Face detection and identity score, to check likeness | No |
| BiRefNet | `gen/birefnet_mask.py` | Measurement | High-resolution person cut-out | No |
| Stable Diffusion 1.5 inpainting | `gen/outpaint_top.py` | Generative | Estimates hair above the photo's top edge | Yes, only in a new strip above the original photo |

## The gen part

### Hair outpaint

Some photos cut off the top of the head. The engraving then shows a flat cut through the hair. `gen/outpaint_top.py` fixes this:

1. The script adds a strip of 10-12 % above the photo.
2. Stable Diffusion 1.5 inpainting fills only that strip, around the head, from a short scene prompt.
3. The script keeps every original pixel unchanged.
4. It writes 4 candidates (seeds 0-3). The owner picks one; it goes to `src/<photo>_outpaint.jpg`.

The model runs locally on the GPU in half precision (6 GB is enough). Nothing is sent to a service.

![Hair outpaint, corridor photo](docs/img/gen_outpaint_laugh.jpg)

![Hair outpaint, shrine photo](docs/img/gen_outpaint_shrine.jpg)

Left: the photo, cut at the top. Middle: the outpaint; only the strip above the red line is new. Right: the engraving built from it.

### Cut-out masks

The 256 px segmenter guesses edges on hard photos: dark clothes on a dark room, other people close by, gaps between arms and body. `gen/birefnet_mask.py` runs BiRefNet at 1024 px and writes `src/<photo>.mask.png`. When that file exists, `pa/measure.py` uses it as the person outline, fills holes smaller than 1 % of the figure, and keeps the segmenter's classes inside it. BiRefNet loads with `trust_remote_code`: the model's Python code and weights download from the `ZhengPeng7/BiRefNet` Hugging Face repository, then run on this machine's GPU. Nothing is sent to a service.

![Segmenter outline in red, final outline in cyan](docs/img/gen_cutout.jpg)

Red: the 256 px segmenter. Cyan: the final outline (BiRefNet mask, main-person filter, hole fill). The colleague and the passers-by drop out, the arm gap opens, and the dark shirt gets a clean edge.

### What the gen part touched in the kit

| Kit photo | Gen output | Why |
|---|---|---|
| laugh | `src/laugh_corridor_outpaint.jpg` (seed 0) + mask | Hair cut by the top edge; dark windows behind the hair |
| shrine | `src/t_shrine_outpaint.jpg` (seed 0) + mask | Hair cut by the top edge; passers-by |
| pout | mask | Black T-shirt on a dark room |
| bench, calton, boat, scrubs, ayutthaya | mask | Cleaner edges; the gap between arm and body (scrubs) |

The other 7 kit photos use the pipeline only. The egg photo has no mask, because BiRefNet picked the egg, not the person.

### Rules

- A generative model may only estimate content that is missing from the photo. It must not change what the photo shows.
- Keep the gen tools in the `portrait_gen` env, so the pipeline env stays free of them.
- Record every gen output in the table above.

## Layout

```
portrait_art/
  envs/       conda env specs: portrait_art (pipeline, CPU), portrait_gen (gen, CUDA)
  scripts/    fetch_models.sh (measurement models into models/), blur_others.py (blur other people's faces)
  src/        input photos (owner's own); *_outpaint.jpg and *.mask.png are gen outputs
  pa/         pipeline: measure, engrave, midway (halftone, stipple), kit, styles, score, sheets
  gen/        outpaint_top.py (hair), birefnet_mask.py (cut-out)
  hero/       grass-selfie hero image (hand-drawn background + engraved person)
  kit/        the portrait kit (built output)
  out/        exploration outputs, kept as history
  legacy/     v0 (first hand-drawn attempt), early (first scripts)
  research/   method and style research (reference images: source URLs only)
  docs/       plan, report, README images (docs/img/, built by docs/make_readme_images.py)
```

Not in git: `models/` (run the fetch script), `work/` (scratch caches), `gen/out/` (outpaint candidates). The Stable Diffusion and BiRefNet weights download into the Hugging Face cache on first run.

## Set up

1. Create the pipeline env: `conda env create -f envs/portrait_art.yml`.
2. Download the measurement models: `scripts/fetch_models.sh`.
3. Install `potrace` and `rsvg-convert` (librsvg) from the system package manager.
4. For the gen part: `conda env create -f envs/portrait_gen.yml`. It needs an NVIDIA GPU with at least 6 GB.

## Setup we used

All results in this repository were made on one laptop, fully offline after the model downloads.

| Part | What we used |
|---|---|
| Machine | HP Victus 15 laptop, Intel Core i5-13500H (16 threads), 62 GB RAM |
| GPU | NVIDIA GeForce RTX 4050 Laptop, 6 GB, driver 615.78, CUDA 12.8 (gen part only) |
| OS | Arch Linux, kernel 6.18 LTS |
| Python | 3.11 in two conda envs (conda 26.1) |
| `portrait_art` env | numpy 2.4, OpenCV 5.1, MediaPipe 1.3, PyTorch 2.15 (CPU), CairoSVG 2.9, scikit-image 0.26, scikit-learn 1.9, LPIPS |
| `portrait_gen` env | PyTorch 2.11 (CUDA 12.8), Diffusers 0.43, Transformers 5.26 |
| System tools | potrace 1.16, rsvg-convert 2.63 (librsvg) |

Run times on this machine:

| Job | Time |
|---|---|
| Full kit build (15 photos x 5 styles, all palettes, logo, wallpapers) | About 2.5 min, CPU only |
| One engraving SVG | About 1-5 s |
| Hair outpaint (4 candidates, 40 steps each, fp16) | A few minutes on the GPU, plus a one-time model download |
| One BiRefNet mask | About 1 min, most of it loading the model |

## Use

1. Put a new photo in `src/` and add it to `PHOTOS` in `pa/kit.py`.
2. If the hair touches the top edge, run `conda run -n portrait_gen python gen/outpaint_top.py src/<photo> 0.12 "<scene prompt>"`.
3. Look at the 4 candidates in `gen/out/`, then copy the chosen one to `src/<photo>_outpaint.jpg`.
4. If the outline is wrong, run `conda run -n portrait_gen python gen/birefnet_mask.py src/<photo>`.
5. Build the kit: `conda run -n portrait_art python -m pa.kit`.
6. Check outlines with `conda run -n portrait_art python -m pa.outlines`, and score a result with `python -m pa.score src/<photo> <file>.svg`.

## Credits

This project stands on other people's work. Licences: see each link.

### Methods

| Work | Used for |
|---|---|
| Banknote and copperplate line engraving, and tools like [ZebraTRACE](https://github.com/maxim-s-barabash/ZebraTrace) | The engraving idea: one family of lines, width carries the tone |
| A. Secord, "Weighted Voronoi Stippling", NPAR 2002 | The stipple style (`pa/midway.py`, `pa/kit.py`) |
| H. Winnemöller et al., "XDoG: An eXtended difference-of-Gaussians compendium", Computers & Graphics 2012 | Ink lines in the exploration styles |
| D. H. Douglas and T. K. Peucker (1973); U. Ramer (1972) | Path simplification (RDP) that keeps the SVG files small |
| Lloyd's algorithm; halftone screening from print | Stipple relaxation; the halftone style |
| `research/styles_catalogue.md` | The full survey of 20 code-made portrait styles, with sources |

### Tools and models

| Work | Used for |
|---|---|
| [Potrace](https://potrace.sourceforge.net/), Peter Selinger | Bitmap to vector tracing |
| [MediaPipe](https://ai.google.dev/edge/mediapipe) Face Landmarker and Selfie Multiclass Segmenter, Google | Face points and body-part classes |
| [OpenCV](https://opencv.org/) and the [OpenCV model zoo](https://github.com/opencv/opencv_zoo) (YuNet, SFace) | Image processing, guided filter, face detection and identity score |
| [BiRefNet](https://github.com/ZhengPeng7/BiRefNet), Peng Zheng et al. | High-resolution cut-out masks (`gen/`) |
| [Stable Diffusion 1.5 inpainting](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-inpainting), Runway and Stability AI, via [Diffusers](https://github.com/huggingface/diffusers) | Hair strips cut off by the frame (`gen/`) |
| [LPIPS](https://github.com/richzhang/PerceptualSimilarity), R. Zhang et al. | Perceptual score during exploration |
| [CairoSVG](https://cairosvg.org/), [librsvg](https://gitlab.gnome.org/GNOME/librsvg), [Pillow](https://python-pillow.org/), NumPy, SciPy, scikit-image, scikit-learn, PyTorch | Rendering, raster work, maths |

## Licence

| Part | Licence |
|---|---|
| Code: `pa/`, `gen/`, `scripts/`, `docs/*.py`, `hero/*.py`, `legacy/` code | MIT, see `LICENSE` |
| Photos and every image made from them: `src/`, `kit/`, `out/`, `hero/` images, `docs/img/`, `legacy/v0/out/` | All rights reserved, see `LICENSE-CONTENT` |
| Duck logo: `kit/logo/duck_engraving*` | CC BY 4.0, an engraved version of the [duck mascot](https://github.com/finerbrighterlighter/duck-mascot) by Htun Teza |

You may reuse the code on your own photos. The photos and portraits show the owner and stay the owner's.

## Privacy

The photos show the owner, who agreed to publish them. Private bystanders' faces in the source photos are blurred (`scripts/blur_others.py`: face detection plus manual boxes). The public tourism poster in the Ayutthaya photo is left as it is. The reference images from the style research are not stored here; `research/styles_catalogue.md` lists their source URLs.
