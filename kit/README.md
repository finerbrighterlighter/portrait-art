# Portrait kit

This kit holds code-made portraits of the owner, built from fifteen photos without generative models, except the estimated hair strips noted under Rules. Every file is a vector SVG in two colours: ink on paper. `python -m pa.kit` rebuilds the kit in about 2.5 minutes.

## Layout

```
kit/
  manifest.json                 every file, its palette and its gzip size
  contact_sheet.png             all styles on all photos (station palette)
  <photo>/<style>/              photo = closeup grass bench calton laugh pout eyes hood labcoat shrine boat egg scrubs steps ayutthaya
    <photo>_<style>_themable.svg     colours from CSS variables
    <photo>_<style>_transparent.svg  no paper; ink from a CSS variable (light themes)
    <photo>_<style>_transparent_dark.svg  same, built for light ink on dark paper
    <photo>_<style>_<palette>.svg    fixed palettes
    <photo>_<style>_preview.png
  logo/                         round badges (station, night), SVG + PNG 64-512;
                                duck_engraving* project logo (python -m pa.duck_logo)
  wallpapers/                   desktop 2560x1440 (Calton Hill), phone 1170x2532 (close-up)
```

## Styles

| Style | Look | Use |
|---|---|---|
| `engraving` | Banknote lines that bulge over the figure; line width carries the tone | Main portrait, CV tile |
| `engraving_bold` | Fewer, thicker lines | Small tiles (190-240 px) |
| `engraving_scene` | Engraving plus a light, sparse background | Wide images with the place in them |
| `halftone` | Dots on a 45-degree grid; dot size follows the face size | Bold, graphic alternative |
| `stipple` | Weighted Voronoi dots (newspaper hedcut) | Print-like detail |

## Sizes (themable SVG, gzip)

| Photo | engraving | bold | scene | halftone | stipple |
|---|---|---|---|---|---|
| closeup | 22.7 KB | 18.1 KB | 26.3 KB | 12.8 KB | 38.2 KB |
| grass | 18.0 KB | 15.2 KB | 36.4 KB | 11.6 KB | 36.2 KB |
| bench | 7.9 KB | 7.2 KB | 20.0 KB | 8.8 KB | 29.6 KB |
| calton | 15.6 KB | 13.9 KB | 27.5 KB | 20.8 KB | 35.2 KB |
| laugh | 18.6 KB | 17.1 KB | 22.8 KB | 27.3 KB | 35.4 KB |
| pout | 16.9 KB | 13.5 KB | 19.1 KB | 12.8 KB | 39.1 KB |
| eyes | 24.8 KB | 19.2 KB | 26.4 KB | 14.5 KB | 38.4 KB |
| hood | 15.6 KB | 13.7 KB | 20.5 KB | 7.1 KB | 36.4 KB |
| labcoat | 17.2 KB | 15.2 KB | 29.3 KB | 22.2 KB | 35.6 KB |
| shrine | 20.4 KB | 18.2 KB | 38.3 KB | 29.6 KB | 37.5 KB |
| boat | 16.4 KB | 14.3 KB | 22.3 KB | 17.7 KB | 37.2 KB |
| egg | 21.5 KB | 18.0 KB | 24.6 KB | 24.5 KB | 38.7 KB |
| scrubs | 18.2 KB | 16.3 KB | 23.4 KB | 21.2 KB | 37.1 KB |
| steps | 15.8 KB | 14.6 KB | 22.9 KB | 19.8 KB | 35.4 KB |
| ayutthaya | 17.4 KB | 15.2 KB | 42.0 KB | 17.0 KB | 36.8 KB |

## Palettes

| Name | Ink | Paper | Note |
|---|---|---|---|
| station | `#00205b` | `#fff6c8` | duck_station navy on cream |
| yellow | `#00205b` | `#ffdc00` | for yellow tiles |
| ink | `#111111` | `#ffffff` | plain black on white |
| red | `#ba0c2f` | `#ffffff` | accent |
| sepia | `#3b2a1d` | `#f3e9d6` | old print |
| night | `#fff6c8` | `#00205b` | built from an inverted master |
| chalk | `#f2f2f2` | `#111111` | built from an inverted master |

Light ink on dark paper must come from an inverted master. A plain colour swap gives a photo negative.

## Theming

## Recolouring (for web use)

Choose the method by how the page loads the file.

| Method | File | How | Works with `<img>` | Notes |
|---|---|---|---|---|
| CSS mask (recommended) | `*_transparent.svg` | The element's `background-color` is the ink; the SVG is the mask; the parent's background is the paper | Yes (CSS, same origin) | Any colour, set in CSS; one file serves every theme; no inline markup |
| Inline SVG | `*_themable.svg` | Paste the SVG into the HTML; set `--pk-ink` and `--pk-paper` on any parent | No | Page CSS reaches the variables only when the SVG is inline |
| Fixed palette | `*_<palette>.svg` | Pick the file | Yes | No code; only the 7 built palettes |

CSS mask example (the tile background is the paper):

```css
.portrait {
  aspect-ratio: 1000 / 1333;
  background-color: var(--ink, #00205b);
  -webkit-mask: url(closeup_engraving_transparent.svg) center / contain no-repeat;
          mask: url(closeup_engraving_transparent.svg) center / contain no-repeat;
}
.tile { background: var(--paper, #fff6c8); }
```

Inline example:

```css
.portrait { --pk-ink: #00205b; --pk-paper: #fff6c8; }
```

As an `<img>`, a themable SVG uses its default colours: page CSS cannot reach into an image.

Light ink on dark paper (for example cream on navy) needs a different master, because the lines carry the dark parts of the photo. A plain colour swap gives a photo negative. For dark themes, use `*_transparent_dark.svg` with the same CSS mask (light ink colour, dark tile background), or the fixed `night` or `chalk` files.

## Rules

- `laugh` and `shrine` build from `src/*_outpaint.jpg`. Only the strip above the original top edge (the crown of the hair) is estimated by a local inpainting model; everything else is the real photo.

- The logo badge is for avatars and badges, 128 px and up. Favicons stay the duck.
- The project logo is the duck mascot, engraved by `pa/duck_logo.py`. Each isometric plane gets its own hatch direction: top 0°, left 30°, right -30°. The line width shows the facet colour. Variants: cream card, transparent navy, and a README pair on transparent ground (`_light`: dark lines for light mode, `_dark`: light lines for dark mode). The files are CC BY 4.0, not all rights reserved.
- The photos and this kit show the owner. They are all rights reserved (`LICENSE-CONTENT`); other people's faces are blurred.
