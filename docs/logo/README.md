# The fempy logo

The logo is computed with fempy. A partial-derivative sign, TeX's bold
∂, is cut out of a square plate with rounded corners; gmsh meshes the
plate, fempy solves transient diffusion from the ∂'s edges and gives, by
forward-mode automatic differentiation through the time steps, the
sensitivity of the concentration to the diffusivity. That field fills
the plate in viridis, linear in each element: the derivative of a finite
element solution, drawn around the sign of a derivative. The computation
is explained step by step, and checked by finite differences, in the
gallery's example [`examples/logo.py`](../../examples/logo.py).

The wordmark "fempy" is set in Inter Medium beside the mark: the *f* is
0.58 of the mark's height, stands 0.16 of it from the mark and is
centred on it. The small icons are flat: the white ∂ of the mark on one
colour, the mean of the mark's colours weighted by area (`#479c75`); the
∂ thickened by 0.6 px at 32 px, and at 16 px 1.12 times larger and
thickened by 0.45 px.

The files are in [`docs/_static/logo`](../_static/logo):

| file | use |
|---|---|
| `fempy-wordmark-light.svg`, `-dark.svg` | mark and wordmark; the text dark / light, for light / dark backgrounds |
| `fempy-mark.svg` | the mark alone (any background); the icon from 48 px; the field is an embedded PNG |
| `fempy-icon-32.svg`, `fempy-icon-16.svg` | the flat icons for 32 and 16 px |
| `fempy-icon-<size>.png` | icons, 16 to 512 px (180 px: `apple-touch-icon`; 512 px: avatars) |
| `favicon.ico` | favicon (16, 32 and 48 px) |
| `fempy-social-light.png`, `-dark.png` | 1280 x 640, a repository's social preview: the wordmark and the tagline under it |

## Regenerating

From the repository's root (needs gmsh):

    PYTHONPATH=.:$PYTHONPATH python docs/logo/make_logo.py [OUTDIR]

PNGs are rendered from the SVGs with `rsvg-convert` (librsvg) or, without
it, `cairosvg`; the ICO and the social previews with Pillow.

The glyphs' outlines are stored in `glyphs.json`, so no fonts are
needed. `glyphs.py` makes them from the fonts with fontTools: the ∂ from
cmmib10 (the AMS Type 1 Computer Modern fonts), the wordmark from the
Adwaita Sans variable font (Inter's GNOME build) at weight 500; all
under the SIL Open Font License:

    python docs/logo/glyphs.py
