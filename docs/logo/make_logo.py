"""
The fempy logo, computed with fempy.

The mark: a partial-derivative sign (TeX's bold ∂, glyphs.json) cut out
of a square plate with rounded corners; gmsh meshes the plate (linear
triangles, finer at the ∂); fempy solves transient diffusion from the
∂'s edges (c = 1 there, c = 0 at t = 0, BDF steps) and gives, by
forward-mode AD through the steps (jax.jvp), the sensitivity d c / d D of
the concentration to the diffusivity at a time t with sqrt(D t) = 0.10 of
the plate's height. The field, linear in the elements, is drawn smoothly
in viridis: one image (PNG) clipped to the plate, while the plate's
outline and the white ∂ stay vector paths. The wordmark puts
"fempy" (Inter Medium) beside the mark: the f 0.58 of the mark's height,
its ink 0.16 of it from the mark, the f centred on the mark. The small
icons are flat: the white ∂ of the mark on one colour, the mean of the
mark's colours; the ∂ thickened by 0.6 px at 32 px, and at 16 px 1.12
times larger and thickened by 0.45 px.

Files (OUTDIR, default docs/_static/logo):

  fempy-wordmark-light.svg, -dark.svg    mark and wordmark (the text dark /
                                         light: for light / dark pages)
  fempy-mark.svg                         the mark (any background; the
                                         icon from 48 px)
  fempy-icon-32.svg, fempy-icon-16.svg   the flat icons (32 px, 16 px)
  fempy-icon-<16|32|48|64|128|180|512>.png, favicon.ico (16, 32, 48)
  fempy-social-light.png, -dark.png      1280 x 640 (a repository's
                                         social preview): the wordmark
                                         and the tagline under it

PNG from the SVG by rsvg-convert (librsvg) or cairosvg; ICO and the social
previews by Pillow.

usage (fempy repo root, PYTHONPATH=.:$PYTHONPATH; needs gmsh):
    python docs/logo/make_logo.py [OUTDIR]
"""
import base64
import io
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import gmsh
import jax
import numpy as np
from matplotlib import colormaps
from matplotlib.colors import to_hex
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D
from matplotlib.tri import LinearTriInterpolator, Triangulation
from scipy.ndimage import distance_transform_edt

import fempy.mesh
from fempy import Analysis, Diffusion, Material, nField
from fempy import materials as M
from fempy.constraints import Dirichlet

jax.config.update("jax_enable_x64", True)
HERE = Path(__file__).parent

# the plate, the ∂'s fit (fractions of the plate's width and height), the
# mesh sizes (at the ∂, far from it, the distance between them, at the
# plate's edge)
MARK = dict(box=(0.0, 0.0, 1.0, 1.0), radius=0.22, fit=(0.68, 0.78),
            mesh=(0.008, 0.03, 0.39, 0.03))
FRONT = 0.10                    # sqrt(D t) / plate height
STEPS = 40
VIRIDIS = (0.15, 0.95)          # the range of the map used
# the flat icons: px -> (the ∂ thickened (px), its size, of the mark's)
FLAT = {32: (0.6, 1.0), 16: (0.45, 1.12)}
PAD = 0.01                      # margin, fraction of the plate's size
RASTER = 512                    # pixels of the field's image (a side)
INK = {"light": "#26292f", "dark": "#e8eaee"}   # the text
PAGE = {"light": "#ffffff", "dark": "#0d1117"}  # social previews
MUTED = {"light": "#59606b", "dark": "#9ea5b0"}  # their tagline
SOCIAL = dict(word=0.70, tag=0.70, gap=0.07)   # widths (of 1280), the gap
#                                               (of the wordmark's height)
WORD_SIZE, WORD_GAP = 0.58, 0.16    # the f, the gap (of the mark's height)
ICON_SIZES = (16, 32, 48, 64, 128, 180, 512)


# ### glyphs

def glyph(name):
    """A glyph of glyphs.json (matplotlib Path, em units)."""
    g = json.loads((HERE / "glyphs.json").read_text())[name]
    return MPath(np.array(g["vertices"]), np.array(g["codes"], np.uint8))


def placed(path, spec=MARK):
    """The glyph scaled to fill spec['fit'] of the plate, centred."""
    (a, b), (c, e) = path.get_extents().get_points()
    x0, y0, w, h = spec["box"]
    s = min(spec["fit"][0] * w / (c - a), spec["fit"][1] * h / (e - b))
    return path.transformed(Affine2D().scale(s).translate(
        x0 + (w - s * (c - a)) / 2 - s * a, y0 + (h - s * (e - b)) / 2 - s * b))


def contours(path):
    """Closed contours of a Path: lists of ('line' | 'bez', points)."""
    out, cur, start, last = [], [], None, None
    for verts, code in path.iter_segments(simplify=False, curves=True):
        v = np.asarray(verts).reshape(-1, 2)
        if code == MPath.MOVETO:
            if cur:
                out.append(cur)
            cur, start, last = [], v[0], v[0]
        elif code == MPath.LINETO:
            if np.linalg.norm(v[0] - last) > 1e-9:
                cur.append(("line", [last, v[0]]))
            last = v[0]
        elif code in (MPath.CURVE3, MPath.CURVE4):
            cur.append(("bez", [last, *v]))
            last = v[-1]
        elif code == MPath.CLOSEPOLY:
            if np.linalg.norm(start - last) > 1e-9:
                cur.append(("line", [last, start]))
            out.append(cur)
            cur, last = [], start
    if cur:
        out.append(cur)
    return [c for c in out if c]


# ### mesh

def _wire(c):
    occ = gmsh.model.occ
    pts = {}

    def point(x):
        key = (round(x[0], 9), round(x[1], 9))
        if key not in pts:
            pts[key] = occ.addPoint(x[0], x[1], 0)
        return pts[key]
    curves = []
    for kind, p in c:
        tags = [point(x) for x in p]
        if kind == "line":
            if tags[0] != tags[1]:
                curves.append(occ.addLine(*tags))
        else:
            curves.append(occ.addBezier(tags))
    return occ.addCurveLoop(curves)


def _surfaces(cs):
    """Plane surfaces of a glyph's contours (contours inside another: its
    holes)."""
    def poly(c):
        return np.array([p[0] for _, p in c] + [c[0][1][0]])
    polys = [MPath(poly(c)) for c in cs]
    parent = [next((j for j in range(len(cs)) if j != i
                    and polys[j].contains_point(poly(c)[0])), None)
              for i, c in enumerate(cs)]
    return [gmsh.model.occ.addPlaneSurface(
        [_wire(c)] + [_wire(cs[j]) for j in range(len(cs)) if parent[j] == i])
        for i, c in enumerate(cs) if parent[i] is None]


def _threshold(f, curves, hmin, hmax, dist):
    fd = f.add("Distance")
    f.setNumbers(fd, "CurvesList", curves)
    f.setNumber(fd, "Sampling", 80)
    ft = f.add("Threshold")
    f.setNumber(ft, "InField", fd)
    f.setNumber(ft, "SizeMin", hmin)
    f.setNumber(ft, "SizeMax", hmax)
    f.setNumber(ft, "DistMin", 0.0)
    f.setNumber(ft, "DistMax", dist)
    return ft


def mesh(path, spec=MARK):
    """fempy Domain (tria3) of the plate with the glyph cut out; boundary
    group 'outer' = the plate's edge."""
    hmin, hmax, dist, hbox = spec["mesh"]
    x0, y0, w, h = spec["box"]
    gmsh.initialize(readConfigFiles=False)
    gmsh.option.setNumber("General.Verbosity", 2)
    gmsh.model.add("logo")
    occ = gmsh.model.occ
    holes = _surfaces(contours(path))
    rect = occ.addRectangle(x0, y0, 0, w, h, roundedRadius=spec["radius"])
    occ.cut([(2, rect)], [(2, s) for s in holes])
    occ.synchronize()
    surfs = [t for _, t in gmsh.model.getEntities(2)]
    gmsh.model.addPhysicalGroup(2, surfs, name="plate")
    curves = {abs(t) for _, t in gmsh.model.getBoundary(
        [(2, s) for s in surfs], oriented=False)}

    def on_box(c):
        a, b, _, p, q, _ = gmsh.model.getBoundingBox(1, c)
        return (abs(a - x0) < 1e-6 or abs(p - x0 - w) < 1e-6
                or abs(b - y0) < 1e-6 or abs(q - y0 - h) < 1e-6)
    outer = sorted(c for c in curves if on_box(c))
    gmsh.model.addPhysicalGroup(1, outer, name="outer")
    f = gmsh.model.mesh.field
    fm = f.add("Min")
    f.setNumbers(fm, "FieldsList", [
        _threshold(f, sorted(curves - set(outer)), hmin, hmax, dist),
        _threshold(f, outer, hbox, hmax, 4 * hbox)])
    f.setAsBackgroundMesh(fm)
    for k in ("Mesh.MeshSizeExtendFromBoundary", "Mesh.MeshSizeFromPoints",
              "Mesh.MeshSizeFromCurvature"):
        gmsh.option.setNumber(k, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.optimize("Laplace2D")
    tags, xyz, _ = gmsh.model.mesh.getNodes()
    X = dict(zip(tags, xyz.reshape(-1, 3)[:, :2]))
    for s in surfs:                              # counter-clockwise
        _, _, en = gmsh.model.mesh.getElements(2, s)
        a, b, c = (X[k] for k in np.asarray(en[0]).reshape(-1, 3)[0])
        u, v = b - a, c - a
        if u[0] * v[1] - u[1] * v[0] < 0:
            gmsh.model.mesh.reverse([(2, s)])
    d = fempy.mesh.from_gmsh("tria3")
    gmsh.finalize()
    return d


# ### the field

def front(d, spec=MARK):
    """d c / d D (nodal) at sqrt(D t) = FRONT * height, D = 1, of
    diffusion from the glyph's edges (c = 1) into the plate (c = 0)."""
    b = d.boundary
    edge = np.setdiff1d(np.asarray(b.nodes), np.asarray(b["outer"].nodes))
    times = np.linspace(0.0, (FRONT * spec["box"][3]) ** 2, STEPS + 1)[1:]

    def concentration(D):
        m = Diffusion(d, Material(diffusion=M.Fick(D), capacity=1.0),
                      constraints=[Dirichlet(edge, 1.0)])
        a = Analysis(m, u=nField(d, 0.0))
        a.run(times, record=[])
        return a.u.data
    _, dc = jax.jvp(concentration, (1.0,), (1.0,))
    return np.asarray(dc)


def field_image(d, z, spec=MARK, res=RASTER):
    """z (nodal) on res x res pixels of the plate, linear in the elements,
    as RGB (uint8, rows from the bottom) in viridis (VIRIDIS) between its
    1st and 99th percentiles by area; and the mask of the pixels on the
    mesh. The others (under the ∂, at the corners' arcs) take the nearest
    pixel's value."""
    x0, y0, w, h = spec["box"]
    x = np.asarray(d.coors)
    tri = Triangulation(x[:, 0], x[:, 1], np.asarray(d.conec))
    g = (np.arange(res) + 0.5) / res
    v = LinearTriInterpolator(tri, z)(*np.meshgrid(x0 + w * g, y0 + h * g))
    on = ~np.ma.getmaskarray(v)
    v = np.asarray(v.filled(0.0))
    v = v[tuple(distance_transform_edt(~on, return_distances=False,
                                       return_indices=True))]
    lo, hi = np.percentile(v[on], [1, 99])
    s = np.clip((v - lo) / (hi - lo), 0, 1)
    rgb = colormaps["viridis"](VIRIDIS[0] + (VIRIDIS[1] - VIRIDIS[0]) * s)
    return (rgb[..., :3] * 255).round().astype(np.uint8), on


def mean_colour(rgb, on):
    """The mean of the mark's colours (of its pixels on the mesh)."""
    return to_hex(rgb[on].mean(0) / 255)


# ### SVG

def num(v):
    return f"{v:.3f}".rstrip("0").rstrip(".") or "0"


def svg_d(path, scale=1.0, dx=0.0, dy=0.0):
    """SVG path data of a matplotlib Path (scaled, moved)."""
    out = []
    for verts, code in path.iter_segments(simplify=False, curves=True):
        cmd = {MPath.MOVETO: "M", MPath.LINETO: "L", MPath.CURVE3: "Q",
               MPath.CURVE4: "C", MPath.CLOSEPOLY: "Z"}[code]
        pts = "" if code == MPath.CLOSEPOLY else " ".join(
            f"{num(dx + scale * x)} {num(dy + scale * y)}"
            for x, y in np.asarray(verts).reshape(-1, 2))
        out.append(cmd + pts)
    return "".join(out)


def plate_svg(body, spec=MARK):
    """An SVG of the plate (y up) plus a margin."""
    x0, y0, w, h = spec["box"]
    p = PAD * max(w, h)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="'
            f'{num(x0 - p)} {num(-(y0 + h + p))} {num(w + 2 * p)} '
            f'{num(h + 2 * p)}"><title>fempy</title>'
            '<g transform="scale(1,-1)" stroke-linecap="round" '
            'stroke-linejoin="round">' + "".join(body) + "</g></svg>\n")


def mark_svg(rgb, path, spec=MARK):
    """The field's image (field_image) clipped to the plate, the glyph
    white."""
    from PIL import Image
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, "PNG", optimize=True)
    data = base64.b64encode(buf.getvalue()).decode()
    x0, y0, w, h = spec["box"]
    box = (f'x="{num(x0)}" y="{num(y0)}" width="{num(w)}" '
           f'height="{num(h)}"')
    body = [f'<clipPath id="fempy-plate"><rect {box} '
            f'rx="{num(spec["radius"])}"/></clipPath>',
            f'<image {box} preserveAspectRatio="none" '
            f'clip-path="url(#fempy-plate)" '
            f'href="data:image/png;base64,{data}"/>',
            f'<path d="{svg_d(path)}" fill="#ffffff"/>']
    return plate_svg(body, spec)


def flat_svg(path, px, fill, spec=MARK):
    """A rounded square of one colour (fill) with the white glyph,
    thickened by FLAT[px][0] px at px pixels."""
    x0, y0, w, h = spec["box"]
    bold = 2 * FLAT[px][0] * (w + 2 * PAD * max(w, h)) / px
    body = [f'<rect x="{num(x0)}" y="{num(y0)}" width="{num(w)}" '
            f'height="{num(h)}" rx="{num(spec["radius"])}" fill="{fill}"/>',
            f'<path d="{svg_d(path)}" fill="#ffffff" stroke="#ffffff" '
            f'stroke-width="{num(bold)}"/>']
    return plate_svg(body)


def wordmark_svg(mark, mode):
    """The mark (100 x 100) and 'fempy': the f WORD_SIZE of the mark's
    height, its ink WORD_GAP of it from the mark, the f centred on it."""
    w = json.loads((HERE / "glyphs.json").read_text())["wordmark"]
    word = MPath(np.array(w["vertices"]), np.array(w["codes"], np.uint8))
    size = 100 * WORD_SIZE / w["f_top"]
    x = 100 * (1 + WORD_GAP) - w["left"] * size
    baseline = 50 + 50 * WORD_SIZE
    flip = word.transformed(Affine2D().scale(1, -1))    # (SVG: y down)
    d = svg_d(flip, size, x, baseline)
    vb = re.search(r'viewBox="([^"]*)"', mark).group(1)
    inner = mark[mark.index("</title>") + 8:mark.rindex("</svg>")]
    m = 2.0
    right = x + w["right"] * size
    bottom = max(100.0, baseline + 0.24 * size)
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="'
            f'{num(-m)} {num(-m)} {num(right + 2 * m)} '
            f'{num(bottom + 2 * m)}"><title>fempy</title>'
            f'<svg width="100" height="100" viewBox="{vb}">{inner}</svg>'
            f'<path d="{d}" fill="{INK[mode]}"/></svg>\n')


# ### PNG, ICO

def png(svg, out, width):
    if shutil.which("rsvg-convert"):
        subprocess.run(["rsvg-convert", "-w", str(width), "-o", str(out),
                        str(svg)], check=True)
    else:
        import cairosvg
        cairosvg.svg2png(url=str(svg), write_to=str(out), output_width=width)


def tagline_svg(mode):
    """The tagline (glyphs.json) in MUTED, its ink edge to edge."""
    t = json.loads((HERE / "glyphs.json").read_text())["tagline"]
    tag = MPath(np.array(t["vertices"]), np.array(t["codes"], np.uint8))
    flip = tag.transformed(Affine2D().scale(100, -100))   # (SVG: y down)
    (a, b), (c, e) = flip.get_extents().get_points()
    return ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="'
            f'{num(a)} {num(b)} {num(c - a)} {num(e - b)}">'
            f'<title>{t["text"]}</title>'
            f'<path d="{svg_d(flip)}" fill="{MUTED[mode]}"/></svg>\n')


def social(out, mode):
    """1280 x 640: the wordmark and the tagline under it, both
    SOCIAL widths of the image, centred as one block."""
    from PIL import Image

    def raster(svg_text, name, width):
        src, tmp = out / f".{name}.svg", out / f".{name}.png"
        src.write_text(svg_text)
        png(src, tmp, int(width * 1280))
        im = Image.open(io.BytesIO(tmp.read_bytes())).convert("RGBA")
        src.unlink()
        tmp.unlink()
        return im
    wm = raster((out / f"fempy-wordmark-{mode}.svg").read_text(),
                f"social-{mode}", SOCIAL["word"])
    tg = raster(tagline_svg(mode), f"tagline-{mode}", SOCIAL["tag"])
    gap = int(SOCIAL["gap"] * wm.height)
    top = (640 - wm.height - gap - tg.height) // 2
    im = Image.new("RGBA", (1280, 640), PAGE[mode])
    im.alpha_composite(wm, ((1280 - wm.width) // 2, top))
    im.alpha_composite(tg, ((1280 - tg.width) // 2, top + wm.height + gap))
    im.convert("RGB").save(out / f"fempy-social-{mode}.png")


def main():
    from PIL import Image
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else \
        HERE.parent / "_static" / "logo"
    out.mkdir(parents=True, exist_ok=True)
    partial = placed(glyph("partial"))
    d = mesh(partial)
    z = front(d)
    print(f"mark: {d.nelem} elements")
    rgb, on = field_image(d, z)
    mark = mark_svg(rgb, partial)
    (out / "fempy-mark.svg").write_text(mark)
    for mode in ("light", "dark"):
        (out / f"fempy-wordmark-{mode}.svg").write_text(
            wordmark_svg(mark, mode))
    fill = mean_colour(rgb, on)
    print("flat icons:", fill)
    for px, (_, size) in FLAT.items():
        g = placed(glyph("partial"),
                   dict(MARK, fit=tuple(size * f for f in MARK["fit"])))
        (out / f"fempy-icon-{px}.svg").write_text(flat_svg(g, px, fill))
    for px in ICON_SIZES:
        src = {16: "fempy-icon-16.svg", 32: "fempy-icon-32.svg"}.get(
            px, "fempy-mark.svg")
        png(out / src, out / f"fempy-icon-{px}.png", px)
    ims = [Image.open(out / f"fempy-icon-{px}.png").convert("RGBA")
           for px in (48, 32, 16)]
    ims[0].save(out / "favicon.ico", format="ICO",
                sizes=[(48, 48), (32, 32), (16, 16)], append_images=ims[1:])
    for mode in ("light", "dark"):
        social(out, mode)
    print("written to", out)


if __name__ == "__main__":
    main()
