r"""
The logo: the derivative of a transient field
=============================================

The logo of fempy is computed with fempy. Let us consider a square plate
with rounded corners, out of which the sign of a partial derivative is
cut. The sign is the bold :math:`\partial` of TeX. Its edges are kept at
the concentration :math:`c = 1`, the plate is at :math:`c = 0` at the
start, and the outer edge of the plate is without a flux. The
concentration satisfies the diffusion equation:

.. math::

    \dot c = \nabla \cdot (D \nabla c).

The logo shows the *sensitivity* of the concentration to the
diffusivity, :math:`\partial c / \partial D`, at the time :math:`t` at
which :math:`\sqrt{D t}` is 0.1 of the height of the plate. Thus, the
derivative of a finite element solution is drawn around the sign of a
derivative. In what follows, the plate is meshed around the outline of
the sign, and the sensitivity is obtained by automatic differentiation
through the time steps. It is then compared with finite differences. The
plate is of unit height, :math:`D = 1`, and no units are used.
"""

import json
from pathlib import Path

import jax
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MPath
from matplotlib.transforms import Affine2D
from matplotlib.tri import Triangulation

import fempy.mesh
from fempy import Analysis, Diffusion, Dirichlet, Material, nField
from fempy import materials as M

radius, fit = 0.22, (0.68, 0.78)    # corners; the sign's width, height
h_sign, h_far = 0.008, 0.03        # sizes of the elements
# The front is the diffusion length sqrt(D t) at the end of the analysis,
# i.e. about how far the concentration has spread from the sign. It fixes
# the end time t = front**2 / D. Since D and t enter only as their
# product, the front alone decides how far the coloured band reaches.
D, front, steps = 1.0, 0.1, 40      # diffusivity; front; time steps

# %%
# The sign
# --------
# The outline of the sign was taken once from the font cmmib10 and stored
# in ``docs/logo/glyphs.json``, so that no fonts are needed. It is a path
# of matplotlib, i.e. vertices and codes, and it consists of cubic Bézier
# curves. Its two closed contours are the outer one and that of the bowl.
# The sign is scaled to 0.68 of the width or 0.78 of the height of the
# plate, whichever is smaller, and centred on the plate.

glyphs = next(p for p in (Path("docs/logo/glyphs.json"),     # from the
                          Path("../docs/logo/glyphs.json"))  # root or
              if p.exists())                                 # examples/
g = json.loads(glyphs.read_text(encoding="utf-8"))["partial"]
sign = MPath(np.array(g["vertices"]), np.array(g["codes"], np.uint8))
(x0, y0), (x1, y1) = sign.get_extents().get_points()
s = min(fit[0] / (x1 - x0), fit[1] / (y1 - y0))
sign = sign.transformed(Affine2D().translate(-(x0 + x1) / 2, -(y0 + y1) / 2)
                        .scale(s).translate(0.5, 0.5))

contours = []                       # of the segments' control points
for v, code in sign.iter_segments(simplify=False, curves=True):
    v = v.reshape(-1, 2)
    if code == MPath.MOVETO:
        contours.append([])
        start = last = v[0]
    elif code == MPath.CLOSEPOLY:
        if np.linalg.norm(last - start) > 1e-9:
            contours[-1].append([last, start])
    else:
        contours[-1].append([last, *v])
        last = v[-1]
print(f"{len(contours)} contours of",
      [len(c) for c in contours], "Bézier curves")

# %%
# The mesh
# --------
# The mesh is made by the API of gmsh, inside :func:`fempy.mesh.model`.
# Each contour becomes a loop of Bézier curves of the OpenCASCADE kernel.
# The surface of the sign is bounded by the outer loop and the loop of the
# bowl, and it is cut out of the plate. The curves of the sign form the
# group ``sign``, and those of the plate's edge the group ``edge``. The
# elements are linear triangles of the size ``h_sign`` at the sign, which
# grows to ``h_far`` over the distance 0.39. The function
# :func:`fempy.mesh.from_gmsh` makes the domain of the mesh.

with fempy.mesh.model() as gmsh:
    occ = gmsh.model.occ

    def loop(contour):
        points = {}

        def point(x):
            key = tuple(np.round(x, 9))
            if key not in points:
                points[key] = occ.addPoint(x[0], x[1], 0)
            return points[key]
        return occ.addCurveLoop(
            [occ.addBezier([point(x) for x in c]) for c in contour])

    def on_edge(curve):
        a, b, _, p, q, _ = gmsh.model.getBoundingBox(1, curve)
        return min(abs(a), abs(b), abs(p - 1), abs(q - 1)) < 1e-6

    outer, bowl = sorted(contours, key=lambda c: -np.ptp(np.vstack(c)))
    hole = occ.addPlaneSurface([loop(outer), loop(bowl)])
    plate = occ.addRectangle(0, 0, 0, 1, 1, roundedRadius=radius)
    occ.cut([(2, plate)], [(2, hole)])
    occ.synchronize()
    surfaces = [tag for _, tag in gmsh.model.getEntities(2)]
    curves = {abs(tag) for _, tag in gmsh.model.getBoundary(
        [(2, tag) for tag in surfaces], oriented=False)}
    edge = sorted(c for c in curves if on_edge(c))
    gmsh.model.addPhysicalGroup(2, surfaces, name="plate")
    gmsh.model.addPhysicalGroup(1, sorted(curves - set(edge)), name="sign")
    gmsh.model.addPhysicalGroup(1, edge, name="edge")

    f = gmsh.model.mesh.field
    fd = f.add("Distance")
    f.setNumbers(fd, "CurvesList", sorted(curves - set(edge)))
    f.setNumber(fd, "Sampling", 80)
    ft = f.add("Threshold")
    for key, value in dict(InField=fd, SizeMin=h_sign, SizeMax=h_far,
                           DistMin=0, DistMax=0.39).items():
        f.setNumber(ft, key, value)
    f.setAsBackgroundMesh(ft)
    for key in ("MeshSizeExtendFromBoundary", "MeshSizeFromPoints",
                "MeshSizeFromCurvature"):
        gmsh.option.setNumber("Mesh." + key, 0)
    gmsh.option.setNumber("Mesh.Algorithm", 6)
    gmsh.model.mesh.generate(2)
    gmsh.model.mesh.optimize("Laplace2D")
    d = fempy.mesh.from_gmsh("tria3")
print(d)

# %%
# The sensitivity
# ---------------
# The function ``concentration`` gives the concentration at the end of the
# analysis for a diffusivity ``D``. The material has the diffusivity of
# :class:`~fempy.materials.Fick` and the unit capacity, and the sign is
# kept at :math:`c = 1` by :class:`~fempy.constraints.Dirichlet`. The
# analysis takes 40 equal steps of the backward Euler method.
#
# The function :func:`jax.jvp` gives the concentration together with its
# derivative in the direction :math:`\delta D = 1`, i.e. the
# sensitivity, in one pass. The tangents are carried through every time
# step. Therefore, the result is the derivative of the discrete solution,
# exact up to round-off, and no other solution is needed.

times = np.linspace(0.0, front ** 2 / D, steps + 1)[1:]


def concentration(D):
    model = Diffusion(d, Material(diffusion=M.Fick(D), capacity=1.0),
                      constraints=[Dirichlet("sign", 1.0)])
    a = Analysis(model, u=nField(d, 0.0))
    a.run(times, record=[])
    return a.u.data


c, dc = jax.jvp(concentration, (D,), (1.0,))
c, dc = np.asarray(c), np.asarray(dc)
print(f"dc/dD from {dc.min():.3f} to {dc.max():.3f} at t = {times[-1]:g}")

# %%
# The diffusivity and the time enter the problem only as their product
# :math:`D t`, and the same holds for the steps of the analysis. Hence,
# :math:`\partial c / \partial D = (t / D) \, \partial c / \partial t`, and
# the sensitivity is the largest where the concentration rises the
# fastest at the time :math:`t`. Next to the sign, the concentration has
# already risen nearly to 1, and the sensitivity is small. It is the
# largest in the middle of the bowl, where the diffusion arrives from all
# sides, and along the edge of the plate, which the front has reached and
# through which nothing flows out. The elements at the sign are much
# smaller than :math:`\sqrt{D t}`, so that the steep rise there is
# resolved.
#
# The logo draws the sensitivity as it is in the elements, i.e. linear,
# without their edges. The values between the 1st and the 99th
# percentiles by area are mapped to 0.15 to 0.95 of the colour map
# viridis; the weight of a node is a third of the area of its elements.
# The sign is white. The files of the logo, i.e. the mark, the wordmark
# and the icons, are written from the same field by
# ``docs/logo/make_logo.py``.

xy, t = np.asarray(d.coors), np.asarray(d.conec)
tri = Triangulation(xy[:, 0], xy[:, 1], t)
u, v = xy[t[:, 1]] - xy[t[:, 0]], xy[t[:, 2]] - xy[t[:, 0]]
area = np.abs(u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]) / 2
weight = np.bincount(t.ravel(), np.repeat(area / 3, 3), len(xy))  # nodes
i = np.argsort(dc)
limits = np.interp([0.01, 0.99], np.cumsum(weight[i]) / weight.sum(),
                   dc[i])
viridis = ListedColormap(plt.get_cmap("viridis")(np.linspace(0.15, 0.95,
                                                             256)))
fig, axes = plt.subplots(1, 2, figsize=(8, 4.2))
for ax, z, cmap, (lo, hi), title in zip(
        axes, [c, dc], ["viridis", viridis], [(0, 1), limits],
        [r"concentration $c$", r"sensitivity $\partial c / \partial D$"]):
    pc = ax.tripcolor(tri, z, shading="gouraud", cmap=cmap, vmin=lo,
                      vmax=hi)
    ax.add_patch(PathPatch(sign, fc="w", ec="none"))
    ax.set(aspect="equal", title=title)
    ax.set_axis_off()
    fig.colorbar(pc, ax=ax, shrink=0.75)
plt.show()

# %%
# The comparison with finite differences
# --------------------------------------
# The central difference :math:`[c(D + h) - c(D - h)] / 2h` needs two
# solutions per step :math:`h`. Its error, relative to the largest
# sensitivity, falls as :math:`h^2`, which is the order of the formula,
# until the round-off of :math:`c` divided by :math:`h` takes over.

print("     h    error")
for h in 10.0 ** -np.arange(1, 8):
    fd = (np.asarray(concentration(D + h))
          - np.asarray(concentration(D - h))) / (2 * h)
    print(f"{h:6.0e} {np.abs(fd - dc).max() / np.abs(dc).max():8.1e}")
