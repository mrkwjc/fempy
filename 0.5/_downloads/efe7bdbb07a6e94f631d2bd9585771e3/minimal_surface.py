r"""
Minimal surface between two rings
=================================

Let us consider a soap film spanned between two coaxial rings. The film
takes the shape of the least area, which is a *catenoid*. It is described
as the graph :math:`z = u(x, y)` over the annulus :math:`R_1 \le r \le R_2`
which minimizes the area:

.. math::

    A(u) = \int \sqrt{1 + |\nabla u|^2} \, dA,

with :math:`u = 0` on the inner ring and :math:`u = h` on the outer one.
The Euler-Lagrange equation of the area, given by:

.. math::

    \nabla \cdot \frac{\nabla u}{\sqrt{1 + |\nabla u|^2}} = 0,

is nonlinear. The exact solution is the catenoid :math:`r = \cosh(z +
\ln 2)`, i.e.:

.. math::

    u(r) = \operatorname{arccosh} r - \ln 2, \qquad R_1 = 1.25, \quad
    R_2 = 2.5,

Its area is equal to :math:`\pi \left[ r \sqrt{r^2 - 1} +
\operatorname{arccosh} r \right]_{R_1}^{R_2}`. The height :math:`h =
u(R_2)` of the outer ring is taken from this catenoid, whose neck, of
radius 1, lies at :math:`z = -\ln 2`, below the inner ring. Another
:math:`h` would give another catenoid, :math:`r = a \cosh((z - z_0) / a)`,
with :math:`a` and :math:`z_0` fitted to the rings. In what follows, the
film is solved on one mesh and compared with the exact solution. Then the
convergence of the error is examined on a sequence of meshes, from a
coarser to finer ones.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

from fempy import (Dirichlet, energy, grad, nField, newton, residual, shapes,
                   tangent)

R1, R2 = 1.25, 2.5


def exact(r):
    return np.arccosh(r) - np.log(2.0)


h = exact(R2)
area = np.pi * ((R2 * np.sqrt(R2 ** 2 - 1) + np.arccosh(R2))
                - (R1 * np.sqrt(R1 ** 2 - 1) + np.arccosh(R1)))

# %%
# The area as an energy
# ---------------------
# The area density is written for one point in plain ``jax.numpy``. Its
# first variation, i.e. the residual, and its second variation, i.e. the
# tangent, are obtained by automatic differentiation.


def psi(u, gu, x):
    return jnp.sqrt(1.0 + gu @ gu)


kernel = energy(psi)

# %%
# The annulus
# -----------
# The annulus is meshed as a rectangle in :math:`(r, \theta)`, which is
# mapped to polar coordinates. Thus the midside nodes of the quadratic
# elements lie on the circles. The seam at :math:`\theta = 0` is closed by
# merging the coincident nodes. The sides ``"left"`` and ``"right"`` of the
# rectangle become the inner and the outer ring.


def polar(c):
    r, t = c[:, 0], c[:, 1]
    return np.c_[r * np.cos(t), r * np.sin(t)]


def annulus(nr):
    """nr cells across the annulus, about square ones around it."""
    nt = int(np.ceil(2 * np.pi * (R1 + R2) / 2 / ((R2 - R1) / nr)))
    return shapes.rectangle(R2 - R1, 2 * np.pi, nr, nt, "quad9",
                            origin=(R1, 0.0), map=polar, merge=True)


# %%
# The film
# --------
# Newton's method diverges when it starts from the flat film, :math:`u =
# 0`, with the jump to :math:`u = h` at the outer ring written into the
# start. Therefore the heights of the rings are given as Dirichlet
# constraints instead. Newton's method then brings them in by its first
# step, from the flat start, where the tangent is the Laplacian. This is
# due to the fact that :math:`\sqrt{1 + g^2} \approx 1 + g^2/2` for small
# slopes. Thus the first iterate is the harmonic film, and the iterations
# then converge quadratically. They are printed with ``verbose=True``.


def system(u):
    d = u.domain
    return residual(d, kernel, u), tangent(d, kernel, u)


def film(d, verbose=False):
    rings = [Dirichlet("left", 0.0), Dirichlet("right", h)]
    return newton(system, nField(d, 0.0), constraints=rings, verbose=verbose)


d = annulus(4)
print(d)
u = film(d, verbose=True)

r = np.linalg.norm(np.asarray(d.coors), axis=1)
print(f"nodal error: max |u - exact| = "
      f"{np.abs(np.asarray(u.data) - exact(r)).max():.3e}")
A = float(grad(u).map(lambda g: psi(0, g, 0)).integrate())
print(f"area: FE {A:.10f}, exact {area:.10f}")

# %%
# Convergence
# -----------
# The :math:`L_2` error of :math:`u` and the error of the area are
# computed on meshes of 2, 4, 8 and 16 cells across the annulus. Their
# rates are the base-2 logarithms of the ratios of the errors on
# successive meshes.

print(f"{'cells':>6} {'nnode':>7} {'L2 error':>10} {'rate':>5} "
      f"{'area error':>11} {'rate':>5}")
prev = None
for nr in (2, 4, 8, 16):
    dn = annulus(nr)
    un = film(dn)
    ue = dn.xg.map(lambda x: jnp.arccosh(jnp.linalg.norm(x)) - jnp.log(2.0))
    e2 = float(jnp.sqrt(((un - ue) ** 2).integrate()))
    ea = abs(float(grad(un).map(lambda g: psi(0, g, 0)).integrate()) - area)
    rates = ("", "") if prev is None else (
        f"{np.log2(prev[0] / e2):5.2f}", f"{np.log2(prev[1] / ea):5.2f}")
    print(f"{nr:>6} {dn.nnode:>7} {e2:10.3e} {rates[0]:>5} {ea:11.3e} "
          f"{rates[1]:>5}")
    prev = (e2, ea)

# %%
# The catenoid
# ------------
# The film is plotted on the finest mesh.

x = np.asarray(dn.coors)
q = dn.conec[:, :4]                             # the elements' corners
tri = Triangulation(x[:, 0], x[:, 1], np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]])
ax = plt.figure(figsize=(7, 6)).add_subplot(projection="3d")
ax.plot_trisurf(tri, np.asarray(un.data), cmap="viridis", edgecolor="none",
                alpha=0.9)
ax.set_box_aspect((1, 1, 0.6))
plt.tight_layout()
plt.show()
