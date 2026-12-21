r"""
Bearing capacity of a strip footing
===================================

Let us consider a rigid strip footing of width :math:`B = 2b`, which is
pressed into weightless soil by a prescribed settlement. The soil has the
cohesion :math:`c` and the friction angle :math:`\varphi`. The mean
pressure under the footing, :math:`p`, levels off at the limit (collapse)
load. Its theoretical value is that of Prandtl, with the surcharge term of
Reissner:

.. math::

    q_u = c N_c + q N_q, \qquad N_q = e^{\pi \tan\varphi}
    \tan^2\left(\frac{\pi}{4} + \frac{\varphi}{2}\right), \qquad
    N_c = (N_q - 1) \cot\varphi,

where :math:`q` is the surcharge on the surface beside the footing, e.g.
the overburden of a footing founded at a depth. Here the footing rests on
the surface, which is unloaded beside it, so that :math:`q = 0` and
:math:`q_u = c N_c`.

The soil is a Mohr-Coulomb material with associated flow, in plane strain,
and the footing is rough. In what follows, the limit load is found by the
analysis. Then its derivative with respect to :math:`\varphi` is taken
through the whole run and compared with the theoretical value, :math:`c \,
dN_c / d\varphi`.

A study over the yield surfaces, the flow rules, the roughness of the
footing, the weight of the soil and the meshes is given by the script
``verification/footing.py`` in the repository. Its results are presented
in the :ref:`verification studies <vf-footing>`.
"""

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.tri import Triangulation

from fempy import Analysis, Dirichlet, Monitor, shapes
from fempy import materials as M
from fempy.elements import element

b, c, E, nu = 1.0, 1.0, 1000.0, 0.3     # half width, cohesion, elasticity
phi = np.radians(30.0)


def N_c(phi):
    Nq = jnp.exp(jnp.pi * jnp.tan(phi)) * jnp.tan(jnp.pi / 4 + phi / 2) ** 2
    return (Nq - 1) / jnp.tan(phi)


qu = float(c * N_c(phi))
print(f"Prandtl: q_u = c N_c = {qu:.4f}")

# %%
# The mesh
# --------
# Only half of the soil is meshed, since the centre line of the footing is
# a plane of symmetry. The domain is 1.5 times as large as the mechanism
# of Prandtl, and the mesh is graded towards the edge of the footing,
# :math:`x = b`. The elements are quadratic with reduced
# integration. The reasoning for this choice is as follows. The plastic
# flow ties the volumetric strain to the shear strain by the dilatancy.
# This is a constraint like incompressibility, under which full
# integration locks.


def extent(phi):
    """Where Prandtl's mechanism reaches the surface (from the centre)."""
    r1 = b / np.cos(np.pi / 4 + phi / 2) * np.exp(np.pi / 2 * np.tan(phi))
    return b + 2 * r1 * np.cos(np.pi / 4 - phi / 2)


W = max(12 * b, 1.5 * extent(phi))
D = 0.85 * W
xf = np.unique(np.r_[0.0, b - b * (np.geomspace(1, 0.08, 8) - 0.08) / 0.92])
h, g = xf[-1] - xf[-2], np.sqrt(1.25)  # the element size at the edge,
k = int(np.ceil(np.log(1 + W * (g - 1) / h) / np.log(g))) + 2
grow = h * np.cumsum(g ** np.arange(k))     # growing by 1.25^(1/2) from it
x = np.unique(np.r_[xf, b + grow[b + grow < W], W])
y = np.unique(np.r_[-D, -grow[grow < D][::-1], 0.0])
d = shapes.grid(x, y, etype=element("quad8", reduced=True))
xy = np.asarray(d.coors)
foot = np.flatnonzero((np.abs(xy[:, 1]) < 1e-9) & (xy[:, 0] <= b + 1e-9))
print(d)

# %%
# The analysis
# ------------
# The nodes of the footing settle by the time :math:`t`, and they do not
# slide, since the footing is rough. The sides of the domain are on
# rollers, and its base is fixed. Newton's method is used with a line
# search, since near the limit the plastic flow makes it cycle without
# one.


def analysis(phi):
    law = M.Plastic(M.isotropic(E, nu), M.MohrCoulomb(c, phi))
    return Analysis(d, law, tol=1e-6, linesearch=True, constraints=[
        Dirichlet("left", comps=0), Dirichlet("right", comps=0),
        Dirichlet("bottom"), Dirichlet(foot, 0.0, comps=0),
        Dirichlet(foot, -1.0, comps=1, amplitude=lambda t: t)])


def pressure(an):
    """The mean pressure under the footing: the reactions over b."""
    return -an.reaction[foot, 1].sum() / b


# %%
# To the limit load
# -----------------
# The method :meth:`~fempy.analysis.Analysis.advance` takes steps that
# grow while Newton's method converges easily. A
# :class:`~fempy.monitor.Monitor` records the pressure at the start, which
# gives the origin of the curve (``initial=True``), and after each step.
# The stop condition reads its history and ends the run on the plateau,
# i.e. where the slope of the load-settlement curve falls below 1 % of
# the elastic slope of the first step.


def plateau(an):
    t, p = an.monitor.history["t"], an.monitor.history["p"]
    slope = np.diff(p) / np.diff(t)     # (per step; the first elastic)
    return len(slope) > 1 and slope[-1] < 1e-2 * slope[0]


an = analysis(phi)
an.monitor = Monitor(metrics={"p": pressure}, disp=True, initial=True)
an.advance(1.0, 0.2 * qu / E, stop=plateau, on_failure="stop",
           max_steps=500, record=())
p_lim = float(an.monitor.history["p"][-1])
# (to three digits: the steps that reach the plateau, and with them the
# last digits, follow from round-off, e.g. on another device)
print(f"the limit load {p_lim:.1f} = {p_lim / qu:.2f} q_u "
      f"({an.ended}: {len(an.times)} steps)")

# %%
# The load-settlement curve
# -------------------------
# The method :meth:`~fempy.monitor.Monitor.plot` draws one metric against
# another, here the pressure against the settlement.

fig = an.monitor.plot(x="t", y="p")
ax = fig.axes[0]
ax.axhline(qu, color="k", ls=":", label="Prandtl")
ax.set(xlabel="settlement", ylabel="pressure p")
ax.legend()
plt.show()

# %%
# The plastic zone
# ----------------
# The equivalent plastic strain :math:`\kappa`, projected to the nodes,
# shows the mechanism of Prandtl. It consists of the wedge under the
# footing, the fan and the passive zone beside it.

kappa = np.asarray(an.field("kappa").onnodes.data)
kappa = np.maximum(kappa, 1e-4 * kappa.max())  # (a log scale: the edge's
q4 = d.conec[:, :4]                             # strain is far the largest)
tri = Triangulation(xy[:, 0], xy[:, 1], np.r_[q4[:, [0, 1, 2]],
                                              q4[:, [0, 2, 3]]])
fig, ax = plt.subplots(figsize=(9, 4))
t = ax.tripcolor(tri, kappa, shading="gouraud", cmap="viridis",
                 norm=LogNorm())
fig.colorbar(t, ax=ax, label=r"$\kappa$")
ax.set(xlim=(0, 1.1 * extent(phi)), ylim=(-0.6 * extent(phi), 0),
       aspect="equal")
ax.grid(True, color="0.85", lw=0.5)
ax.set_axisbelow(True)                          # (the grid under the soil)
plt.tight_layout()
plt.show()

# %%
# The derivative of the limit load
# --------------------------------
# The limit load is written as a function of :math:`\varphi`, which runs a
# new analysis through the same settlements. Its derivative is taken by
# :func:`jax.jacfwd` in the forward mode, in which the tangent is carried
# through every step, the plastic state included.

times = list(an.times)


def limit(phi):
    an = analysis(phi)
    an.run(times, record=())
    return pressure(an)


t0 = time.perf_counter()
dp = jax.jacfwd(limit)(phi)
dqu = c * jax.grad(N_c)(phi)
print(f"d p_lim / d phi = {float(dp):.0f} per radian (Prandtl: "
      f"{float(dqu):.1f}, the ratio {float(dp / dqu):.2f}), "
      f"{time.perf_counter() - t0:.1f} s")
