r"""
Factor of safety of a slope
===========================

Let us consider the slope of example 1 of Griffiths and Lane (1999). The
slope has the height :math:`H = 10` and the inclination 2:1 (26.6
degrees), and it rests on a foundation layer. The soil has the unit weight
:math:`\gamma = 20`, the cohesion :math:`c = 0.05 \gamma H` and the
friction angle :math:`\varphi = 20` degrees. In what follows, the factor
of safety of the slope is found by *strength reduction*. The strength
parameters are divided by a factor :math:`F`:

.. math::

    c_F = \frac{c}{F}, \qquad \tan\varphi_F = \frac{\tan\varphi}{F},

which grows until the slope collapses. The factor of safety is the value
of :math:`F` at the collapse. Griffiths and Lane give 1.4, and the charts
of Bishop and Morgenstern give 1.38.

A study over the meshes, the dilatancy and the depth of the foundation is
given by the script ``verification/slope.py`` in the repository. Its
results are presented in the :ref:`verification studies <vf-slope>`.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

from fempy import (Analysis, Collapse, Dirichlet, Gravity, Material, Monitor,
                   of, shapes)
from fempy import materials as M
from fempy.elements import element

H, rho, g, E, nu = 10.0, 2.0, 10.0, 1e5, 0.3
gamma = rho * g
c, phi = 0.05 * gamma * H, np.radians(20.0)

# %%
# The mesh
# --------
# The mesh is joined from three blocks of quadratic elements with reduced
# integration. The first block is the slope with the upper level, onto
# which a rectangle is mapped. The second is the foundation under it, down
# to :math:`1.5 H` below the crest. The third is the lower level before
# the toe, which is at the origin.

q8 = element("quad8", reduced=True)
L = 4 * H                               # from the toe to the right side


def slope(p):                           # (the unit square onto the slope)
    y = p[:, 1] * H
    return np.c_[2 * y + p[:, 0] * (L - 2 * y), y]


def unit(k):                            # (k equal parts of [0, 1])
    return np.linspace(0.0, 1.0, k + 1)


y = np.linspace(-0.5 * H, 0.0, 7)
d = shapes.join(shapes.grid(unit(48), unit(12), etype=q8, map=slope),
                shapes.grid(L * unit(48), y, etype=q8),
                shapes.grid(np.linspace(-1.5 * H, 0.0, 19), y, etype=q8))
x = np.asarray(d.coors)


def at(k, v):                           # (the nodes with x_k = v)
    return np.flatnonzero(np.abs(x[:, k] - v) < 1e-6 * H)


crest = int(np.argmin(np.hypot(x[:, 0] - 2 * H, x[:, 1] - H)))
print(d)

# %%
# The strength reduction
# ----------------------
# The law is made a function of the time :math:`t` by
# :func:`~fempy.materials.of`, with :math:`F = \max(1, t)`. It is the
# Drucker-Prager plasticity with associated flow and the reduced strength.
# The weight is applied first, in ten steps to :math:`t = 1`, where
# :math:`F = 1`. Then :math:`t` grows. The IMPL-EX scheme
# (:class:`~fempy.materials.Implex`) extrapolates the plastic strain, so
# that each step takes one linear solve.


def law(t, c, phi):
    F = jnp.maximum(t, 1.0)
    return M.Implex(M.Plastic(M.isotropic(E, nu), M.DruckerPrager(
        c / F, jnp.arctan(jnp.tan(phi) / F))))


an = Analysis(d, Material(rho=rho, solid=of("t", law, c, phi)),
              constraints=[Dirichlet(at(1, x[:, 1].min())),
                           Dirichlet(at(0, x[:, 0].min()), comps=0),
                           Dirichlet(at(0, x[:, 0].max()), comps=0)],
              loads=[Gravity(g, amplitude=lambda t: min(t, 1.0))], tol=1e-6)
an.run(np.linspace(0.1, 1.0, 10), record=())


def delta(an):
    """The crest's displacement, scaled: E delta / (gamma H^2)."""
    return float(np.hypot(*np.asarray(an.u[crest]))) * E / (
        gamma * H ** 2)


print(f"the weight: E delta / (gamma H^2) = {delta(an):.4f} at the crest")

# %%
# To the collapse
# ---------------
# The criterion :class:`~fempy.analysis.Collapse` chooses the steps, which
# are small where the plastic bands form. Moreover, it stops the run at a
# mechanism, i.e. when the elastic share of the change of the deformation,
# :math:`\eta_W`, stays below 0.05. The monitor prints every 20th step,
# together with the displacement of the crest.

col = Collapse()
an.monitor = Monitor(metrics={"delta": delta}, disp=20)
an.advance(3.0, 0.0025, stop=col, on_failure="stop", max_steps=3000,
           record=())
F = float(an.t)
print(f"{col.reason}: the factor of safety F = {F:.4f} (eta_W < {col.eta:g} "
      f"from F = {col.first:.4f})")

# %%
# The crest's displacement
# ------------------------
# The displacement of the crest grows slowly while the slope stands, and
# rapidly as :math:`F` approaches the factor of safety.

fig = an.monitor.plot(x="t", y="delta")
ax = fig.axes[0]
ax.set(xlabel="F", ylabel=r"$E \delta / (\gamma H^2)$")
plt.show()

# %%
# The mechanism
# -------------
# The plastic strain at the collapse, projected to the nodes, shows the
# slip band, which runs from the toe to behind the crest.

kappa = np.asarray(an.field("kappa").onnodes.data)
q4 = d.conec[:, :4]
tri = Triangulation(x[:, 0], x[:, 1], np.r_[q4[:, [0, 1, 2]],
                                            q4[:, [0, 2, 3]]])
fig, ax = plt.subplots(figsize=(10, 3.5))
t = ax.tripcolor(tri, kappa, shading="gouraud", cmap="viridis")
fig.colorbar(t, ax=ax, label=r"$\kappa$")
ax.set_aspect("equal")
ax.grid(True, color="0.85", lw=0.5)
ax.set_axisbelow(True)                  # (the grid under the soil)
plt.tight_layout()
plt.show()
