r"""
Cantilever beam
===============

Let us consider a linear elastic cantilever beam in plane stress. The
beam has the length :math:`L` and the height :math:`H`. It is clamped at
its left end and loaded at its right end by the shear force :math:`P`,
which is given per unit thickness. In what follows, the tip deflection of
the beam is compared with the theoretical solution of Timoshenko's beam
theory:

.. math::

    \delta = \frac{P L^3}{3 E I} + \frac{P L}{\kappa G A},
    \qquad I = \frac{H^3}{12}, \quad A = H, \quad \kappa = \frac{5}{6},
    \quad G = \frac{E}{2 (1 + \nu)}.

Then the balance of the forces and of the energy is checked, and the
bending stress is compared against the theory, :math:`\sigma_{xx} = M y /
I`, where :math:`M` is the bending moment and :math:`y` is measured from
the axis of the beam. Finally, the deformed beam is plotted.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.tri import Triangulation

from fempy import Analysis, Dirichlet, Load, shapes, tensor as T
from fempy import materials as M

# %%
# The beam
# --------
# The beam is meshed as a rectangle of 20 x 2 quadratic elements. Linear
# elements (``"quad4"``) are not used, since they lock in shear in bending,
# so that the beam would be too stiff. The sides of the rectangle are groups
# of nodes, which are named ``"left"``, ``"right"``, ``"bottom"`` and
# ``"top"``.

L, H, P = 10.0, 1.0, 1e-5
E, nu = 1.0, 0.3
etype = "quad9"

d = shapes.rectangle(L, H, nx=20, ny=2, etype=etype)
print(d)

# %%
# The analysis
# ------------
# The material law is three-dimensional. The option ``plane="stress"``
# condenses it at every point, so that :math:`\sigma_{zz} = 0`. All the
# quantities are then given per unit thickness, and another thickness can
# be set by ``Domain.with_measure(thickness=t)``. The left end of the beam
# is clamped, and its right end carries a shear traction. Since the problem
# is linear, one step, which takes a single solve, is sufficient.

law = M.Elastic(M.isotropic(E, nu))
clamp = Dirichlet("left")                       # u = 0
tip_load = Load("right", [0.0, -P / H])         # a traction
an = Analysis(d, law, plane="stress", constraints=[clamp], loads=[tip_load])
an.step(1.0)
u = an.u

# %%
# The deflection and the balance of forces
# ----------------------------------------
# Besides the tip deflection, two balances are checked. The reaction of
# the support, which is kept on its constraint, should balance the load.
# Moreover, the strain energy of a linear problem should be equal to half
# the work of the load, by Clapeyron's theorem.

tip = u["right"][:, 1].mean()
G = E / (2 * (1 + nu))
I, A, kappa = H ** 3 / 12, H, 5 / 6
timoshenko = -(P * L ** 3 / (3 * E * I) + P * L / (kappa * G * A))
print(f"tip deflection: FE {tip:.6e}, Timoshenko {timoshenko:.6e}, "
      f"ratio {tip / timoshenko:.4f}")

fext = an.external()
print("reaction:", clamp.reaction.sum(0),
      " load:", fext.sum())

sigma, eps = an.stress, an.strain               # 3 x 3 at the Gauss points
W = (0.5 * T.ddot(sigma, eps)).integrate()
print(f"strain energy: {W:.6e}, half the work: "
      f"{0.5 * T.dot(fext, u).sum():.6e}")

# %%
# The stresses
# ------------
# The bending stress at the Gauss points is compared away from the ends of
# the beam, since at the clamped end the Poisson contraction is blocked,
# which makes the stresses singular. The von Mises stress is transferred
# to the nodes for the plot below.

beam = d.xg.map(lambda x: P * (L - x[0]) * (x[1] - H / 2) / I)
inner = (d.xg[..., 0] > 0.2 * L) & (d.xg[..., 0] < 0.8 * L)
err = jnp.abs(sigma[..., 0, 0] - beam[:])[inner].max() / abs(beam).max()
print(f"bending stress: largest deviation from the beam's {err:.2%}")

mises = an.mises.onnodes                        # a field on the nodes

# %%
# The deformed beam
# -----------------
# The displacements are magnified, and the colours show the von Mises
# stress.

scale = 50 * max(1, round(0.2 * L / abs(tip) / 50))     # (a round number)
x = np.asarray(d.move(scale * u).coors)         # the deformed nodes
q = d.conec[:, :4]                              # the elements' corners
tri = np.r_[q[:, [0, 1, 2]], q[:, [0, 2, 3]]]
fig, ax = plt.subplots(figsize=(10, 3))
t = ax.tripcolor(Triangulation(x[:, 0], x[:, 1], tri), np.asarray(mises.data),
                 shading="gouraud", cmap="viridis")
fig.colorbar(t, ax=ax, label="von Mises stress")
ax.set_aspect("equal")
ax.grid(True, color="0.85", lw=0.5)
ax.set_axisbelow(True)                          # (the grid under the beam)
ax.set_title(f"displacements x {scale:g}")
plt.tight_layout()
plt.show()
