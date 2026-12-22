r"""
Large deflection of a cantilever
================================

Let us consider a beam like that of the cantilever example, but twice as
slender, :math:`L = 10` and :math:`H = 0.5`, now in plane strain and loaded
at its end by a vertical force :math:`P`. The force is a dead load, i.e.
its direction does not follow the rotating end, and it is large enough to
bend the beam through about 70 degrees. Since the displacements
are no longer small, the strain energy is written with the deformation
gradient :math:`\mathbf{F} = \mathbf{I} + \nabla \mathbf{u}`. The material
is compressible neo-Hookean, with the energy in plane strain given by:

.. math::

    \psi = \frac{\mu}{2} (I_1 - 3) - \mu \ln J + \frac{\lambda}{2}
    (\ln J)^2, \qquad I_1 = \operatorname{tr}(\mathbf{F}^T \mathbf{F})
    + 1, \quad J = \det \mathbf{F},

For small strains it reduces to linear elasticity with the Lamé constants
:math:`\lambda` and :math:`\mu`. In what follows, the energy is written
directly as a function of the displacement gradient at a point, and fempy
obtains the residual and the tangent from it by differentiation. The load
is applied in steps.

The reference solution is the *elastica*, i.e. an inextensible
Euler-Bernoulli beam with the rotation :math:`\theta(s)` along its arc
length :math:`s`:

.. math::

    EI \, \theta'' = -P \cos\theta, \qquad \theta(0) = 0, \quad
    \theta'(L) = 0,

where :math:`EI = E H^3 / (12 (1 - \nu^2))` is the bending stiffness in
plane strain. The tip displacements are then given by :math:`v = \int_0^L
\sin\theta \, ds` and :math:`L - u = \int_0^L \cos\theta \, ds`.
"""

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from scipy.integrate import solve_bvp

from fempy import (dofs, energy, load, nField, newton, residual, shapes,
                   tangent, tensor as T)

# %%
# The strain energy
# -----------------
# The energy is written for one point in plain ``jax.numpy``. Its
# arguments ``u`` and ``gu`` are the displacement and its gradient at the
# point, and ``x`` are the coordinates of the point. The function
# :func:`~fempy.assembly.energy` turns it into a kernel, whose residual and
# tangent are the first and the second derivative of the energy.

L, H = 10.0, 0.5
E, nu = 1.0, 0.3
mu = E / (2 * (1 + nu))
lam = E * nu / ((1 + nu) * (1 - 2 * nu))
EI = E / (1 - nu ** 2) * H ** 3 / 12


def psi(u, gu, x):
    F = T.eye(2) + gu
    J = T.det(F)
    I1 = T.ddot(F, F) + 1.0                     # tr C, with C_zz = 1
    return 0.5 * mu * (I1 - 3) - mu * jnp.log(J) + 0.5 * lam * jnp.log(J) ** 2


kernel = energy(psi)

# %%
# The beam, its support and its load
# ----------------------------------
# The displacement is a field on the nodes, and the degrees of freedom of
# the clamped end are fixed. The end load is a unit total force spread
# over the right end, which is scaled by :math:`P` in each step.

d = shapes.rectangle(L, H, nx=40, ny=2, etype="quad9")
u = nField(d, [0.0, 0.0])
fixed = dofs(u, "left")
unit = load(d.boundary["right"], [0.0, -1.0 / H])


def system(u, P):
    """The residual and the tangent at the load P (compiled once)."""
    return residual(d, kernel, u) - P * unit, tangent(d, kernel, u)


# %%
# The elastica
# ------------
# The boundary value problem of the elastica is solved by
# :func:`scipy.integrate.solve_bvp`, with the arc length scaled to 1.

def elastica(alpha):
    """The elastica's tip displacements (u/L, v/L) at alpha = PL^2/EI."""
    s = np.linspace(0, 1, 201)
    sol = solve_bvp(lambda s, y: np.vstack([y[1], -alpha * np.cos(y[0])]),
                    lambda a, b: np.array([a[0], b[1]]), s,
                    np.zeros((2, s.size)), tol=1e-10)
    th = sol.sol(s)[0]
    return 1 - np.trapezoid(np.cos(th), s), np.trapezoid(np.sin(th), s), sol


# %%
# The load steps
# --------------
# The load parameter :math:`\alpha = P L^2 / EI` is increased in ten
# steps. Each step is solved by :func:`~fempy.solvers.newton`, starting
# from the solution of the previous one.

tip = d.ngroup("right")
print(f"{'PL^2/EI':>8} {'FE u/L':>8} {'v/L':>8}   {'elastica u/L':>12} "
      f"{'v/L':>8} {'rotation':>9}")
history = []
for alpha in np.linspace(0.5, 5.0, 10):
    P = alpha * EI / L ** 2
    u = newton(system, u, fixed, args=(P,))
    ut, vt = -float(u[tip][:, 0].mean()) / L, -float(u[tip][:, 1].mean()) / L
    ue, ve, sol = elastica(alpha)
    print(f"{alpha:8.2f} {ut:8.4f} {vt:8.4f}   {ue:12.4f} {ve:8.4f} "
          f"{np.degrees(sol.sol(1.0)[0]):8.1f}d")
    history.append((alpha, np.asarray(d.move(u).coors), sol))

# %%
# The deformed shapes
# -------------------
# The outline of the beam at some of the steps is plotted together with
# the centreline of the elastica.

fig, ax = plt.subplots(figsize=(8, 6))
edges = d.boundary.conec[:, :2]                 # the outline's segments
s = np.linspace(0, 1, 201)
for alpha, x, sol in history[1::3]:
    for e in edges:
        ax.plot(*x[e].T, "b-", lw=1)
    th = sol.sol(s)[0]
    ds = np.diff(s, prepend=0.0)
    ax.plot(L * np.cumsum(np.cos(th) * ds),
            H / 2 - L * np.cumsum(np.sin(th) * ds), "r--", lw=1)
    ax.annotate(f"{alpha:g}", x[tip].mean(0), xytext=(6, -10),
                textcoords="offset points", va="top")
ax.plot([], [], "b-", label="FE, neo-Hookean")
ax.plot([], [], "r--", label="elastica (centreline)")
ax.set_aspect("equal")
ax.grid(True, color="0.85", lw=0.5)
ax.legend()
ax.set_title(r"a dead end load (labels: $PL^2/EI$)")
plt.tight_layout()
plt.show()
