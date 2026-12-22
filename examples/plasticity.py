r"""
Thick-walled cylinder under internal pressure
=============================================

Let us consider an elastic-plastic thick-walled cylinder, :math:`a \le r
\le b`, in plane strain, with von Mises plasticity. The internal pressure
:math:`p` is raised in steps towards the limit pressure and then removed.
For perfect plasticity of an incompressible material, with the shear yield
stress :math:`k = \sigma_y / \sqrt{3}`, the plastic zone :math:`a \le r \le
c` satisfies:

.. math::

    p = k \left( 1 - \frac{c^2}{b^2} + 2 \ln\frac{c}{a} \right), \qquad
    p_{lim} = 2 k \ln\frac{b}{a}.

The cylinder below has :math:`\nu = 0.3`, for which this solution is a
close approximation, since the axial stress is then not exactly the mean of
the other two principal stresses. In what follows, the radius of the
plastic zone is compared with this solution during the loading. After the
unloading, the bore keeps a compressive residual hoop stress, which is the
principle of the *autofrettage* of gun barrels and pressure vessels.
Finally, the derivative of the displacement of the bore at the highest load
with respect to the yield stress is taken through all the loading steps.
"""

import time

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fempy import Analysis, Dirichlet, Load, Model, Monitor, shapes
from fempy import materials as M

# %%
# The cylinder
# ------------
# A quarter of the cross-section is meshed as a rectangle in :math:`(r,
# \theta)`, which is mapped to polar coordinates. The cut faces are planes
# of symmetry. The pressure on the bore follows the load factors :math:`p
# / p_{lim}` given at the times :math:`t = 1, 2, \dots`, so that the
# cylinder is first loaded and then unloaded.
#
# A :class:`~fempy.model.Model` describes what is solved. It is a pytree,
# so that its parameters, here the yield stress, can be traced by JAX,
# e.g. under :func:`jax.grad`. An :class:`~fempy.analysis.Analysis` drives
# the model in time and keeps its state, i.e. the plastic strains.

a, b = 1.0, 2.0                         # the bore's and the outer radius
E, nu, sy = 200.0, 0.3, 0.25            # perfect plasticity
k = sy / np.sqrt(3)
p_lim = 2 * k * np.log(b / a)


def polar(x):
    return jnp.stack([x[:, 0] * jnp.cos(x[:, 1]),
                      x[:, 0] * jnp.sin(x[:, 1])], 1)


d = shapes.rectangle(b - a, np.pi / 2, nx=8, ny=12, etype="quad8",
                     origin=(a, 0.0), map=polar)
bore = d.boundary["left"]               # r = a
factors = [0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.0]
steps = np.arange(1, len(factors) + 1)


def cylinder(sy):
    return Model(d, M.Plastic(M.isotropic(E, nu), M.Mises(sy)),
                 constraints=[Dirichlet("bottom", comps=1),
                              Dirichlet("top", comps=0)],
                 loads=[Load(bore, -p_lim * bore.normal,
                             amplitude=(np.r_[0, steps], [0] + factors))])


# %%
# Loading
# -------
# A :class:`~fempy.monitor.Monitor` records a row per step. The row holds
# the time, the number of Newton iterations, the wall time and the given
# metrics. Here the metrics are the radial displacement of the bore and
# the radius of the plastic zone, i.e. of the farthest Gauss point that
# has yielded. They are written in ``jax.numpy``, so that they are also
# evaluated inside the compiled steps.

r_bore = np.flatnonzero(np.isclose(np.hypot(*np.asarray(d.coors).T), a))
rg = jnp.hypot(d.xg[..., 0], d.xg[..., 1])


def ur_bore(an):
    return jnp.mean(jnp.hypot(*an.u[r_bore].T))


def plastic_radius(an):
    return jnp.max(jnp.where(an.field("kappa").data > 0, rg, a))


cyl = Analysis(cylinder(sy))
cyl.run(steps[:-1], record=(),
        monitor=Monitor(metrics={"u_r": ur_bore, "c": plastic_radius}))

h = cyl.monitor.history
cs = np.linspace(a, b, 20001)
print(f"p_lim = {p_lim:.4f}")
print(f"{'p / p_lim':>10} {'u_r(a)':>10} {'c (FE)':>8} {'c (theory)':>11} "
      f"{'iterations':>11}")
for f, ur, c, it in zip(factors, h["u_r"], h["c"], h["iterations"]):
    c_th = cs[np.argmin(np.abs(1 - cs ** 2 / b ** 2 + 2 * np.log(cs / a)
                               - f * p_lim / k))]
    print(f"{f:10.2f} {ur:10.5f} {c:8.3f} {c_th:11.3f} {it:11d}")

# %%
# Unloading: the residual stresses
# --------------------------------
# The pressure is removed in one more step.

cyl.run(steps[-1:], record=())
s = np.asarray(cyl.field("stress").data)
xg = np.asarray(d.xg.data)
theta = np.arctan2(xg[..., 1], xg[..., 0])
hoop = (s[..., 0, 0] * np.sin(theta) ** 2 + s[..., 1, 1] * np.cos(theta) ** 2
        - 2 * s[..., 0, 1] * np.sin(theta) * np.cos(theta))
near = np.asarray(rg) < float(rg.min()) + 0.05
print(f"after unloading: the residual hoop stress at the bore "
      f"{hoop[near].mean():.4f}, u_r(a) = {float(ur_bore(cyl)):.5f}")

fig, ax = plt.subplots(figsize=(6, 4))
ax.plot(np.asarray(rg).ravel(), hoop.ravel(), ".", ms=3)
ax.axhline(0.0, color="k", lw=0.5)
ax.set(xlabel="r", ylabel="residual hoop stress")
ax.grid(True, color="0.85", lw=0.5)
plt.tight_layout()
plt.show()

# %%
# A derivative through the load path
# ----------------------------------
# The displacement of the bore at the highest load is written as a
# function of the yield stress, which runs a new analysis through the
# loading steps. Its derivative is taken by :func:`jax.grad` in the
# reverse mode, through all the steps and the plastic state. It is
# compared with central finite differences.


def ur_max(sy):
    cyl = Analysis(cylinder(sy))
    cyl.run(steps[:-1], record=())
    return ur_bore(cyl)


t0 = time.perf_counter()
g = jax.grad(ur_max)(sy)
t_grad = time.perf_counter() - t0
dh = 1e-6
t0 = time.perf_counter()
fd = (ur_max(sy + dh) - ur_max(sy - dh)) / (2 * dh)
t_fd = time.perf_counter() - t0
print(f"d u_r(a) / d sy: {float(g):.5f} by jax.grad ({t_grad:.1f} s), "
      f"{float(fd):.5f} by finite differences ({t_fd:.1f} s, two runs)")
