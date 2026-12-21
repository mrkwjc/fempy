r"""
Damage under a load turned through a right angle
================================================

Let us consider a material that is first pulled along :math:`x` beyond
its strength, then unloaded and pulled along :math:`y`. Its cracks of the
first loading are perpendicular to :math:`x`, so that they should not
weaken it along :math:`y`. The isotropic law
:class:`~fempy.materials.Damage`, however, describes the cracks by a
scalar, which reduces the stiffness in every direction. In the
anisotropic law :class:`~fempy.materials.AnisotropicDamage`, on the other
hand, the damage is a tensor, and the history of the loading is kept for
each direction separately. Thus the material pulled along :math:`y`
behaves as an undamaged one.

The material is tested on a single element in uniaxial strain, i.e.
with all the other strains held at zero. In this state, the equivalent
strain is proportional to the strain, :math:`e = c \, \varepsilon`, and
the stress along the pull is given by:

.. math::

    \sigma = (1 - d_s(\kappa)) (\lambda + 2 \mu) \, \varepsilon,

where :math:`d_s` is the damage of the softening and :math:`\kappa` the
largest equivalent strain in the direction of the pull. In what follows,
the stresses of both laws are compared with this solution. Then the
stiffness left after the first loading is shown in all the directions of
the plane.
"""

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np

from fempy import Analysis, Dirichlet, Monitor, shapes
from fempy import materials as M

# %%
# The test
# --------
# The element is a unit square in plane strain, held on rollers on its
# four sides. The right side is moved along :math:`x` up to the strain
# :math:`\varepsilon_1` at :math:`t = 1` and back by :math:`t = 2`. Then
# the top side is moved along :math:`y` up to :math:`\varepsilon_2` at
# :math:`t = 3`. The strain is thus prescribed, and the stress follows
# from the law alone. Both laws are given the same parameters of a
# concrete: the strength :math:`\kappa_0` of the equivalent strain and
# the softening of rate :math:`\beta`. The modified von Mises strain,
# with the ratio :math:`k = 10` of the compressive to the tensile
# strength, is the equivalent strain.

E, nu = 30e3, 0.2                       # MPa
kappa0, beta, k = 1e-4, 2000.0, 10.0
eps1, eps2 = 1.6e-4, 4e-4
C = M.isotropic(E, nu)
lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))

d = shapes.rectangle(1.0, 1.0, 1, 1)
rollers = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
           Dirichlet("right", eps1, comps=0,
                     amplitude=([0, 1, 2], [0, 1, 0])),
           Dirichlet("top", eps2, comps=1, amplitude=([2, 3], [0, 1]))]
steps = np.r_[np.linspace(0, 1, 21)[1:], np.linspace(1, 2, 6)[1:],
              np.linspace(2, 3, 31)[1:]]

laws = {"isotropic": M.Damage(C, kappa0, beta=beta, k=k, nu=nu),
        "anisotropic": M.AnisotropicDamage(C, kappa0, beta=beta, k=k,
                                           nu=nu)}

# %%
# The loading
# -----------
# A :class:`~fempy.monitor.Monitor` records the stresses of each step.
# The analysis is stopped after the unloading, at :math:`t = 2`, where
# the state of the material left by the first loading is kept. Then it
# is continued with the pull along :math:`y`. The damage tensor stays
# diagonal, and its diagonal is printed.

stress = {"sx": lambda an: an.field("stress").data[..., 0, 0].mean(),
          "sy": lambda an: an.field("stress").data[..., 1, 1].mean()}
runs, after = {}, {}
for name, law in laws.items():
    an = Analysis(d, law, constraints=rollers)
    an.run(steps[steps <= 2], record=(), monitor=Monitor(metrics=stress))
    after[name] = tuple(an.field(n).data[0, 0] for n in law.state_names)
    an.run(steps[steps > 2], record=())
    runs[name] = an
    D1 = np.asarray(after[name][law.state_names.index("damage")])
    D2 = np.asarray(an.field("damage").data[0, 0])
    if D1.ndim == 2:
        D1, D2 = np.diag(D1), np.diag(D2)
    print(f"{name:>11}: the damage after the first loading "
          f"{np.round(D1, 4).tolist()}, at the end "
          f"{np.round(D2, 4).tolist()}")

# %%
# The stresses are compared with the solution given above. The
# equivalent strain of a uniaxial strain gives the factor :math:`c`. The
# history of the isotropic law is a scalar, which the pull along
# :math:`y` exceeds only beyond the largest strain along :math:`x`. In
# the anisotropic law, the history along :math:`y` starts from zero.

c = float(M.equivalent_strain(jnp.diag(jnp.array([1.0, 0.0, 0.0])), k, nu))
soft = laws["isotropic"].softening
t = np.asarray(runs["isotropic"].monitor.history["t"])
ex = eps1 * np.interp(t, [0, 1, 2, 3], [0, 1, 0, 0])
ey = eps2 * np.interp(t, [2, 3], [0, 1])
kappa_x = c * eps1 * np.minimum(t, 1)


def sigma(kappa, eps):
    return (1 - soft(kappa)) * (lam + 2 * mu) * eps


theory = {"isotropic": np.where(t <= 2, sigma(kappa_x, ex), sigma(
              np.maximum(kappa_x, c * ey), ey)),
          "anisotropic": np.where(t <= 2, sigma(kappa_x, ex),
                                  sigma(c * ey, ey))}
for name, an in runs.items():
    h = an.monitor.history
    fe = np.where(t <= 2, h["sx"], h["sy"])
    print(f"{name:>11}: the largest difference from the solution "
          f"{np.abs(fe - theory[name]).max():.1e} MPa, the strength along "
          f"y {max(h['sy']):.2f} MPa")

t0 = np.r_[0.0, t]
x, y = t0 <= 2, t0 >= 2
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
for (name, an), style in zip(runs.items(), ("C3-", "C2--")):
    h = an.monitor.history
    axes[0].plot(1e3 * np.r_[0, ex][x], np.r_[0, h["sx"]][x], style,
                 label=name)
    axes[1].plot(1e3 * np.r_[0, ey][y], np.r_[0, h["sy"]][y], style,
                 label=name)
for name in laws:
    axes[0].plot(1e3 * np.r_[0, ex][x], np.r_[0, theory[name]][x], "k:")
    axes[1].plot(1e3 * np.r_[0, ey][y], np.r_[0, theory[name]][y], "k:",
                 label="theory" if name == "anisotropic" else None)
axes[0].set(title=r"the pull along $x$",
            xlabel=r"$\varepsilon_{xx}$ [$10^{-3}$]",
            ylabel=r"$\sigma_{xx}$, $\sigma_{yy}$ [MPa]")
axes[1].set(title=r"the pull along $y$",
            xlabel=r"$\varepsilon_{yy}$ [$10^{-3}$]",
            ylim=(0, 1.3 * float(np.max(theory["anisotropic"]))))
axes[1].legend(loc="upper right", fontsize=8)
for ax in axes:
    ax.grid(True, color="0.85", lw=0.5)
plt.tight_layout()
plt.show()

# %%
# The stiffness left in each direction
# ------------------------------------
# The damage left after the first loading is shown by the stiffness
# against a uniaxial strain along each direction of the plane,
# :math:`\mathbf{n} \cdot \boldsymbol{\sigma}(\mathbf{n} \otimes
# \mathbf{n}) \cdot \mathbf{n}`. It is given by the stress of each law
# at its damage, ``stress_at``, at the state kept at :math:`t = 2`.
# Undamaged, it is :math:`\lambda + 2 \mu` in every direction.

theta = np.linspace(0, 2 * np.pi, 181)


def stiffness(law, state):
    def along(a):
        n = jnp.array([jnp.cos(a), jnp.sin(a), 0.0])
        return n @ law.stress_at(jnp.outer(n, n), state)[0] @ n
    return np.asarray(jax.vmap(along)(theta)) / (lam + 2 * mu)


fig, ax = plt.subplots(figsize=(4.6, 4.6), subplot_kw={"projection": "polar"})
ax.plot(theta, np.ones_like(theta), "k:", label="undamaged")
for (name, law), style in zip(laws.items(), ("C3-", "C2-")):
    ax.plot(theta, stiffness(law, after[name]), style, label=name)
ax.set_rmax(1.1)
ax.set_rticks([0.5, 1.0])
ax.legend(loc="upper left", bbox_to_anchor=(0.9, 1.1), fontsize=8)
plt.tight_layout()
plt.show()
