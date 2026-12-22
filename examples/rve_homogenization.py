r"""
Apparent stiffness of a composite cell
======================================

Let us consider a periodic composite in plane strain, whose unit cell
contains a stiff circular inclusion. The *apparent stiffness* of the cell,
:math:`C_{ijkl} = \partial \bar\sigma_{ij} / \partial
\bar\varepsilon_{kl}`, is the derivative of the average stress with
respect to the average strain. It depends on the boundary conditions by
which the average strain is imposed on the cell. These conditions are as
follows, the minimal ones giving the softest stiffness and the affine ones
the stiffest.

minimal
    Only the average strain is prescribed, by Lagrange multipliers. This
    gives a uniform traction on the boundary.
generalized
    The average strain is prescribed, and springs hold the boundary to
    :math:`\bar{\boldsymbol\varepsilon} \mathbf{x}`. Their stiffness is
    :math:`\mathbf{D} = \mathbf{n} \cdot \mathbb{C} \cdot \mathbf{n} / \ell`,
    i.e. the acoustic tensor of the material next to the boundary over a
    length :math:`\ell`. The limit :math:`\ell \to \infty` gives the
    minimal conditions, and :math:`\ell \to 0` the affine ones. No
    periodic mesh is needed.
periodic
    The displacements satisfy :math:`\mathbf{u}(\text{right}) =
    \mathbf{u}(\text{left}) + \bar{\boldsymbol\varepsilon}
    (\mathbf{x}_\text{right} - \mathbf{x}_\text{left})`, and the same
    holds between the bottom and the top.
affine
    The displacements :math:`\mathbf{u} = \bar{\boldsymbol\varepsilon}
    \mathbf{x}` are prescribed on the whole boundary.

The apparent tensors lie between the bounds of Reuss (uniform stress) and
Voigt (uniform strain):

.. math::

    \text{Reuss} \le \text{minimal} \le \text{generalized}(\ell) \le
    \text{affine} \le \text{Voigt}, \qquad \text{minimal} \le
    \text{periodic} \le \text{affine}.

In what follows, the apparent tensors are computed under each kind of
conditions, and their order is checked. Finally, they are checked against
a cell under uniaxial stress.
"""

import matplotlib.pyplot as plt
import numpy as np

from fempy import Mechanics, dofs, nField, shapes
from fempy import materials as M
from fempy.constraints import Affine, Generalized, Macro, Minimal, Periodic
from fempy.homogenization import apparent, self_consistent

# %%
# The cell
# --------
# The cell is a square of 40 x 40 quadratic elements. The elements whose
# centres lie in the circle form the inclusion, which is thus a staircase
# circle, and the rest form the matrix.

n, radius = 40, 0.3
E, nu = (1.0, 10.0), (0.3, 0.2)             # the matrix, the inclusion

d = shapes.rectangle(1.0, 1.0, n, n, "quad8")
xc = np.asarray(d.coors)[d.conec[:, :4]].mean(1)        # element centres
inside = np.linalg.norm(xc - 0.5, axis=1) < radius
d = d.with_groups(egroups={"matrix": np.flatnonzero(~inside),
                           "inclusion": np.flatnonzero(inside)})
frac = inside.mean()                        # (the elements' areas equal)
materials = {"matrix": M.Elastic(M.isotropic(E[0], nu[0])),
             "inclusion": M.Elastic(M.isotropic(E[1], nu[1]))}
print(d)
print(f"the inclusion's volume fraction {frac:.4f} "
      f"(the circle's {np.pi * radius ** 2:.4f})")

# %%
# The cell under each kind of conditions
# --------------------------------------
# A :class:`~fempy.model.Model` of the cell is given its conditions by
# :meth:`~fempy.model.Model.with_constraints`. The conditions drive a
# :class:`~fempy.constraints.Macro`, i.e. the average strain. The periodic
# conditions leave a rigid translation free, and therefore a corner is
# fixed.

x = np.asarray(d.coors)
corner = np.flatnonzero(np.all(x == 0.0, axis=1))


def cell(bc, E, ell=None):
    """The cell (a Model) under the conditions bc, driving the Macro E."""
    if bc == "periodic":
        m = Mechanics(d, materials, fixed=dofs(nField(d, [0.0, 0.0]),
                                               corner))
        return m.with_constraints([Periodic("left", "right", macro=E),
                                   Periodic("bottom", "top", macro=E)])
    m = Mechanics(d, materials)
    if bc == "minimal":
        return m.with_constraints([Minimal(d.boundary, E)])
    if bc == "affine":
        return m.with_constraints([Affine(d.boundary, E)])
    return m.with_constraints([Generalized(d.boundary, E, C=m, ell=ell)])


def zero():
    return Macro(strain=np.zeros((2, 2)))


def voigt(C):
    """C_ijkl (2, 2, 2, 2) as a Voigt matrix [xx, yy, xy]."""
    ij = [(0, 0), (1, 1), (0, 1)]
    return np.array([[C[a + b] for b in ij] for a in ij])


def C_iso(E, nu):
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return np.array([[lam + 2 * mu, lam, 0], [lam, lam + 2 * mu, 0],
                     [0, 0, mu]])


# %%
# The apparent tensors
# --------------------
# The function :func:`~fempy.homogenization.apparent` differentiates the
# average stress with respect to the average strain. It applies
# :func:`jax.jacfwd` through Newton's method, which takes a solve per
# independent component of the strain. The generalized conditions are
# used over a range of :math:`\ell`. In addition, the self-consistent
# conditions are used, whose springs take the apparent tensor itself,
# :math:`\mathbb{C}_s = \mathbb{C}_{app}(\mathbb{C}_s)`. They are solved by
# :func:`~fempy.homogenization.self_consistent`.

Cm, Ci = C_iso(E[0], nu[0]), C_iso(E[1], nu[1])
R = {"Reuss": np.linalg.inv((1 - frac) * np.linalg.inv(Cm)
                            + frac * np.linalg.inv(Ci)),
     "minimal": voigt(apparent(cell("minimal", zero()))),
     "periodic": voigt(apparent(cell("periodic", zero()))),
     "affine": voigt(apparent(cell("affine", zero()))),
     "Voigt": (1 - frac) * Cm + frac * Ci}
ells = [1e3, 10.0, 1.0, 0.3, 0.1, 0.01, 1e-4]
general = {ell: voigt(apparent(cell("generalized", zero(), ell)))
           for ell in ells}
consistent = {}
for ell in (1.0, 0.3):
    info = {}
    C, Cs = self_consistent(cell("generalized", zero(), ell), info=info)
    consistent[ell] = voigt(C), info["iterations"]


def row(name, C):
    print(f"{name:22s}" + "".join(f"{v:10.4f}" for v in
                                  (C[0, 0], C[1, 1], C[0, 1], C[2, 2])))


print(f"{'':22s}{'C11':>10s}{'C22':>10s}{'C12':>10s}{'C66':>10s}")
for name, C in R.items():
    row(name, C)
print("generalized (ell / the cell's size):")
for ell, C in general.items():
    row(f"  ell = {ell:g}", C)
print("self-consistent generalized:")
for ell, (C, its) in consistent.items():
    row(f"  ell = {ell:g} ({its} its)", C)

# %%
# The order of the bounds
# -----------------------
# The tensors are compared as quadratic forms, i.e. :math:`\mathbf{A} \le
# \mathbf{B}` if :math:`\mathbf{B} - \mathbf{A}` is positive semidefinite.
# Moreover, the periodic tensor of the square cell should be symmetric and
# have the symmetry of the square.


def below(a, b):
    return np.linalg.eigvalsh(b - a).min() >= -1e-10


chain = [R["Reuss"], R["minimal"]] + list(general.values()) + \
    [R["affine"], R["Voigt"]]
print("Reuss <= minimal <= generalized (ell decreasing) <= affine <= "
      f"Voigt: {all(map(below, chain[:-1], chain[1:]))}")
print(f"minimal <= periodic <= affine: "
      f"{below(R['minimal'], R['periodic'])} and "
      f"{below(R['periodic'], R['affine'])}")
print(f"ell -> inf, ell -> 0: |C - minimal| = "
      f"{abs(general[ells[0]] - R['minimal']).max():.1e}, |C - affine| = "
      f"{abs(general[ells[-1]] - R['affine']).max():.1e}")
Cp = R["periodic"]
print(f"periodic: |C - C^T| = {abs(Cp - Cp.T).max():.1e}, "
      f"C11 - C22 = {Cp[0, 0] - Cp[1, 1]:.1e}, "
      f"|C13|, |C23| = {abs(Cp[:2, 2]).max():.1e}")

# %%
# Under the generalized conditions, :math:`C_{11}` goes from the minimal
# value to the affine one as :math:`\ell` decreases. The bounds of Reuss
# and Voigt lie far below and above, and they are left out of the plot.

fig, ax = plt.subplots(figsize=(7, 4))
ax.semilogx(ells, [C[0, 0] for C in general.values()], "o-",
            label="generalized")
for name, ls, color in (("minimal", "--", "C1"), ("periodic", "-.", "C2"),
                        ("affine", "--", "C3")):
    ax.axhline(R[name][0, 0], ls=ls, color=color, label=name)
ax.set(xlabel=r"$\ell$ / the cell's size", ylabel=r"$C_{11}$")
ax.grid(True, color="0.85", lw=0.5)
ax.legend(fontsize=8, ncol=2)
plt.tight_layout()
plt.show()

# %%
# Uniaxial stress
# ---------------
# A :class:`~fempy.constraints.Macro` can also be mixed-controlled. Here
# the strain :math:`\bar\varepsilon_{xx}` is given, and the other average
# stresses are zero. The modulus obtained in this way should be equal to
# :math:`E'_x = \bar\sigma_{xx} / \bar\varepsilon_{xx} = 1 /
# (\mathbb{C}^{-1})_{1111}` of the apparent tensor.

nan = np.nan
print("uniaxial stress, the plane strain modulus E'_x = sxx / exx:")
for bc, C in (("minimal", R["minimal"]), ("generalized", general[0.3]),
              ("periodic", Cp), ("affine", R["affine"])):
    Em = Macro(strain=[[0.01, nan], [nan, nan]],
               stress=[[nan, 0.0], [0.0, 0.0]])
    m = cell(bc, Em, 0.3)
    m.solve()
    Ex = Em.stress[0, 0] / Em.strain[0, 0]
    print(f"{bc:12s}{Ex:10.4f}   1 / (C^-1)_11 = "
          f"{1 / np.linalg.inv(C)[0, 0]:.4f}   eyy / exx = "
          f"{Em.strain[1, 1] / Em.strain[0, 0]:+.4f}")
print("the anisotropy (periodic): 2 C66 / (C11 - C12) = "
      f"{2 * Cp[2, 2] / (Cp[0, 0] - Cp[0, 1]):.4f}")
