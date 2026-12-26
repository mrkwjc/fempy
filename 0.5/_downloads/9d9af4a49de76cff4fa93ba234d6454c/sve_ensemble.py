r"""
An ensemble of random cells
===========================

Small cells of a random two-phase material, i.e. *statistical volume
elements*, are not representative. Their apparent stiffness depends on the
boundary conditions, and it scatters from cell to cell. In what follows,
an ensemble of such cells is treated as an
:class:`~fempy.application.Application` without time steps. One run gives
the apparent stiffness of each cell, its mean and its scatter. Their
derivatives with respect to the material parameters are obtained by
automatic differentiation. Finally, a short
:class:`~fempy.application.Study` samples the parameters.

Each cell is a square of :math:`8 \times 8` voxels in plane strain. Each
voxel is either the stiffer inclusion, with :math:`E_{inc}` and
:math:`\nu_{inc}`, with the probability 0.4, or the matrix, with :math:`E
= 1` and :math:`\nu = 0.3`. The conditions are those of the
:ref:`composite cell example <sphx_glr_examples_rve_homogenization.py>`.
The generalized conditions take :math:`\ell = 0.33 \, d`, where
:math:`d` is the size of a voxel. The self-consistent conditions make the
springs of the mean tensor of the ensemble.
"""

import tempfile

import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import ListedColormap

from fempy import Mechanics, dofs, eField, nField, shapes
from fempy import materials as M
from fempy.application import Application, Output, Parameter, Study
from fempy.constraints import Affine, Generalized, Macro, Minimal, Periodic
from fempy.homogenization import apparent, self_consistent

# %%
# The application
# ---------------
# The microstructure is given by the options, i.e. the number of cells,
# their size, the random seed and the conditions. It is fixed for a run,
# which solves the whole ensemble at one set of parameters. The materials
# are element fields on one mesh, so that all the cells have one structure
# and are compiled once. The constants of the inclusion are the
# parameters, which are traced. The method ``build`` returns the cells,
# i.e. the models, and ``final`` returns the outputs. The outputs are
# written in ``jax.numpy``, so that they can be differentiated.

CONDITIONS = ["minimal", "generalized", "self-consistent", "periodic",
              "affine"]


class SVEs(Application):
    """n random voxel cells under the given conditions."""

    name, version = "sve-ensemble", "1"
    parameters = [Parameter("E_inc", 10.0, (2.0, 50.0), scale="log"),
                  Parameter("nu_inc", 0.2, (0.1, 0.4))]
    outputs = [Output("C_app"), Output("C_mean"), Output("C_std")]

    def setup(self, n=20, size=8, seed=0, conditions="generalized",
              ell_over_d=0.33, frac=0.4):
        if conditions not in CONDITIONS:
            raise ValueError(f"conditions: one of {CONDITIONS}")
        self.domain = d = shapes.rectangle(1.0, 1.0, size, size)
        rng = np.random.default_rng(seed)
        self.masks = [rng.random(len(d.conec)) < frac for _ in range(n)]
        self.conditions = conditions
        self.ell = ell_over_d / size            # (the cell: a unit square)
        corner = np.flatnonzero(np.all(np.asarray(d.coors) == 0, axis=1))
        self.corner = dofs(nField(d, [0.0, 0.0]), corner)

    def cell(self, mask, p):
        d, bc = self.domain, self.conditions
        E = eField(d, jnp.where(mask, p["E_inc"], 1.0))
        nu = eField(d, jnp.where(mask, p["nu_inc"], 0.3))
        law = M.Elastic(M.isotropic(E, nu))
        H = Macro(strain=np.zeros((2, 2)))
        if bc == "periodic":
            m = Mechanics(d, law, fixed=self.corner)
            return m.with_constraints([Periodic("left", "right", macro=H),
                                       Periodic("bottom", "top", macro=H)])
        m = Mechanics(d, law)
        if bc == "minimal":
            return m.with_constraints([Minimal(d.boundary, H)])
        if bc == "affine":
            return m.with_constraints([Affine(d.boundary, H)])
        return m.with_constraints([Generalized(d.boundary, H, C=m,
                                               ell=self.ell)])

    def build(self, p):
        return [self.cell(mask, p) for mask in self.masks]

    def final(self, cells, result):
        if self.conditions == "self-consistent":
            C, _ = self_consistent(cells)
        else:
            C = apparent(cells)
        return {"C_app": C, "C_mean": C.mean(0), "C_std": C.std(0)}


# %%
# Some of the cells
# -----------------
# The first four cells of the ensemble are shown voxel by voxel. The
# inclusions are yellow, and the matrix is violet.

app = SVEs(conditions="generalized")
d = app.domain
size = int(round(np.sqrt(len(d.conec))))
xc = np.asarray(d.coors)[d.conec].mean(1)      # the voxels' centres
iy, ix = np.floor(xc[:, ::-1] * size).astype(int).T
two = ListedColormap([plt.cm.viridis(0.0), plt.cm.viridis(1.0)])
fig, axes = plt.subplots(1, 4, figsize=(9, 2.5))
fig.patch.set_alpha(0.0)                        # (a transparent background)
for ax, mask in zip(axes, app.masks):
    image = np.zeros((size, size))
    image[iy, ix] = mask
    ax.imshow(image, origin="lower", extent=(0, 1, 0, 1), cmap=two,
              vmin=0, vmax=1)
    ax.set_axis_off()
plt.tight_layout()
plt.show()

# %%
# The conditions: the bias and the scatter
# ----------------------------------------
# One run is made for each kind of conditions, at the default parameters,
# where :math:`E_{inc} / E = 10`. It gives the mean and the standard
# deviation of two components of the apparent tensor over the 20 cells.

print(f"{'':16s}{'C1111 mean':>12s}{'std':>9s}{'C1212 mean':>12s}"
      f"{'std':>9s}{'wall':>8s}")
C1111 = {}
for bc in CONDITIONS:
    r = SVEs(conditions=bc).run()
    if r.status != "ok":
        raise RuntimeError(r.message)
    m, s = r.outputs["C_mean"], r.outputs["C_std"]
    C1111[bc] = r.outputs["C_app"][:, 0, 0, 0, 0]
    print(f"{bc:16s}{m[0, 0, 0, 0]:12.4f}{s[0, 0, 0, 0]:9.4f}"
          f"{m[0, 1, 0, 1]:12.4f}{s[0, 1, 0, 1]:9.4f}{r.wall:7.1f}s")

fig, ax = plt.subplots(figsize=(7, 3.5))
for i, bc in enumerate(CONDITIONS):
    ax.plot(np.full(len(C1111[bc]), i), C1111[bc], "o", alpha=0.4)
    ax.plot(i, C1111[bc].mean(), "k_", ms=20)
ax.set_xticks(range(len(CONDITIONS)), CONDITIONS)
ax.set_ylabel(r"$C_{1111}$ of each cell")
ax.grid(True, color="0.85", lw=0.5)
plt.tight_layout()
plt.show()

# %%
# Derivatives of the mean and the scatter
# ---------------------------------------
# The method :meth:`~fempy.application.Application.check` first verifies
# that every parameter reaches the model as a traced value. The Jacobians
# are then exact, since they are obtained by automatic differentiation
# through the solves.

app = SVEs(conditions="generalized").check()
for out in ("C_mean", "C_std"):
    v, dv = app.jacobian(out, ["E_inc", "nu_inc"])
    print(f"{out}_1111 = {v[0, 0, 0, 0]:.4f}: d / d E_inc = "
          f"{dv['E_inc'][0, 0, 0, 0]:.4f}, d / d nu_inc = "
          f"{dv['nu_inc'][0, 0, 0, 0]:.4f}")

# %%
# A study over the materials
# --------------------------
# Four Sobol' points are taken within the bounds of the parameters. The
# runs and their Jacobians are kept in a store, here a temporary folder.
# A study resumes from its store.

with tempfile.TemporaryDirectory() as tmp:
    st = Study(app, tmp, free=["E_inc", "nu_inc"])
    st.sample(4, plan="sobol", seed=0)
    st.run()
    X, Y = st.arrays("C_mean")
    _, Z = st.arrays("C_app")
    st.jacobians("C_std")
    _, S, J = st.jacobian_arrays("C_std")
print(f"{len(X)} points, C_app of shape {Z.shape}")
print(f"{'E_inc':>8s}{'nu_inc':>8s}{'C1111':>9s}{'std':>8s}"
      f"{'d std / d E_inc':>17s}")
for x, y, s, j in zip(X, Y, S, J):
    print(f"{x[0]:8.3f}{x[1]:8.3f}{y[0, 0, 0, 0]:9.4f}"
          f"{s[0, 0, 0, 0]:8.4f}{j[0, 0, 0, 0, 0]:17.4f}")
