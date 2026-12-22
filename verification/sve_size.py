"""
Size convergence of the apparent conductivity of random voxel cells
under each kind of boundary conditions (as example 2 of Wojciechowski,
SGEM 2023; D10 in docs/design/model-design.md).

A random two-phase medium of W x W square voxels of the size d: each
conducts k = 10 with probability 0.4, else k = 1 (2D, isotropic in the
mean). It is cut into square windows of the side L = 2 d, 4 d, ..., W d,
each window a cell; the mean apparent conductivity k_app = (k_xx +
k_yy) / 2 over the windows of one size against L / d (every size
averages the same medium):

    minimal      the average gradient only: too soft for small cells
                 (the mean of the resistivities, <K^-1>^-1)
    affine       T = H . x on the boundary: too stiff
    periodic     between them (on a non-periodic medium)
    generalized  springs D = (n . k . n) / ell, ell / d = 1 and 0.33 (the
                 2023 paper's choice for its soils)
    self-cons.   generalized with D of the windows' mean tensor (C_s),
                 ell / d = 0.33

The windows partition the medium, so the mean of the affine ones
decreases with L and the minimal one (of the resistivities) increases
(Huet's partition theorem): both tend to the effective conductivity,
bounding it from both sides at every L. The generalized means lie in
between; how flat they are in L depends on ell.

Run from the repository root (or after 'pip install -e .'):
    python verification/sve_size.py             # a 16 x 16 medium
    python verification/sve_size.py 32          # 32 x 32 (~4 min)
"""

import functools
import sys
import time

import numpy as np

from fempy import Heat, dofs, eField, nField, shapes
from fempy import materials as M
from fempy.constraints import Affine, Generalized, Macro, Minimal, Periodic
from fempy.homogenization import apparent, self_consistent

W = int(sys.argv[1]) if len(sys.argv) > 1 else 16
sizes = [n for n in (2, 4, 8, 16, 32, 64) if n <= W and W % n == 0]
k1, k2 = 1.0, 10.0
d = 1.0                                 # the voxel size
medium = np.random.default_rng(0).random((W, W)) < 0.4   # [y, x]


@functools.cache
def domain(n):
    """The mesh of a cell of n x n voxels (the side L = n d): one per
    size, so all its cells and conditions compile once (a new mesh
    compiles again)."""
    return shapes.rectangle(n * d, n * d, n, n)


def windows(n):
    """The masks (inclusions per element) of the (W / n)^2 windows."""
    mesh = domain(n)
    xc = np.asarray(mesh.coors)[np.asarray(mesh.conec)].mean(1)
    ix, iy = np.floor(xc / d).astype(int).T
    return [medium[j + iy, i + ix] for j in range(0, W, n)
            for i in range(0, W, n)]


def cells(n, bc, masks, ell_over_d=None):
    """Cells of n x n voxels, one per mask (generalized: ell = ell_over_d
    d)."""
    mesh = domain(n)
    corner = np.flatnonzero(np.all(np.asarray(mesh.coors) == 0, axis=1))
    out = []
    for mask in masks:
        law = M.Fourier(eField(mesh, np.where(mask, k2, k1)))
        H = Macro(grad=np.zeros(2), sym=False)
        if bc == "periodic":
            m = Heat(mesh, law, fixed=dofs(nField(mesh, 0.0), corner))
            out.append(m.with_constraints([
                Periodic("left", "right", macro=H),
                Periodic("bottom", "top", macro=H)]))
            continue
        m = Heat(mesh, law)
        b = mesh.boundary
        g = {"minimal": lambda: Minimal(b, H),
             "affine": lambda: Affine(b, H),
             "generalized": lambda: Generalized(b, H, C=m,
                                                ell=ell_over_d * d)}[bc]()
        out.append(m.with_constraints([g]))
    return out


def k_mean(K, compliance=False):
    """(k_xx + k_yy) / 2 of the mean tensor of the cells (n, 2, 2): <K>,
    or <K^-1>^-1 (compliance)."""
    K = np.asarray(K)
    m = np.linalg.inv(np.linalg.inv(K).mean(0)) if compliance else \
        K.mean(0)
    return 0.5 * (m[0, 0] + m[1, 1])


columns = ["minimal", "gen 1", "gen 0.33", "self-cons.", "periodic",
           "affine"]
f = medium.mean()
print(f"{W} x {W} voxels, k = {k1:g} / {k2:g}, fraction {f:.3f}; Voigt "
      f"{(1 - f) * k1 + f * k2:.4f}, Reuss "
      f"{1 / ((1 - f) / k1 + f / k2):.4f}")
head = "".join(f"{c:>11s}" for c in columns)
print(f"\n{'L / d':>6s}{'cells':>7s}{head}{'wall':>7s}")
for n in sizes:
    masks = windows(n)
    t = time.perf_counter()
    row = [apparent(cells(n, "minimal", masks))]
    row += [apparent(cells(n, "generalized", masks, ell_over_d))
            for ell_over_d in (1.0, 0.33)]
    row.append(self_consistent(cells(n, "generalized", masks,
                                     ell_over_d=0.33))[0])
    row += [apparent(cells(n, bc, masks)) for bc in ("periodic", "affine")]
    ks = [k_mean(row[0], compliance=True)] + [k_mean(K) for K in row[1:]]
    print(f"{n:6d}{len(masks):7d}" + "".join(f"{k:11.4f}" for k in ks)
          + f"{time.perf_counter() - t:6.1f}s")
