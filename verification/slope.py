"""
Factor of safety of a slope by strength reduction (plane strain,
Drucker-Prager plasticity, associated or not; IMPL-EX to the collapse
detected by fempy.Collapse). The slope of Griffiths & Lane (1999,
example 1): height H = 10, 2:1 (26.6 degrees), unit weight gamma = 20,
c = 0.05 gamma H, phi = 20 degrees, E = 1e5, nu = 0.3; their factor of
safety 1.4 (Bishop and Morgenstern's charts: 1.38).

The domain: the upper level 2 H beyond the crest, the slope, the lower
level 1.5 H before the toe, on a foundation layer down to the depth
D H below the crest (D = 1: the base at the toe, Griffiths & Lane's
case, no lower level; D = 1.5 by default). The base fixed, the sides on
rollers; quad8 with reduced integration on three blocks joined (the
slope mapped from a rectangle, the foundation under it and the lower
level, of the same element size).

Strength reduction: the law of the time t (fempy.of), c / F and
arctan(tan(phi) / F) with F = max(1, t); psi stays (psi = 0: no
dilatancy at any F; associated: the potential of the reduced phi,
tan(psi) = tan(phi) / F). The weight first:
Material(rho=2, solid=law) with Gravity(10, amplitude=min(t, 1)), in
10 steps to t = 1 (F = 1); then t (= F) grows from 1 in adaptive steps,
first dF = 0.0025: IMPL-EX (one linear solve a step, robust also for psi
< phi, where newton fails), Collapse() both steps (the failure process,
the plastic bands and IMPL-EX's own error resolved: associated flow
within ~0.8 % of newton's collapse on any mesh) and stops (eta_W, the
elastic share of the deformation change, below 0.05 over a window: a
mechanism). The factor of safety: F at the stop. Printed along: eta_W
and the crest displacement E delta / (gamma H^2) (the total, the weight
included). Non-associated flow (psi = 0) collapses earlier (no length
scale: the bands, and so F a little, depend on the mesh and the steps).

Run from the repository root (or after 'pip install -e .'):
    python verification/slope.py [level] [psi] [D]
e.g. python verification/slope.py 0 0 (level: the mesh, 0 coarse; psi in
degrees, fixed while phi is reduced, or phi: associated, the default),
or python verification/slope.py 1 phi 1
"""

import sys
import time

import jax.numpy as jnp
import numpy as np

from fempy import (Analysis, Collapse, Dirichlet, Gravity, Material, of,
                   compilation_cache, shapes)
from fempy import materials as M
from fempy.elements import element

compilation_cache()                     # (a rerun skips most compilation)
args = sys.argv[1:]
level = int(args[0]) if args else 0
psi = (None if len(args) < 2 or args[1] == "phi"   # (None: associated)
       else np.radians(float(args[1])))
D = float(args[2]) if len(args) > 2 else 1.5
H, rho, g, E, nu = 10.0, 2.0, 10.0, 1e5, 0.3
gamma = rho * g
c, phi = 0.05 * gamma * H, np.radians(20.0)
F_max, dF0 = 3.0, 0.0025                # the reduction's bound, first step
if D < 1:
    sys.exit(f"D: the depth below the crest in H, at least 1, not {D:g}")


def mesh(level, D):
    """The upper level (2 H) and the slope (2:1), on the foundation
    (down to D H below the crest) with the lower level (1.5 H): the
    toe at (0, 0); elements of about H / 6 / 2^level."""
    q8 = element("quad8", reduced=True)
    n = 2 ** level
    L = 4 * H                           # the toe to the right side

    def slope(p):                       # (the unit square onto the slope)
        y = p[:, 1] * H
        return np.c_[2 * y + p[:, 0] * (L - 2 * y), y]
    unit = lambda k: np.linspace(0.0, 1.0, k + 1)
    blocks = [shapes.grid(unit(24 * n), unit(6 * n), etype=q8, map=slope)]
    if D > 1:
        y = np.linspace(-(D - 1) * H, 0.0,
                        max(1, round(6 * n * (D - 1))) + 1)
        blocks += [shapes.grid(L * unit(24 * n), y, etype=q8),
                   shapes.grid(np.linspace(-1.5 * H, 0.0, 9 * n + 1), y,
                               etype=q8)]
    return shapes.join(*blocks)


d = mesh(level, D)
x = np.asarray(d.coors)
at = lambda k, v: np.flatnonzero(np.abs(x[:, k] - v) < 1e-6 * H)
crest = int(np.argmin(np.hypot(x[:, 0] - 2 * H, x[:, 1] - H)))
C = M.isotropic(E, nu)


def law(t, c, phi):
    F = jnp.maximum(t, 1.0)
    g = None if psi is None else M.DruckerPrager(phi=psi)
    return M.Implex(M.Plastic(C, M.DruckerPrager(
        c / F, jnp.arctan(jnp.tan(phi) / F)), g))


an = Analysis(d, Material(rho=rho, solid=of("t", law, c, phi)),
              constraints=[Dirichlet(at(1, x[:, 1].min())),
                           Dirichlet(at(0, x[:, 0].min()), comps=0),
                           Dirichlet(at(0, x[:, 0].max()), comps=0)],
              loads=[Gravity(g, amplitude=lambda t: min(t, 1.0))], tol=1e-6)


def delta(an):
    """The crest displacement, E delta / (gamma H^2)."""
    return float(np.hypot(*np.asarray(an.u.data[crest]))) * E / (
        gamma * H ** 2)


dil = "associated" if psi is None else f"psi = {np.degrees(psi):g} deg"
print(f"slope 2:1, H = {H:g}, c / (gamma H) = {c / (gamma * H):g}, phi = "
      f"{np.degrees(phi):g} deg, {dil}, D = {D:g}: {d.nelem} quad8")
t0 = time.perf_counter()
an.run(np.linspace(0.1, 1.0, 10), record=())
print(f"the weight: E delta / (gamma H^2) = {delta(an):.4f} at the crest")
print(f"{'F':>7} {'eta_W':>7} {'E delta / (gamma H^2)':>22}")
history = []


def monitor(an):
    history.append((float(an.t), delta(an)))
    if len(history) % 20 == 1:          # (one in twenty: many small steps)
        print(f"{history[-1][0]:7.4f} {col.etas[-1][1]:7.4f} "
              f"{history[-1][1]:22.4f}")


col = Collapse()                        # (the stop and the steps)
an.advance(F_max, dF0, stop=col, callback=monitor, on_failure="stop",
           max_steps=3000, record=())
steps = f"{len(history)} steps, {time.perf_counter() - t0:.1f} s"
if col.reason != "collapse":
    why = col.reason or (f"no convergence at {an.failed:.4f}"
                         if an.failed is not None else an.ended)
    print(f"no collapse up to F = {float(an.t):.4f} ({why}), {steps}")
    sys.exit(1)
print(f"collapse: the factor of safety F = {float(an.t):.4f} (eta_W < "
      f"{col.eta:g} from F = {col.first:.4f}), E delta / (gamma H^2) = "
      f"{history[-1][1]:.4f} at the crest, {steps}")
