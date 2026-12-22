"""
Bearing capacity of a strip footing on cohesive-frictional soil (plane
strain, Drucker-Prager or Mohr-Coulomb plasticity, associated or not,
weightless or with its weight; fempy.Analysis with adaptive steps to the
limit load: newton to the load plateau or IMPL-EX to the collapse).

A rigid footing of width B = 2 b is pressed into the soil by a prescribed
settlement; the load levels off at the limit (collapse) load, which for
weightless soil of cohesion c and friction angle phi is Prandtl's

    q_u = c N_c,   N_c = (N_q - 1) cot(phi),
    N_q = exp(pi tan(phi)) tan(pi/4 + phi/2)^2      (phi = 0: N_c = 2 + pi)

for a rough footing (no slip: Prandtl's rigid wedge under it) and a
smooth one (free slip: Hill's mechanism) alike. Half of it is modelled
(symmetry), on a mesh graded towards the footing's edge; the half of
the domain is max(12 b, 1.5 times the extent of Prandtl's mechanism)
wide and 0.85 times as deep. The elements are quad8 with reduced
integration (the plastic flow ties the volumetric strain to the shear
strain by the dilatancy, a constraint like incompressibility: full
integration locks, the load keeps rising). The models, the same in
plane strain:

    dp   Drucker-Prager fitted to Mohr-Coulomb in plane strain
         (Plastic(C, DruckerPrager(c, phi), DruckerPrager(phi=psi)),
         fit="plane_strain")
    mc   Mohr-Coulomb (Plastic(C, MohrCoulomb(c, phi), MohrCoulomb(phi=
         psi))): with an isotropic C and a Mohr-Coulomb potential its
         default corners are exact, the pyramid itself, by the
         closed-form return in principal stresses
    mcs  the smooth Mohr-Coulomb yield (MohrCoulomb(c, phi, corners=
         "smooth"), rounded at its edges) with the Drucker-Prager
         potential of the same fit (a smooth flow rule)

and the dilatancy angle psi (the potential's; psi = phi: associated).

The weight (gamma = rho g, given as gamma B / c): Material(rho=gamma,
solid=law) with Gravity(1.0), the soil first brought to its geostatic
state in one step: the exact 1D field of the box (rollers at the sides,
a fixed base) settles the surface uniformly by u0 = gamma D^2 / (2 M),
M = E (1 - nu) / ((1 + nu) (1 - 2 nu)), and the footing follows it (no
reaction from the weight; holding it at 0 would pull the soil under it
into tension); the settlement s on top of that. The limit load then
exceeds c N_c; Terzaghi's superposition c N_c + gamma b N_gamma (for a
rough footing at phi = 30 degrees N_gamma = 14.75, exact: Martin 2005)
is conservative: the mechanism of both is stronger than the sum of
each one's (the meshes here: 15-22 % above it at gamma B / c = 1).

Two ways to the limit:

    newton  the rate-independent return and newton (associated flow:
            exact equilibrium each step); the settlement steps grow
            while newton converges easily (Analysis.advance), with a
            line search (plastic flow near the limit makes newton
            cycle); the run stops on the plateau: the load-settlement
            slope below 1e-2 of the elastic one (or at collapse: a
            settlement step without equilibrium after a nearly flat
            one). Finally the derivative of the limit load with
            respect to phi, by forward AD through the whole run (the
            weightless one against Prandtl's c dN_c/dphi).
    implex  IMPL-EX (Implex(Plastic(...)): the plastic strain
            extrapolated, the tangent the elastic C: one linear solve a
            step, robust also for non-associated flow, psi < phi, where
            newton fails); Collapse() both steps (the failure process,
            the plastic bands and IMPL-EX's own error resolved) and
            stops (eta_W, the elastic share of the deformation change,
            below 0.05 over a window: a mechanism). Non-associated flow
            (psi = 0) has no load plateau: the load peaks and softens
            as the mechanism forms (no length scale: on finer meshes it
            forms earlier, at a lower load; the peak depends on the
            steps too).

Run from the repository root (or after 'pip install -e .'):
    python verification/footing.py [phi] [level] [dp|mc|mcs] [rough|smooth]
                               [newton|implex] [psi] [gamma B / c]
e.g. python verification/footing.py 30 1 mc (level: the mesh, 0 coarse;
angles in degrees, psi by default phi), or
    python verification/footing.py 30 0 dp rough implex 0 1
"""

import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from fempy import (Analysis, Collapse, Dirichlet, Gravity, Material,
                   compilation_cache, shapes)
from fempy import materials as M
from fempy.elements import element

compilation_cache()                     # (a rerun skips most compilation)
args = sys.argv[1:]
phi = np.radians(float(args[0]) if args else 20.0)
level = int(args[1]) if len(args) > 1 else 0
model = args[2] if len(args) > 2 else "dp"
base = args[3] if len(args) > 3 else "rough"
method = args[4] if len(args) > 4 else "newton"
psi = np.radians(float(args[5])) if len(args) > 5 else None  # (None: phi)
GAMMA = float(args[6]) if len(args) > 6 else 0.0
b, c, E, nu = 1.0, 1.0, 1000.0, 0.3     # half width, cohesion, elasticity
gamma = GAMMA * c / (2 * b)             # the unit weight
implex = method == "implex"
if method not in ("newton", "implex"):
    sys.exit(f"method: newton or implex, not {method!r}")
if model not in ("dp", "mc", "mcs"):
    sys.exit(f"model: dp, mc or mcs, not {model!r}")


def N_c(phi):
    Nq = jnp.exp(jnp.pi * jnp.tan(phi)) * jnp.tan(jnp.pi / 4 + phi / 2) ** 2
    # (phi = 0: the limit 2 + pi and its slope pi^2 / 2 + 2 pi + 2)
    return jnp.where(phi == 0,
                     2 + jnp.pi + (jnp.pi ** 2 / 2 + 2 * jnp.pi + 2) * phi,
                     (Nq - 1) / jnp.tan(jnp.where(phi == 0, 1.0, phi)))


def extent(phi):
    """Where Prandtl's mechanism reaches the surface (from the centre)."""
    r1 = b / np.cos(np.pi / 4 + phi / 2) * np.exp(np.pi / 2 * np.tan(phi))
    return b + 2 * r1 * np.cos(np.pi / 4 - phi / 2)


def mesh(level, W, D, growth=1.25):
    """Half the domain, W x D, graded towards the footing's edge x = b:
    4 2^level - 1 elements under the footing, the element size growing by
    growth^(1/2^level) away from it."""
    n = 4 * 2 ** level
    xf = np.unique(np.r_[0.0, b - b * (np.geomspace(1, 0.08, n) - 0.08)
                         / 0.92])
    h = xf[-1] - xf[-2]
    g = growth ** (1.0 / 2 ** level)
    k = int(np.ceil(np.log(1 + max(W, D) * (g - 1) / h) / np.log(g))) + 2
    steps = h * np.cumsum(g ** np.arange(k))
    x = np.unique(np.r_[xf, b + steps[b + steps < W], W])
    y = np.unique(np.r_[-D, -steps[steps < D][::-1], 0.0])
    return shapes.grid(x, y, etype=element("quad8", reduced=True))


W = max(12 * b, 1.5 * extent(phi))     # the mechanism inside, with margin
D = 0.85 * W
d = mesh(level, W, D)
x = np.asarray(d.coors)
foot = np.flatnonzero((np.abs(x[:, 1]) < 1e-9) & (x[:, 0] <= b + 1e-9))
Mo = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))   # (the oedometric modulus)
u0 = gamma * D ** 2 / (2 * Mo)          # the geostatic surface settlement


def material(phi):
    C = M.isotropic(E, nu)
    g = M.DruckerPrager(phi=phi if psi is None else psi)
    if model == "dp":
        law = M.Plastic(C, M.DruckerPrager(c, phi), g)
    elif model == "mc":
        law = M.Plastic(C, M.MohrCoulomb(c, phi),
                        None if psi is None else M.MohrCoulomb(phi=psi))
    else:
        law = M.Plastic(C, M.MohrCoulomb(c, phi, corners="smooth"), g)
    law = M.Implex(law) if implex else law
    return Material(rho=gamma, solid=law) if gamma else law


def analysis(phi):
    """Settlement t at the footing (u_y = -(u0 + t); rough: u_x = 0
    too)."""
    bcs = [Dirichlet("left", comps=0), Dirichlet("right", comps=0),
           Dirichlet("bottom"),
           Dirichlet(foot, -1.0, comps=1, amplitude=lambda t: u0 + t)]
    if base == "rough":
        bcs.append(Dirichlet(foot, 0.0, comps=0))
    an = Analysis(d, material(phi), constraints=bcs,
                  loads=[Gravity(1.0)] if gamma else [], tol=1e-6,
                  linesearch=not implex)
    if gamma:                           # the geostatic state (s ~ 0)
        an.run([1e-9 * qu / E], record=())
    return an


def pressure(an):
    """The mean pressure under the footing (the reactions / b)."""
    return -an.reaction.data[foot, 1].sum() / b


qu = float(c * N_c(phi))
dil = "associated" if psi is None else f"psi = {np.degrees(psi):g} deg"
weight = f", gamma B / c = {GAMMA:g}" if gamma else ""
print(f"strip footing ({base}, {model}, {dil}{weight}), phi = "
      f"{np.degrees(phi):g} deg, {method}: {d.nelem} quad8, Prandtl q_u = "
      f"c N_c = {qu:.4f}")
print(f"{'settlement':>11} {'q / q_u':>9} {'slope':>9} "
      + ("eta_W" if implex else "newton").rjust(7))
history = [(0.0, 0.0)]
slopes = [1.0]                          # load-settlement slope / elastic


def monitor(an):
    """The load and the load-settlement slope (of the elastic one)."""
    history.append((float(an.t), float(pressure(an))))
    (t0, q0), (t1, q1) = history[-2:]
    slopes.append((q1 - q0) / (t1 - t0) / (history[1][1] / history[1][0]))
    if implex:
        if len(history) % 10 == 2:      # (one in ten: many small steps)
            print(f"{t1:11.4f} {q1 / qu:9.4f} {slopes[-1]:9.2e} "
                  f"{col.etas[-1][1]:7.4f}")
    else:
        print(f"{t1:11.4f} {q1 / qu:9.4f} {slopes[-1]:9.2e} "
              f"{an.iterations:7d}")


def plateau(an):
    """The limit reached: the slope below 1e-2 of the elastic one (the
    load then within ~0.2 % of its plateau; further flow only piles up
    plastic strain at the footing's edge)."""
    monitor(an)
    return slopes[-1] < 1e-2


t0 = time.perf_counter()
an = analysis(phi)
if implex:
    # small steps at first (IMPL-EX lags by about a step), then the rule
    col = Collapse()                    # (the stop and the steps)
    an.advance(1.0, 0.2 * qu / E, dt_max=0.05 * b, stop=col,
               callback=monitor, on_failure="stop", max_steps=5000,
               record=())
else:
    an.advance(1.0, 0.2 * qu / E, stop=plateau, on_failure="stop",
               max_steps=5000, record=())
q_lim = history[-1][1]
q_max = max(q for _, q in history)
steps = f"{len(history) - 1} steps, {time.perf_counter() - t0:.1f} s"
if implex:
    if col.reason != "collapse":
        how = (f"no collapse: {col.reason}" if col.fired else
               f"no convergence at settlement {an.failed:.4f}"
               if an.failed is not None else
               f"the step cap at settlement {float(an.t):.4f}"
               if an.ended == "max_steps" else "no collapse by the end")
        print(f"{how} (eta_W {col.etas[-1][1]:.4f}): q {q_lim / qu:.4f} "
              f"q_u, the peak {q_max / qu:.4f} q_u, {steps}")
        sys.exit(1)
    first = dict(history)[col.first]
    print(f"collapse at settlement {float(an.t):.4f} (eta_W < {col.eta:g} "
          f"from {col.first:.4f}, q {first / qu:.4f} q_u there): q "
          f"{q_lim / qu:.4f} q_u, the peak {q_max / qu:.4f} q_u = "
          f"{q_max:.4f}, {steps}")
else:
    if an.failed is not None and slopes[-1] > 5e-2:   # (not on the plateau)
        print(f"no convergence at settlement {an.failed:.4f} before the "
              f"limit (slope {slopes[-1]:.2e}): q >= {q_lim / qu:.4f} q_u "
              f"only, {steps}")
        sys.exit(1)
    if an.ended != "stop" and an.failed is None:
        print(f"the {'step cap' if an.ended == 'max_steps' else 'end'} at "
              f"settlement {float(an.t):.4f} before the plateau (slope "
              f"{slopes[-1]:.2e}): q >= {q_lim / qu:.4f} q_u only, {steps}")
        sys.exit(1)
    how = "the plateau" if an.failed is None else "collapse (no equilibrium)"
    print(f"limit load ({how}) {q_lim:.4f} = {q_lim / qu:.4f} q_u, {steps}")
if gamma and base == "rough" and abs(np.degrees(phi) - 30) < 1e-9:
    qref = qu + gamma * b * 14.75       # (Martin's N_gamma, superposed)
    q = q_max if implex else q_lim
    print(f"c N_c + gamma b N_gamma = {qref:.4f} (N_gamma = 14.75: Martin "
          f"2005; superposed, conservative): q = {q / qref:.4f} of it")
if implex:
    sys.exit()


# the derivative of the limit load (at the last settlement) with respect
# to phi: forward AD through the same steps
def limit(phi):
    an = analysis(phi)
    an.run(an_times[1:] if gamma else an_times, record=())
    return pressure(an)


an_times = list(an.times)
t0 = time.perf_counter()
dq = jax.jacfwd(limit)(phi)
dqu = c * jax.grad(N_c)(phi)
if gamma:
    print(f"d q_lim / d phi = {float(dq):.3f} per radian (Prandtl's c "
          f"dN_c/dphi, weightless: {float(dqu):.3f}), "
          f"{time.perf_counter() - t0:.1f} s")
else:
    print(f"d q_lim / d phi = {float(dq):.3f} per radian (Prandtl: "
          f"{float(dqu):.3f}, ratio {float(dq / dqu):.4f}), "
          f"{time.perf_counter() - t0:.1f} s")
