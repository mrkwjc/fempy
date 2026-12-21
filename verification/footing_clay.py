"""
The load rate and the bearing capacity of a strip footing on clay (plane
strain): Biot's consolidation (Coupled u-p: BiotStorage, EffectiveStress,
Darcy) with Mohr-Coulomb plasticity acting on the effective stress. Fast
loading leaves the pore water no time to flow: the clay responds
undrained, the excess pore pressure carries part of the load and the
capacity is the undrained one; slow loading lets the pressure dissipate
and the capacity rises to the drained one; between them partial drainage.
The rate enters by the normalized velocity

    V = v B / c_v,     c_v = k M

(v the settlement rate, B = 2 b the footing's width, k the permeability
over the unit weight of the water, M the oedometric modulus): undrained
above V ~ 10, drained below V ~ 0.01 (Finnie & Randolph 1994).

The clay: c' = 1, phi' = 25 deg, no dilatancy (psi = 0: with psi > 0 the
undrained strength has no bound), E = 1000 c', nu = 0.3, the buoyant
weight gamma' B / c' = 1, at rest from the start: InitialStress(
geostatic(gamma', K0)), K0 = 1 - sin(phi'), the excess pore pressure p
zero (the hydrostatic pressure balances the buoyancy). The footing rough
and impermeable, the surface beside it drained, the sides and the base
impermeable; half of it modelled (symmetry), on the mesh of
verification/footing.py. Taylor-Hood: u on quad8 (reduced integration), p on
its corner nodes (d.linear(): inf-sup stable in the undrained limit).
The settlement prescribed at the rate v; IMPL-EX (Implex(Plastic(...)):
the plastic strain extrapolated, one linear solve a step; newton fails
for psi < phi, drained or undrained); the scheme monolithic.

The capacity: the load at the settlement s = 0.1 B (as in the rate
studies: drained, the peak comes later). Two references on the same
mesh:

    undrained  total stress, Tresca (MohrCoulomb(s_u, 0), nu_u = 0.495,
               IMPL-EX too)
               with the undrained strength of the clay at rest: plane
               strain, psi = 0, no volume change -> the in-plane mean
               effective stress stays and sigma'_zz is the intermediate
               one, so s_u = c' cos(phi') + gamma' z (1 + K0) / 2
               sin(phi'), growing with the depth z (Davis & Booker 1973)
    drained    the effective stress alone (Mechanics, IMPL-EX, no p)

The fast end comes out a few % above the Tresca reference: the mixed u-p
discretization keeps the volume only on average (p linear), at the
footing's edge the volume changes at the Gauss points, the effective mean
stress there with it and so the strength (less on finer meshes: 7 % at
level 0, 5 % at 1); besides, beside the drained surface the edge drains
even at high V. The capacities relative to the references hardly depend
on the mesh (half of the drained gain at V ~ 0.07 at levels 0 and 1).

Run from the repository root (or after 'pip install -e .'):
    python verification/footing_clay.py [level] [V ...] [--plot]
e.g. python verification/footing_clay.py 0 1000 1 0.001 (level: the mesh,
0 coarse; by default V = 1000, 100, ..., 0.001; --plot: the load-
settlement curves and the capacities, matplotlib).
"""

import sys
import time

import jax.numpy as jnp
import numpy as np

from fempy import (BDF, Analysis, BiotStorage, Coupled, Dirichlet,
                   EffectiveStress, Flow, Gravity, InitialStress, Material,
                   Mechanics, Static, compilation_cache, of, shapes)
from fempy import materials as M
from fempy.elements import element
from fempy.geomechanics import geostatic

compilation_cache()                     # (a rerun skips most compilation)
args = [a for a in sys.argv[1:] if not a.startswith("--")]
level = int(args[0]) if args else 0
rates = [float(a) for a in args[1:]] or [1e3, 1e2, 10.0, 1.0, 0.1, 0.01,
                                         1e-3]
b, c, E, nu = 1.0, 1.0, 1000.0, 0.3     # half width, cohesion, elasticity
phi = np.radians(25.0)
gamma = 1.0 * c / (2 * b)               # buoyant weight: gamma' B / c' = 1
K0 = 1 - np.sin(phi)                    # (Jaky)
Mo = E * (1 - nu) / ((1 + nu) * (1 - 2 * nu))   # the oedometric modulus
k = 1.0 / Mo                            # c_v = k M = 1
s_end, ds = 0.2 * b, 0.002 * b          # s = 0.1 B, the settlement steps


def extent(phi):
    """Where Prandtl's mechanism reaches the surface (from the centre)."""
    r1 = b / np.cos(np.pi / 4 + phi / 2) * np.exp(np.pi / 2 * np.tan(phi))
    return b + 2 * r1 * np.cos(np.pi / 4 - phi / 2)


def mesh(level, W, D, growth=1.25):
    """Half the domain, W x D, graded towards the footing's edge x = b
    (as verification/footing.py)."""
    n = 4 * 2 ** level
    xf = np.unique(np.r_[0.0, b - b * (np.geomspace(1, 0.08, n) - 0.08)
                         / 0.92])
    h = xf[-1] - xf[-2]
    g = growth ** (1.0 / 2 ** level)
    m = int(np.ceil(np.log(1 + max(W, D) * (g - 1) / h) / np.log(g))) + 2
    steps = h * np.cumsum(g ** np.arange(m))
    x = np.unique(np.r_[xf, b + steps[b + steps < W], W])
    y = np.unique(np.r_[-D, -steps[steps < D][::-1], 0.0])
    return shapes.grid(x, y, etype=element("quad8", reduced=True))


W = max(12 * b, 1.5 * extent(phi))
D = 0.85 * W
d = mesh(level, W, D)
x = np.asarray(d.coors)
top = np.abs(x[:, 1]) < 1e-9
foot = np.flatnonzero(top & (x[:, 0] <= b + 1e-9))
drained = np.intersect1d(np.flatnonzero(top & (x[:, 0] >= b - 1e-9)),
                         d.linear().nodes)      # (p: the corner nodes)
law = M.Implex(M.Plastic(M.isotropic(E, nu), M.MohrCoulomb(c, phi),
                         M.MohrCoulomb(phi=0.0)))
at_rest = InitialStress(geostatic(gamma, K0))


def supports(amplitude):
    """Rollers at the sides, a fixed base, the rough footing settling by
    amplitude(t)."""
    return [Dirichlet("left", comps=0), Dirichlet("right", comps=0),
            Dirichlet("bottom"), Dirichlet(foot, 0.0, comps=0),
            Dirichlet(foot, -1.0, comps=1, amplitude=amplitude)]


def undrained():
    """Tresca in total stress, s_u of the clay at rest (no weight: it
    does not change the limit load for phi = 0)."""
    G = E / (2 * (1 + nu))
    nu_u = 0.495
    Cu = M.isotropic(2 * G * (1 + nu_u), nu_u)

    def tresca(x):
        su = c * jnp.cos(phi) + gamma * (-x[1]) * (1 + K0) / 2 * jnp.sin(phi)
        return M.Implex(M.Plastic(Cu, M.MohrCoulomb(su, 0.0)))
    m = Mechanics(d, Material(solid=of("x", tresca)),
                  constraints=supports(lambda t: t))
    return Analysis(m), 1.0, False


def drained_():
    """The effective stress alone (no excess pressure)."""
    m = Mechanics(d, Material(rho=gamma, solid=law), loads=[Gravity(1.0)],
                  constraints=supports(lambda t: t))
    return Analysis(m.with_effects([at_rest])), 1.0, False


def coupled(V):
    """Biot u-p, the settlement rate v = V c_v / B."""
    v = V * k * Mo / (2 * b)
    mat = Material(rho=gamma, biot=1.0, solid=law, flow=M.Darcy(k))
    mech = Mechanics(d, mat, loads=[Gravity(1.0)],
                     constraints=supports(lambda t: v * t))
    flow = Flow(d.linear(), mat, constraints=[Dirichlet(drained, 0.0)])
    cp = Coupled({"p": flow, "u": mech}, scheme="monolithic",
                 effects=[BiotStorage(), EffectiveStress(), at_rest])
    return Analysis(cp, integrator={"p": BDF(1), "u": Static()},
                    tol=1e-6), v, True


def load(make):
    """The load-settlement curve to s_end: (s, q), and the largest
    excess pressure under the footing at the end."""
    a, v, cp = make()
    out = [(0.0, 0.0)]
    for s in np.arange(1, round(s_end / ds) + 1) * ds:
        a.step(s / v)
        r = a.field("u.reaction" if cp else "reaction")
        out.append((s, -float(np.asarray(r.data)[foot, 1].sum()) / b))
    pf = float(np.asarray(a.field("p").data)[foot].max()) if cp else 0.0
    return np.array(out), pf


print(f"strip footing on clay (rough, impermeable; mc, phi' = "
      f"{np.degrees(phi):g} deg, psi = 0, gamma' B / c' = "
      f"{gamma * 2 * b / c:g}, K0 = {K0:.3f}): {d.nelem} quad8, the "
      f"capacity q at s = 0.1 B")
t0 = time.perf_counter()
ref_u, _ = load(undrained)
ref_d, _ = load(drained_)
q_un, q_dr = ref_u[-1, 1], ref_d[-1, 1]
print(f"undrained (Tresca, s_u of the clay at rest): q = {q_un:.3f}\n"
      f"drained (effective stress alone):            q = {q_dr:.3f}  "
      f"({q_dr / q_un:.2f} times), {time.perf_counter() - t0:.1f} s")
print(f"{'V':>8} {'T':>9} {'q':>8} {'q/q_un':>7} {'degree':>7} "
      f"{'p/q':>6} {'time':>6}")
curves, caps = {}, []
for V in rates:
    t0 = time.perf_counter()
    cur, pf = load(lambda: coupled(V))
    curves[V] = cur
    q = cur[-1, 1]
    caps.append(q)
    # T = c_v t / B^2 at s = 0.1 B; degree: of the drained gain; p/q: the
    # excess pore pressure under the footing (its largest) over q
    print(f"{V:8g} {0.1 / V:9.3g} {q:8.3f} {q / q_un:7.3f} "
          f"{(q - q_un) / (q_dr - q_un):7.3f} {pf / q:6.3f} "
          f"{time.perf_counter() - t0:5.1f}s")
deg = (np.array(caps) - q_un) / (q_dr - q_un)
order = np.argsort(rates)
lv, dg = np.log10(np.array(rates)[order]), deg[order]
if len(rates) > 1 and dg.min() < 0.5 < dg.max():
    i = np.flatnonzero((dg[:-1] - 0.5) * (dg[1:] - 0.5) <= 0)[0]
    V50 = 10 ** (lv[i] + (0.5 - dg[i]) / (dg[i + 1] - dg[i])
                 * (lv[i + 1] - lv[i]))
    print(f"half of the drained gain at V50 = {V50:.3g} (log-interpolated)")

if "--plot" in sys.argv:
    import matplotlib.pyplot as plt
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
    for V, cur in curves.items():
        ax1.plot(cur[:, 0] / (2 * b), cur[:, 1] / c, label=f"V = {V:g}")
    ax1.plot(ref_u[:, 0] / (2 * b), ref_u[:, 1] / c, "k:",
             label="undrained (Tresca)")
    ax1.plot(ref_d[:, 0] / (2 * b), ref_d[:, 1] / c, "k--",
             label="drained")
    ax1.set(xlabel="s / B", ylabel="q / c'")
    ax1.legend(fontsize=8)
    ax2.semilogx(rates, np.array(caps) / q_un, "o-")
    ax2.axhline(1.0, color="k", ls=":")
    ax2.axhline(q_dr / q_un, color="k", ls="--")
    ax2.set(xlabel="V = v B / c_v", ylabel="q / q_undrained (s = 0.1 B)")
    fig.tight_layout()
    plt.show()
