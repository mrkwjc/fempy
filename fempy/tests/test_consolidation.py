"""Consolidation with plasticity: Coupled u-p (BiotStorage,
EffectiveStress, Darcy) with Plastic acting on the effective stress. A
triaxial sample (axisymmetric, drained top): consolidated under an
all-round pressure, then sheared by the top displacement, undrained (CU:
the drainage closed) and drained (CD: slowly); the strengths in closed
form."""

import math

import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Coupled, Dirichlet,
                   EffectiveStress, Flow, Load, Material, Mechanics, Static,
                   shapes)
from fempy import materials as M

E, NU, C0, PHI, Q0 = 1000.0, 0.3, 1.0, math.radians(30.0), 10.0
R, H = 0.5, 1.0
S = math.sin(PHI)
NPHI = (1 + S) / (1 - S)
# triaxial compression, psi = 0, from p'0 = Q0 (compression positive):
# undrained p' = p'0, q = 6 (p' sin(phi) + c cos(phi)) / (3 - sin(phi));
# drained sigma_3' = Q0, sigma_1' = N_phi sigma_3' + 2 c sqrt(N_phi)
QU = 6 * (Q0 * S + C0 * math.cos(PHI)) / (3 - S)
QD = Q0 * (NPHI - 1) + 2 * C0 * math.sqrt(NPHI)


def law(kind):
    C = M.isotropic(E, NU)
    if kind == "mc":                    # (exact corners)
        return M.Plastic(C, M.MohrCoulomb(C0, PHI), M.MohrCoulomb(phi=0.0))
    return M.Plastic(C, M.DruckerPrager(C0, PHI, fit="compression"),
                     M.DruckerPrager(phi=0.0))


def triaxial(d, kind, scheme, top=None, drained=True):
    """The sample under the all-round pressure Q0; top: the amplitude of
    the top displacement in place of the load there; drained: the top
    drained (else closed)."""
    mat = Material(biot=1.0, solid=law(kind), flow=M.Darcy(1.0))
    cons = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]
    loads = [Load("right", [-Q0, 0.0])]
    if top is None:
        loads.append(Load("top", [0.0, -Q0]))
    else:
        cons.append(Dirichlet("top", 1.0, comps=1, amplitude=top))
    mech = Mechanics(d, mat, constraints=cons, loads=loads,
                     axisymmetric=True)
    flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)] if drained
                else [], axisymmetric=True)
    # (aitken: at yield the drained bulk stiffness falls, 3 K / (N_phi +
    # 2) here, and the fixed-stress split of the elastic K slows down)
    return Coupled({"p": flow, "u": mech}, scheme=scheme, relax="aitken",
                   effects=[BiotStorage(fixed_stress=True),
                            EffectiveStress()])


def shear(kind, scheme, drained, rate, times):
    """Consolidated (p'0 = Q0, no excess pressure), then sheared at
    'rate' (axial strain per time): q from the top reaction, p' and the
    pore pressure at the Gauss points, at each of 'times' after the
    consolidation."""
    d = shapes.rectangle(R, H, 1, 1, "quad8")
    a = Analysis(triaxial(d, kind, scheme),
                 integrator={"p": BDF(1), "u": Static()})
    a.run(np.geomspace(1e-4, 1.0, 12), record=[])
    p = np.asarray(a.field("p").data)
    sig = np.asarray(a.field("u.stress").data)
    assert abs(p).max() < 1e-9
    np.testing.assert_allclose(np.diagonal(sig, axis1=-2, axis2=-1), -Q0,
                               rtol=1e-9)
    top = np.flatnonzero(np.isclose(np.asarray(d.coors)[:, 1], H))
    uz0, t0 = float(np.asarray(a.field("u").data)[top, 1].mean()), a.t
    a.coupled = triaxial(d, kind, scheme, drained=drained,
                         top=lambda t: uz0 - rate * H * (t - t0))
    out = []
    for t in t0 + np.asarray(times):
        a.step(t)
        Fz = float(np.asarray(a.field("u.reaction").data)[top, 1].sum())
        sig = np.asarray(a.field("u.stress").data)
        pw = np.asarray(a.field("p").ongauss.data)
        out.append((-Fz / (math.pi * R ** 2) - Q0,
                    -np.trace(sig, axis1=-2, axis2=-1) / 3 - pw, pw))
    return out


@pytest.mark.parametrize("scheme", ["staggered", "monolithic"])
@pytest.mark.parametrize("kind", ["mc", "dp"])
def test_triaxial_undrained(kind, scheme):
    """CU: p' stays p'0 (psi = 0: no volume change), the pore pressure
    takes the mean total stress, q reaches the undrained strength and
    stays there."""
    out = shear(kind, scheme, False, 0.05, [0.1, 0.2, 0.3, 0.4])
    q, pe, pw = zip(*out)
    G = E / (2 * (1 + NU))              # (undrained: E_u = 3 G)
    np.testing.assert_allclose(q[0], 3 * G * 0.05 * 0.1, rtol=1e-8)
    np.testing.assert_allclose(q[2:], QU, rtol=1e-8)
    np.testing.assert_allclose(pe, Q0, rtol=1e-8)
    np.testing.assert_allclose([x.mean() for x in pw], np.array(q) / 3,
                               rtol=1e-8)


@pytest.mark.parametrize("scheme", ["staggered", "monolithic"])
def test_triaxial_drained(scheme):
    """CD (slow: a small excess pressure, gone on the plateau, psi = 0):
    p' rises by q / 3, q reaches the drained strength."""
    out = shear("mc", scheme, True, 0.025, [0.5, 2.0, 3.0])
    q, pe, pw = zip(*out)
    np.testing.assert_allclose(q[0], E * 0.025 * 0.5, rtol=1e-3)
    assert q[0] < QU < QD
    np.testing.assert_allclose(pe[0], Q0 + q[0] / 3, rtol=1e-3)
    np.testing.assert_allclose(q[1], QD, rtol=1e-4)   # (the excess
    np.testing.assert_allclose(q[2], QD, rtol=1e-6)   # pressure decays)
    assert abs(pw[-1]).max() < 1e-5


# ### The end of the consolidation, a closed body (the convergence tests)
def soil_column(scheme="staggered", drained=True, fixed=True, E=1000.0,
                k=1e-3, q=10.0, **kw):
    """(a column 1 m high under the load q at its top, incompressible
    constituents; its oedometric modulus)."""
    d = shapes.rectangle(0.1, 1.0, 1, 10, "quad8")
    mat = Material(biot=1.0, solid=M.Elastic(M.isotropic(E, 0.25)),
                   flow=M.Darcy(k))
    mech = Mechanics(d, mat, loads=[Load("top", [0.0, -q])], constraints=[
        Dirichlet("left", comps=0), Dirichlet("right", comps=0),
        Dirichlet("bottom", comps=1)])
    flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)] if drained
                else [])
    c = Coupled({"p": flow, "u": mech}, scheme=scheme, effects=[
        BiotStorage(fixed_stress=fixed), EffectiveStress()], **kw)
    return c, E * 0.75 / (1.25 * 0.5)


SI = dict(E=20e6, k=1e-13, q=100e3)         # (Pa, m^2/(Pa s))


@pytest.mark.parametrize("kw, dt", [
    ({}, 5.0), ({}, 1.0), ({}, 50.0), ({"relax": "aitken"}, 5.0),
    (SI, 1e5)], ids=["5", "1", "50", "aitken", "SI"])
def test_consolidated_equal_steps(kw, dt):
    """Equal steps until the pressure has decayed to round-off: the sweeps
    converge (the displacement's solve, its start good enough for newton,
    went back to it in each sweep: a cycle, no convergence), without cuts;
    the pressure as by the monolithic scheme, the settlement q H / M."""
    c, Moed = soil_column(**kw)
    a = Analysis(c, cutback=0)
    b = Analysis(soil_column("monolithic", **{
        n: v for n, v in kw.items() if n != "relax"})[0], tol=1e-13)
    q = kw.get("q", 10.0)
    for i in range(40):
        a.step((i + 1) * dt)
        b.step((i + 1) * dt)
        pa, pb = (np.asarray(x["p"].u.data) for x in (a, b))
        np.testing.assert_allclose(pa, pb, atol=1e-7 * abs(pb).max()
                                   + 1e-9 * q)
    assert abs(pa).max() < 1e-7 * q
    top = float(np.asarray(a["u"].u["top"])[:, 1].mean())
    np.testing.assert_allclose(-top, q / Moed, rtol=1e-7)


@pytest.mark.parametrize("kw", [{}, SI], ids=["kPa", "SI"])
@pytest.mark.parametrize("scheme", ["staggered", "monolithic"])
def test_closed_column_from_rest(scheme, kw):
    """A closed, incompressible column loaded from rest: no strain, the
    pressure carries the load (monolithic: the terms of the flow all
    vanish, at round-off; their test never passed)."""
    a = Analysis(soil_column(scheme, drained=False, **kw)[0], cutback=0)
    q = kw.get("q", 10.0)
    for t in (0.01, 0.1, 1.0):
        a.step(t)
        np.testing.assert_allclose(a["p"].u.data, q, rtol=1e-8)
        assert abs(np.asarray(a["u"].u.data)).max() < 1e-9 * q / kw.get(
            "E", 1000.0)


def test_diverged_sweeps_are_no_measure():
    """The plain split diverges (stiff fluid), the step is cut and
    diverges again: an error. The round-off limit of the sweeps is of the
    fields' sizes at the starts of the steps: with those of the diverged
    sweeps the cut step would be accepted (a pressure of 833 under q =
    10). The fields and their sizes stay as at the start."""
    a = Analysis(soil_column(fixed=None)[0], cutback=1)
    with pytest.raises(RuntimeError, match="no convergence"):
        a.step(0.01)
    assert a.t == 0.0 and a._sizes == {"p": 0.0, "u": 0.0}
    assert abs(np.asarray(a["p"].u.data)).max() == 0.0


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
def test_diverged_sweeps_to_overflow():
    """The plain split, more sweeps: the fields grow to |p| ~ 1e158, where
    the norms of newton's residual and force scale overflow. Their test
    is not passed (inf <= tol inf: the starts of both fields passed, no
    change counted, the step accepted): an error."""
    a = Analysis(soil_column(fixed=None, maxiter=200)[0], cutback=0)
    with pytest.raises(RuntimeError, match="no convergence"):
        a.step(0.01)
    assert a.t == 0.0 and abs(np.asarray(a["p"].u.data)).max() == 0.0


def test_restart_after_the_decay(tmp_path):
    """Saved when the pressure has decayed, loaded and gone on: as the run
    that did not stop (the sizes of the fields are saved: its own value
    is round-off)."""
    a = Analysis(soil_column()[0], cutback=0)
    for i in range(25):
        a.step(5.0 * (i + 1))
    a.save(tmp_path / "a.npz")
    b = Analysis(soil_column()[0], cutback=0).load(tmp_path / "a.npz")
    assert b._sizes == a._sizes and b._sizes["p"] > 1e-2
    for i in range(25, 30):
        a.step(5.0 * (i + 1))
        b.step(5.0 * (i + 1))
        np.testing.assert_array_equal(a["p"].u.data, b["p"].u.data)
        assert a.sweeps == b.sweeps


@pytest.mark.parametrize("solver", ["auto", "scipy"])
@pytest.mark.parametrize("scheme", ["staggered", "monolithic"])
def test_load_beyond_the_limit(scheme, solver):
    """Perfectly plastic (von Mises), a load beyond the limit 2 sy /
    sqrt(3) of plane strain: not accepted by newton's test at each dof
    either, whose round-off may rise above that of the start."""
    d = shapes.rectangle(1.0, 1.0, 2, 2, "quad8")
    mat = Material(biot=1.0, flow=M.Darcy(1.0), solid=M.Plastic(
        M.isotropic(E, NU), M.Mises(10.0)))
    mech = Mechanics(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)],
        loads=[Load("top", [0.0, -100.0], amplitude=lambda t: t)])
    flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)])
    a = Analysis(Coupled({"p": flow, "u": mech}, scheme=scheme, effects=[
        BiotStorage(fixed_stress=True), EffectiveStress()]), cutback=3,
        solver=solver, local=True)
    a.advance(1.0, dt=0.02, on_failure="stop", record=[])
    assert a.ended == "failed"
    assert 0.9 < 100.0 * a.t / (20.0 / math.sqrt(3)) <= 1.0 + 1e-6
    assert abs(np.asarray(a["u"].u.data)).max() < 0.05
