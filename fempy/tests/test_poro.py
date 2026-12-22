"""Poromechanics: EffectiveStress (several pressures, Bishop), Biot's
consolidation (Terzaghi) by the fixed-stress split."""

import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Coupled, Dirichlet,
                   EffectiveStress, Flow, Load, Material, Mechanics, Static,
                   nField, of, shapes)
from fempy import materials as M

H, Q = 1.0, 1.0


def column(nu=0.3, E=1.0, k=1.0, n=20):
    """A drained top, an impermeable fixed bottom, no lateral strain
    (oedometer), a load Q on top; incompressible grains and fluid."""
    d = shapes.rectangle(0.1, H, 1, n, "quad8")
    mat = Material(biot=1.0, solid=M.Elastic(M.isotropic(E, nu)),
                   flow=M.Darcy(k))
    mech = Mechanics(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("right", comps=0),
        Dirichlet("bottom")], loads=[Load("top", [0.0, -Q])])
    flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)])
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    return d, mech, flow, lam + 2 * mu          # (oedometric modulus)


def terzaghi(t, z, cv, terms=200):
    """The excess pressure at depth z below the drained top and the
    degree of consolidation."""
    p, U = 0.0, 1.0
    for m in range(terms):
        Mm = (2 * m + 1) * np.pi / 2
        e = np.exp(-Mm ** 2 * cv * t / H ** 2)
        p = p + 2 * Q / Mm * np.sin(Mm * z / H) * e
        U = U - 2 / Mm ** 2 * e
    return p, U


def test_terzaghi():
    """From the undrained state (p = Q, no strain): p(z, t) and the
    settlement U Q H / M as the series solution, c_v = k M."""
    d, mech, flow, Moed = column()
    c = Coupled({"u": mech, "p": flow}, effects=[
        BiotStorage(fixed_stress=1.0 / Moed), EffectiveStress()])
    assert c.cyclic and c.order == ["p", "u"]   # (fixed-stress: p first)
    a = Analysis(c, u={"p": nField(d, Q)},
                 integrator={"p": BDF(2), "u": Static()})
    y = np.asarray(d.coors)[:, 1]
    top = np.argmax(y)
    for t in np.geomspace(1e-3, 0.5, 48):
        a.step(t)
    p, U = terzaghi(a.t, H - y, Moed)
    assert abs(a.field("p").data - p).max() < 3e-3
    np.testing.assert_allclose(-a.field("u").data[top, 1],
                               U * Q * H / Moed, rtol=3e-3)
    # the total stress carries the load: sigma_yy = -Q
    np.testing.assert_allclose(a.field("stress").data[..., 1, 1], -Q,
                               atol=2e-2)


def test_drained_split_fails_fixed_stress_converges():
    """Incompressible constituents: the plain staggered (drained) split
    does not contract; the fixed-stress split (its parameter from the material)
    does."""
    d, mech, flow, _ = column()
    plain = Analysis(Coupled({"p": flow, "u": mech}, effects=[
        BiotStorage(), EffectiveStress()]), u={"p": nField(d, Q)},
        integrator={"p": BDF(1), "u": Static()}, cutback=1)
    with pytest.raises(RuntimeError, match="no convergence"):
        plain.step(1e-2)
    fixed = Analysis(Coupled({"p": flow, "u": mech}, effects=[
        BiotStorage(fixed_stress=True), EffectiveStress()]),
        u={"p": nField(d, Q)}, integrator={"p": BDF(1), "u": Static()})
    fixed.run([1e-2, 2e-2], record=[])
    assert float(fixed.field("p").data.max()) < Q


def test_several_pressures():
    """Coussy: sigma = sigma'(eps) - b ((1 - s) p_l + s p_i) I; no strain
    (all nodes fixed): the stress is the pore part."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    mech = Mechanics(d, Material(biot=0.7, solid=M.Elastic(
        M.isotropic(10.0, 0.3))), constraints=[
        Dirichlet(np.arange(d.nnode))])
    eff = EffectiveStress(p={"pl": of("s", lambda s: 1 - s),
                             "pi": of("s", lambda s: s)})
    assert set(eff.fields) == {"pl", "pi", "s"}
    c = Coupled({"u": mech, "pl": 2.0, "pi": 5.0, "s": 0.3}, effects=[eff])
    a = Analysis(c)
    a.step(1.0)
    sig = np.asarray(a.field("stress").data)
    np.testing.assert_allclose(sig, np.broadcast_to(
        -0.7 * (0.7 * 2.0 + 0.3 * 5.0) * np.eye(3), sig.shape), atol=1e-12)


def test_bishop_of_the_saturation():
    """Unsaturated column at hydrostatic equilibrium (water table at
    y = 1): Bishop's chi = S_e from the flow's state 'p.saturation';
    no strain: sigma = -S_e p I."""
    d = shapes.rectangle(0.1, 2.0, 1, 8, "quad8")
    vg = M.VanGenuchten(1e-5, alpha=3.6, n=1.56, theta_r=0.078,
                        theta_s=0.43, weight=[0.0, -1.0])
    flow = Flow(d, vg, constraints=[Dirichlet("bottom", 1.0)])
    mech = Mechanics(d, Material(biot=1.0, solid=M.Elastic(
        M.isotropic(10.0, 0.3))), constraints=[
        Dirichlet(np.arange(d.nnode))])
    c = Coupled({"p": flow, "u": mech}, effects=[
        EffectiveStress(p={"p": of("p.saturation", lambda S: S)})])
    assert c.order == ["p", "u"] and not c.cyclic
    a = Analysis(c, u={"p": nField(d, -0.5)},
                 integrator={"p": Static(), "u": Static()})
    a.step(1.0)
    p = np.asarray(a.field("p").ongauss.data)
    Se = np.asarray(a.field("saturation").data)
    sig = np.asarray(a.field("stress").data)
    np.testing.assert_allclose(sig[..., 0, 0], -Se * p, atol=1e-9)
    np.testing.assert_allclose(sig[..., 2, 2], -Se * p, atol=1e-9)
    assert Se.min() < 0.9 and Se.max() == 1.0


def test_poro_errors_and_bulk_modulus():
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    E, nu = 10.0, 0.3
    C = M.isotropic(E, nu)
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    np.testing.assert_allclose(M.bulk_modulus(C), E / (3 * (1 - 2 * nu)))
    np.testing.assert_allclose(M.bulk_modulus(C, 2), lam + mu)
    flow = Flow(d, Material(biot=1.0, flow=M.Darcy(1.0)))
    with pytest.raises(TypeError, match="acts on a solid"):
        flow.with_effects([EffectiveStress()])
    with pytest.raises(ValueError, match="drained bulk modulus"):
        flow.named("p").with_effects([BiotStorage(fixed_stress=True)])
    mech = Mechanics(d, M.Elastic(C))
    with pytest.raises(ValueError, match="no biot"):
        mech.with_effects([EffectiveStress()])
