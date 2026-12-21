"""Initial stress (fempy.coupling.InitialStress, the eigenstrain -C^-1 :
sigma0) and the ground at rest (fempy.geomechanics): a geostatic column
under gravity stays at rest, alone and with a pore pressure (excess or
total, staggered and monolithic); a triaxial sample sheared undrained
from its initial stress (no consolidation stage) reaches the strength
of the consolidated one; an initial stress on the yield surface flows
from the first increment."""

import math

import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Coupled, Dirichlet,
                   EffectiveStress, Flow, Gravity, InitialStress, Load,
                   Material, Mechanics, Static, nField, of, shapes)
from fempy import materials as M
from fempy.geomechanics import geostatic, hydrostatic

E, NU = 1000.0, 0.3
C = M.isotropic(E, NU)
PHI = math.radians(30.0)
S = math.sin(PHI)
NPHI = (1 + S) / (1 - S)
H, K0, GW, GS = 5.0, 0.7, 10.0, 20.0        # (K0 != nu / (1 - nu))


def test_geostatic_and_hydrostatic():
    """sigma_v = -(q + gamma depth), sigma_h = K0 sigma_v in both
    horizontal directions (2D: x and the out-of-plane z; 3D: x, y); q
    above the surface; the hydrostatic pressure below the water table."""
    g = geostatic(20.0, 0.5, top=3.0, q=4.0)
    np.testing.assert_allclose(g(dict(x=np.array([0.3, 1.0]))),
                               np.diag([-22.0, -44.0, -22.0]))
    np.testing.assert_allclose(g(dict(x=np.array([0.0, 2.0, 1.0]))),
                               np.diag([-22.0, -22.0, -44.0]))
    np.testing.assert_allclose(g(dict(x=np.array([0.0, 5.0]))),
                               np.diag([-2.0, -4.0, -2.0]))
    h = hydrostatic(10.0, level=2.0)
    assert float(h(dict(x=np.array([0.0, -1.5])))) == pytest.approx(35.0)
    assert float(h(dict(x=np.array([0.0, 2.5])))) == 0.0


def column(rho, law=None, flow=None):
    """A plane strain column 1 x H (rollers on the sides, fixed bottom)
    under gravity."""
    d = shapes.rectangle(1.0, H, 1, 5, "quad8")
    law = M.Plastic(C, M.MohrCoulomb(1.0, PHI)) if law is None else law
    mat = Material(rho=rho, biot=1.0, storage=1e-4, solid=law,
                   **({} if flow is None else {"flow": flow}))
    mech = Mechanics(d, mat, loads=[Gravity(10.0)],
                     constraints=[Dirichlet("left", comps=0),
                                  Dirichlet("right", comps=0),
                                  Dirichlet("bottom")])
    return d, mat, mech


@pytest.mark.parametrize("kind", ["elastic", "mc", "implex-dp"])
def test_geostatic_column_at_rest(kind):
    """The geostatic stress (any K0) is in equilibrium with the weight:
    no displacement, the stress sigma0 (inside the yield surfaces)."""
    law = {"elastic": M.Elastic(C),
           "mc": M.Plastic(C, M.MohrCoulomb(1.0, PHI)),
           "implex-dp": M.Implex(M.Plastic(C, M.DruckerPrager(1.0, PHI)))
           }[kind]
    d, _, mech = column(GS / 10.0, law)
    m = mech.with_effects([InitialStress(geostatic(GS, K0, top=H))])
    a = Analysis(m)
    a.run([0.5, 1.0], record=[])
    assert abs(np.asarray(a.field("u").data)).max() < 1e-12
    sig = np.asarray(a.field("stress").data)
    xg = np.asarray(nField(d, d.coors).ongauss.data)
    sv = -GS * (H - xg[..., 1])
    np.testing.assert_allclose(sig[..., 1, 1], sv, rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(sig[..., 0, 0], K0 * sv, rtol=1e-10,
                               atol=1e-10)
    np.testing.assert_allclose(sig[..., 2, 2], K0 * sv, rtol=1e-10,
                               atol=1e-10)


@pytest.mark.parametrize("scheme", ["staggered", "monolithic"])
@pytest.mark.parametrize("water", ["excess", "excess+hydrostatic", "total"])
def test_geostatic_column_with_water_at_rest(water, scheme):
    """Biot u-p, the effective geostatic stress (buoyant weight): the
    excess pressure p (zero) with the buoyant weight, or with the
    saturated weight and the hydrostatic pressure in EffectiveStress, or
    the total p (hydrostatic at the start, Darcy's weight) with the
    saturated weight: u and p stay; the total stress sigma' - p_w I."""
    rho = (GS - GW) / 10.0 if water == "excess" else GS / 10.0
    darcy = M.Darcy(1e-3, weight=[0.0, -GW] if water == "total" else None)
    d, mat, mech = column(rho, flow=darcy)
    flow = Flow(d, mat,
                constraints=[Dirichlet("top", 0.0)])
    # (with_effects adds to the model's effects, Coupled adds its own)
    mech = mech.with_effects([InitialStress(geostatic(GS - GW, K0,
                                                      top=H))])
    p = "p" if water != "excess+hydrostatic" else [
        ("p", 1.0), (hydrostatic(GW, level=H), 1.0)]
    cp = Coupled({"p": flow, "u": mech}, scheme=scheme,
                 effects=[BiotStorage(fixed_stress=True),
                          EffectiveStress(p=p, biot=1.0)])
    y = np.asarray(d.coors)[:, 1]
    p0 = GW * (H - y) if water == "total" else 0.0 * y
    a = Analysis(cp, integrator={"p": BDF(1), "u": Static()},
                 u={"p": nField(d, p0)})
    a.run([0.1, 1.0, 10.0], record=[])
    assert abs(np.asarray(a.field("u").data)).max() < 1e-12
    assert abs(np.asarray(a.field("p").data) - p0).max() < 1e-10
    xg = np.asarray(nField(d, d.coors).ongauss.data)
    sv = -(GS - GW) * (H - xg[..., 1])
    pw = 0.0 if water == "excess" else GW * (H - xg[..., 1])
    sig = np.asarray(a.field("u.stress").data)
    np.testing.assert_allclose(sig[..., 1, 1], sv - pw, atol=1e-9)
    np.testing.assert_allclose(sig[..., 0, 0], K0 * sv - pw, atol=1e-9)


# a triaxial sample (axisymmetric R x 2R, one quad8) at sigma'0 = -Q0 I
R, Q0, C0 = 0.5, 10.0, 1.0
QU = 6 * (Q0 * S + C0 * math.cos(PHI)) / (3 - S)
QD = Q0 * (NPHI - 1) + 2 * C0 * math.sqrt(NPHI)


def axial_q(a, d, name="reaction"):
    top = np.flatnonzero(np.isclose(np.asarray(d.coors)[:, 1], 2 * R))
    Fz = float(np.asarray(a.field(name).data)[top, 1].sum())
    return -Fz / (math.pi * R ** 2) - Q0


@pytest.mark.parametrize("scheme", ["staggered", "monolithic"])
def test_triaxial_undrained_from_initial_stress(scheme):
    """CU from sigma'0 = -Q0 I (no consolidation stage: the cell
    pressure balances it): as the consolidated sample, slope 3G, the
    undrained strength, p' stays, p = q / 3."""
    d = shapes.rectangle(R, 2 * R, 1, 1, "quad8")
    law = M.Plastic(C, M.MohrCoulomb(C0, PHI), M.MohrCoulomb(phi=0.0))
    mat = Material(biot=1.0, solid=law, flow=M.Darcy(1.0),
                   sigma0=-Q0 * np.eye(3))
    rate = 0.05
    mech = Mechanics(d, mat, axisymmetric=True,
                     loads=[Load("right", [-Q0, 0.0])],
                     constraints=[Dirichlet("left", comps=0),
                                  Dirichlet("bottom", comps=1),
                                  Dirichlet("top", -rate * 2 * R, comps=1,
                                            amplitude=lambda t: t)])
    flow = Flow(d, mat, axisymmetric=True)
    cp = Coupled({"p": flow, "u": mech}, scheme=scheme, relax="aitken",
                 effects=[BiotStorage(fixed_stress=True),
                          EffectiveStress(), InitialStress()])
    a = Analysis(cp, integrator={"p": BDF(1), "u": Static()})
    q, pe, pw = [], [], []
    for t in [0.1, 0.2, 0.3, 0.4]:
        a.step(t)
        q.append(axial_q(a, d, "u.reaction"))
        sig = np.asarray(a.field("u.stress").data)
        p = np.asarray(a.field("p").ongauss.data)
        pe.append(-np.trace(sig, axis1=-2, axis2=-1) / 3 - p)
        pw.append(p.mean())
    G = E / (2 * (1 + NU))
    np.testing.assert_allclose(q[0], 3 * G * rate * 0.1, rtol=1e-8)
    np.testing.assert_allclose(q[2:], QU, rtol=1e-8)
    np.testing.assert_allclose(pe, Q0, rtol=1e-8)
    np.testing.assert_allclose(pw, np.array(q) / 3, rtol=1e-8)


def test_initial_stress_on_the_yield_surface():
    """Drained, from the failure state sigma3' = -Q0, sigma1' = -(Q0 +
    QD): plastic flow from the first increment (q stays QD; without the
    initial stress the first steps are elastic, slope E)."""
    d = shapes.rectangle(R, 2 * R, 1, 1, "quad8")
    law = M.Plastic(C, M.MohrCoulomb(C0, PHI), M.MohrCoulomb(phi=0.0))
    s0 = -np.diag([Q0, Q0 + QD, Q0])
    m = Mechanics(d, Material(solid=law), axisymmetric=True,
                  loads=[Load("right", [-Q0, 0.0])],
                  constraints=[Dirichlet("left", comps=0),
                               Dirichlet("bottom", comps=1),
                               Dirichlet("top", -1e-3, comps=1,
                                         amplitude=lambda t: t)])
    a = Analysis(m.with_effects([InitialStress(s0)]))
    a.step(1e-3)
    assert axial_q(a, d) == pytest.approx(QD, rel=1e-9)
    assert float(np.asarray(a.field("plastic_strain").data)[..., 1, 1]
                 .max()) < 0.0
    a.step(1.0)
    assert axial_q(a, d) == pytest.approx(QD, rel=1e-9)


def test_initial_stress_errors():
    d = shapes.rectangle(1.0, 1.0, 1, 1, "quad4")
    el = M.Elastic(C)
    with pytest.raises(ValueError, match="no sigma0"):
        Mechanics(d, Material(solid=el)).with_effects([InitialStress()])
    with pytest.raises(ValueError, match="3 x 3"):
        Mechanics(d, Material(solid=el)).with_effects(
            [InitialStress(np.eye(2))])
    lawof = of("x", lambda x: M.Elastic(C))
    with pytest.raises(ValueError, match="no stiffness C"):
        Mechanics(d, Material(solid=lawof)).with_effects(
            [InitialStress(np.eye(3))])
    m = Mechanics(d, Material(solid=lawof, C=C)).with_effects(
        [InitialStress(-np.eye(3))])
    assert m.effects[0][0].C is C
    with pytest.raises(TypeError, match="acts on a solid"):
        Flow(d, Material(flow=M.Darcy(1.0))).with_effects(
            [InitialStress(np.eye(3))])
