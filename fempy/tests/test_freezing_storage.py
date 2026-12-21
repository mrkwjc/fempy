"""FreezingStorage: Coussy's linearized poromechanics of freezing as the
water content of the liquid pressure field (the compressibilities of the
pores, the liquid and the ice, the thermal expansions); water_density."""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, BiotStorage, Content, Coupled, Dirichlet,
                   EffectiveStress, Flow, Heat, Material, Mechanics,
                   ThermalExpansion, nField, of, shapes)
from fempy import freezing as F
from fempy import materials as M

B, PHI, NU, ALPHA = 0.6, 0.12, 0.2, 1e-5


def test_water_density_and_expansion():
    """Kell's formula: the tabulated densities (also supercooled), the
    maximum at 4 C, the anomalous expansion below it."""
    T = jnp.array([-30.0, -20.0, -10.0, 0.0, 4.0, 20.0, 40.0])
    ref = [983.854, 993.547, 998.117, 999.840, 999.972, 998.207, 992.22]
    np.testing.assert_allclose(F.water_density(T), ref, atol=5e-3)
    beta = F.water_expansion(T)
    np.testing.assert_allclose(beta[3], -68e-6, rtol=0.01)
    np.testing.assert_allclose(beta[4], 0.0, atol=1e-6)
    np.testing.assert_allclose(beta[5], 2.07e-4, rtol=0.01)
    assert beta[1] < beta[2] < beta[3] < 0


def stresses():
    """The pore stress of the liquid and the ice (Coussy: S_L, S_C)."""
    return EffectiveStress(p=[
        ("p", of("T.ice", lambda s: 1 - s)),
        (of(("p", "T"), F.ice_pressure), of("T.ice", lambda s: s))])


def specimen(E, T, effects, drained=False, alpha=None, k=1e-12, **mat):
    """Heat (Freezing, T(t) prescribed), Flow, Mechanics (plane strain,
    free to expand) on a unit square, coupled by 'effects'."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    heat = Heat(d, F.Freezing(2.0, 2e6, 1e8, dT=10.0), constraints=[
        Dirichlet(np.arange(d.nnode), 1.0, amplitude=T)])
    extra = {} if alpha is None else dict(alpha=alpha, T0=float(T(0.0)))
    m = Material(biot=B, flow=M.Darcy(k),
                 solid=M.Elastic(M.isotropic(E, NU)), **extra, **mat)
    mech = Mechanics(d, m, constraints=[Dirichlet("left", comps=0),
                                        Dirichlet("bottom", comps=1)])
    flow = Flow(d, m, constraints=[Dirichlet("top", 0.0)] if drained
                else [])
    return d, {"T": heat, "p": flow, "u": mech}, effects


def moduli(E):
    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    return lam + 2 * mu / 3, lam + mu       # K, plane strain K2


def undrained(E, T, S, T0, thermal=True, Kw=F.K_WATER, Ki=F.K_ICE,
              Ks=None, rho_w=None, rho_i=F.RHO_ICE):
    """The closed form of an undrained specimen free to expand in plane
    strain, uniform T, S (the ice saturation), from T0 unfrozen and
    stress free: (p, tr eps). Stress: K2 tr eps = 3 K alpha (T - T0) + b
    p*; the water mass of FreezingStorage conserved (linear in p)."""
    K, K2 = moduli(E)
    Ks = K / (1 - B) if Ks is None else Ks
    a = ALPHA if thermal else 0.0
    rw0 = float(F.water_density(T0 if thermal else 0.0)) if rho_w is None \
        else rho_w
    w = float(F.water_density(T)) / rw0 - 1 if thermal and rho_w is None \
        else 0.0
    r, q, dT = rho_i / rw0, F.DS_ICE * max(-T, 0.0), T - T0
    bi = F.BETA_ICE if thermal else 0.0

    def ev(p):
        return (3 * K * a * dT + B * (p + S * q)) / K2

    def mass(p):
        return PHI * (1 - S) * (1 + p / Kw + w) + \
            r * PHI * S * (1 + (p + q) / Ki - bi * T) + \
            (1 - S + r * S) * (B * ev(p) + (p + S * q) * (B - PHI) / Ks -
                               3 * a * (B - PHI) * dT)
    m0 = mass(0.0)
    p = (PHI - m0) / (mass(1.0) - m0)
    return p, ev(p)


def probe(d, a):
    """(p, T, S, tr eps) of the uniform specimen per step."""
    right = np.argmax(np.asarray(d.coors)[:, 0])
    return [(float(p.data.mean()), float(T.data.mean()),
             float(np.asarray(S.data).mean()),
             2 * float(np.asarray(u.data)[right, 0]))
            for p, T, S, u in zip(*(a.results[n]
                                    for n in ("p", "T", "ice", "u")))]


@pytest.mark.parametrize("E", [30e9, 30e6])
def test_undrained_frozen_with_the_compressibilities(E):
    """Frozen at -5 C (half the pores ice), no thermal terms: the
    closed form; the compressibilities lower the expulsion pressure of a
    stiff skeleton about four times (p > 0), a soft one sucks the liquid
    (cryo-suction, p < 0)."""
    d, f, _ = specimen(E, lambda t: 5.0 - 10.0 * jnp.minimum(t, 1.0), ())
    cpl = Coupled(f, effects=[F.FreezingStorage(porosity=PHI, thermal=False),
                              stresses()],
                  scheme="monolithic")
    a = Analysis(cpl, u={"T": nField(d, 5.0)})
    a.run([1.0], record=["p", "T", "ice", "u"])
    p, T, S, ev = probe(d, a)[-1]
    np.testing.assert_allclose(S, 0.5)
    pe, eve = undrained(E, T, S, 5.0, thermal=False)
    np.testing.assert_allclose(p, pe, rtol=1e-6)
    np.testing.assert_allclose(ev, eve, rtol=1e-6)
    stiff = undrained(E, T, S, 5.0, thermal=False, Kw=np.inf, Ki=np.inf,
                      Ks=np.inf)[0]
    assert (pe > 0 and 3 < stiff / pe < 5) if E > 1e9 else pe < 0


@pytest.mark.parametrize("E, scheme", [(30e9, "monolithic"),
                                       (30e9, "staggered"),
                                       (30e6, "monolithic")])
def test_undrained_cooling_through_freezing(E, scheme):
    """Cooled from 5 to -20 C, undrained, free (Coussy and Monteiro's
    undrained case, with the liquid's anomalous expansion and the
    expansions of the ice and the pores): the closed form at each step.
    It contracts while unfrozen, dilates by freezing (stiff: the expelled
    water, p > 0; soft: the ice pressure, p < 0) and contracts again once
    frozen."""
    d, f, _ = specimen(E, lambda t: 5.0 - t, (), alpha=ALPHA)
    cpl = Coupled(f, effects=[
        F.FreezingStorage(porosity=PHI, fixed_stress=scheme == "staggered"),
        stresses(), ThermalExpansion()],
        scheme=scheme, relax="aitken", maxiter=200, tol=1e-10)
    a = Analysis(cpl, u={"T": nField(d, 5.0)})
    a.run(np.arange(1.0, 26.0), record=["p", "T", "ice", "u"])
    out = np.array(probe(d, a))
    exact = np.array([undrained(E, T, S, 5.0) for _, T, S, _ in out])
    np.testing.assert_allclose(out[:, 0], exact[:, 0], rtol=1e-6,
                               atol=1e-6 * abs(exact[:, 0]).max())
    np.testing.assert_allclose(out[:, 3], exact[:, 1], rtol=1e-6,
                               atol=1e-10)
    T, ev = out[:, 1], out[:, 3]
    assert np.all(np.diff(ev[T >= 0]) < 0)             # cooling
    assert ev[T == -10.0][0] > 10 * abs(ev[T == 0.0][0])     # freezing
    assert np.all(np.diff(ev[T <= -10]) < 0)           # frozen, cooling
    pf = out[T == -10.0, 0][0]
    assert pf > 0 if E > 1e9 else pf < 0


def test_thermal_pressurization():
    """Unfrozen, undrained, no strain, heated from 5 to 40 C: p (phi /
    K_w + 1 / N) = 3 alpha (b - phi) dT - phi (rho_w(T) / rho_w(T0) - 1)
    (the pores shrink, the water expands)."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    heat = Heat(d, F.Freezing(2.0, 2e6, 1e8, dT=10.0), constraints=[
        Dirichlet(np.arange(d.nnode), 1.0, amplitude=lambda t: 5.0 + t)])
    K_s = 40e9
    m = Material(biot=B, porosity=PHI, K_s=K_s, alpha=ALPHA, T0=5.0,
                 flow=M.Darcy(1e-12))
    cpl = Coupled({"T": heat, "p": Flow(d, m), "u": nField(d, [0.0, 0.0])},
                  effects=[F.FreezingStorage()])
    a = Analysis(cpl, u={"T": nField(d, 5.0)})
    a.run([10.0, 35.0], record=["p"])
    for t, p in zip(a.times, a.results["p"]):
        T = 5.0 + t
        w = float(F.water_density(T) / F.water_density(5.0)) - 1
        exact = (3 * ALPHA * (B - PHI) * t - PHI * w) / (
            PHI / F.K_WATER + (B - PHI) / K_s)
        assert exact > 0
        np.testing.assert_allclose(p.data, exact, rtol=1e-9)


def test_reduction_to_biot_and_expulsion():
    """Incompressible grains, liquid and ice, no thermal terms: the
    present model, BiotStorage + the expelled water, + the ice's share of
    the pore volume change -(1 - rho_i / rho_w) b S tr eps; drained at
    the top, cooled through freezing."""
    rho_w, rho_i = F.RHO_WATER, F.RHO_ICE
    expel = 1 - rho_i / rho_w

    def run(effects):
        d, f, _ = specimen(30e9, lambda t: 5.0 - t, (), drained=True,
                           k=1e-17, porosity=PHI)
        a = Analysis(Coupled(f, effects=effects + [stresses()],
                             scheme="monolithic"),
                     u={"T": nField(d, 5.0)})
        a.run([3.0, 6.0, 8.0, 10.0, 12.0], record=["p", "u"])
        return a.results["p"], a.results["u"]

    p1, u1 = run([F.FreezingStorage(thermal=False, K_s=np.inf, K_water=np.inf,
                                  K_ice=np.inf, rho_water=rho_w,
                                  rho_ice=rho_i)])
    p2, u2 = run([BiotStorage(),
                  Content("p", of("T.ice", lambda s: -expel * PHI * s)),
                  Content("p", of(("T.ice", "u.strain"), lambda s, e:
                                  -expel * B * s * jnp.trace(e)))])
    assert abs(float(p1[-1].data.max() - p1[-1].data.min())) > 1e5
    for a, b in zip(p1 + u1, p2 + u2):
        np.testing.assert_allclose(a.data, b.data, rtol=1e-9,
                                   atol=1e-9 * float(abs(b.data).max()))


def test_freezing_storage_errors():
    d, f, _ = specimen(30e9, lambda t: 5.0 - t, (), storage=1e-10)
    with pytest.raises(ValueError, match="storage"):
        Coupled(f, effects=[F.FreezingStorage(porosity=PHI, thermal=False)])
    d, f, _ = specimen(30e9, lambda t: 5.0 - t, ())
    with pytest.raises(ValueError, match="BiotStorage"):
        Coupled(f, effects=[F.FreezingStorage(porosity=PHI), BiotStorage()])
    with pytest.raises(ValueError, match="no porosity"):
        Coupled(f, effects=[F.FreezingStorage(thermal=False)])
    with pytest.raises(ValueError, match="no alpha.*thermal=False"):
        Coupled(f, effects=[F.FreezingStorage(porosity=PHI)])
    flow = Flow(d, Material(biot=B, porosity=PHI, flow=M.Darcy(1.0)))
    with pytest.raises(ValueError, match="no K_s"):
        Coupled({**f, "p": flow},
                effects=[F.FreezingStorage(thermal=False)])
    e = F.FreezingStorage(fixed_stress=True)
    assert e.replace_fixed_stress().fixed_stress is None
    assert repr(e) == "FreezingStorage(p='p', T='T', u='u')"
