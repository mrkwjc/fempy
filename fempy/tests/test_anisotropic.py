"""Anisotropic damage (a damage tensor), the ice pressure in the effective stress (Powers' expulsion against
cryo-suction)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, BiotStorage, Content, Coupled, Dirichlet,
                   EffectiveStress, Flow, Heat, Material, Mechanics, nField,
                   of, shapes)
from fempy import freezing as F
from fempy import materials as M
from fempy.materials import _tension

C1 = M.isotropic(1.0, 0.0)
K0 = 1e-4
Z3 = jnp.zeros((3, 3))
ZERO = (Z3, Z3, 0.0, 0.0, Z3, 0.0)


def test_tension():
    """The tensile principal directions, weighted by their strains
    (largest: 1)."""
    M_ = _tension(jnp.diag(jnp.array([1e-3, -2e-4, 5e-4])))
    np.testing.assert_allclose(M_, jnp.diag(jnp.array([1.0, 0.0, 0.5])),
                               atol=1e-12)
    assert float(jnp.abs(_tension(-jnp.eye(3))).max()) == 0.0


def test_isotropic_limit():
    """An isotropic history K = kappa I (no growth below it): D = d_s(kappa)
    I and sigma = (1 - d) C : eps, as the scalar law."""
    C = M.isotropic(10.0, 0.3)
    law = M.AnisotropicDamage(C, K0)
    kappa = 3 * K0
    d = float(law.softening(kappa))
    eps = jnp.array([[1e-5, 2e-6, 0.0], [2e-6, -3e-6, 1e-6],
                     [0.0, 1e-6, 4e-6]])
    sig, (D, K, *_) = law.stress(eps, (Z3, kappa * jnp.eye(3), 0.0, 0.0,
                                       Z3, 0.0))
    np.testing.assert_allclose(K, kappa * jnp.eye(3))
    np.testing.assert_allclose(D, d * jnp.eye(3), rtol=1e-12)
    np.testing.assert_allclose(sig, (1 - d) * M.T.ddot(C, eps), rtol=1e-10)


def test_uniaxial_tension_damages_its_axis():
    """Tension in x: D grows in xx only, sigma_xx as the scalar law;
    afterwards the stiffness in y is the undamaged one."""
    law = M.AnisotropicDamage(C1, K0, beta=300.0)
    st = ZERO
    for ex in np.linspace(0, 4e-4, 9)[1:]:
        sig, st = law.stress(jnp.diag(jnp.array([ex, 0.0, 0.0])), st)
    d = float(law.softening(4e-4))
    np.testing.assert_allclose(st[0], jnp.diag(jnp.array([d, 0.0, 0.0])),
                               atol=1e-12)
    np.testing.assert_allclose(sig[0, 0], (1 - d) * 4e-4, rtol=1e-10)
    probe = lambda e: law.stress(jnp.diag(jnp.array(e)), st)[0]  # noqa
    np.testing.assert_allclose(probe([0.0, 1e-5, 0.0])[1, 1], 1e-5,
                               rtol=1e-10)                 # (undamaged)
    np.testing.assert_allclose(probe([1e-5, 0.0, 0.0])[0, 0],
                               (1 - d) * 1e-5, rtol=1e-10)
    g = jax.jacfwd(lambda e: law.stress(e, st)[0])(
        jnp.diag(jnp.array([5e-4, 0.0, 0.0])))
    assert np.all(np.isfinite(g))
    g0 = jax.jacfwd(lambda e: law.stress(e, ZERO)[0])(jnp.zeros((3, 3)))
    np.testing.assert_allclose(g0, C1, atol=1e-12)


def test_softening_and_fatigue_as_the_scalar_law():
    """Uniaxial strain in x past the peak, then cycles below the envelope:
    the softening and the fatigue both act, and D_xx is the scalar law's
    damage 1 - (1 - d_s)(1 - d_f), not d_s + d_f; sigma_xx and d_f as
    the scalar law's."""
    f = M.SemiLog(0.0685)
    aniso = M.AnisotropicDamage(C1, K0, beta=300.0, fatigue=f)
    scalar = M.Damage(C1, K0, beta=300.0, fatigue=f)
    sa = ZERO
    ss = tuple(jnp.zeros(s) for s in scalar.state_shapes)
    for e in [2 * K0] + [0.3 * K0, 1.8 * K0] * 5:
        eps = jnp.diag(jnp.array([e, 0.0, 0.0]))
        sig_a, sa = aniso.stress(eps, sa)
        sig_s, ss = scalar.stress(eps, ss)
        np.testing.assert_allclose(sa[0], jnp.diag(jnp.array(
            [ss[4], 0.0, 0.0])), rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(sa[4], jnp.diag(jnp.array(
            [ss[3], 0.0, 0.0])), rtol=1e-12, atol=1e-15)
        np.testing.assert_allclose(sig_a[0, 0], sig_s[0, 0], rtol=1e-12)
    ds, df = float(scalar.softening(2 * K0)), float(ss[3])
    assert ds > 0.5 and ds * df > 1e-4          # (the two forms differ)


def _path(law, strains, st=None):
    """The law along the strains: (the stresses, the last state)."""
    st = tuple(jnp.zeros(s) for s in law.state_shapes) if st is None else st
    out = []
    for eps in strains:
        sig, st = law.stress(eps, st)
        out.append(sig)
    return out, st


@pytest.mark.parametrize("fatigue", [None, M.SemiLog(0.0685)])
def test_turned_tension_starts_undamaged(fatigue):
    """Uniaxial strain in x past the peak (and cycles below it, with a
    fatigue law), unloaded, then in y: y follows the curve of the
    undamaged law along x, the damage of x stays; the scalar law's y is
    weakened from the start."""
    law = M.AnisotropicDamage(C1, K0, beta=300.0, fatigue=fatigue)
    ex = [2 * K0] + ([0.3 * K0, 1.8 * K0] * 3 if fatigue else []) + [0.0]
    _, st = _path(law, [jnp.diag(jnp.array([e, 0.0, 0.0])) for e in ex])
    Dx = float(st[0][0, 0])
    assert Dx > 0.5
    ey = np.linspace(0.0, 4 * K0, 17)[1:]
    sig_y, st = _path(law, [jnp.diag(jnp.array([0.0, e, 0.0])) for e in ey],
                      st)
    fresh, _ = _path(law, [jnp.diag(jnp.array([e, 0.0, 0.0])) for e in ey])
    np.testing.assert_allclose([s[1, 1] for s in sig_y],
                               [s[0, 0] for s in fresh], rtol=1e-10)
    d = float(law.softening(4 * K0))
    np.testing.assert_allclose(st[0], jnp.diag(jnp.array([Dx, d, 0.0])),
                               rtol=1e-10, atol=1e-14)
    assert max(s[1, 1] for s in sig_y) <= K0 * 1.0001      # (the strength)
    scalar = M.Damage(C1, K0, beta=300.0, fatigue=fatigue)
    _, ss = _path(scalar, [jnp.diag(jnp.array([e, 0.0, 0.0])) for e in ex])
    sig, _ = scalar.stress(jnp.diag(jnp.array([0.0, 0.5 * K0, 0.0])), ss)
    np.testing.assert_allclose(sig[1, 1], (1 - float(ss[4])) * 0.5 * K0,
                               rtol=1e-10)


def test_history_per_direction():
    """Coaxial steps: the history is the largest strain of each direction
    (e M); turned ones: it bounds both the old history and e M from
    above (K - K_old and K - e M positive semidefinite)."""
    law = M.AnisotropicDamage(C1, K0, k=1.0, nu=0.0)
    e = lambda eps: float(M.equivalent_strain(eps))     # noqa: E731
    path = [jnp.diag(jnp.array(v)) for v in
            ([3e-4, 1e-4, 0.0], [1e-4, 2e-4, 0.0], [0.0, 0.0, 5e-5])]
    K = np.zeros((3, 3))
    for eps in path:
        _, st = law.stress(eps, (Z3, K, 0.0, 0.0, Z3, 0.0))
        lam = np.diag(eps)
        target = e(eps) * np.maximum(lam, 0) / lam.max()
        K = np.maximum(np.diag(K), target)
        np.testing.assert_allclose(st[1], np.diag(K), rtol=1e-12,
                                   atol=1e-18)
        K = np.asarray(st[1])
    Q = np.asarray(M.rotation(0.6)[:3, :3])
    eps = Q @ jnp.diag(jnp.array([4e-4, -1e-4, 0.0])) @ Q.T
    _, st = law.stress(eps, (Z3, K, 0.0, 0.0, Z3, 0.0))
    Kn = np.asarray(st[1])
    assert np.linalg.eigvalsh(Kn - K).min() > -1e-18
    assert np.linalg.eigvalsh(Kn - e(eps) * np.asarray(_tension(eps))).min() \
        > -1e-18


@pytest.mark.parametrize("fatigue", [None, M.SemiLog(0.0685)])
def test_tangent_of_a_turned_history(fatigue):
    """The tangent of the stress (AD through the functions of the
    eigenvalues) against central differences, at a history and a fatigue
    damage turned against the strain."""
    law = M.AnisotropicDamage(M.isotropic(1.0, 0.2), K0, beta=300.0,
                              nu=0.2, fatigue=fatigue)
    Q = np.asarray(M.rotation(0.4)[:3, :3])
    K = Q @ np.diag([3 * K0, 0.5 * K0, 0.0]) @ Q.T
    F = Q @ np.diag([0.05, 0.0, 0.0]) @ Q.T
    _, st = law.stress(jnp.diag(jnp.array([3 * K0, 0.0, 0.0])),
                       (Z3, K, 0.0, 0.0, F, 0.0))
    st = st[:2] + (2 * K0, 0.5 * K0) + st[4:]      # (a reloading below)
    eps = jnp.array([[1e-4, 2e-4, 0.0], [2e-4, 3e-4, 0.0], [0, 0, -5e-5]])

    def sig(eps):
        return law.stress(eps, st)[0]
    g = np.asarray(jax.jacfwd(sig)(eps)).reshape(9, 9)
    h = 1e-9
    for k in range(9):
        de = np.zeros(9)
        de[k] = h
        de = de.reshape(3, 3)
        de = (de + de.T) / 2
        fd = (sig(eps + de) - sig(eps - de)) / (2 * h)
        np.testing.assert_allclose(
            (g @ de.reshape(9)) / h, np.asarray(fd).reshape(9),
            rtol=1e-5, atol=1e-6 * float(jnp.abs(fd).max()))


def test_compression_cracks_parallel_to_the_load():
    """Plane strain, compressed in y, free in x: the lateral tension
    damages x only (the cracks run along the load)."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    law = M.AnisotropicDamage(M.isotropic(1.0, 0.25), K0, beta=300.0)
    m = Mechanics(d, law, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", 1.0, comps=1, amplitude=lambda t: -t)])
    a = Analysis(m)
    for t in np.linspace(0, 6e-4, 7)[1:]:
        a.step(t)
    D = np.asarray(a.field("damage").data).mean((0, 1))
    assert D[0, 0] > 0.1
    np.testing.assert_allclose([D[1, 1], D[2, 2], D[0, 1]], 0.0, atol=1e-10)


def test_anisotropic_permeability_of_the_damage():
    """K = K0 (I + a (tr D I - D)): water flows along the cracks. Tension
    in x opens cracks across x (D_xx): the flux in y (along them) grows,
    the flux in x (across them) does not."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    e = 3 * K0
    law = M.AnisotropicDamage(C1, K0, beta=300.0)
    mech = Mechanics(d, law, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", comps=1), Dirichlet("right", e, comps=0)])

    def darcy(D):
        return M.Darcy(jnp.eye(3) + 100.0 * (jnp.trace(D) * jnp.eye(3) - D))
    dmg = float(law.softening(e))
    for side, comp, k in (("right", 0, 1.0), ("top", 1, 1.0 + 100.0 * dmg)):
        start = "left" if side == "right" else "bottom"
        flow = Flow(d, of("u.damage", darcy), constraints=[
            Dirichlet(start, 0.0), Dirichlet(side, 1.0)])
        a = Analysis(Coupled({"u": mech, "p": flow}))
        a.step(1.0)
        q = np.asarray(a.field("flux").data)
        np.testing.assert_allclose(q[..., comp], -k, rtol=1e-9)
        np.testing.assert_allclose(q[..., 1 - comp], 0.0, atol=1e-12)


def frozen(E, S=1e-10, b=0.5, phi=0.15, dTf=5.0):
    """A saturated specimen, undrained, frozen at -dTf with half of its
    pores ice (a wide freezing range), free to expand in plane strain:
    (p_l, the closed form). Water: the liquid content S p + b tr eps -
    (1 - rho_i / rho_w) phi S_i stays 0 (Powers' expulsion); the solid:
    sigma = sigma' - b (S_l p_l + S_i p_i) I = 0, p_i = p_l + ds dTf
    (Clapeyron)."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    nu = 0.2
    lam, mu = E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))
    c = (1 - F.RHO_ICE / F.RHO_WATER) * phi
    heat = Heat(d, F.Freezing(2.0, 2e6, 1e8, dT=10.0),
                constraints=[Dirichlet(np.arange(d.nnode), -dTf)])
    mat = Material(biot=b, storage=S, flow=M.Darcy(1e-12),
                   solid=M.Elastic(M.isotropic(E, nu)))
    mech = Mechanics(d, mat, constraints=[Dirichlet("left", comps=0),
                                          Dirichlet("bottom", comps=1)])
    eff = EffectiveStress(p=[
        ("p", of("T.ice", lambda s: 1 - s)),
        (of(("p", "T"), F.ice_pressure), of("T.ice", lambda s: s))])
    assert set(eff.fields) == {"p", "T"}
    cpl = Coupled({"T": heat, "p": Flow(d, mat), "u": mech}, effects=[
        BiotStorage(fixed_stress=True),
        Content("p", of("T.ice", lambda s: -c * s)), eff],
        relax="aitken", maxiter=100)
    assert cpl.order == ["T", "p", "u"] and cpl.once == 1
    a = Analysis(cpl, u={"T": nField(d, 5.0)})
    a.step(60.0)
    Si = float(np.asarray(a.field("ice").data).mean())
    np.testing.assert_allclose(Si, 0.5)
    K2 = lam + mu
    exact = (c * Si - b ** 2 * Si * F.DS_ICE * dTf / K2) / (S + b ** 2 / K2)
    return np.asarray(a.field("p").data), exact


def test_ice_pressure_expulsion_or_suction():
    """A stiff skeleton: the expelled water wins (p > 0); a soft one: the
    ice pressure expands the pores, the liquid is sucked (p < 0)."""
    p, exact = frozen(30e9)
    assert exact > 0
    np.testing.assert_allclose(p, exact, rtol=1e-9)
    p, exact = frozen(30e6)
    assert exact < 0
    np.testing.assert_allclose(p, exact, rtol=1e-9)


@pytest.mark.parametrize("anisotropic", [False, True])
def test_crack_strain(anisotropic):
    """The volume the damage opens, tr <eps - C^-1 : sigma>: uniaxial
    tension d e (the damaged axis); unloading closes it (secant), so
    does compression; finite derivative."""
    law = (M.AnisotropicDamage if anisotropic else M.Damage)(
        C1, K0, beta=300.0)
    st = ZERO if anisotropic else (0.0,) * 6
    e = 4e-4
    for ex in np.linspace(0, e, 5)[1:]:
        _, st = law.stress(jnp.diag(jnp.array([ex, 0.0, 0.0])), st)
    names = list(law.state_names)
    d = float(law.softening(e))
    np.testing.assert_allclose(st[names.index("crack")], d * e, rtol=1e-10)
    crack = lambda eps: law.stress(eps, st)[1][names.index("crack")]  # noqa
    np.testing.assert_allclose(crack(jnp.diag(jnp.array([e / 2, 0, 0]))),
                               d * e / 2, rtol=1e-10)
    assert float(crack(jnp.diag(jnp.array([-e, 0.0, 0.0])))) == 0.0
    g = jax.grad(crack)(jnp.diag(jnp.array([e / 2, 1e-5, 0.0])))
    assert np.all(np.isfinite(g))


def test_isotropic_limit_of_the_crack():
    """D = d I: the crack of the scalar law, d tr <eps>."""
    C = M.isotropic(10.0, 0.3)
    law = M.AnisotropicDamage(C, K0)
    d = 0.3
    eps = jnp.array([[2e-5, 1e-6, 0.0], [1e-6, -3e-6, 0.0],
                     [0.0, 0.0, 4e-6]])
    _, st = law.stress_at(eps, (d * jnp.eye(3), Z3, 0.0, 0.0, Z3, 0.0))
    np.testing.assert_allclose(st[-1], d * float(jnp.trace(
        M.T.positive_part(eps))), rtol=1e-9)


def test_flow_reads_the_crack():
    """K = K0 (1 + a crack): another physics reads 'u.crack'."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    e = 3 * K0
    law = M.Damage(C1, K0, beta=300.0)
    mech = Mechanics(d, law, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", comps=1), Dirichlet("right", e, comps=0)])
    flow = Flow(d, of("u.crack", lambda c: M.Darcy(1.0 + 1e4 * c)),
                constraints=[Dirichlet("left", 0.0), Dirichlet("right", 1.0)])
    a = Analysis(Coupled({"u": mech, "p": flow}))
    a.step(1.0)
    crack = float(law.softening(e)) * e
    np.testing.assert_allclose(np.asarray(a.field("flux").data)[..., 0],
                               -(1.0 + 1e4 * crack), rtol=1e-9)
