"""Damage: the Damage law (softening, fatigue), the nonlocal equivalent
strain e - l^2 lap e = eps_eq (Reaction), gradient damage by Coupled
(mesh objective, the local law is not), Aitken relaxation."""

import contextlib
import io

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Coupled, Diffusion,
                   Dirichlet, EffectiveStress, Flow, Load, Material,
                   Mechanics, Reaction, Static, nField, of, shapes)
from fempy import materials as M
from fempy.solvers import ConvergenceError

C1 = M.isotropic(1.0, 0.0)              # E = 1, nu = 0: uniaxial strain
K0 = 1e-4


def test_equivalent_strain():
    e = 2e-3
    np.testing.assert_allclose(M.equivalent_strain(jnp.diag(
        jnp.array([e, 0.0, 0.0]))), e, rtol=1e-12)
    # k = 10, nu = 0.2: compression counts 1/10 (uniaxial stress)
    nu, k = 0.2, 10.0
    t = jnp.diag(jnp.array([e, -nu * e, -nu * e]))
    assert M.equivalent_strain(-t, k, nu) < M.equivalent_strain(t, k, nu)
    g = jax.grad(lambda x: M.equivalent_strain(x))(jnp.zeros((3, 3)))
    assert np.all(np.isfinite(g))       # (finite at zero strain)



def test_tensile_strain():
    """Mazars: the positive principal strains; compression of the volume
    does not offset the lateral tension (de Vree's does)."""
    e, nu = 2e-3, 0.2
    np.testing.assert_allclose(M.tensile_strain(jnp.diag(
        jnp.array([e, 0.0, 0.0]))), e, rtol=1e-12)
    c = jnp.diag(jnp.array([-e, nu * e, nu * e]))     # (uniaxial compression)
    np.testing.assert_allclose(M.tensile_strain(c), np.sqrt(2) * nu * e,
                               rtol=1e-10)
    assert float(M.equivalent_strain(c, 10.0, nu)) < float(
        M.tensile_strain(c))
    g = jax.grad(M.tensile_strain)(jnp.zeros((3, 3)))
    assert np.all(np.isfinite(g))

def test_helmholtz_reaction():
    """e - l^2 e'' = cos(w x), no flux at the ends: e = cos(w x) / (1 +
    l^2 w^2), w the wavenumber."""
    L, l = 1.0, 0.1
    d = shapes.rectangle(L, 0.05, 40, 1, "quad8")
    x = np.asarray(d.coors)[:, 0]
    w = 2 * np.pi / L
    m = Diffusion(d, M.Fick(l ** 2), loads=[
        Reaction(1.0, of("x", lambda x: jnp.cos(w * x[0])))])
    e = m.solve(m.zero(), m.initial_state())
    np.testing.assert_allclose(e.data, np.cos(w * x) / (1 + l ** 2 * w ** 2),
                               atol=1e-6)


def element(law, strains):
    """One element in uniaxial strain e(t) (t = the steps): the stress
    and the state after each."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    steps = np.arange(1.0, len(strains) + 1)
    m = Mechanics(d, law, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", comps=1),
        Dirichlet("right", 1.0, comps=0, amplitude=(steps, strains))])
    a = Analysis(m, integrator=Static())
    out = []
    for t in steps:
        a.step(t)
        out.append((float(a.field("stress").data[..., 0, 0].mean()),
                    {n: float(a.field(n).data.mean())
                     for n in ("kappa", "fatigue", "damage")}))
    return out


def test_softening_curve():
    """Monotonic uniaxial strain: sigma = (1 - d_s(e)) E e."""
    law = M.Damage(C1, K0, alpha=0.99, beta=300.0)
    strains = np.linspace(0.5, 8.0, 12) * K0
    for e, (s, st) in zip(strains, element(law, strains)):
        d = float(law.softening(e))
        np.testing.assert_allclose(s, (1 - d) * e, rtol=1e-9)
        np.testing.assert_allclose(st["damage"], d, rtol=1e-9, atol=1e-15)


def test_delay_damage_relaxation():
    """Delayed(Damage) (the delay damage model): a strain step held, the
    damage relaxes to the law's d(kappa), the gap falling by 1 / (1 + dt
    / tau) a step, the stress (1 - d) E eps, kappa the law's; the tangent
    = finite differences; in an Analysis (dt from the steps) also inside
    KelvinVoigt and an `of`."""
    law = M.Damage(C1, K0, beta=300.0)
    e = 3 * K0
    eps = jnp.diag(jnp.array([e, 0.0, 0.0]))
    d_bar = float(law.softening(e))
    dt, tau = 0.1, 1.0
    m = M.Delayed(law, tau, dt)
    S = jax.jit(lambda st: m.stress(eps, st))
    st = (jnp.array(0.0),) * 6
    for n in range(1, 21):
        sig, st = S(st)
        np.testing.assert_allclose(d_bar - st[4], d_bar * (1 + dt / tau)
                                   ** -n, rtol=1e-10)
        np.testing.assert_allclose(sig[0, 0], (1 - st[4]) * e, rtol=1e-12)
        np.testing.assert_allclose(st[0], e, rtol=1e-15)
    st0 = (jnp.array(e),) + (jnp.array(0.0),) * 3 + (st[4], jnp.array(0.0))
    for x in (2.0 * K0, 4.0 * K0):          # (unloading, loading)
        def f(a):
            return m.stress(jnp.diag(jnp.array([a, 0.0, 0.0])), st0)[0][0, 0]
        h = 1e-6 * K0
        np.testing.assert_allclose(jax.grad(f)(x), (f(x + h) - f(x - h))
                                   / (2 * h), rtol=1e-6)
    held = [e] * 8                          # (dt = 1, tau = 1: w = 1 / 2)
    for wrap in (lambda m: m, lambda m: M.KelvinVoigt(m, 0.0 * C1),
                 lambda m: of("t", lambda t: m)):
        out = element(wrap(M.Delayed(law, 1.0)), held)
        for n, (_, st) in enumerate(out, 1):
            np.testing.assert_allclose(d_bar - st["damage"], d_bar * 0.5
                                       ** n, rtol=1e-8)


def test_delay_anisotropic_damage_relaxation():
    """Delayed(AnisotropicDamage): a strain step held, D relaxes to the
    law's (the gap by 1 / (1 + dt / tau) a step: D is a function of the
    records, so what a step holds back is not lost); the records (the
    history) are the law's at once; the law alone: D11 = d_s along the
    pulled axis."""
    law = M.AnisotropicDamage(C1, K0, beta=300.0)
    e = 3 * K0
    eps = jnp.diag(jnp.array([e, 0.0, 0.0]))
    st0 = tuple(jnp.zeros(s) for s in law.state_shapes)
    _, ri = law.stress(eps, st0)
    d_bar = float(law.softening(e))
    np.testing.assert_allclose(ri[0], jnp.diag(jnp.array([d_bar, 0, 0])),
                               rtol=1e-12, atol=1e-15)
    dt, tau = 0.1, 1.0
    S = jax.jit(lambda st: M.Delayed(law, tau, dt).stress(eps, st))
    st = st0
    for n in range(1, 61):
        sig, st = S(st)
        np.testing.assert_allclose(d_bar - st[0][0, 0],
                                   d_bar * (1 + dt / tau) ** -n, rtol=1e-9)
        np.testing.assert_allclose(st[1], ri[1], rtol=1e-12)
    assert float(jnp.abs(st[0] - ri[0]).max()) < 4e-3 * d_bar


def test_delay_damage_softening_bar():
    """A brittle local softening bar: newton fails at the peak with the
    rate-independent law, passes with Delayed(Damage) (and softens)."""
    def run(tau):
        d = shapes.rectangle(1.0, 0.05, 20, 1, "quad8")
        weak = np.arange(20) == 10
        d = d.with_groups(egroups={"weak": weak, "rest": ~weak})

        def law(k0):
            m = M.Damage(C1, k0, beta=3000.0)
            return m if tau is None else M.Delayed(m, tau)
        mech = Mechanics(d, {"weak": law(0.9 * K0), "rest": law(K0)},
                         constraints=[
                             Dirichlet("left", comps=0),
                             Dirichlet(np.array([0]), comps=1),
                             Dirichlet("right", 4e-4, comps=0,
                                       amplitude=lambda t: t)])
        a = Analysis(mech, integrator=Static())
        right = np.flatnonzero(np.isclose(np.asarray(d.coors)[:, 0], 1.0))
        F = []
        for t in (0.25, 0.5, 0.75, 1.0):
            a.step(t)
            F.append(float(np.asarray(a.field("reaction").data)[right,
                                                                0].sum()))
        return np.array(F)
    with pytest.raises(ConvergenceError):
        run(None)
    F = run(0.1)
    assert F.argmax() in (1, 2) and F[-1] < 0.8 * F.max()


def test_implex_damage():
    """Implex(Damage): the state the law's update (and the damage's
    increment, the step's length); the stress (1 - d_ex) C : eps, d_ex =
    d0 + r dd (r = 1 at equal steps, 0 on the first), clipped to dmax;
    the tangent (1 - d_ex) C; _state_stress; affine. The brittle bar of
    test_delay_damage_softening_bar: one linear solve a step, it peaks
    and softens (rate independent newton fails)."""
    law = M.Damage(C1, K0, beta=300.0)
    ix = M.Implex(law, dt=0.1)
    assert ix.linearity == "affine" and ix.state_names == law.state_names + (
        "damage_increment", "last_dt")
    st = tuple(jnp.zeros(s) for s in ix.state_shapes)
    st_r = tuple(jnp.zeros(s) for s in law.state_shapes)
    S = jax.jit(ix.stress)
    d_old = 0.0
    for n, e in enumerate((2 * K0, 3 * K0, 4 * K0, 60 * K0)):
        eps = jnp.diag(jnp.array([e, 0.0, 0.0]))
        d_ex = min(float(st[4] + (n > 0) * st[6]), law.dmax)
        sig, st = S(eps, st)
        _, st_r = law.stress(eps, st_r)
        assert all(np.allclose(a, b, rtol=1e-14) for a, b in zip(st, st_r))
        np.testing.assert_allclose(st[6], st_r[4] - d_old, rtol=1e-12)
        np.testing.assert_allclose(sig[0, 0], (1 - d_ex) * e, rtol=1e-12)
        D = jax.jacfwd(lambda x: ix.stress(x, st)[0])(eps)
        assert np.allclose(D, (1 - min(float(st[4] + st[6]), law.dmax))
                           * C1, rtol=1e-12)
        s1, s0 = ix._state_stress(eps, st)
        np.testing.assert_allclose([s1[0, 0], s0[0, 0]],
                                   [(1 - st[4]) * e, (1 - d_old) * e],
                                   rtol=1e-12)
        d_old = float(st[4])
    assert d_old > 0.9 and st[7] == 0.1

    d = shapes.rectangle(1.0, 0.05, 20, 1, "quad8")
    weak = np.arange(20) == 10
    d = d.with_groups(egroups={"weak": weak, "rest": ~weak})
    mech = Mechanics(d, {"weak": M.Implex(M.Damage(C1, 0.9 * K0,
                                                   beta=3000.0)),
                         "rest": M.Implex(M.Damage(C1, K0, beta=3000.0))},
                     constraints=[Dirichlet("left", comps=0),
                                  Dirichlet(np.array([0]), comps=1),
                                  Dirichlet("right", 4e-4, comps=0,
                                            amplitude=lambda t: t)])
    a = Analysis(mech, integrator=Static())
    right = np.flatnonzero(np.isclose(np.asarray(d.coors)[:, 0], 1.0))
    F = []
    for t in np.linspace(0, 1, 41)[1:]:
        a.step(t)
        assert a.iterations == 1 and a.cuts == 0
        F.append(float(np.asarray(a.field("reaction").data)[right, 0].sum()))
    F = np.array(F)
    assert 0 < F.argmax() < 30 and F[-1] < 0.5 * F.max()


def cycles(law, path, sub=4):
    """The law at a point under uniaxial strain along 'path' (each leg
    in 'sub' steps): the states after each leg."""
    step = jax.jit(law.stress)
    st = tuple(jnp.zeros(s) for s in law.state_shapes)
    e_old, out = 0.0, []
    for e in path:
        for x in np.linspace(e_old, e, sub + 1)[1:]:
            _, st = step(jnp.diag(jnp.array([x, 0.0, 0.0])), st)
        e_old = e
        out.append(dict(zip(law.state_names, st)))
    return out


def reference(f, path, sub=4):
    """d_f of the fatigue law f along a uniaxial strain path below kappa0
    (no softening) by the rule of Fatigue in plain Python: reloading
    below the previous maximum, S = (1 - D) e / K0 at the start of each
    step, R = e_rev / e."""
    D = kappa = e_old = e_rev = 0.0
    out = []
    for e in path:
        for x in np.linspace(e_old, e, sub + 1)[1:]:
            top = min(x, kappa)
            if top > e_old:
                lo = max(e_old, e_rev)
                Rlo = min(e_rev / lo, 1.0) if lo > 0 else 0.0
                D += float(f.G((1 - D) * top / K0, e_rev / top)
                           - f.G((1 - D) * lo / K0, Rlo))
            e_rev = x if x < e_old else e_rev
            kappa, e_old = max(kappa, x), x
        out.append(D)
    return out


def test_fatigue_tepfers_cycles():
    """SemiLog under strain cycles from R S to S below the first loading's
    maximum: the rule of Fatigue (the reference); the first loading adds
    none, the first reloading (1 - S) / N (Tepfers' N; a few % less: the
    damage lowers sigma / f_t within it), the next ones less (strain
    control); the damage is the fatigue's (no softening below kappa0)."""
    f = M.SemiLog(0.0685)
    law = M.Damage(C1, K0, fatigue=f)
    for S, R in ((0.85, 0.0), (0.85, 0.3), (0.95, 0.5)):
        F = (1 - S) / float(f.life(S, R))
        path = [S * K0] + [R * S * K0, S * K0] * 5
        out = cycles(law, path)
        df = np.array([float(o["fatigue"]) for o in out])
        np.testing.assert_allclose(df, reference(f, path), rtol=1e-9,
                                   atol=1e-300)
        assert df[0] == 0.0 and 0.9 * F < df[2] < F
        assert np.all(np.diff(df[::2]) <= df[2] * (1 + 1e-9))
        np.testing.assert_allclose(float(out[-1]["damage"]), df[-1],
                                   rtol=1e-12)


def test_fatigue_under_load_control():
    """Stress cycles at S = sigma_max / f_t, R: S is the applied stress
    ratio, the strength (1 - d) f_t falls by (1 - S) / N a cycle: the
    point fails at Tepfers' N (+ the uncounted first loading, the
    envelope's cut as the strain ratchets up: <= 1.2 N)."""
    f = M.SemiLog(0.0685)
    law = M.Damage(C1, K0, fatigue=f)
    step = jax.jit(law.stress)

    def at(sig, st):                    # (1 - d(e)) e = sig: fixed point
        e = sig
        for _ in range(30):
            _, new = step(jnp.diag(jnp.array([e, 0.0, 0.0])), st)
            e = sig / (1.0 - float(new[4]))
        return new
    for S, R in ((0.9, 0.0), (0.85, 0.2), (0.8, 0.0)):
        st = at(S * K0, tuple(jnp.zeros(s) for s in law.state_shapes))
        N, n = float(f.life(S, R)), 0
        while float(st[4]) < 0.99 and n < 2 * N:
            st = at(S * K0, at(R * S * K0, st))
            n += 1
        assert N < n < 1.2 * N, (S, R, n, N)


def test_fatigue_counts_reloading_below_the_envelope():
    """No fatigue on a monotonic ramp or above the previous maximum (new
    maxima: the softening's); variable amplitudes add (1 - S) / N per
    reloading; past the peak S = (1 - d) e / kappa0 <= 1: fatigue goes
    on."""
    f = M.SemiLog(0.0685)
    law = M.Damage(C1, K0, beta=300.0, fatigue=f)
    ramp = cycles(law, [0.99 * K0])
    assert float(ramp[-1]["fatigue"]) == 0.0
    up = cycles(law, [0.5 * K0, 0.0, 0.7 * K0, 0.0, 0.9 * K0, 0.0, 0.8 * K0])
    expect = sum((1 - S) / float(f.life(S)) for S in (0.5, 0.7, 0.8))
    np.testing.assert_allclose(float(up[-1]["fatigue"]), expect, rtol=2e-3)
    past = cycles(law, [3 * K0] + [0.0, 3 * K0] * 3)
    ds = float(law.softening(3 * K0))
    S = (1 - ds) * 3                    # (the envelope's sigma / f_t)
    assert S < 1 - 0.0685 / np.log(10)  # (below the cap of G)
    df = [float(o["fatigue"]) for o in past[::2]]
    assert df[0] == 0.0
    np.testing.assert_allclose(df[1], (1 - S) / float(f.life(S)), rtol=0.1)
    assert df[1] < df[2] < df[3]


def test_fatigue_power_and_anisotropic():
    """Power: the rule of Fatigue with G = c S^(m+1) / (m + 1); Aniso-
    tropicDamage: the same fatigue in uniaxial strain, along the tensile
    direction only; a tuple is refused."""
    c, m = 0.05, 3.0
    f = M.Power(c, m)
    path = [0.8 * K0, 0.2 * K0, 0.8 * K0, 0.2 * K0, 0.6 * K0]
    out = cycles(M.Damage(C1, K0, fatigue=f), path)
    np.testing.assert_allclose([float(o["fatigue"]) for o in out],
                               reference(f, path), rtol=1e-9)
    np.testing.assert_allclose(float(out[2]["fatigue"]),
                               c * (0.8 ** 4 - 0.2 ** 4) / 4, rtol=1e-2)
    an = M.AnisotropicDamage(C1, K0, fatigue=M.SemiLog())
    iso = M.Damage(C1, K0, fatigue=M.SemiLog())
    path = [0.9 * K0, 0.0, 0.9 * K0, 0.1 * K0, 0.85 * K0]
    a, b = cycles(an, path)[-1], cycles(iso, path)[-1]
    Fa = np.asarray(a["fatigue"])
    np.testing.assert_allclose(Fa, np.diag([float(b["fatigue"]), 0.0, 0.0]),
                               rtol=1e-12, atol=1e-15)
    D = np.asarray(a["damage"])
    np.testing.assert_allclose(D[0, 0], float(b["fatigue"]), rtol=1e-12)
    assert D[1, 1] == D[2, 2] == 0.0
    with pytest.raises(TypeError, match="SemiLog"):
        M.Damage(C1, K0, fatigue=(1.0, 2.0, 0.0))


def test_fatigue_derivative_in_beta():
    """d d_f / d beta through a few cycles: finite differences."""
    def df(b):
        law = M.Damage(C1, K0, fatigue=M.SemiLog(b))
        st = tuple(jnp.zeros(s) for s in law.state_shapes)
        for e in [0.9, 0.2, 0.9, 0.2, 0.9]:
            _, st = law.stress(jnp.diag(jnp.array([e * K0, 0.0, 0.0])), st)
        return st[3]
    g = float(jax.grad(df)(0.0685))
    h = 1e-6
    np.testing.assert_allclose(g, (df(0.0685 + h) - df(0.0685 - h)) / (2 * h),
                               rtol=1e-6)
    assert g > 0


def bar(n, gradient, steps=4, umax=1.6e-4):
    """A bar pulled at the right end, one weaker element in the middle:
    the end forces."""
    d = shapes.rectangle(1.0, 0.05, n, 1, "quad8")
    weak = np.arange(n) == n // 2
    d = d.with_groups(egroups={"weak": weak, "rest": ~weak})

    def law(k0):
        if not gradient:
            return M.Damage(C1, k0, beta=300.0)
        return of("e", lambda e: M.Damage(C1, k0, beta=300.0, e=e))
    mech = Mechanics(d, {"weak": law(0.9 * K0), "rest": law(K0)},
                     constraints=[
                         Dirichlet("left", comps=0),
                         Dirichlet(np.array([0]), comps=1),
                         Dirichlet("right", 1.0, comps=0,
                                   amplitude=lambda t: t)])
    if gradient:
        nl = Diffusion(d, M.Fick(0.1 ** 2), loads=[
            Reaction(1.0, of("u.strain", M.equivalent_strain))])
        a = Analysis(Coupled({"u": mech, "e": nl}, tol=1e-6, maxiter=200,
                             relax="aitken"),
                     integrator={"u": Static(), "e": Static()})
        field = a["u"].field
    else:
        a = Analysis(mech, integrator=Static())
        field = a.field
    right = np.flatnonzero(np.isclose(np.asarray(d.coors)[:, 0], 1.0))
    F = []
    for t in np.linspace(0, umax, steps + 1)[1:]:
        a.step(t)
        F.append(float(np.asarray(field("reaction").data)[right, 0].sum()))
    return np.array(F)


def test_gradient_damage_is_mesh_objective():
    """Past the peak, the local law localizes in one element (the force
    falls with the element size); the gradient law does not (l = 0.1)."""
    local = [bar(n, False) for n in (10, 20)]
    assert abs(local[1][-1] - local[0][-1]) > 0.2 * local[0][-1]
    grad = [bar(n, True) for n in (20, 40)]
    assert grad[0][-1] < grad[0].max()              # (past the peak)
    np.testing.assert_allclose(grad[1], grad[0], rtol=1e-2)


def test_aitken_relaxation():
    """Biot consolidation (fixed stress, the default beta): the same
    result in fewer sweeps."""
    d = shapes.rectangle(0.1, 1.0, 1, 10, "quad8")
    mat = Material(biot=1.0, solid=M.Elastic(M.isotropic(1.0, 0.3)),
                   flow=M.Darcy(1.0))
    mech = Mechanics(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("right", comps=0),
        Dirichlet("bottom")], loads=[Load("top", [0.0, -1.0])])
    flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)])
    out = []
    for relax in (None, "aitken"):
        c = Coupled({"p": flow, "u": mech}, relax=relax, maxiter=100,
                    effects=[BiotStorage(fixed_stress=True),
                             EffectiveStress()])
        a = Analysis(c, u={"p": nField(d, 1.0)},
                     integrator={"p": BDF(1), "u": Static()}, verbose=True)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            a.run([0.01, 0.02, 0.04], record=[])
        out.append((buf.getvalue().count("Coupled: iteration"),
                    np.asarray(a.field("p").data)))
    assert out[1][0] < out[0][0]
    np.testing.assert_allclose(out[1][1], out[0][1], atol=1e-6)


def test_flow_reads_the_damage():
    """K of 'u.damage': cracks open the pores."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    e = 3 * K0
    mech = Mechanics(d, M.Damage(C1, K0, beta=300.0), constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", comps=1), Dirichlet("right", e, comps=0)])
    flow = Flow(d, of("u.damage", lambda dm: M.Darcy(1.0 + 100.0 * dm)),
                constraints=[Dirichlet("left", 0.0),
                             Dirichlet("right", 1.0)])
    a = Analysis(Coupled({"u": mech, "p": flow}),
                 integrator={"u": Static(), "p": Static()})
    a.step(1.0)
    dmg = float(M.Damage(C1, K0, beta=300.0).softening(e))
    q = np.asarray(a.field("flux").data)[..., 0]
    np.testing.assert_allclose(q, -(1.0 + 100.0 * dmg), rtol=1e-9)
