"""Coupling: `of` (laws depending on fields, position, time), effects
(ThermalExpansion, HygroExpansion), Model.with_fields / with_effects."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, Dirichlet, Heat, HygroExpansion, Material,
                   Mechanics, ThermalExpansion, of, shapes)
from fempy import materials as M
from fempy.fields import gField, nField

E, NU, ALPHA = 200.0, 0.3, 1e-3


def plate(n=2, etype="quad8"):
    return shapes.rectangle(1.0, 1.0, n, n, etype)


def solid(**kw):
    return Material(solid=M.Elastic(M.isotropic(E, NU)), alpha=ALPHA, **kw)


def thermal(d, T, constraints, T0=None, **mat):
    m = Mechanics(d, solid(**mat), constraints=constraints)
    m = m.with_effects([ThermalExpansion(T0=T0)]).with_fields(T=T)
    u = m.solve(m.zero(), m.initial_state())
    return m, u, m.stress(u, m.initial_state()).data


def symmetric():
    return [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]


# ### Thermal strain
def test_free_uniform_heating():
    """Plane strain, free in plane: eps = (1 + nu) alpha dT in plane,
    in-plane stress 0, sigma_zz = -E alpha dT."""
    d = plate()
    dT = 50.0
    m, u, s = thermal(d, nField(d, 20.0 + dT), symmetric(), T0=20.0)
    eps = m.strain(u).data
    np.testing.assert_allclose(eps[..., 0, 0], (1 + NU) * ALPHA * dT,
                               rtol=1e-10)
    np.testing.assert_allclose(s[..., :2, :2], 0.0, atol=1e-10)
    np.testing.assert_allclose(s[..., 2, 2], -E * ALPHA * dT, rtol=1e-10)


def test_restrained_heating():
    """All displacements fixed: sigma = -3 K alpha dT I (3K = E/(1-2nu))."""
    d = plate()
    dT = 10.0
    bc = [Dirichlet(s) for s in ("left", "right", "bottom", "top")]
    _, _, s = thermal(d, nField(d, dT), bc, T0=0.0)
    p = -E / (1 - 2 * NU) * ALPHA * dT
    np.testing.assert_allclose(np.diagonal(s, axis1=-2, axis2=-1), p,
                               rtol=1e-10)
    np.testing.assert_allclose(s[..., 0, 1], 0.0, atol=1e-10)


def test_linear_temperature_is_stress_free_in_plane():
    """T linear in x: a compatible thermal strain (u quadratic, exact with
    quad8): no in-plane stress under point supports, sigma_zz = -E alpha
    (T - T0)."""
    d = plate(3)
    x = np.asarray(d.coors)
    T = nField(d, jnp.asarray(5.0 + 30.0 * x[:, 0]))
    o = np.flatnonzero((abs(x[:, 0]) < 1e-12) & (abs(x[:, 1]) < 1e-12))
    r = np.flatnonzero((abs(x[:, 0] - 1) < 1e-12) & (abs(x[:, 1]) < 1e-12))
    m, u, s = thermal(d, T, [Dirichlet(o), Dirichlet(r, comps=1)],
                      T0=5.0)
    np.testing.assert_allclose(s[..., :2, :2], 0.0, atol=1e-9)
    Tg = T.ongauss.data
    np.testing.assert_allclose(s[..., 2, 2], -E * ALPHA * (Tg - 5.0),
                               rtol=1e-9, atol=1e-9)


def test_reference_temperature_and_errors():
    """T0 of the material overrides the effect's default; missing alpha
    or T0, effects on heat: errors."""
    d = plate()
    _, _, s1 = thermal(d, nField(d, 30.0), symmetric(), T0=0.0)
    m = Mechanics(d, solid(T0=10.0), constraints=symmetric())
    m = m.with_effects([ThermalExpansion(T0=0.0)]).with_fields(
        T=nField(d, 40.0))
    s2 = m.stress(m.solve(m.zero(), m.initial_state()),
                  m.initial_state()).data
    np.testing.assert_allclose(s2, s1, rtol=1e-12, atol=1e-12)  # dT 30
    law = M.Elastic(M.isotropic(E, NU))
    with pytest.raises(ValueError, match="has no alpha"):
        Mechanics(d, Material(solid=law)).with_effects([ThermalExpansion()])
    with pytest.raises(ValueError, match="no T0"):
        Mechanics(d, solid()).with_effects([ThermalExpansion()])
    with pytest.raises(ValueError, match="has no Material"):
        Mechanics(d, law).with_effects([ThermalExpansion(T0=0.0)])
    with pytest.raises(TypeError, match="acts on a solid"):
        Heat(d, Material(heat=M.Fourier(1.0), alpha=1.0)).with_effects(
            [ThermalExpansion(T0=0.0)])


def test_unbound_model():
    d = plate()
    m = Mechanics(d, solid(T0=0.0)).with_effects([ThermalExpansion()])
    assert m.reads == ("T",)
    with pytest.raises(ValueError, match="reads 'T'"):
        m.initial_state()
    h = Heat(d, of("u.kappa", lambda k: M.Fourier(1.0 + k)))
    with pytest.raises(ValueError, match="must be given itself"):
        h.with_fields(u=nField(d, [0.0, 0.0]))


def test_hygroexpansion():
    """Swelling beta (w - w0) as thermal strain: same stress."""
    d = plate()
    m = Mechanics(d, Material(solid=M.Elastic(M.isotropic(E, NU)),
                              beta=ALPHA, w0=0.0), constraints=symmetric())
    m = m.with_effects([HygroExpansion()]).with_fields(w=nField(d, 0.4))
    s = m.stress(m.solve(m.zero(), m.initial_state()),
                 m.initial_state()).data
    np.testing.assert_allclose(s[..., 2, 2], -E * ALPHA * 0.4, rtol=1e-10)


# ### of
def test_modulus_of_temperature():
    """solid=of('T', ...) at a uniform T: Elastic with E(T)."""
    d = plate()
    law = of("T", lambda T: M.Elastic(M.isotropic(E * (1 - 0.01 * T), NU)))
    bc = symmetric() + [Dirichlet("right", 0.01, comps=0)]
    m = Mechanics(d, law, constraints=bc).with_fields(T=nField(d, 20.0))
    st = m.initial_state()
    s = m.stress(m.solve(m.zero(), st), st).data
    ref = Mechanics(d, M.Elastic(M.isotropic(0.8 * E, NU)), constraints=bc)
    sr0 = ref.initial_state()
    sr = ref.stress(ref.solve(ref.zero(), sr0), sr0).data
    np.testing.assert_allclose(s, sr, rtol=1e-12,
                               atol=1e-12 * abs(sr).max())


def test_own_field_dependence():
    """Heat with heat=of('T', k(T)): its own temperature, implicit (the
    Kirchhoff solution of k = k0 (1 + beta T))."""
    beta = 2.0
    d = shapes.rectangle(2.0, 0.25, 32, 1, "quad8")
    h = Heat(d, of("T", lambda T: M.Fourier(1.0 + beta * T)),
             constraints=[Dirichlet("left", 0.0), Dirichlet("right", 1.0)])
    assert h.reads == ()
    T = h.solve(h.zero(), h.initial_state())
    x = np.asarray(d.coors)[:, 0]
    theta = (1 + beta / 2) * x / 2.0
    np.testing.assert_allclose(T.data, (np.sqrt(1 + 2 * beta * theta) - 1)
                               / beta, atol=1e-6)


def test_graded_by_position():
    """k = k0 (1 + x), T(0) = 1, T(1) = 0: T = 1 - ln(1 + x) / ln 2."""
    d = shapes.rectangle(1.0, 0.2, 16, 1, "quad8")
    h = Heat(d, Material(heat=of("x", lambda x: M.Fourier(2.0 * (1 + x[0])))),
             constraints=[Dirichlet("left", 1.0), Dirichlet("right", 0.0)])
    T = h.solve(h.zero(), h.initial_state())
    x = np.asarray(d.coors)[:, 0]
    np.testing.assert_allclose(T.data, 1 - np.log1p(x) / np.log(2.0),
                               atol=1e-6)


def test_derived_and_state_sources():
    """Heat reading the strain of a displacement field and a state entry
    given as a gField: k of those."""
    d = plate()
    x = np.asarray(d.coors)
    u = nField(d, jnp.asarray(np.c_[0.01 * x[:, 0], 0.02 * x[:, 1]]))
    T = nField(d, jnp.asarray(x[:, 0]))
    h = Heat(d, of("u.strain", lambda e: M.Fourier(1.0 + 10 * jnp.trace(e))))
    assert h.reads == ("u.strain",)
    q = h.with_fields(u=u).flux(T, h.with_fields(u=u).initial_state()).data
    np.testing.assert_allclose(q[..., 0], -1.3, rtol=1e-12)
    k = gField(d, jnp.full((d.nelem, d.ngauss), 2.0))
    h = Heat(d, of("u.kappa", lambda k: M.Fourier(1.0 + k)))
    h = h.with_fields(**{"u.kappa": k})
    np.testing.assert_allclose(h.flux(T, h.initial_state()).data[..., 0],
                               -3.0, rtol=1e-12)


def test_time_source():
    d = plate()
    h = Heat(d, of("t", lambda t: M.Fourier(1.0 + t)),
             constraints=[Dirichlet("left", 0.0), Dirichlet("right", 1.0)])
    a = Analysis(h, integrator="static")
    a.step(1.0)
    np.testing.assert_allclose(a.field("flux").data[..., 0], -2.0,
                               rtol=1e-12)


def test_of_kind_checked():
    d = plate()
    with pytest.raises(TypeError, match="Diffusive law is needed"):
        Heat(d, of("x", lambda x: M.Elastic(M.isotropic(1.0, 0.3))))
    with pytest.raises(ValueError, match="own state"):
        Heat(d, of("T.kappa", lambda k: M.Fourier(1.0)))


def test_viscoelastic_of_gets_the_step():
    """A law built by `of` gets the Analysis' dt (as a plain law)."""
    d = plate()
    C = M.isotropic(E, NU)
    visco = M.Viscoelastic(C, [(C, 2.0)], dt=1.0)
    bc = symmetric() + [Dirichlet("right", 0.01, comps=0)]
    times = [0.1, 0.5, 1.5]
    plain = Analysis(Mechanics(d, visco, constraints=bc))
    plain.run(times, record=["stress"])
    wrapped = Analysis(Mechanics(d, of("x", lambda x: visco),
                                 constraints=bc))
    wrapped.run(times, record=["stress"])
    # atol: the zero components are round-off (~1e-16), which differs on a
    # GPU, where the two programs are compiled apart and sum in another order
    for a, b in zip(plain.results["stress"], wrapped.results["stress"]):
        np.testing.assert_allclose(b.data, a.data, rtol=1e-12,
                                   atol=1e-12 * np.abs(a.data).max())


def test_derivative_wrt_alpha():
    """Free heating: u proportional to alpha; d u / d alpha through
    solve with the model built inside."""
    d = plate()
    corner = int(np.argmax(np.asarray(d.coors).sum(1)))

    def ux(alpha):
        mat = Material(solid=M.Elastic(M.isotropic(E, NU)), alpha=alpha,
                       T0=0.0)
        m = Mechanics(d, mat, constraints=symmetric())
        m = m.with_effects([ThermalExpansion()]).with_fields(
            T=nField(d, 50.0))
        return m.solve(m.zero(), m.initial_state()).data[corner, 0]

    np.testing.assert_allclose(jax.grad(ux)(ALPHA), ux(ALPHA) / ALPHA,
                               rtol=1e-8)


# ### Coupled
from fempy import BDF, Convection, Coupled  # noqa: E402
from fempy.coupling import CoupledAnalysis  # noqa: E402


def heat_strip(d, **kw):
    return Heat(d, Material(heat=M.Fourier(2.0), **kw),
                constraints=[Dirichlet("left", 5.0),
                             Dirichlet("right", 35.0)])


def point_supports(d):
    x = np.asarray(d.coors)
    o = np.flatnonzero((abs(x[:, 0]) < 1e-12) & (abs(x[:, 1]) < 1e-12))
    r = np.flatnonzero((abs(x[:, 0] - 1) < 1e-12) & (abs(x[:, 1]) < 1e-12))
    return [Dirichlet(o), Dirichlet(r, comps=1)]


def test_coupled_one_way_steady():
    """Heat (linear T) -> mechanics with thermal expansion: ordered, the
    in-plane stress zero, sigma_zz = -E alpha (T - T0)."""
    d = plate(3)
    mech = Mechanics(d, solid(T0=5.0), constraints=point_supports(d))
    c = Coupled({"u": mech, "T": heat_strip(d)},
                effects=[ThermalExpansion()])
    assert c.order == ["T", "u"] and not c.cyclic
    a = Analysis(c)
    assert isinstance(a, CoupledAnalysis)
    a.step(1.0)
    T = a.field("T")
    np.testing.assert_allclose(T.data, 5.0 + 30.0 * np.asarray(d.coors)[:, 0],
                               atol=1e-10)
    s = a.field("stress").data
    np.testing.assert_allclose(s[..., :2, :2], 0.0, atol=1e-9)
    np.testing.assert_allclose(s[..., 2, 2],
                               -E * ALPHA * (T.ongauss.data - 5.0),
                               rtol=1e-9)
    assert a.field("flux").data.shape[-1] == 3          # only Heat has it
    with pytest.raises(KeyError, match="several fields"):
        a.field("reaction")
    a.field("u.reaction"), a.field("T.reaction")
    with pytest.raises(KeyError, match="no result"):
        a.field("nothing")


def test_coupled_evaluate():
    """A function of all the fields of a coupled model and their results,
    whichever physics reads them; a prescribed field."""
    d = plate(3)
    mech = Mechanics(d, solid(T0=5.0), constraints=point_supports(d))
    a = Analysis(Coupled({"u": mech, "T": heat_strip(d)},
                         effects=[ThermalExpansion()])).step(1.0)
    v = a.evaluate(of(("t", "T", "T.grad", "u.strain"),
                      lambda t, T, g, e: t * T * g[0] + e[0, 0]))
    assert np.allclose(v.data, a.field("T").ongauss.data
                       * a.field("T.gradient").data[..., 0]
                       + a.field("u.strain").data[..., 0, 0])
    top = a.evaluate(of("T", lambda T: T), where="top")
    assert np.allclose(top.data, 5.0 + 30.0 * top.domain.xg.data[..., 0])
    with pytest.raises(KeyError, match="no source 'p'"):
        a.evaluate(of("p", lambda p: p))
    with pytest.raises(TypeError, match="fempy.materials.of"):
        a.evaluate(1.0)
    c = Coupled({"u": mech, "T": lambda t: nField(d, 10.0 * t)},
                effects=[ThermalExpansion()])
    b = Analysis(c).step(2.0)
    assert np.allclose(b.evaluate(of("T", lambda T: T)).data, 20.0)


def test_coupled_transient_matches_manual_loop():
    """Transient heat (BDF2) and static mechanics: the coupled analysis
    equals solving them one after the other by hand."""
    d = plate(2)
    heat = Heat(d, Material(rho=1.0, c=1.0, heat=M.Fourier(1.0)),
                constraints=[Dirichlet("left", 100.0)])
    mech = Mechanics(d, solid(T0=0.0), constraints=symmetric())
    times = [0.05, 0.1, 0.2]
    a = Analysis(Coupled({"T": heat, "u": mech},
                         effects=[ThermalExpansion()]),
                 integrator={"T": BDF(2)})
    res = a.run(times, record=["T", "u", "stress"])
    h = Analysis(heat, integrator=BDF(2))
    m0 = mech.with_effects([ThermalExpansion()])
    for i, t in enumerate(times):
        h.step(t)
        m = m0.with_fields(T=h.u)
        u = m.solve(m.zero(), m.initial_state())
        np.testing.assert_allclose(res["T"][i].data, h.u.data, rtol=1e-12)
        np.testing.assert_allclose(res["u"][i].data, u.data, rtol=1e-10,
                                   atol=1e-14)
    assert a.times == times


def test_prescribed_fields():
    """A temperature history instead of a heat model (a function of t, or
    a number)."""
    d = plate()
    bc = [Dirichlet(s) for s in ("left", "right", "bottom", "top")]
    mech = Mechanics(d, solid(T0=0.0), constraints=bc)
    c = Coupled({"u": mech, "T": lambda t: nField(d, 10.0 * t)},
                effects=[ThermalExpansion()])
    a = Analysis(c)
    a.run([1.0, 2.0], record=["stress", "T"])
    for t, s in zip((1.0, 2.0), a.results["stress"]):
        np.testing.assert_allclose(s.data[..., 0, 0],
                                   -E / (1 - 2 * NU) * ALPHA * 10.0 * t,
                                   rtol=1e-10)
    c2 = Coupled({"u": mech, "T": 10.0}, effects=[ThermalExpansion()])
    a2 = Analysis(c2).step(1.0)
    np.testing.assert_allclose(a2.field("stress").data,
                               a.results["stress"][0].data, rtol=1e-10)


def test_two_way_iterated():
    """Mechanics reads T (expansion), heat reads the strain (k of tr
    eps): a cycle, iterated to a fixed point of both."""
    d = plate(2)
    heat = Heat(d, of("u.strain",
                      lambda e: M.Fourier(1.0 + 50.0 * jnp.trace(e))),
                constraints=[Dirichlet("left", 0.0),
                             Dirichlet("right", 40.0)],
                loads=[Convection("top", 3.0, 10.0)])
    mech = Mechanics(d, solid(T0=0.0), constraints=symmetric())
    c = Coupled({"T": heat, "u": mech}, effects=[ThermalExpansion()],
                tol=1e-12)
    assert c.cyclic
    a = Analysis(c).step(1.0)
    T, u = a.field("T"), a.field("u")
    h = c._base["T"].with_fields(u=u)
    np.testing.assert_allclose(h.solve(T, h.initial_state()).data, T.data,
                               rtol=1e-10)
    m = c._base["u"].with_fields(T=T)
    np.testing.assert_allclose(m.solve(u, m.initial_state()).data, u.data,
                               rtol=1e-9, atol=1e-14)


def test_state_entry_source():
    """Heat reads a state entry of a viscoelastic solid (its strain at the
    end of the step): k = 1 + 10 tr(strain_old)."""
    d = plate()
    C = M.isotropic(E, NU)
    mech = Mechanics(d, M.Viscoelastic(C, [(C, 1.0)], dt=1.0),
                     constraints=symmetric() + [
                         Dirichlet("right", 0.02, comps=0)])
    heat = Heat(d, of("u.strain_old",
                      lambda e: M.Fourier(1.0 + 10.0 * jnp.trace(e))),
                constraints=[Dirichlet("left", 0.0),
                             Dirichlet("right", 1.0)])
    c = Coupled({"T": heat, "u": mech})
    assert c.order == ["u", "T"]
    a = Analysis(c).step(0.5)
    tr = float(np.trace(a.field("u.strain").data[0, 0]))
    np.testing.assert_allclose(a.field("flux").data[..., 0],
                               -(1.0 + 10.0 * tr), rtol=1e-10)


def test_coupled_errors():
    d = plate()
    mech = Mechanics(d, solid(T0=0.0))
    with pytest.raises(ValueError, match="no field 'T'"):
        Coupled({"u": mech}, effects=[ThermalExpansion()])
    with pytest.raises(ValueError, match="a prescribed field"):
        Coupled({"u": nField(d, [0.0, 0.0]), "T": heat_strip(d)},
                effects=[ThermalExpansion()])
    with pytest.raises(ValueError, match="reserved"):
        Coupled({"t": heat_strip(d)})
    with pytest.raises(ValueError, match="reserved"):
        Coupled({"u": mech, "v": nField(d, 1.0)})
    with pytest.raises(ValueError, match="Heat.named: 'flux'"):
        Coupled({"flux": heat_strip(d)})        # (a result of its own)
    with pytest.raises(ValueError, match="'grad' of a scalar"):
        Coupled({"T": Heat(d, of("u.grad", lambda g: M.Fourier(1.0))),
                 "u": mech})
    with pytest.raises(ValueError, match="'strain' of a displacement"):
        Coupled({"T": heat_strip(d),
                 "u": Mechanics(d, of("T.strain", lambda e: M.Elastic(
                     M.isotropic(1.0, 0.3))))})
    with pytest.raises(ValueError, match="no state entry"):
        Coupled({"T": Heat(d, of("u.kappa", lambda k: M.Fourier(1.0))),
                 "u": mech})
    with pytest.raises(ValueError, match="one default name"):
        Coupled([heat_strip(d), heat_strip(d)])
    with pytest.raises(ValueError, match="share one domain"):
        Coupled({"T": heat_strip(d), "u": Mechanics(plate(), solid())})
    with pytest.raises(ValueError, match="no physics model"):
        Coupled({"T": 1.0})
    c = Coupled([heat_strip(d), Mechanics(d, solid(T0=0.0),
                                          constraints=symmetric())],
                effects=[ThermalExpansion()])
    assert c.names == ("T", "u")
    with pytest.raises(ValueError, match="initial u of unknown"):
        Analysis(c, u={"w": nField(d, 0.0)})


def test_iterations_not_converging_cut_then_fail():
    d = plate(2)
    heat = Heat(d, of("u.strain",
                      lambda e: M.Fourier(1.0 + 50.0 * jnp.trace(e))),
                constraints=[Dirichlet("left", 0.0),
                             Dirichlet("right", 40.0)])
    mech = Mechanics(d, solid(T0=0.0), constraints=symmetric())
    c = Coupled({"T": heat, "u": mech}, effects=[ThermalExpansion()],
                tol=1e-30, maxiter=2)
    with pytest.raises(RuntimeError, match="after 1 step cuts"):
        Analysis(c, cutback=1).step(1.0)
    a = Analysis(c, cutback=1)
    a.advance(1.0, 1.0, on_failure="stop")
    assert a.failed == 1.0 and a.ended == "failed" and a.t == 0.0


def test_coupled_advance():
    """CoupledAnalysis.advance as Analysis.advance: fixed steps (grow
    1) equal run, the fields recorded by default; the steps grow after
    easy ones (newton's iterations and a cycle's sweeps), not after a
    cycle's sweeps above the Coupled's maxiter // 2."""
    d = plate(2)
    heat = Heat(d, Material(rho=1.0, c=1.0, heat=M.Fourier(1.0)),
                constraints=[Dirichlet("left", 100.0)])
    mech = Mechanics(d, solid(T0=0.0), constraints=symmetric())

    def make():
        return Analysis(Coupled({"T": heat, "u": mech},
                                effects=[ThermalExpansion()]),
                        integrator={"T": BDF(2)})
    a, b = make(), make()
    a.advance(0.2, 0.05, grow=1.0)
    b.run([0.05, 0.1, 0.15, 0.2])
    assert set(a.results) == {"T", "u"} and len(a.times) == 4
    np.testing.assert_allclose(a.times, b.times, rtol=1e-12)
    for n in ("T", "u"):
        np.testing.assert_allclose(a.results[n][-1].data,
                                   b.results[n][-1].data, rtol=1e-10,
                                   atol=1e-14)
    a = make()
    a.advance(1.0, 0.05, stop=lambda a: a.t >= 0.5, record=())
    assert a.ended == "stop" and 0.5 <= a.t < 1.0 and len(a.times) < 10
    assert a.cuts == 0 and a.sweeps == 0 and a.iterations >= 1
    # a cycle: its sweeps (12-14 here) easy below maxiter // 2
    heat = Heat(d, of("u.strain",
                      lambda e: M.Fourier(1.0 + 50.0 * jnp.trace(e))),
                constraints=[Dirichlet("left", 0.0),
                             Dirichlet("right", 40.0, amplitude=lambda t: t)],
                loads=[Convection("top", 3.0, 10.0)])
    for maxiter, times in ((30, [0.25, 0.625, 1.0]),
                           (20, [0.25, 0.5, 0.75, 1.0])):
        a = Analysis(Coupled({"T": heat, "u": mech},
                             effects=[ThermalExpansion()], tol=1e-12,
                             maxiter=maxiter))
        a.advance(1.0, 0.25, record=())
        np.testing.assert_allclose(a.times, times, rtol=1e-12)
        assert 10 < a.sweeps <= 14         # (of the last step)


def test_coupled_implex_steps():
    """Implex laws in a CoupledAnalysis: advance warns without a rule
    (the steps would grow unchecked), not with fixed steps; Collapse is
    not for a CoupledAnalysis (a TypeError)."""
    import warnings
    from fempy import Collapse
    d = plate(2)
    law = M.Implex(M.Plastic(M.isotropic(E, NU), M.Mises(1e3)))
    mech = Mechanics(d, Material(solid=law, alpha=ALPHA, T0=0.0),
                     constraints=symmetric())

    def make():
        return Analysis(Coupled({"u": mech, "T": lambda t: nField(d, t)},
                                effects=[ThermalExpansion()]))
    with pytest.warns(UserWarning, match="advance: Implex laws"):
        make().advance(1.0, 0.1, max_steps=1, record=())
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        make().advance(1.0, 0.1, grow=1.0, max_steps=1, record=())
    with pytest.raises(TypeError, match="not a CoupledAnalysis"):
        make().advance(1.0, 0.1, stop=Collapse(), record=())


def test_derivative_through_coupled_run():
    """d u / d h (convection: through T) and d u / d alpha through a
    coupled analysis, against central differences."""
    d = plate(2)
    corner = int(np.argmax(np.asarray(d.coors).sum(1)))

    def ux(p):
        h, alpha = p
        heat = Heat(d, M.Fourier(2.0), constraints=[Dirichlet("left", 50.0)],
                    loads=[Convection("right", h, 0.0)])
        mat = Material(solid=M.Elastic(M.isotropic(E, NU)), alpha=alpha,
                       T0=0.0)
        mech = Mechanics(d, mat, constraints=symmetric())
        a = Analysis(Coupled({"T": heat, "u": mech},
                             effects=[ThermalExpansion()])).step(1.0)
        return a.field("u").data[corner, 0]

    p = jnp.array([3.0, ALPHA])
    g = jax.grad(ux)(p)
    for i, step in enumerate((1e-4, 1e-8)):
        e = np.zeros(2)
        e[i] = step
        fd = (ux(p + e) - ux(p - e)) / (2 * step)
        np.testing.assert_allclose(g[i], fd, rtol=1e-5)


# ### of in densities, capacities, loads, boundary terms
from fempy import Load, Radiation  # noqa: E402


def heat_bar(d, **kw):
    return Heat(d, kw.pop("law", M.Fourier(1.0)),
                constraints=[Dirichlet("left", 0.0)], **kw)


def test_density_and_capacity_of_fields():
    """rho(w) of a given field; c(x) graded: their matrices."""
    d = plate()
    law = M.Elastic(M.isotropic(E, NU))
    m = Mechanics(d, Material(rho=of("w", lambda w: 1000.0 * (1 + w)),
                              solid=law))
    assert m.reads == ("w",) and m._varying_matrices
    m = m.with_fields(w=nField(d, 0.5))
    ref = Mechanics(d, Material(rho=1500.0, solid=law))
    np.testing.assert_allclose(m.mass().todense(), ref.mass().todense(),
                               rtol=1e-12)
    h = Heat(d, Material(rho=2.0, c=of("x", lambda x: 1.0 + x[0]),
                         heat=M.Fourier(1.0)))
    assert not h._varying_matrices
    cg = gField(d, 2.0 * (1.0 + d.xg.data[..., 0]))
    np.testing.assert_allclose(h.damping().todense(),
                               Heat(d, Material(rho=1.0, c=cg,
                                                heat=M.Fourier(1.0))
                                    ).damping().todense(),
                               rtol=1e-12)


def test_capacity_of_time_reassembled():
    """capacity = 1 + t: Analysis reassembles C each step (BDF1: the same
    as switching models by hand)."""
    d = shapes.rectangle(1.0, 0.25, 4, 1, "quad8")
    bc = [Dirichlet("left", 1.0)]
    def heat(c):
        return Heat(d, Material(rho=1.0, c=c, heat=M.Fourier(1.0)),
                    constraints=bc)
    a = Analysis(heat(of("t", lambda t: 1.0 + t)))
    a.run([0.1, 0.3])
    b = Analysis(heat(1.1))
    b.step(0.1)
    b.model = heat(1.3)
    b._mats = None
    b.step(0.3)
    np.testing.assert_allclose(a.u.data, b.u.data, rtol=1e-12)


def test_loads_of_position_time_fields():
    d = shapes.rectangle(1.0, 0.25, 4, 1, "quad8")
    x = np.asarray(d.coors)[:, 0]
    a = heat_bar(d, loads=[Load(d, of("x", lambda x: x[0]))])
    b = heat_bar(d, loads=[Load(d, nField(d, jnp.asarray(x)))])
    np.testing.assert_allclose(a.load_vectors()[0], b.load_vectors()[0],
                               rtol=1e-12)
    # of t: as an amplitude; of another field: through Coupled
    a = Analysis(heat_bar(d, loads=[Load("right", of("t",
                                                     lambda t: 2.0 * t))]))
    b = Analysis(heat_bar(d, loads=[Load("right", 2.0,
                                         amplitude=lambda t: t)]))
    c = Analysis(Coupled({"T": heat_bar(d, loads=[
        Load("right", of("w", lambda w: 2.0 * w))]),
        "w": lambda t: nField(d, t)}))
    for t in (0.5, 1.5):
        a.step(t), b.step(t), c.step(t)
        np.testing.assert_allclose(a.u.data, b.u.data, rtol=1e-12)
        np.testing.assert_allclose(c.field("T").data, b.u.data, rtol=1e-12)


def test_boundary_terms_of():
    d = shapes.rectangle(1.0, 0.25, 4, 1, "quad8")
    a = heat_bar(d, loads=[Convection("right", of("t", lambda t: 5.0),
                                      of("x", lambda x: 20.0))])
    b = heat_bar(d, loads=[Convection("right", 5.0, 20.0)])
    Ta = a.solve(a.zero(), a.initial_state(), t=1.0)
    Tb = b.solve(b.zero(), b.initial_state(), t=1.0)
    np.testing.assert_allclose(Ta.data, Tb.data, rtol=1e-12)
    a = heat_bar(d, loads=[Radiation("right", of("x", lambda x: 0.8), 0.0)])
    b = heat_bar(d, loads=[Radiation("right", 0.8, 0.0)])
    Ta = a.solve(a.zero() + 50.0, a.initial_state())
    Tb = b.solve(b.zero() + 50.0, b.initial_state())
    np.testing.assert_allclose(Ta.data, Tb.data, rtol=1e-12)


def test_of_values_errors():
    d = plate()
    with pytest.raises(ValueError, match="reads the own field"):
        Heat(d, Material(rho=1.0, c=of("T", lambda T: 1.0 + T),
                         heat=M.Fourier(1.0)),
             constraints=[Dirichlet("left", 0.0)]).damping()
    h = Heat(d, M.Fourier(1.0),
             loads=[Load("right", of("u.strain", lambda e: jnp.trace(e)))])
    h = h.with_fields(u=nField(d, [0.0, 0.0]))
    with pytest.raises(ValueError, match="on a boundary"):
        h.load_vectors()
    c = Coupled({"T": Heat(d, Material(rho=1.0,
                                       c=of("w", lambda w: 1.0 + w),
                                       heat=M.Fourier(1.0))),
                 "w": 0.5})
    assert c.reads("T") == ("w",)


def test_constant_stiffness_with_effects():
    """An elastic solid with affine coupling effects (thermal expansion):
    constant K, assembled once while the inputs change (rebound as by
    Coupled), the steps equal to fresh solves; an affine effect of its
    own strain: K each step, the reason named."""
    from fempy import analysis as A
    from fempy import linearity as L
    d = plate(4)
    m = Mechanics(d, solid(T0=0.0), constraints=symmetric()).with_effects(
        [ThermalExpansion()])

    def T(t):
        return nField(d, 10.0 * t * (1.0 + d.coors[:, 0] ** 2))
    an = Analysis(m.with_fields(T=T(0.0)))
    assert "linear, constant stiffness" in an.summary()
    assert A._same_but_inputs(an.model, m.with_fields(T=T(1.0)))
    assert not A._same_but_inputs(an.model, Mechanics(
        d, solid(T0=0.0), constraints=symmetric()).with_effects(
            [ThermalExpansion()]).with_fields(T=T(1.0)))
    for k in (1.0, 2.0, 3.0):
        an.model = m.with_fields(T=T(k))
        an.step(k)
        K = an._stiff[2]
        if k == 1.0:
            first = K
        assert K is first and an._stiff[3] is None  # (r0 per step)
        ref = m.with_fields(T=T(k))
        u = ref.solve(ref.zero(), ref.initial_state())
        np.testing.assert_allclose(an.u.data, u.data, rtol=1e-12,
                                   atol=1e-14)

    class Own:                          # (an affine eigenstrain of u.strain)
        def bind(self, material, key, model):
            return M.Eigenstrain("u.strain", 0.1, 0.0)
    own = Mechanics(d, solid(T0=0.0), constraints=symmetric()).with_effects(
        [Own()])
    assert L.tier(own) == ("linear", "Elastic with coupling terms "
                           "(Eigenstrain('eigenstrain')) of its own field "
                           "(u.strain)")
    assert L._stiffness_varies(own) == "Elastic with coupling terms " \
        "(Eigenstrain('eigenstrain')) of its own field (u.strain)"
