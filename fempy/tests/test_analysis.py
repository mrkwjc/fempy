import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Collapse, Dirichlet, Gravity, Load, Analysis, Material,
                   energy, load, newton, of, residual, shapes, tangent)
from fempy import materials as M
from fempy import tensor as T
from fempy.fields import eField, nField
from fempy.analysis import BDF, GeneralizedAlpha, Newmark
from fempy.model import amplitude
from fempy.solvers import dofs

allc = np.allclose


def test_amplitude():
    assert amplitude(None)(3.0) == 1.0
    assert amplitude(2.5)(0.1) == 2.5
    assert amplitude(lambda t: t ** 2)(3.0) == 9.0
    a = amplitude(([0, 1, 2], [0, 1, 0]))
    assert [a(t) for t in (-1, 0.5, 1, 1.5, 3)] == [0, 0.5, 1, 0.5, 0]
    with pytest.raises(ValueError, match="increasing"):
        amplitude(([0, 0], [1, 2]))


def bar(n=10, **kw):
    """A necked bar (plastic) pulled at its right end, 0.02 at t = 1."""
    neck = lambda x: x * np.c_[np.ones(len(x)),
                               1 - 0.2 * np.exp(-(x[:, 0] - 5) ** 2)]
    d = shapes.rectangle(10, 1, nx=n, ny=2, etype="quad8", map=neck)
    pull = Dirichlet("right", 0.02, comps=0, amplitude=lambda t: t)
    mat = kw.pop("mat", M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0),
                                  H=2e3))
    return Analysis(d, mat, constraints=[Dirichlet("left", comps=0),
                                         Dirichlet("bottom", comps=1), pull],
                    **kw), pull


def test_viscoplastic_relaxation():
    """Duvaut-Lions (Delayed Plastic) in an Analysis (dt from the steps): pulled to
    t = 1 the reaction above the rate-independent one (an overstress),
    then held: it relaxes monotonically to a rate-independent
    equilibrium (the yield condition everywhere; not the rate-independent
    run's: the necked bar's hardening path differs); tau = 0 the
    rate-independent run."""
    C, mat = M.isotropic(200e3, 0.3), M.Plastic
    pull_to = [0.25, 0.5, 1.0]
    hold = [1.0 + 0.1 * k for k in range(1, 11)] + \
        [float(k) for k in range(3, 31)]    # (tau_eff ~ 6 tau: the bar)

    def force(p):
        return float(jnp.sum(p.reaction["right"][:, 0]))
    p0, _ = bar(mat=mat(C, M.Mises(250.0), H=2e3))
    p0.run(pull_to)
    pz, _ = bar(mat=M.Delayed(mat(C, M.Mises(250.0), H=2e3), 0.0))
    pz.run(pull_to)
    # (to round-off: tau traced, w = 1 selects the law's, but the compiled
    # programs differ; jax 0.12.1: 6e-16 relative)
    assert allc(pz.u.data, p0.u.data, rtol=1e-12, atol=0)
    pv, pull = bar(mat=M.Delayed(mat(C, M.Mises(250.0), H=2e3), 0.1))
    pull.amplitude = lambda t: min(t, 1.0)
    def over(p):                # (the largest overstress)
        f = p.field("mises").data - 250.0 - 2e3 * p.field("kappa").data
        return float(jnp.max(f))
    pv.run(pull_to)
    assert force(pv) > 1.05 * force(p0) and over(pv) > 10.0
    assert abs(over(p0)) < 1e-6
    fs = [force(pv)]
    for t in hold:
        pv.run([t])
        fs.append(force(pv))
    assert all(np.diff(fs) <= 0) and abs(fs[-1] - fs[-2]) < 1e-5 * fs[-1]
    assert over(pv) < 1e-3


def test_material_steps_as_newton():
    """Analysis.run = the load loop by hand (newton, update)."""
    p, pull = bar()
    times = [0.25, 0.5, 1.0]
    res = p.run(times, record=["u", "kappa", "mises", "reaction"])
    assert p.times == times and len(res["u"]) == 3
    assert allc(p.u["right"][:, 0], 0.02)
    assert float(jnp.max(p.field("kappa").data)) > 0
    d, mat = p.domain, p.physics
    u, state = nField(d, [0.0, 0.0]), M.initial_state(d, mat)
    right = dofs(u, "right", 0)
    end = Dirichlet("right", comps=0)
    bcs = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1), end]

    def system(u, state, mat):
        return M.residual(d, mat, u, state), M.tangent(d, mat, u, state)
    for t in times:
        end.value = 0.02 * t
        u = newton(system, u, constraints=bcs, args=(state, mat))
        R = float(jnp.sum(M.residual(d, mat, u, state).data[right // 2, 0]))
        state = M.update(d, mat, u, state)
    assert allc(p.u.data, u.data, atol=1e-10)
    assert allc(p.state[1].data, state[1].data, atol=1e-12)
    assert allc(pull.reaction.sum(), R)
    assert allc(res["reaction"][-1]["right"][:, 0].sum(), R)
    assert allc(res["mises"][-1].data, T.mises(p.stress).data)


def test_step_cutting(capsys):
    """One step too large for 3 newton iterations: cut in halves."""
    p, _ = bar(maxiter=3, verbose=True)
    p.step(1.0)
    assert p.t == 1.0 and "step cut" in capsys.readouterr().out
    q, _ = bar()
    q.run(np.linspace(0, 1, 9)[1:], record=())
    assert allc(p.u.data, q.u.data, atol=1e-4)     # (3e-5: path)
    p, _ = bar(maxiter=1, cutback=1)
    with pytest.raises(RuntimeError, match="step cuts"):
        p.step(1.0)
    assert p.t < 1.0                    # the last converged state kept


def test_advance():
    """Adaptive steps: they grow after easy steps (fewer than fixed
    ones to the same end, the same result), stop() ends early, a step
    that cannot converge raises or (on_failure="stop") ends with
    'failed'; dt_min; the line search option."""
    p, pull = bar()
    p.advance(1.0, 0.05, record=("u",))
    assert p.t == 1.0 and len(p.times) < 20
    assert np.all(np.diff(p.times) > 0) and max(np.diff(p.times)) > 0.05
    q, _ = bar()
    q.run(np.linspace(0, 1, 21)[1:], record=())
    assert allc(p.u.data, q.u.data, atol=1e-4)
    p, pull = bar()
    p.advance(1.0, 0.05, stop=lambda a: a.t >= 0.3, record=())
    assert 0.3 <= p.t < 1.0
    p, _ = bar(maxiter=1, cutback=1)
    with pytest.raises(RuntimeError, match="step cuts"):
        p.advance(1.0, 1.0)
    p, _ = bar(maxiter=1, cutback=1)
    p.advance(1.0, 1.0, on_failure="stop", record=())
    assert p.failed == 1.0 and p.t < 1.0
    p, _ = bar(maxiter=2, cutback=6)
    p.advance(1.0, 1.0, dt_min=0.5, on_failure="stop", record=())
    assert p.failed is not None
    assert p.ended == "failed"
    p, _ = bar()
    p.advance(1.0, 0.05, grow=1.0, max_steps=3, record=())
    assert len(p.times) == 3 and p.failed is None and p.ended == "max_steps"
    assert abs(p.t - 0.15) < 1e-12           # (no raise: the steps converged)
    p, _ = bar()
    p.advance(1.0, 0.25, grow=1.0, max_steps=4, record=())
    assert p.t == 1.0 and p.ended == "end"   # (the cap met at the end)
    p.advance(2.0, 0.25, stop=lambda a: True, record=())
    assert p.ended == "stop" and p.failed is None
    p, _ = bar(linesearch=True)
    p.advance(1.0, 0.25, record=())
    assert p.t == 1.0 and allc(p.u.data, q.u.data, atol=1e-4)


def test_advance_dt_min_remainder():
    """dt_min bounds the planned step lengths, not the last remainder to
    t_end: 0.4 + 0.4 + 0.2 with dt_min = 0.3 reaches t_end (was: the 0.2
    failed); a planned length below dt_min (here by a rule) still
    fails."""
    p, _ = bar()
    p.advance(1.0, 0.4, dt_min=0.3, grow=1.0, record=())
    assert p.t == 1.0 and p.ended == "end" and p.failed is None
    assert np.allclose(np.diff(np.r_[0.0, p.times]), [0.4, 0.4, 0.2])
    p, _ = bar()
    with pytest.raises(RuntimeError, match="dt_min"):
        p.advance(1.0, 0.4, dt_min=0.3, rule=lambda a, dt: 0.1, record=())
    assert abs(p.t - 0.4) < 1e-12


def test_implex_steps():
    """Implex(Plastic) in an Analysis: the residual linear in u (the
    tangent C), each step one linear solve (newton's lift, no
    iteration); the necked bar's force near the rate-independent one
    (an explicit error: 7e-4 in 40 steps); the state's stress on the
    yield surface where the last step was plastic."""
    C = M.isotropic(200e3, 0.3)
    right = lambda a: float(a.reaction.data[
        np.asarray(a.domain.coors)[:, 0] > 10 - 1e-9, 0].sum())
    q, _ = bar()
    q.run(np.linspace(0, 1, 41)[1:], record=())
    p, _ = bar(mat=M.Implex(M.Plastic(C, M.Mises(250.0), H=2e3)))
    for t in np.linspace(0, 1, 41)[1:]:
        p.step(t)
        assert p.iterations == 1 and p.cuts == 0
    assert abs(right(p) / right(q) - 1) < 1e-3
    ep, k = p.field("plastic_strain").data, p.field("kappa").data
    last = np.abs(p.field("plastic_strain_increment").data).max((-2, -1)) > 0
    sig = jnp.einsum("ijkl,...kl->...ij", C, p.strain.data - ep)
    s = sig - jnp.trace(sig, axis1=-2, axis2=-1)[..., None, None] / 3 \
        * jnp.eye(3)
    f = jnp.sqrt(1.5 * jnp.sum(s * s, (-2, -1))) - 250.0 - 2e3 * k
    assert last.sum() > 0 and allc(f[last], 0.0, atol=1e-9)


def test_affine_steps():
    """Elastic and IMPL-EX models (an `of` of the time too) are linear:
    newton's linear (one evaluation a step); rate-independent Plastic
    not; the IMPL-EX bar the same with newton iterations."""
    from fempy import of
    from fempy.linearity import tier
    C = M.isotropic(200e3, 0.3)
    ix = M.Implex(M.Plastic(C, M.Mises(250.0), H=2e3))
    assert tier(bar(mat=ix)[0].model)[0] == "linear"
    assert tier(bar(mat=M.Elastic(C))[0].model)[0] == "constant"
    assert tier(bar()[0].model)[0] == "nonlinear"
    grow = of("t", lambda t: M.Implex(M.Plastic(C, M.Mises(250.0 * (1 + t)))))
    assert tier(bar(mat=grow)[0].model.at_time(0.5))[0] == "linear"
    runs = []
    for fastest in ("constant", "nonlinear"):
        p, _ = bar(mat=ix, fastest=fastest)
        p.run(np.linspace(0, 1, 11)[1:], record=())
        runs.append((p.u.data, p.reaction.data,
                     p.field("plastic_strain").data))
    assert float(jnp.abs(runs[0][2]).max()) > 0        # (yielded)
    for a, b in zip(*runs):
        assert allc(a, b, atol=1e-10 * float(jnp.abs(b).max()))


def test_summary_tiers(capsys):
    """summary: the model's laws and constraints, the integrator, newton's
    tier and why not the faster one (an elastic bar: K once; IMPL-EX:
    linear, its tangent not constant; Plastic: newton iterations, its
    internal variables named, Implex suggested); lines of at most 79;
    verbose prints the tier once."""
    from fempy import linearity as L
    C = M.isotropic(200e3, 0.3)
    el = bar(mat=M.Elastic(C))[0]
    s = el.summary()
    assert "law: Elastic" in s and "integrator: Static() (chosen" in s
    assert "linear, constant stiffness" in s
    assert max(map(len, s.splitlines())) <= 79
    ix = bar(mat=M.Implex(M.Plastic(C, M.Mises(250.0), H=2e3)))[0]
    ix.step(0.1)
    s = " ".join(ix.summary().split())
    assert "law: Implex(Plastic(Mises))" in s
    assert "one evaluation and one solve a step (K each step: " \
        "Implex(Plastic(Mises)): its tangent is not constant)" in s
    assert "integrator: Static()" in s and "last step: dt 0.1" in s
    pl = bar()[0]
    why = L.tier(pl.model.at_time(0.0))[1]
    assert why == "Plastic(Mises) has internal variables (plastic_strain, " \
        "kappa, backstress; Implex of it: linear)"
    assert "nonlinear, newton iterations (not linear: Plastic(Mises)" in \
        " ".join(pl.summary().split())
    assert "Dirichlet('left', comps=0)" in pl.model.summary()
    v = bar(mat=M.Elastic(C), verbose=True)[0]
    v.run([0.5, 1.0], record=())
    out = capsys.readouterr().out
    assert out.count("Analysis: linear, constant stiffness") == 1


def test_reaction_kept_from_newton():
    """Static steps: the reaction is newton's residual at the solution,
    kept (not recomputed) while u stays; the recomputed one equal; a new
    u recomputes it; dynamic steps recompute (their residual has the
    inertia)."""
    from fempy.analysis import _reaction, _result
    p, _ = bar()
    p.run([0.5, 1.0], record=())
    kept = p.reaction
    assert p.reaction is kept                   # (kept)
    states, mm = p._last
    again = _result(mm, "reaction", _reaction, p.u, states, p.external())
    assert allc(kept.data, again.data, atol=1e-9 * float(
        jnp.abs(again.data).max()))
    p.u = p.u * 1.0                             # (a new u: recomputed)
    assert p.reaction is not kept and allc(p.reaction.data, again.data)
    q, _ = bar(mat=M.Elastic(M.isotropic(200e3, 0.3)), integrator=BDF(1))
    q.step(0.5)
    assert q._reaction is None


def _pulled(amp=lambda t: t, mat=None):
    """A plane strain bar pulled to 0.01 at t = 1 (perfectly plastic:
    yield at t ~0.5, then contained flow, sigma_z relaxing)."""
    d = shapes.rectangle(4, 1, nx=4, ny=1, etype="quad4")
    if mat is None:
        mat = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
    return Analysis(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("right", 0.01, comps=0, amplitude=amp)])


def test_collapse_stop():
    """Collapse: elastic steps eta_W = 1, no stop; the plane strain bar
    (eta_W ~0.17 -> 0.09 in its contained flow; eta 0.2 here) stops only
    after its strain grew by one window past the first crossing (t_b /
    (1 - window) for a proportional strain), not when it unloads after a
    dip; re-based where advance starts: a later stage stops earlier than
    one measured from rest; a NaN state stops ("non-finite"); C needed
    where the law varies over the points."""
    from fempy import Collapse, of
    an = _pulled(mat=M.Elastic(M.isotropic(200e3, 0.3)))
    col = Collapse()
    an.advance(1.0, 0.05, stop=col, record=())
    assert an.t == 1.0 and not col.fired
    assert allc([e for _, e in col.etas], 1.0, atol=1e-12)
    an.u = an.u * np.nan
    assert col(an) and col.reason == "non-finite"
    an = _pulled()
    col = Collapse(eta=0.2)
    an.advance(1.0, 0.02, grow=1.0, stop=col, record=())
    assert col.reason == "collapse" and 0.6 < col.first < 0.7
    assert col.first / 0.8 - 0.03 < an.t < col.first / 0.8 + 0.03
    assert all(e >= 0.2 for t, e in col.etas if t < col.first - 1e-9)
    an = _pulled(amp=lambda t: t if t <= 0.66 else 1.32 - t)  # (a dip)
    col = Collapse(eta=0.2)
    an.advance(0.9, 0.02, grow=1.0, stop=col, record=())
    assert an.t > 0.9 - 1e-9 and not col.fired and col.first is None
    assert min(e for _, e in col.etas) < 0.2
    ts = []
    for rebase in (True, False):
        an = _pulled()
        an.advance(0.5, 0.05, grow=1.0, record=())   # (an elastic stage)
        col = Collapse(eta=0.2)
        an.advance(1.0, 0.02, grow=1.0, record=(),
                   stop=col if rebase else (lambda a: col(a)))
        assert col.reason == "collapse"
        ts.append(an.t)
    assert ts[0] < ts[1]
    d = shapes.rectangle(4, 1, nx=4, ny=1, etype="quad4")
    an = Analysis(d, of("x", lambda x: M.Elastic(M.isotropic(1.0 + x[0],
                                                             0.3))),
                  constraints=[Dirichlet("left")])
    with pytest.raises(ValueError, match="give C="):
        Collapse().start(an)
    Collapse(C=M.isotropic(1.0, 0.3)).start(an)


def test_implex_step_warnings():
    """No silent growth of IMPL-EX steps: advance warns before the first
    step with Implex laws, no rule and growing steps (not with grow=1, a
    rule, a working Collapse, or without Implex laws); Collapse warns of
    the Implex laws it does not measure (coupling effects, an `of`
    varying over the points, inside another law); a CoupledAnalysis is
    a TypeError (test_coupling)."""
    import warnings
    from fempy import Collapse, InitialStress, of
    C = M.isotropic(200e3, 0.3)

    def ix(sy=250.0):
        return M.Implex(M.Plastic(C, M.Mises(sy)))

    def silent(an, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            an.advance(1.0, 0.1, max_steps=1, record=(), **kw)
    with pytest.warns(UserWarning, match="advance: Implex laws and no "
                                         "step rule"):
        _pulled(mat=ix()).advance(1.0, 0.1, max_steps=1, record=())
    silent(_pulled(mat=ix()), grow=1.0)
    silent(_pulled(mat=ix()), rule=lambda an, dt: dt)
    silent(_pulled(mat=ix()), stop=Collapse())
    silent(_pulled())                           # (newton's Plastic)
    an = _pulled(mat=ix())
    an.model = an.model.with_effects([InitialStress(np.zeros((3, 3)), C=C)])
    with pytest.warns(UserWarning, match=r"the model \(coupling effects\) "
                                         "are not measured: next_dt"):
        an.advance(1.0, 0.1, max_steps=1, stop=Collapse(), record=())
    an = _pulled(mat=of("x", lambda x: ix(250.0 + x[0])))
    with pytest.warns(UserWarning, match="varying over the points"):
        Collapse(C=C).start(an)
    an = _pulled(mat=M.KelvinVoigt(ix(), 0.01 * C))
    with pytest.warns(UserWarning, match="inside KelvinVoigt"):
        Collapse().start(an)


def test_collapse_strength_reduction():
    """IMPL-EX with Collapse and its step rule under strength reduction
    (the plane strain bar under a fixed traction p, its Mises strength
    sy / F(t), the law of t evaluated by Collapse for C and sy): the stop
    within 1 % of the exact factor at the collapse, F_c = 2 sy /
    (sqrt(3) p) (IMPL-EX never fails: past F_c the deformation runs away
    while the state's stresses stop changing); the steps x [0.5, 1.2]
    each (dt_max aside); the released stress finite once yielded, NaN
    without IMPL-EX."""
    from fempy import Collapse, of
    C, sy, p = M.isotropic(200e3, 0.3), 250.0, 125.0
    d = shapes.rectangle(4, 1, nx=4, ny=1, etype="quad4")

    def analysis(implex):
        wrap = M.Implex if implex else (lambda law: law)
        law = of("t", lambda t, sy: wrap(M.Plastic(
            C, M.Mises(sy / jnp.maximum(t, 1.0)))), sy)
        an = Analysis(d, law, constraints=[Dirichlet("left", comps=0),
                                           Dirichlet("bottom", comps=1)],
                      loads=[Load("right", [p, 0.0],
                                  amplitude=lambda t: min(t, 1.0))])
        an.advance(1.0, 0.25, grow=1.0, record=())   # (elastic)
        return an
    an, col = analysis(True), Collapse()
    an.advance(5.0, 0.01, dt_max=0.02, stop=col, record=())
    Fc = 2 * sy / (np.sqrt(3) * p)
    assert col.reason == "collapse" and abs(an.t / Fc - 1) < 1e-2
    dts = np.diff([t for t, _ in col.etas])
    r = dts[1:] / dts[:-1]
    assert np.all((r > 0.5 - 1e-5) & ((r < 1.2 + 1e-5) |  # (dt ~ 1e-9
                                      (dts[1:] > 0.02 - 1e-9)))  # at t 2.3)
    assert np.isfinite(col.released()) and col.released() > 0
    an = analysis(False)
    col = Collapse()
    col.start(an)
    an.step(2.0)
    col(an)
    assert np.isnan(col.released())


@pytest.mark.parametrize("solver", ["auto", "scipy"])
def test_strength_reduction(solver):
    """Strength reduction by a law of the time, of("t", ...): a plane
    strain bar under a fixed traction p (applied for t <= 1), its Mises
    strength sy / F with F = t from 1 on, to collapse by advance; the
    exact factor at the collapse, F_c = 2 sy / (sqrt(3) p) (sigma_z
    relaxed to p / 2; first yield at F = sy / (p sqrt(1 - nu + nu^2)),
    contained flow between); the law evaluated in every (cut) step at its
    own time. SuperLU past the collapse: |u| ~ 1e12 from the singular K,
    not accepted by newton's round-off floor."""
    from fempy import of
    C, sy, p = M.isotropic(200e3, 0.3), 250.0, 125.0
    law = of("t", lambda t, sy: M.Plastic(
        C, M.Mises(sy / jnp.maximum(t, 1.0))), sy)
    d = shapes.rectangle(4, 1, nx=4, ny=1, etype="quad4")
    an = Analysis(d, law, constraints=[Dirichlet("left", comps=0),
                                       Dirichlet("bottom", comps=1)],
                  loads=[Load("right", [p, 0.0],
                              amplitude=lambda t: min(t, 1.0))], tol=1e-8,
                  solver=solver)
    an.advance(3.0, 0.25, on_failure="stop", record=())
    Fc = 2 * sy / (np.sqrt(3) * p)
    assert an.t < Fc < an.failed and Fc - an.t < 1e-4   # (1.4e-5: cuts)
    assert float(an.field("kappa").data.max()) > 0      # (yielded)
    sig = np.asarray(an.stress.data)
    assert allc(sig[..., 0, 0], p, rtol=1e-8)
    assert allc(sig[..., 2, 2], p / 2, rtol=1e-2)   # (0.497: near F_c)


def test_step_cutting_local_failure(capsys):
    """A material whose local return fails on a large step (NaN): newton
    halves its step in vain (the trial is from the step's start), the
    Analysis cuts the load step and recovers the result of small
    steps. IMPL-EX: the stress of equilibrium does not see the failed
    return (no halving), its NaN state cuts the step."""
    from fempy.tests.test_materials import Steep

    def plate(implex=False, **kw):
        d = shapes.rectangle(1, 1, 2, 2, "quad4")
        mat = M.Plastic(M.isotropic(200e3, 0.3), Steep(250.0), H=2e3)
        mat = M.Implex(mat) if implex else mat
        pull = Dirichlet("right", 0.025, comps=0, amplitude=lambda t: t)
        return Analysis(d, mat, constraints=[
            Dirichlet("left", comps=0), Dirichlet("bottom", comps=1), pull],
            **kw)
    p = plate(verbose=True)
    p.step(1.0)
    out = capsys.readouterr().out
    assert p.t == 1.0 and "step halved" in out and "step cut" in out
    q = plate()
    q.run(np.linspace(0, 1, 33)[1:], record=())
    assert allc(p.u.data, q.u.data, atol=1e-6)
    with pytest.raises(RuntimeError, match="step cuts"):
        plate(cutback=0).step(1.0)
    p = plate(implex=True, verbose=True)
    p.step(1.0)
    out = capsys.readouterr().out
    assert p.t == 1.0 and "step halved" not in out and "step cut" in out
    assert all(bool(jnp.all(jnp.isfinite(a.data))) for a in p.state)
    with pytest.raises(RuntimeError, match="step cuts"):
        plate(implex=True, cutback=0).step(1.0)


def test_kernel_and_loads():
    """A kernel with its parameters, a traction and a weight following
    their amplitudes; reactions balance the loads."""
    d = shapes.rectangle(4, 1, 8, 2, "quad8")
    kern = energy(lambda u, gu, x, lam, mu: 0.5 * lam * T.tr(gu) ** 2
                  + mu * T.ddot(T.sym(gu), T.sym(gu)))
    clamp = Dirichlet("left")
    p = Analysis(d, kern, params=(1.0, 0.5), u=nField(d, [0.0, 0.0]),
                 constraints=[clamp],
                 loads=[Load("right", [0.0, -0.1], amplitude=lambda t: t),
                        Load(d, [0.0, -0.01])])
    p.step(2.0)
    f = load(d.boundary["right"], [0.0, -0.2]) + load(d, [0.0, -0.01])
    u = newton(lambda u: (residual(d, kern, u, 1.0, 0.5) - f,
                          tangent(d, kern, u, 1.0, 0.5)),
               nField(d, [0.0, 0.0]), dofs(d.x, "left"))
    assert allc(p.u.data, u.data)
    assert allc(clamp.reaction.sum(0), [0.0, 0.2 * 1 + 0.01 * 4])
    assert allc(p.reaction["left"].sum(0), clamp.reaction.sum(0))
    assert allc(p.external().data, f.data)
    with pytest.raises(ValueError, match="no material"):
        p.stress
    with pytest.raises(KeyError, match="no result"):
        p.field("kappa")
    with pytest.raises(ValueError, match="needs u"):
        Analysis(d, kern)


def test_viscoelastic_steps_set_dt():
    """A strain ramped over the first step and held, steps of different
    lengths: each step gets its dt (exact relaxation), the stress is
    that of the step."""
    Ci, Cs = M.isotropic(1.0, 0.3), M.shear(2.0)
    tau, e = 0.5, 1e-3
    mat = M.Viscoelastic(Ci, [(Cs, tau)], dt=1.0)
    d = shapes.rectangle(1, 1, 2, 2, "quad4")
    p = Analysis(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", comps=1),
        Dirichlet("right", e, comps=0, amplitude=([0, 0.1], [0, 1]))])
    times = [0.1, 0.3, 0.4, 1.0, 2.5]
    res = p.run(times, record=["stress", "branch_stress1"])
    t = np.asarray(times)
    dt = 0.1
    ana = (Ci[0, 0, 0, 0] + Cs[0, 0, 0, 0] * tau / dt
           * (1 - np.exp(-dt / tau)) * np.exp(-(t - dt) / tau)) * e
    sxx = [float(s.data[..., 0, 0].mean()) for s in res["stress"]]
    assert allc(sxx, ana, rtol=1e-10)
    h = res["branch_stress1"][-1].data[..., 0, 0]
    assert allc(sxx[-1], Ci[0, 0, 0, 0] * e + h.mean(), rtol=1e-12)


def test_derivative_through_run():
    """jax.grad through Analysis.run (the material traced in newton's
    args) = finite differences."""
    def reaction(sy):
        p, _ = bar(n=6, mat=M.Plastic(M.isotropic(200e3, 0.3), M.Mises(sy),
                                      H=2e3))
        p.run([0.5, 1.0], record=())
        return jnp.sum(p.reaction["right"][:, 0])
    sy, h = 250.0, 1e-3
    fd = (reaction(sy + h) - reaction(sy - h)) / (2 * h)
    assert allc(jax.grad(reaction)(sy), fd, rtol=1e-5)


def test_write_read(tmp_path):
    pytest.importorskip("gmsh")
    import fempy.mesh
    p, _ = bar(n=4)
    p.run([0.5, 1.0], record=["u", "kappa"])
    path = tmp_path / "bar.msh"
    p.write(path)
    d, fields, times = fempy.mesh.read(path, fields=True, times=True)
    assert len(fields["u"]) == 2 and times["kappa"] == [0.5, 1.0]
    assert allc(fields["u"][1].data, p.u.data)
    assert allc(fields["kappa"][1].data, p.field("kappa").onelems.data)


def heated(law, **kw):
    """A square of a heat law held at 10 on the left and 0 on the
    right."""
    from fempy import Heat
    d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    return Analysis(Heat(d, Material(heat=law), constraints=[
        Dirichlet("left", 10.0), Dirichlet("right", 0.0)], **kw))


def lam(t, T):
    return 1.0 + 0.5 * t + 0.1 * T


def test_moduli_result():
    """The tangent moduli as a result: elastic C; the consistent tangent
    of a plastic step, softer; by name and recorded; a conductivity of
    the time and the temperature at their current values."""
    C = M.isotropic(200e3, 0.3)
    el, _ = bar(n=4, mat=M.Elastic(C))
    el.step(0.5)
    assert allc(el.moduli.data, np.broadcast_to(C, el.moduli.data.shape))
    pl, _ = bar(n=4)
    res = pl.run([0.5, 1.0], record=["moduli", "kappa"])
    assert len(res["moduli"]) == 2
    assert allc(res["moduli"][-1].data, pl.field("moduli").data)
    yielded = np.asarray(pl.field("kappa").data) > 0
    c = np.asarray(pl.moduli.data)[..., 0, 0, 0, 0]
    assert yielded.any() and (c[yielded] < 0.9 * C[0, 0, 0, 0]).all()
    assert allc(c[~yielded], C[0, 0, 0, 0])
    an = heated(of(("t", "T"), lambda t, T: M.Fourier(lam(t, T))))
    an.run([0.5, 1.0])
    k = np.asarray(an.moduli.data)
    T = np.asarray(an.field("u").ongauss.data)
    assert allc(k, lam(1.0, T)[..., None, None] * np.eye(3))


def test_evaluate():
    """A function of the fields, the position and the time at the Gauss
    points: the own field and its results by name, a field given to the
    model, on a boundary; errors."""
    from fempy import Heat
    law = of(("t", "T"), lambda t, T: M.Fourier(lam(t, T)))
    an = heated(law)
    an.run([0.5, 1.0], record={
        "lam": lambda a: a.evaluate(of(("t", "T"), lam))})
    T = np.asarray(an.field("u").ongauss.data)
    k = an.results["lam"][-1]
    assert k.shape == T.shape and allc(k.data, lam(1.0, T))
    assert allc(an.moduli.data[..., 0, 0], k.data)
    d = an.model.domain
    g = an.evaluate(of(("x", "T.grad"), lambda x, g: x[0] * g[0]))
    assert allc(g.data, d.xg.data[..., 0] * an.field("gradient").data[..., 0])
    q = an.evaluate(of("T.flux", lambda q: q[0]))
    assert allc(q.data, an.field("flux").data[..., 0])
    left = an.evaluate(of("T", lambda T: 2.0 * T), where="left")
    assert left.domain.pelem is not None and allc(left.data, 20.0)
    assert allc(an.evaluate(of("t", lambda t: t)).data, 1.0)
    with pytest.raises(ValueError, match="on a boundary"):
        an.evaluate(of("T.grad", lambda g: g[0]), where="left")
    with pytest.raises(TypeError, match="fempy.materials.of"):
        an.evaluate(lam)
    with pytest.raises(ValueError, match="'p', of other physics"):
        an.evaluate(of("p", lambda p: p))
    with pytest.raises(KeyError, match="no result 'nothing'"):
        an.evaluate(of("T.nothing", lambda v: v))
    # a field of other physics given to the model
    p = nField(d, np.asarray(d.coors)[:, 1])
    heat = Heat(d, of(("T", "p"), lambda T, p: M.Fourier(1.0 + p)),
                constraints=[Dirichlet("left", 1.0)]).with_fields(p=p)
    hp = Analysis(heat).step(1.0)
    assert allc(hp.evaluate(of("p", lambda p: 3.0 * p)).data,
                3.0 * p.ongauss.data)
    # mechanics: the displacement, the stress, a state entry
    pl, _ = bar(n=4)
    pl.step(1.0)
    v = pl.evaluate(of(("u", "u.stress", "u.kappa"),
                       lambda u, s, k: u[0] + s[0, 0] + k))
    assert allc(v.data, pl.u.ongauss.data[..., 0]
                + pl.stress.data[..., 0, 0] + pl.field("kappa").data)


def test_field_by_name():
    """The model's field by its name and its results prefixed by it (as
    in a CoupledAnalysis), recorded; Model.field the same; the names a
    model cannot take."""
    from fempy import Heat, Mechanics
    an = heated(M.Fourier(2.0))
    res = an.run([0.5, 1.0], record=["T", "T.flux", "flux"])
    assert allc(an.field("T").data, an.u.data)
    assert allc(res["T"][-1].data, an.u.data)
    assert allc(res["T.flux"][-1].data, res["flux"][-1].data)
    assert allc(an.field("T.v").data, an.field("v").data)
    assert allc(an.field("T.u").data, an.u.data)
    with pytest.raises(KeyError, match=r"\(u, v, a, T, flux"):
        an.field("nothing")
    with pytest.raises(KeyError, match="no result 'nothing'"):
        an.field("T.nothing")
    with pytest.raises(KeyError, match="no result 'p.flux'"):
        an.field("p.flux")              # (not the field of this model)
    m, st = an.model, an._states
    assert m.field("T", an.u, st) is an.u
    assert allc(m.field("T.flux", an.u, st).data, an.field("flux").data)
    pl, _ = bar(n=4)
    pl.step(0.5)
    assert allc(pl.field("u.kappa").data, pl.field("kappa").data)
    for bad in ("v", "x", "t", "reaction", "a.b", "", "stress", "kappa"):
        with pytest.raises(ValueError, match="named"):
            pl.model.named(bad)
    with pytest.raises(ValueError, match="named: 'flux'"):
        Heat(an.model.domain, Material(heat=M.Fourier(1.0))).named("flux")
    assert pl.model.named("w").name == "w"
    assert Mechanics(pl.model.domain,
                     M.Elastic(M.isotropic(1.0, 0.3))).named("T").name == "T"


def test_model_takes_analysis_state():
    """The methods of a model take the state as Analysis.state gives it
    (the entries of the law, a dict by group) as well as per group: a
    plastic law, an elastic one (no entries), two groups."""
    pl, _ = bar(n=4)
    pl.step(1.0)
    m, u = pl.model, pl.u
    assert len(pl.state) == 3 and len(pl._states) == 1
    assert allc(m.moduli(u, pl.state).data, m.moduli(u, pl._states).data)
    assert allc(m.stress(u, pl.state).data, m.stress(u, pl._states).data)
    assert allc(m.field("kappa", u, pl.state).data, pl.field("kappa").data)
    assert allc(m.residual(u, pl.state, 1.0).data,
                m.residual(u, pl._states, 1.0).data)
    new = m.update(u, pl.state)
    assert len(new) == 1 and allc(new[0][1].data,
                                  m.update(u, pl._states)[0][1].data)
    el, _ = bar(n=4, mat=M.Elastic(M.isotropic(200e3, 0.3)))
    el.step(0.5)
    assert el.state == ()
    assert allc(el.model.moduli(el.u, el.state).data, el.moduli.data)
    assert allc(el.model.field("mises", el.u, el.state).data,
                el.field("mises").data)
    d, soft = layered(4)
    C = M.isotropic(200e3, 0.3)
    a = pulled(d, {"soft": M.Plastic(C, M.Mises(200.0), H=2e3),
                   "hard": M.Elastic(C)})
    a.step(1.0)
    assert set(a.state) == {"soft", "hard"} and a.state["hard"] == ()
    g = a.model
    assert allc(g.moduli(a.u, a.state).data, g.moduli(a.u, a._states).data)
    assert allc(g.field("kappa", a.u, a.state).data, a.field("kappa").data)
    with pytest.raises(ValueError, match="the state of the groups"):
        g.stress(a.u, {"soft": a.state["soft"]})


def layered(n=8):
    """A strip in two element groups: 'soft' (x < 5) and 'hard'."""
    d = shapes.rectangle(10, 1, nx=n, ny=2, etype="quad8")
    soft = np.asarray(d.xe.data)[:, 0] < 5     # element centres
    return d.with_groups(egroups={"soft": soft, "hard": ~soft}), soft


def pulled(d, physics, **kw):
    return Analysis(d, physics, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("right", 0.03, comps=0, amplitude=lambda t: t)], **kw)


def test_groups_equal_one_material_with_fields():
    """Two plastic groups = one material with sy an element field (given
    on the domain, cut to the groups)."""
    d, soft = layered()
    C = M.isotropic(200e3, 0.3)
    sy = eField(d, np.where(soft, 200.0, 300.0))
    a = pulled(d, {"soft": M.Plastic(C, M.Mises(200.0), H=2e3),
                   "hard": M.Plastic(C, M.Mises(sy), H=2e3)})  # sy cut: 'hard'
    b = pulled(d, M.Plastic(C, M.Mises(sy), H=2e3))
    for x in (a, b):
        x.run([0.5, 1.0], record=["kappa", "mises"])
    assert allc(a.u.data, b.u.data, atol=1e-12)
    assert allc(a.field("kappa").data, b.field("kappa").data, atol=1e-14)
    assert allc(a.mises.data, b.mises.data, rtol=1e-10)
    assert allc(a.results["kappa"][0].data, b.results["kappa"][0].data,
                atol=1e-14)
    assert set(a.state) == {"soft", "hard"}
    assert a.state["soft"][1].shape[0] == int(soft.sum())
    assert float(jnp.max(a.field("kappa").data[soft])) > 0
    assert allc(a.reaction["right"][:, 0].sum(),
                b.reaction["right"][:, 0].sum())


def test_groups_of_different_materials():
    """Elastic and viscoelastic groups: each its own state (zero in the
    other group when gathered), dt set per step in the viscoelastic one."""
    d, soft = layered(4)
    C = M.isotropic(1.0, 0.3)
    ve = M.Viscoelastic(C, [(M.shear(2.0), 0.5)], dt=1.0)
    a = pulled(d, {"soft": ve, "hard": M.Elastic(C)})
    a.run([0.1, 0.4], record=["branch_stress1", "stress"])
    h = a.field("branch_stress1").data
    assert float(jnp.abs(h[~soft]).max()) == 0
    assert float(jnp.abs(h[soft]).max()) > 0
    assert a.stress.data.shape == (d.nelem, d.ngauss, 3, 3)
    with pytest.raises(KeyError, match="no result"):
        a.field("kappa")


def test_group_errors():
    d, soft = layered(4)
    C = M.isotropic(1.0, 0.3)
    with pytest.raises(ValueError, match="cover each element once"):
        Analysis(d, {"soft": M.Elastic(C)})
    d2 = d.with_groups(egroups={"all": np.ones(d.nelem, bool)})
    with pytest.raises(ValueError, match="cover each element once"):
        Analysis(d2, {"soft": M.Elastic(C), "all": M.Elastic(C)})
    with pytest.raises(TypeError, match="group -> law or Material"):
        Analysis(d, {"soft": M.Elastic(C), "hard": energy(lambda u, g, x:
                                                         0.0)})


def test_groups_derivative():
    """jax.grad with respect to one group's yield stress."""
    d, _ = layered(4)
    C = M.isotropic(200e3, 0.3)

    def reaction(sy):
        a = pulled(d, {"soft": M.Plastic(C, M.Mises(sy), H=2e3),
                       "hard": M.Plastic(C, M.Mises(300.0), H=2e3)})
        a.run([0.5, 1.0], record=())
        return jnp.sum(a.reaction["right"][:, 0])
    sy, h = 200.0, 1e-3
    fd = (reaction(sy + h) - reaction(sy - h)) / (2 * h)
    assert allc(jax.grad(reaction)(sy), fd, rtol=1e-5)


# ### Axisymmetry
def test_axisymmetric_lame_cylinder():
    """Thick cylinder a <= r <= b under internal pressure p, u_z = 0 (a
    slice of a long tube): Lame's u_r(r) and hoop stress."""
    a, b, p, E, nu = 1.0, 2.0, 1.0, 100.0, 0.3
    d = shapes.rectangle(b - a, 0.2, nx=8, ny=1, etype="quad8",
                         origin=(a, 0.0))
    an = Analysis(d, M.Elastic(M.isotropic(E, nu)), axisymmetric=True,
                  constraints=[Dirichlet("bottom", comps=1),
                               Dirichlet("top", comps=1)],
                  loads=[Load("left", [p, 0.0])])
    an.step(1.0)
    r = np.asarray(d.coors)[:, 0]
    ur = (1 + nu) * p * a ** 2 / (E * (b ** 2 - a ** 2)) * (
        (1 - 2 * nu) * r + b ** 2 / r)
    assert allc(an.u.data[:, 0], ur, rtol=1e-5)
    rg = np.asarray(d.xg.data)[..., 0]
    hoop = p * a ** 2 / (b ** 2 - a ** 2) * (1 + b ** 2 / rg ** 2)
    assert allc(an.stress.data[..., 2, 2], hoop, rtol=5e-3)   # (0.2 %)
    assert allc(an.strain.data[..., 2, 2], an.u.ongauss.data[..., 0] / rg)
    # the pressure's total force over the full circle is zero radially;
    # the bore load vector sums to p * 2 pi a * h along r
    assert allc(an.external().data[:, 0].sum(), p * 2 * np.pi * a * 0.2)


def test_axisymmetric_solid_cylinder_reaction():
    """Solid cylinder (the axis r = 0) under pressure q on its top:
    uniaxial stress, u_r = nu q r / E, the bottom reaction q pi R^2."""
    R, H, q, E, nu = 0.5, 1.0, 2.0, 100.0, 0.25
    d = shapes.rectangle(R, H, nx=3, ny=4, etype="quad8")
    base = Dirichlet("bottom", comps=1)
    an = Analysis(d, M.Elastic(M.isotropic(E, nu)), axisymmetric=True,
                  constraints=[Dirichlet("left", comps=0), base],
                  loads=[Load("top", [0.0, -q])])
    an.step(1.0)
    x = np.asarray(d.coors)
    assert allc(an.u.data[:, 0], nu * q * x[:, 0] / E, atol=1e-12)
    assert allc(an.u.data[:, 1], -q * x[:, 1] / E, atol=1e-12)
    s = an.stress.data
    assert allc(s[..., 1, 1], -q) and allc(s[..., 2, 2], 0, atol=1e-12)
    assert allc(base.reaction.sum(), q * np.pi * R ** 2)


def test_axisymmetric_plastic_cylinder():
    """Elastic-plastic thick cylinder (perfect plasticity, u_z = 0): the
    plastic radius c of p = k (1 - c^2 / b^2 + 2 ln(c / a))."""
    a, b, sy = 1.0, 2.0, 0.25
    k = sy / np.sqrt(3)
    p_lim = 2 * k * np.log(b / a)
    d = shapes.rectangle(b - a, 0.1, nx=16, ny=1, etype="quad8",
                         origin=(a, 0.0))
    an = Analysis(d, M.Plastic(M.isotropic(200.0, 0.3), M.Mises(sy)),
                  axisymmetric=True,
                  constraints=[Dirichlet("bottom", comps=1),
                               Dirichlet("top", comps=1)],
                  loads=[Load("left", [p_lim, 0.0], amplitude=lambda t: t)])
    rg = np.asarray(d.xg.data)[..., 0]
    cs = np.linspace(a, b, 20001)
    for f in (0.8, 0.9):
        an.step(f)
        c_fe = rg[np.asarray(an.field("kappa").data) > 0].max()
        c = cs[np.argmin(np.abs(1 - cs ** 2 / b ** 2 + 2 * np.log(cs / a)
                                - f * p_lim / k))]
        assert abs(c_fe - c) < (b - a) / 16          # within an element


# ### Dynamics
def wave_bar(integrator, nx=20, load=True, **kw):
    """A bar 10 x 1 (nu = 0: 1D, c = 1) fixed at the left end, a step
    load P = 1 on the right end from t = 0."""
    d = shapes.rectangle(10.0, 1.0, nx=nx, ny=1, etype="quad8")
    mat = Material(rho=1.0, solid=kw.pop("mat",
                                         M.Elastic(M.isotropic(1.0, 0.0))))
    loads = [Load("right", [1.0, 0.0])] if load else []
    return Analysis(d, mat, integrator=integrator, loads=loads,
                    constraints=[Dirichlet("left", comps=0),
                                 Dirichlet("bottom", comps=1)], **kw)


def energy_of(a):
    """Kinetic + strain energy, the work of the load f . u."""
    Mm, _ = a.matrices()
    K = M.tangent(a.domain, a.model.materials[0], a.u * 0.0)
    u, v = a.u.data.reshape(-1), a.v.data.reshape(-1)
    return float(0.5 * v @ (Mm @ v) + 0.5 * u @ (K @ u)), \
        float(a.external().data.reshape(-1) @ u)


def test_dynamic_constant_stiffness(monkeypatch):
    """Elastic dynamics (Newmark with Rayleigh damping, generalized-alpha):
    the step matrix (1 - am) c0 M + (1 - af) (K + dt gamma c0 C) kept
    over equal steps (one factorization), the solution that of the
    general path (the step matrix each step); the eager steps (not
    compiled ones, fempy._scan)."""
    from fempy import _scan
    from fempy import analysis as A
    from fempy.analysis import GeneralizedAlpha, Newmark
    monkeypatch.setattr(_scan, "_ENABLED", False)
    ts = np.linspace(0.0, 2.0, 11)[1:]
    for make, kw in [(Newmark, dict(rayleigh=(0.05, 0.01))),
                     (lambda: GeneralizedAlpha(0.8), {})]:
        a = wave_bar(make(), nx=8, **kw)
        a.run(ts, record=())
        assert "linear, constant stiffness" in a.summary()
        Mm, C = a.matrices()
        kept = A._STEP_MATRIX[0][1]
        assert kept[1] is Mm and kept[2] is C
        assert a.options["solver"].factorizations == 1
        b = wave_bar(make(), nx=8, fastest="linear", **kw)
        b.run(ts, record=())
        for x, y in [(a.u, b.u), (a.v, b.v), (a.a, b.a)]:
            np.testing.assert_allclose(x.data, y.data, rtol=1e-12, atol=1e-12
                                       * float(np.abs(y.data).max()))


def test_dynamic_bar_step_load():
    """Suddenly applied end load: the tip moves as a sawtooth of period
    4 L / c, peak 2 P L / E (twice the static), mean P L / E."""
    from fempy.analysis import Newmark
    a = wave_bar(Newmark())
    tip = a.domain.ngroup("right")
    ts = np.arange(1, 81) * 0.5
    ut = []
    for t in ts:
        a.step(t)
        ut.append(float(a.u.data[tip, 0].mean()))
    ut = np.array(ut)
    assert abs(ut.max() - 20.0) < 0.6 and abs(ts[ut.argmax()] - 20) <= 1
    assert abs(ut.mean() - 10.0) < 0.1
    assert a.field("v").shape == a.u.shape and a.field("a") is a.a


@pytest.mark.parametrize("solver", ["scipy", "pardiso"])
def test_linear_dynamics_factorizes_once(solver, monkeypatch):
    """A linear dynamic analysis keeps one direct solver: one
    factorization (PARDISO: also one symbolic analysis) over all steps
    (dt = t1 - t0 differs by rounding between the steps); the eager
    steps (not compiled ones, fempy._scan)."""
    from fempy import _scan
    from fempy.analysis import GeneralizedAlpha
    from fempy.solvers import _have_pardiso
    monkeypatch.setattr(_scan, "_ENABLED", False)
    if solver == "pardiso" and not _have_pardiso():
        pytest.skip("pypardiso (MKL) not available")
    a = wave_bar(GeneralizedAlpha(0.8), solver=solver)
    a.run(np.arange(1, 21) * 0.1)
    s = a.options["solver"]
    assert s.factorizations == 1
    assert solver == "scipy" or s.analyses == 1


def test_linear_dynamic_steps(monkeypatch):
    """The dynamic steps of an affine model are newton's linear (one
    evaluation, one solve): Kelvin-Voigt and viscoelastic laws too
    (affine at the state of the step start), not a Kelvin-Voigt plastic
    law (the tests' tier check off: its newton calls; the eager steps,
    not compiled ones, fempy._scan)."""
    import fempy.analysis
    import fempy.solvers as fs
    from fempy import _scan
    from fempy.analysis import GeneralizedAlpha
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    monkeypatch.setattr(_scan, "_ENABLED", False)
    seen = []
    newton = fs._newton

    def spy(*a, **k):
        seen.append(k.get("linear"))
        return newton(*a, **k)
    monkeypatch.setattr(fs, "_newton", spy)
    C = M.isotropic(1.0, 0.0)
    for mat, linear in [
            (M.Elastic(C), True), (M.KelvinVoigt(C, 0.01 * C), True),
            (M.Viscoelastic(C, [(C, 1.0)], dt=0.1), True),
            (M.KelvinVoigt(M.Plastic(C, M.Mises(1e3)), 0.01 * C), False)]:
        seen.clear()
        a = wave_bar(GeneralizedAlpha(0.8), nx=8, mat=mat)
        a.run([0.1, 0.2])
        assert seen == [linear] * 2, mat


def test_constant_stiffness_assembled_once():
    """A model of a constant stiffness (Elastic, KelvinVoigt, Viscoelastic
    at its dt) assembles K once per dt, r = K u + r0 - f (r0 of the
    viscoelastic branch stresses each step): the same histories and
    derivatives as the system assembled each step, K again after a
    change of dt."""
    from fempy.analysis import GeneralizedAlpha
    times = [0.2, 0.4, 0.6, 0.9, 1.2]

    def run(E, law, once):
        C = M.isotropic(E, 0.0)
        mat = {"elastic": M.Elastic(C),
               "kv": M.KelvinVoigt(C, 0.05 * C),
               "visco": M.Viscoelastic(C, [(2.0 * C, 0.3)], dt=1.0)}[law]
        a = wave_bar(GeneralizedAlpha(0.8), nx=8, mat=mat,
                     fastest="constant" if once else "linear")
        ks = []
        for t in times:
            a.step(t)
            ks.append(None if a._stiff is None else id(a._stiff[2]))
        return a.u.data, ks
    for law in ("elastic", "kv", "visco"):
        u1, ks = run(1.0, law, True)
        u0, _ = run(1.0, law, False)
        assert np.allclose(u1, u0, rtol=1e-10, atol=1e-12), law
        assert len(set(ks[:3])) == 1 and None not in ks  # (dt off by
        assert ks[3] != ks[2] and ks[4] == ks[3]   # ulps; 0.2 -> 0.3)
        d1 = jax.jvp(lambda E: run(E, law, True)[0], (1.0,), (1.0,))[1]
        d0 = jax.jvp(lambda E: run(E, law, False)[0], (1.0,), (1.0,))[1]
        assert np.allclose(d1, d0, rtol=1e-8, atol=1e-10), law


def test_newmark_conserves_energy():
    """The average acceleration rule conserves the energy of a linear
    undamped system under a constant load (to round-off)."""
    from fempy.analysis import Newmark
    a = wave_bar(Newmark(), nx=8)
    E, scale = [], 0.0
    for t in np.arange(1, 21) * 0.7:
        a.step(t)
        ek, w = energy_of(a)
        E.append(ek - w)                # 0 (from rest)
        scale = max(scale, ek)
    assert np.ptp(E) < 1e-10 * scale


def test_generalized_alpha_dissipates():
    from fempy.analysis import GeneralizedAlpha
    a = wave_bar(GeneralizedAlpha(0.5), nx=8)
    E, scale = [], 0.0
    for t in np.arange(1, 41) * 0.7:
        a.step(t)
        ek, w = energy_of(a)
        E.append(ek - w)
        scale = max(scale, ek)
    E = np.array(E)
    assert E[-1] < -1e-3 * scale                    # energy lost
    assert np.all(np.diff(E) < 1e-10 * scale)       # never gained
    with pytest.raises(ValueError, match="rho_inf"):
        GeneralizedAlpha(1.5)


def test_rayleigh_mass_damping_free_vibration():
    """Free vibration from the static deflection (the initial
    acceleration from the internal forces): with C = alpha M every mode
    loses energy as exp(-alpha t)."""
    from fempy.analysis import Newmark
    st = wave_bar(None)
    st.step(1.0)                                    # static deflection
    alpha = 0.05
    a = wave_bar(Newmark(), load=False, rayleigh=(alpha, 0.0))
    a.u = st.u
    E0 = energy_of(a)[0]
    for t in np.arange(1, 81) * 0.25:
        a.step(t)
    assert allc(energy_of(a)[0] / E0, np.exp(-alpha * 20.0), rtol=0.03)
    with pytest.raises(ValueError, match="needs the density"):
        Analysis(st.domain, st.physics.get("solid"), integrator=True)


def test_kelvin_voigt_creep_quasistatic():
    """Constant stress on a Kelvin-Voigt solid, D = tau C: backward Euler
    gives eps_n = eps_inf (1 - (1 + dt / tau)^-n); the stress (with the
    dashpot) carries the load."""
    E, tau, s = 10.0, 0.5, 1.0
    C = M.isotropic(E, 0.0)
    d = shapes.rectangle(1.0, 1.0, nx=2, ny=2, etype="quad4")
    a = Analysis(d, M.KelvinVoigt(M.Elastic(C), tau * C),
                 constraints=[Dirichlet("left", comps=0),
                              Dirichlet("bottom", comps=1)],
                 loads=[Load("right", [s, 0.0])])
    dt = 0.1
    for n in range(1, 11):
        a.step(n * dt)
        eps = float(a.u.data[d.ngroup("right"), 0].mean())
        assert allc(eps, s / E * (1 - (1 + dt / tau) ** -n), rtol=1e-10)
        assert allc(a.stress.data[..., 0, 0], s, rtol=1e-10)


def creep(integrator, times, E=10.0, tau=0.5, s=1.0):
    """Kelvin-Voigt creep (D = tau C) under a constant stress s: the
    strain at the right end after the steps 'times' (exact: s / E (1 -
    exp(-t / tau)))."""
    C = M.isotropic(E, 0.0)
    d = shapes.rectangle(1.0, 1.0, nx=2, ny=2, etype="quad4")
    a = Analysis(d, M.KelvinVoigt(M.Elastic(C), tau * C),
                 constraints=[Dirichlet("left", comps=0),
                              Dirichlet("bottom", comps=1)],
                 loads=[Load("right", [s, 0.0])], integrator=integrator)
    for t in times:
        a.step(t)
    eps = float(a.u.data[d.ngroup("right"), 0].mean())
    return eps, s / E * (1 - np.exp(-a.t / tau)), a


def test_bdf_orders():
    """BDF(1) and BDF(2) on Kelvin-Voigt creep: the error at t = 1 falls
    2x and 4x when the step is halved (BDF(2) from 20 steps on: 5.1,
    4.2, 4.05 - the first, backward Euler step); with steps of varying
    length (halved ones as after a step cut) BDF(2) is ~5x more accurate
    than BDF(1) and second order when all steps are split; the default
    for a damped model is BDF(1)."""
    from fempy import BDF
    err = {}
    for k in (1, 2):
        for n in (10, 20, 40, 80):
            eps, exact, _ = creep(BDF(k), np.arange(1, n + 1) / n)
            err[k, n] = abs(eps - exact)
    for n in (10, 20, 40):
        assert 1.8 < err[1, n] / err[1, 2 * n] < 2.2
    for n in (20, 40):
        assert 3.7 < err[2, n] / err[2, 2 * n] < 4.5
    assert err[2, 20] < err[1, 20] / 10
    steps = np.array([0.05, 0.1, 0.05, 0.025, 0.025, 0.15, 0.2, 0.2, 0.2])
    e = {}
    for k in (1, 2):
        for split in (1, 2, 4):
            ts = np.cumsum(np.repeat(steps / split, split))
            eps, exact, _ = creep(BDF(k), ts)
            e[k, split] = abs(eps - exact)
    assert e[2, 1] < e[1, 1] / 4
    assert 3.5 < e[2, 2] / e[2, 4] < 4.5        # second order, uneven
    eps1, _, a = creep(None, [0.1])
    assert isinstance(a.integrator, BDF) and a.integrator.order == 1
    assert allc(eps1, creep(BDF(1), [0.1])[0])


def test_integrator_choice():
    """integrator= objects and names; Static() ignores the damping (the
    elastic solution at once); errors."""
    from fempy import BDF, Static
    a1 = wave_bar(GeneralizedAlpha(0.8))
    a2 = wave_bar("generalized-alpha")
    for t in (0.5, 1.0):
        for a in (a1, a2):
            a.step(t)
    assert allc(a1.u.data, a2.u.data)
    eps, exact, a = creep(Static(), [0.1])
    assert allc(eps, 1.0 / 10.0)
    assert isinstance(wave_bar(None, load=False).integrator, type(None))
    with pytest.raises(ValueError, match="order 1 or 2"):
        BDF(3)
    with pytest.raises(TypeError, match="integrator ="):
        wave_bar("rk4")
    with pytest.raises(ValueError, match="BDF step needs t >"):
        creep(BDF(2), [0.0])


def test_kelvin_voigt_equals_stiffness_rayleigh():
    """A Kelvin-Voigt dashpot D = beta C is Rayleigh damping beta K."""
    from fempy.analysis import Newmark
    beta = 0.3
    C = M.isotropic(1.0, 0.0)
    a = wave_bar(Newmark(), nx=8, mat=M.KelvinVoigt(M.Elastic(C), beta * C))
    b = wave_bar(Newmark(), nx=8, rayleigh=(0.0, beta))
    for t in np.arange(1, 11) * 0.5:
        a.step(t)
        b.step(t)
    assert allc(a.u.data, b.u.data, rtol=1e-10, atol=1e-12)
    assert float(jnp.abs(a.u.data).max()) > 1


def test_burgers_creep():
    """Constant stress on a Burgers solid (tensors proportional to one
    isotropic shape, nu = 0): backward Euler creep, exact for the
    viscous flow, the Kelvin strain by its recursion; steps of
    different lengths (dt set per step); affine at the step's state with
    a constant tangent at its dt: K assembled once per dt."""
    S = M.isotropic(1.0, 0.0)
    EM, eM, EK, eK, s = 10.0, 50.0, 5.0, 2.0, 1.0
    d = shapes.rectangle(1.0, 1.0, nx=2, ny=2, etype="quad4")
    a = Analysis(d, M.Burgers(EM * S, eM * S, EK * S, eK * S),
                 constraints=[Dirichlet("left", comps=0),
                              Dirichlet("bottom", comps=1)],
                 loads=[Load("right", [s, 0.0])])
    t0, ev, ek = 0.0, 0.0, 0.0
    for t in (0.1, 0.3, 0.4, 1.0, 2.0):
        dt, t0 = t - t0, t
        a.step(t)
        ev += dt * s / eM
        ek = (s + eK * ek / dt) / (EK + eK / dt)
        eps = float(a.u.data[d.ngroup("right"), 0].mean())
        assert allc(eps, s / EM + ev + ek, rtol=1e-10)
        assert allc(a.field("viscous_strain").data[..., 0, 0], ev)
    assert "linear, constant stiffness" in a.summary()
    # Maxwell only, and a standard linear solid (no flow)
    for mat, J in ((M.Burgers(EM * S, eM * S), s / EM + 2.0 * s / eM),
                   (M.Burgers(EM * S, None, EK * S, None),
                    s / EM + s / EK)):
        b = Analysis(d, mat, constraints=a.constraints, loads=a.loads)
        b.step(2.0)
        assert allc(float(b.u.data[d.ngroup("right"), 0].mean()), J)
    with pytest.raises(ValueError, match="D_K needs C_K"):
        M.Burgers(S, D_K=S)


def test_absorbing_boundary():
    """A pulse through a bar into an absorbing end (exact at normal
    incidence): the energy leaves; with a fixed end it stays."""
    from fempy.analysis import GeneralizedAlpha
    from fempy.model import absorbing
    d = shapes.rectangle(10.0, 1.0, nx=20, ny=1, etype="quad8")
    mat = M.Elastic(M.isotropic(1.0, 0.0))
    pulse = lambda t: np.sin(np.pi * t / 2.0) if t < 2.0 else 0.0

    def final_energy(fixed_end):
        cons = [Dirichlet("bottom", comps=1)]
        if fixed_end:
            cons.append(Dirichlet("right", comps=0))
        a = Analysis(d, Material(rho=1.0, solid=mat),
                     integrator=GeneralizedAlpha(0.9),
                     constraints=cons, dampers=[] if fixed_end else
                     [absorbing("right", 1.0, 0.0, 1.0)],
                     loads=[Load("left", [1.0, 0.0], amplitude=pulse)])
        for t in np.arange(1, 81) * 0.2:
            a.step(t)
        Mm, _ = a.matrices()
        K = M.tangent(d, mat, d.x * 0.0)
        u, v = a.u.data.reshape(-1), a.v.data.reshape(-1)
        return float(0.5 * v @ (Mm @ v) + 0.5 * u @ (K @ u))
    E_fix, E_abs = final_energy(True), final_energy(False)
    assert E_fix > 0.9 and E_abs < 5e-3 * E_fix     # (0.2 %: dispersion)


def test_axisymmetric_axis():
    """u_r = 0 on the axis is added (the same as given explicitly); other
    values there and negative x are errors."""
    R, H, q, E, nu = 0.5, 1.0, 2.0, 100.0, 0.25
    d = shapes.rectangle(R, H, nx=3, ny=4, etype="quad8")
    mat = M.Elastic(M.isotropic(E, nu))
    load = [Load("top", [0.0, -q])]
    a = Analysis(d, mat, axisymmetric=True, loads=load,
                 constraints=[Dirichlet("bottom", comps=1)])
    a.step(1.0)
    b = Analysis(d, mat, axisymmetric=True, loads=load,
                 constraints=[Dirichlet("bottom", comps=1),
                              Dirichlet("left", comps=0)])
    b.step(1.0)
    assert allc(a.u.data, b.u.data, atol=1e-14)
    assert allc(a.u.data[d.ngroup("left"), 0], 0.0)
    c = Analysis(d, mat, axisymmetric=True, loads=load,
                 constraints=[Dirichlet("bottom", comps=1),
                              Dirichlet("left", 0.01, comps=0)])
    with pytest.raises(ValueError, match="u_r = 0 on the axis"):
        c.step(1.0)
    ramp = Dirichlet("left", 0.01, comps=0, amplitude=([0, 1, 2], [0, 0, 1]))
    e = Analysis(d, mat, axisymmetric=True, loads=load,
                 constraints=[Dirichlet("bottom", comps=1), ramp])
    e.step(1.0)                         # zero until t = 1
    with pytest.raises(ValueError, match="u_r = 0 on the axis"):
        e.step(2.0)
    u = nField(d, [0.0, 0.0])
    f = Analysis(d, mat, axisymmetric=True, loads=load,
                 constraints=[Dirichlet("bottom", comps=1)],
                 fixed=dofs(u, "left", 0),
                 u=nField(d, u.data.at[np.asarray(d.ngroup("left")), 0]
                          .set(0.01)))
    with pytest.raises(ValueError, match="fixed dof"):
        f.step(1.0)
    shifted = shapes.rectangle(R, H, nx=3, ny=4, etype="quad8",
                               origin=(-0.25, 0.0))
    with pytest.raises(ValueError, match="the axis is x = 0"):
        Analysis(shifted, mat, axisymmetric=True)
    hollow = shapes.rectangle(R, H, nx=3, ny=4, etype="quad8",
                              origin=(1.0, 0.0))
    assert Analysis(hollow, mat, axisymmetric=True).model.axis is None


def test_axisymmetric_axis_given():
    """The axis nodes given (axis=: a node selection as Dirichlet's) =
    found from the coordinates; axis=False: none added (a Dirichlet
    holds it); given nodes off x = 0 and axis= of a body that is not an
    axisymmetric solid are errors."""
    from fempy import Model
    R, H, q, E, nu = 0.5, 1.0, 2.0, 100.0, 0.25
    d = shapes.rectangle(R, H, nx=3, ny=4, etype="quad8")
    mat = M.Elastic(M.isotropic(E, nu))
    load = [Load("top", [0.0, -q])]
    base = [Dirichlet("bottom", comps=1)]
    a = Analysis(d, mat, axisymmetric=True, loads=load, constraints=base)
    a.step(1.0)
    for axis in ("left", d.boundary["left"], d.ngroup("left")):
        b = Analysis(Model(d, mat, axisymmetric=True, axis=axis,
                           loads=load, constraints=base))
        assert np.array_equal(np.sort(b.model.axis.nodes),
                              np.sort(a.model.axis.nodes))
        b.step(1.0)
        assert allc(b.u.data, a.u.data, atol=1e-14)
    c = Analysis(d, mat, axisymmetric=True, axis=False, loads=load,
                 constraints=base + [Dirichlet("left", comps=0)])
    assert c.model.axis is None
    c.step(1.0)
    assert allc(c.u.data, a.u.data, atol=1e-14)
    with pytest.raises(ValueError, match="axis node"):
        Model(d, mat, axisymmetric=True, axis="right")
    with pytest.raises(ValueError, match="axisymmetric solids"):
        Model(d, mat, axis="left")
    with pytest.raises(TypeError, match="belong to the Model"):
        Analysis(a.model, axis="left")


def test_axisymmetric_traced_coordinates():
    """A geometry parameter of an axisymmetric solid: the height L of a
    cylinder under pressure q on its top (uniaxial stress: u_top = -q L
    / E); d u_top / d L = -q / E through the solve (jax.grad, jax.jvp,
    jax.jacfwd), the axis given (axis=) or found from the value of the
    traced coordinates; under jax.jit (no value) it must be given (a
    clear error, not a conversion of a tracer)."""
    from fempy import Model
    R, q, E, nu = 0.5, 2.0, 100.0, 0.25
    d = shapes.rectangle(R, 1.0, nx=3, ny=4, etype="quad8")
    mat = M.Elastic(M.isotropic(E, nu))
    top = np.flatnonzero(np.isclose(np.asarray(d.coors)[:, 1], 1.0))

    def u_top(L, axis="left"):
        dl = d.replace(coors=d.coors * jnp.array([1.0, L]))
        an = Analysis(Model(dl, mat, axisymmetric=True, axis=axis,
                            constraints=[Dirichlet("bottom", comps=1)],
                            loads=[Load("top", [0.0, -q])]))
        an.step(1.0)
        return an.u.data[top, 1].mean()
    L = 1.5
    assert allc(u_top(L), -q * L / E)
    assert allc(u_top(L, None), -q * L / E)     # concrete: found
    assert allc(jax.grad(u_top)(L), -q / E, rtol=1e-10)
    found = (lambda L: u_top(L, None))
    assert allc(jax.grad(found)(L), -q / E, rtol=1e-10)
    assert allc(jax.jvp(found, (L,), (1.0,))[1], -q / E, rtol=1e-10)
    assert allc(jax.jacfwd(found)(L), -q / E, rtol=1e-10)

    def model(L, axis):
        dl = d.replace(coors=d.coors * jnp.array([1.0, L]))
        m = Model(dl, mat, axisymmetric=True, axis=axis)
        return jnp.asarray(len(m.axis.nodes))
    assert jax.jit(model, static_argnums=1)(L, "left") == 9
    with pytest.raises(ValueError, match="jax.jit or jax.vmap"):
        jax.jit(model, static_argnums=1)(L, None)


def test_dirichlet_values_traced():
    """Prescribed values as parameters: a plane strain bar (L x H, on
    rollers) stretched by u_x = s on its right end, s a scalar, an array,
    f(x) closing over s, under an amplitude: its free end contracts by
    u_y = -nu / (1 - nu) s H / L; jax.grad, jax.jvp, jax.jacfwd exact.
    f(x) of traced coordinates: u_y = -a y on the top of a body of
    height L, d u_top / dL = -a (was 0: the values from the concrete
    mesh)."""
    E, nu, L, H = 100.0, 0.25, 2.0, 1.0
    d = shapes.rectangle(L, H, nx=4, ny=2, etype="quad8")
    mat = M.Elastic(M.isotropic(E, nu))
    x = np.asarray(d.coors)
    corner = np.flatnonzero(np.isclose(x[:, 0], L) & np.isclose(x[:, 1], H))
    right = np.flatnonzero(np.isclose(x[:, 0], L))
    forms = {"scalar": lambda s: Dirichlet("right", s, comps=0),
             "array": lambda s: Dirichlet("right", s * jnp.ones(right.size),
                                          comps=0),
             "callable": lambda s: Dirichlet("right", lambda x: s * x[:, 0]
                                             / L, comps=0),
             "amplitude": lambda s: Dirichlet("right", 2 * s, comps=0,
                                              amplitude=([0, 2], [0, 1]))}

    def uy(s, form):
        an = Analysis(d, mat, constraints=[
            Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
            forms[form](s)])
        an.step(1.0)
        return an.u.data[corner, 1].sum()
    s, k = 0.01, -nu / (1 - nu) * H / L
    for form in forms:
        assert allc(uy(s, form), k * s, rtol=1e-10)
        assert allc(jax.grad(uy)(s, form), k, rtol=1e-10)
        assert allc(jax.jvp(lambda s: uy(s, form), (s,), (1.0,))[1], k,
                    rtol=1e-10)
        assert allc(jax.jacfwd(uy)(s, form), k, rtol=1e-10)
    top = np.flatnonzero(np.isclose(x[:, 1], H))
    a = 0.01

    def u_top(h):
        dh = d.replace(coors=d.coors * jnp.array([1.0, h]))
        an = Analysis(dh, mat, constraints=[
            Dirichlet("bottom"), Dirichlet("top", lambda x: -a * x[:, 1],
                                           comps=1)])
        an.step(1.0)
        return an.u.data[top, 1].mean()
    assert allc(u_top(1.5), -a * 1.5, rtol=1e-12)
    assert allc(jax.grad(u_top)(1.5), -a, rtol=1e-10)


def test_dirichlet_value_traced_on_the_axis():
    """An axisymmetric solid with a traced value prescribed on the axis:
    u_r = 0 there passes check() (its value, not its tracer), u_r != 0
    is the error."""
    d = shapes.rectangle(0.5, 1.0, nx=2, ny=2, etype="quad8")
    mat = M.Elastic(M.isotropic(100.0, 0.25))

    def f(s):
        an = Analysis(d, mat, axisymmetric=True, constraints=[
            Dirichlet("bottom", comps=1), Dirichlet("left", s, comps=0),
            Dirichlet("top", -0.01 + s, comps=1)])
        an.step(1.0)
        return an.u.data[:, 1].sum()
    assert np.isfinite(jax.grad(f)(0.0))
    with pytest.raises(ValueError, match="u_r = 0 on the axis"):
        jax.grad(f)(0.1)


def test_axisymmetric_dynamic_derivative():
    """jax.jvp of an axisymmetric dynamic run (Newmark, Kelvin-Voigt, a
    load pulse) with respect to the modulus = finite differences: the
    residual of the start and u in the axis check are traced."""
    d = shapes.rectangle(1.0, 1.0, nx=3, ny=3, etype="quad8")
    times = np.linspace(0.0, 0.2, 9)[1:]

    def history(E):
        C = M.isotropic(E, 0.3)
        an = Analysis(d, Material(rho=1.0, solid=M.KelvinVoigt(
                          M.Elastic(C), 0.01 * C)),
                      axisymmetric=True, integrator=Newmark(),
                      loads=[Load("top", [0.0, -1.0],
                                  amplitude=([0.0, 0.1, 0.2], [0, 1, 0]))],
                      constraints=[Dirichlet("right", comps=0),
                                   Dirichlet("bottom")])
        out = []
        for t in times:
            an.step(float(t))
            out.append(an.u.data[:, 1])
        return jnp.stack(out)
    E, h = 100.0, 1e-3
    u, du = jax.jvp(history, (E,), (1.0,))
    fd = (history(E + h) - history(E - h)) / (2 * h)
    assert np.abs(u).max() > 1e-3
    assert allc(du, fd, rtol=1e-5, atol=1e-9)



def test_dynamic_derivative_boundaries_rayleigh():
    """jax.jvp of an axisymmetric dynamic run with absorbing boundaries
    (Lysmer: rho v_p, rho v_s of the modulus) and Rayleigh damping, with
    respect to the modulus (material and boundaries) and to the Rayleigh
    coefficients = finite differences; the coefficients are model data
    (another value: the same structure, no recompilation)."""
    from fempy import Model, absorbing
    d = shapes.rectangle(1.0, 1.0, nx=3, ny=3, etype="quad8")
    times = np.linspace(0.0, 0.2, 9)[1:]

    def history(E, a, b):
        an = Analysis(d, Material(rho=1.0,
                                  solid=M.Elastic(M.isotropic(E, 0.3))),
                      axisymmetric=True, integrator=GeneralizedAlpha(0.8),
                      rayleigh=(a, b),
                      loads=[Load("top", [0.0, -1.0],
                                  amplitude=([0.0, 0.1, 0.2], [0, 1, 0]))],
                      dampers=[absorbing("right", E, 0.3, 1.0),
                               absorbing("bottom", E, 0.3, 1.0)])
        out = []
        for t in times:
            an.step(float(t))
            out.append(an.u.data[:, 1])
        return jnp.stack(out)
    x = (100.0, 0.5, 1e-3)
    u = history(*x)
    assert np.abs(u).max() > 1e-3
    for i, h in enumerate((1e-3, 1e-4, 1e-7)):
        e = [0.0, 0.0, 0.0]
        e[i] = 1.0
        _, du = jax.jvp(history, x, tuple(e))
        xp, xm = list(x), list(x)
        xp[i] += h
        xm[i] -= h
        fd = (history(*xp) - history(*xm)) / (2 * h)
        assert np.abs(fd).max() > 1e-6
        assert allc(du, fd, rtol=1e-5, atol=1e-9 * np.abs(fd).max())
    mat = Material(rho=1.0, solid=M.Elastic(M.isotropic(100.0, 0.3)))
    m1 = Model(d, mat, rayleigh=(0.5, 1e-3))
    m2 = Model(d, mat, rayleigh=(0.7, 2e-3))
    assert m1._s == m2._s and m2.rayleigh == (0.7, 2e-3)
    m3 = Model(d, mat, rayleigh=(0.0, 2e-3))
    assert m3._s != m1._s

def test_kelvin_voigt_results():
    """strain_rate and viscous_stress (quasi-static creep: D : d eps/dt =
    sigma - C : eps), zero in a group without a dashpot; nested
    Kelvin-Voigt wrappers add their viscosities."""
    E, tau, s, dt = 10.0, 0.5, 1.0, 0.1
    C = M.isotropic(E, 0.0)
    d, soft = layered(4)
    cons = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]
    load = [Load("right", [s, 0.0])]
    a = Analysis(d, M.KelvinVoigt(M.Elastic(C), tau * C), constraints=cons,
                 loads=load)
    eps0 = 0.0
    for n in (1, 2, 3):
        a.step(n * dt)
        eps = a.field("strain").data[..., 0, 0]
        assert allc(a.field("viscous_stress").data[..., 0, 0], s - E * eps)
        assert allc(a.field("strain_rate").data[..., 0, 0],
                    (eps - eps0) / dt)
        eps0 = eps
    g = Analysis(d, {"soft": M.KelvinVoigt(M.Elastic(C), tau * C),
                     "hard": M.Elastic(C)}, constraints=cons, loads=load)
    g.step(dt)
    sv = g.field("viscous_stress").data[..., 0, 0]
    assert float(jnp.abs(sv[~soft]).max()) == 0
    assert float(jnp.abs(sv[soft]).max()) > 0
    e = Analysis(d, M.Elastic(C), constraints=cons, loads=load)
    e.step(dt)
    assert float(jnp.abs(e.field("viscous_stress").data).max()) == 0
    nested = Analysis(d, M.KelvinVoigt(M.KelvinVoigt(M.Elastic(C), 0.2 * C),
                                       0.3 * C), constraints=cons, loads=load)
    flat = Analysis(d, M.KelvinVoigt(M.Elastic(C), 0.5 * C),
                    constraints=cons, loads=load)
    for x in (nested, flat):
        x.step(dt)
    assert allc(nested.u.data, flat.u.data, rtol=1e-12)
    assert allc(nested.field("viscous_stress").data,
                flat.field("viscous_stress").data, rtol=1e-12)


def test_maxwell():
    """Maxwell = Burgers without the Kelvin element (creep: backward Euler
    exact for the flow); with D = tau C it converges (first order in dt)
    to the exponential Viscoelastic(0 C, [(C, tau)]) under a held strain;
    KelvinVoigt(C, D) = KelvinVoigt(Elastic(C), D)."""
    S = M.isotropic(1.0, 0.0)
    E, eta, s = 10.0, 5.0, 1.0
    d = shapes.rectangle(1.0, 1.0, nx=2, ny=2, etype="quad4")
    cons = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]
    load = [Load("right", [s, 0.0])]
    a = Analysis(d, M.Maxwell(E * S, eta * S), constraints=cons, loads=load)
    b = Analysis(d, M.Burgers(E * S, eta * S), constraints=cons, loads=load)
    for t in (0.1, 0.3, 1.0):
        a.step(t)
        b.step(t)
        assert allc(a.u.data, b.u.data, rtol=1e-12)
        assert allc(float(a.u.data[d.ngroup("right"), 0].mean()),
                    s / E + t * s / eta)
    assert allc(a.field("viscous_strain").data,
                b.field("viscous_strain").data, rtol=1e-12)
    assert M.Maxwell(S, S).state_names == ("viscous_strain",)
    # relaxation of a held strain: sigma -> E e exp(-t / tau)
    tau, e = eta / E, 1e-3
    eps = jnp.zeros((3, 3)).at[0, 0].set(e)

    def relaxed(dt):
        m = M.Maxwell(E * S, eta * S, dt=dt)
        st = (jnp.zeros((3, 3)),)
        for _ in range(int(round(1.0 / dt))):
            sig, st = m.stress(eps, st)
        return float(sig[0, 0])
    exact = E * e * np.exp(-1.0 / tau)
    e1, e2 = abs(relaxed(0.02) - exact), abs(relaxed(0.01) - exact)
    assert e2 < 0.1 * exact and allc(e1 / e2, 2.0, rtol=0.1)
    ve = M.Viscoelastic(0 * S, [(E * S, tau)], dt=0.01)
    st = (jnp.zeros((3, 3)),) * 2
    sig, st = ve.stress(eps, st)                # ramped over the first step
    for _ in range(99):
        sig, st = ve.stress(eps, st)
    ana = E * e * tau / 0.01 * (1 - np.exp(-0.01 / tau)) * \
        np.exp(-(1.0 - 0.01) / tau)
    assert allc(float(sig[0, 0]), ana, rtol=1e-10)
    assert abs(relaxed(0.01) - ana) < 0.05 * ana
    # KelvinVoigt of a stiffness tensor
    k1 = Analysis(d, M.KelvinVoigt(E * S, 0.5 * S), constraints=cons,
                  loads=load)
    k2 = Analysis(d, M.KelvinVoigt(M.Elastic(E * S), 0.5 * S),
                  constraints=cons, loads=load)
    k1.step(0.1)
    k2.step(0.1)
    assert allc(k1.u.data, k2.u.data, rtol=1e-12)


def _footing(phi=np.radians(20.0), c=1.0, b=1.0):
    """A rigid rough strip footing on weightless soil (plane strain, half
    of it, a coarse mesh of quad8 with reduced integration graded towards
    its edge): (domain, the footing's nodes, its constraints with the
    settlement t, Prandtl's c N_c)."""
    from fempy.elements import element
    Nq = np.exp(np.pi * np.tan(phi)) * np.tan(np.pi / 4 + phi / 2) ** 2
    qu = c * (Nq - 1) / np.tan(phi)
    xf = np.unique(np.r_[0.0, b - b * (np.geomspace(1, 0.08, 4) - 0.08)
                         / 0.92])
    h = xf[-1] - xf[-2]
    steps = h * np.cumsum(1.25 ** np.arange(40))
    x = np.unique(np.r_[xf, b + steps[b + steps < 12.0], 12.0])
    y = np.unique(np.r_[-10.0, -steps[steps < 10.0][::-1], 0.0])
    d = shapes.grid(x, y, etype=element("quad8", reduced=True))
    xy = np.asarray(d.coors)
    foot = np.flatnonzero((np.abs(xy[:, 1]) < 1e-9) & (xy[:, 0] <= b + 1e-9))
    bcs = [Dirichlet("left", comps=0), Dirichlet("right", comps=0),
           Dirichlet("bottom"), Dirichlet(foot, 0.0, comps=0),
           Dirichlet(foot, -1.0, comps=1, amplitude=lambda t: t)]
    return d, foot, bcs, qu


def test_footing_bearing_capacity():
    """A rigid rough strip footing on weightless soil (phi = 20 deg,
    _footing) pressed to its limit by adaptive settlement steps (a
    plateau stop): Prandtl's c N_c within the coarse mesh's error (5 %,
    converging with refinement, see verification/footing.py), Drucker-Prager
    with the plane-strain fit and Mohr-Coulomb yield with its potential
    the same."""
    c, phi, b = 1.0, np.radians(20.0), 1.0
    d, foot, bcs, qu = _footing(phi, c, b)
    C = M.isotropic(1000.0, 0.3)
    limits = []
    for mat in (M.Plastic(C, M.DruckerPrager(c, phi)),
                M.Plastic(C, M.MohrCoulomb(c, phi), M.DruckerPrager(phi=phi))):
        an = Analysis(d, mat, constraints=bcs, tol=1e-6, linesearch=True)
        q = [0.0]

        def plateau(a, t=[0.0]):
            q.append(-float(a.reaction.data[foot, 1].sum()) / b)
            k = (q[-1] - q[-2]) / (float(a.t) - t[-1])
            t.append(float(a.t))
            return k < 1e-2 * q[1] / t[1]
        an.advance(1.0, 0.003, stop=plateau, max_steps=30, record=())
        assert an.failed is None and len(q) < 20
        limits.append(q[-1] / qu)
    assert 1.0 < limits[0] < 1.07
    assert allc(limits[0], limits[1], rtol=1e-2)


def test_footing_implex_collapse():
    """The footing of test_footing_bearing_capacity by IMPL-EX (one
    linear solve a step) with Collapse and its rule: associated, the
    collapse within 1 % of newton's plateau there (1.0522 c N_c);
    psi = 0, where newton fails, collapses too, a little lower (no
    length scale: lower still on finer meshes, see verification/footing.py)."""
    c, phi, b = 1.0, np.radians(20.0), 1.0
    d, foot, bcs, qu = _footing(phi, c, b)
    C = M.isotropic(1000.0, 0.3)
    peaks = []
    for psi in (None, 0.0):
        g = None if psi is None else M.DruckerPrager(phi=psi)
        an = Analysis(d, M.Implex(M.Plastic(C, M.DruckerPrager(c, phi), g)),
                      constraints=bcs)
        col = Collapse()
        an.advance(1.0, 0.003, dt_max=0.05, stop=col, on_failure="stop",
                   max_steps=400, record={
                       "q": lambda a: -float(a.reaction.data[foot, 1].sum())
                       / b / qu})
        assert an.failed is None and col.reason == "collapse"
        assert an.iterations == 1       # (one linear solve a step)
        peaks.append(max(an.results["q"]))
    assert allc(peaks[0], 1.0522, rtol=1e-2)
    assert 0.9 * peaks[0] < peaks[1] < peaks[0]


def _slope(D, H=10.0):
    """The 2:1 slope of Griffiths & Lane (1999, example 1; H = 10) as in
    verification/slope.py: the upper level 2 H, the lower level 1.5 H on a
    foundation down to D H below the crest (D = 1: none), quad8 reduced,
    elements ~ H / 6, three blocks joined; (domain, constraints)."""
    from fempy.elements import element
    q8, L = element("quad8", reduced=True), 4 * H
    unit = lambda k: np.linspace(0.0, 1.0, k + 1)

    def slope(p):
        y = p[:, 1] * H
        return np.c_[2 * y + p[:, 0] * (L - 2 * y), y]
    blocks = [shapes.grid(unit(24), unit(6), etype=q8, map=slope)]
    if D > 1:
        y = np.linspace(-(D - 1) * H, 0.0, round(6 * (D - 1)) + 1)
        blocks += [shapes.grid(L * unit(24), y, etype=q8),
                   shapes.grid(np.linspace(-1.5 * H, 0.0, 10), y, etype=q8)]
    d = shapes.join(*blocks)
    x = np.asarray(d.coors)
    at = lambda k, v: np.flatnonzero(np.abs(x[:, k] - v) < 1e-6 * H)
    return d, [Dirichlet(at(1, x[:, 1].min())),
               Dirichlet(at(0, x[:, 0].min()), comps=0),
               Dirichlet(at(0, x[:, 0].max()), comps=0)]


@pytest.mark.parametrize("D,psi,F", [(1.0, None, 1.4177), (1.0, 0.0, 1.3777),
                                     (1.5, None, 1.3849), (1.5, 0.0, 1.3621)])
def test_slope_strength_reduction(D, psi, F):
    """The factor of safety of a slope (_slope; c = 0.05 gamma H, phi =
    20 deg, gamma = 20) by strength reduction (the law of t: c / F,
    arctan(tan(phi) / F), F = max(1, t)) with IMPL-EX, Collapse stopping
    and stepping, after the weight (Material(rho=), Gravity with an
    amplitude) in 10 steps: associated, newton's (its last converged F)
    within 1 % (D = 1: 1.4062, Griffiths & Lane's 1.4; a foundation
    layer, D = 1.5, lowers it: 1.3852, the mechanism may pass under the
    toe); psi = 0 lower (its F depends on the steps: no length scale; a
    regression value); one linear solve a step."""
    H, rho, g = 10.0, 2.0, 10.0
    c, phi = 0.05 * rho * g * H, np.radians(20.0)
    C = M.isotropic(1e5, 0.3)

    def law(t, c, phi):
        Fr = jnp.maximum(t, 1.0)
        g = None if psi is None else M.DruckerPrager(phi=psi)
        return M.Implex(M.Plastic(C, M.DruckerPrager(
            c / Fr, jnp.arctan(jnp.tan(phi) / Fr)), g))
    d, bcs = _slope(D, H)
    an = Analysis(d, Material(rho=rho, solid=of("t", law, c, phi)),
                  constraints=bcs, tol=1e-6,
                  loads=[Gravity(g, amplitude=lambda t: min(t, 1.0))])
    an.run(np.linspace(0.1, 1.0, 10), record=())
    col = Collapse()
    an.advance(3.0, 0.0025, stop=col, on_failure="stop", max_steps=600,
               record=())
    assert an.failed is None and col.reason == "collapse"
    assert an.iterations <= 1           # (one linear solve a step)
    assert allc(an.t, F, rtol=1e-3)
    if psi is None:
        assert allc(an.t, {1.0: 1.4062, 1.5: 1.3852}[D], rtol=1e-2)
