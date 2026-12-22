"""Compiled steps (fempy._scan): runs of equal steps of a constant
stiffness as one lax.scan equal to the eager steps (Analysis.step), for
each integrator, with material state, prescribed values changing in
time, reactions and the records of fields; eager where they are not for
it (a record that needs t concrete, a failure; the first step while
the tiers are checked, as in these tests by default)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import Analysis, Dirichlet, Load, Material, _scan, shapes
from fempy import materials as M
from fempy.analysis import BDF, GeneralizedAlpha, Newmark, Static
from fempy.application import Application, Output, Parameter, \
    Study

C = M.isotropic(1.0, 0.25)
D = shapes.rectangle(10.0, 1.0, nx=8, ny=2, etype="quad8")


def bar(integrator, mat=None, amp=None, loads=None, **kw):
    """A bar 10 x 1 fixed at the left end, an end load P = 1 (or
    'loads'; amp: a prescribed end displacement amp(t) instead); one
    domain: one structure."""
    d = D
    mat = Material(rho=1.0, solid=mat or M.Elastic(C))
    cons = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]
    loads = [Load("right", [1.0, 0.0])] if loads is None else loads
    if amp is not None:
        cons.append(Dirichlet("right", 0.5, comps=0, amplitude=amp))
        loads = []
    return Analysis(d, mat, integrator=integrator, constraints=cons,
                    loads=loads, **kw)


def spy(monkeypatch):
    """The steps compiled (counted by _scan._run)."""
    seen = []
    run = _scan._run

    def counted(an, plan, times, record, prepared=None):
        out = run(an, plan, times, record, prepared)
        seen.append(len(times))
        return out
    monkeypatch.setattr(_scan, "_run", counted)
    return seen


def both(make, times, record, monkeypatch):
    """(compiled, eager) analyses after run(times, record)."""
    a = make()
    a.run(times, record=record)
    with monkeypatch.context() as m:
        m.setattr(_scan, "_ENABLED", False)
        b = make()
        b.run(times, record=record)
    return a, b


def lead():
    """The eager steps before a compiled run from the start: the first
    while the tiers are checked (the tests' default), else none."""
    import fempy.analysis
    return 1 if fempy.analysis._CHECK_TIERS else 0


def close(x, y, rtol=1e-10, scale=None):
    """Equal to rtol of the largest entry, or of 'scale' (the quantities
    of the bar ~1: round-off zeros, e.g. reactions, to 1e-12)."""
    x, y = np.asarray(x), np.asarray(y)
    assert x.shape == y.shape
    if y.size:
        if scale is None:
            scale = float(np.abs(y).max())
        np.testing.assert_allclose(x, y, rtol=rtol,
                                   atol=rtol * scale + 1e-12)


TIMES = np.arange(1, 13) * 0.25
CASES = {
    "newmark": lambda: bar(Newmark(), rayleigh=(0.05, 0.01)),
    "alpha-kv": lambda: bar(GeneralizedAlpha(0.8),
                            M.KelvinVoigt(M.Elastic(C), 0.05 * C)),
    "alpha-visco": lambda: bar(GeneralizedAlpha(0.6), M.Viscoelastic(
        C, [(2.0 * C, 0.4), (C, 2.0)], dt=1.0)),
    "bdf1-creep": lambda: bar(BDF(1), M.KelvinVoigt(M.Elastic(C), 0.5 * C)),
    "bdf2-visco": lambda: bar(BDF(2), M.Viscoelastic(C, [(C, 0.7)],
                                                     dt=1.0)),
    "static-lift": lambda: bar(Static(), M.Viscoelastic(C, [(C, 0.7)],
                                                        dt=1.0),
                               amp=lambda t: np.sin(t)),
    "alpha-lift": lambda: bar(GeneralizedAlpha(0.8), amp=lambda t: t),
    # (loads of their own amplitudes: the step's vector of the amplitudes)
    "alpha-amplitudes": lambda: bar(
        GeneralizedAlpha(0.8), M.KelvinVoigt(M.Elastic(C), 0.05 * C),
        loads=[Load("right", [1.0, 0.0], amplitude=([0, 1, 4], [0, 1, 0])),
               Load("top", [0.0, -0.2], amplitude=np.cos)]),
    # (the integrator chosen at the first step: Static, BDF(1) if damped)
    "auto-static": lambda: bar(None),
    "auto-bdf1": lambda: bar(None, M.KelvinVoigt(M.Elastic(C), 0.5 * C)),
}


@pytest.mark.parametrize("start", [False, True])
@pytest.mark.parametrize("case", list(CASES))
def test_compiled_equals_eager(case, start, monkeypatch):
    """The steps compiled (one run; the first eager while the tiers are
    checked; start: not checked), the same u, v, a, state, records (u,
    stress: of the state), reactions (Dirichlet's, the static one) as
    eager; the kept factorization freed."""
    import fempy.analysis
    from fempy.solvers import _HOSTS
    if start:
        monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    before = {(id(h), t) for h in _HOSTS
              for t in h.__dict__.get("_kept", ())}
    seen = spy(monkeypatch)
    rec = ["u", "stress", "reaction"]
    a, b = both(CASES[case], TIMES, rec, monkeypatch)
    # (BDF(2): its first step BDF(1), eager)
    eager = 1 if case == "bdf2-visco" else lead()
    assert seen == [len(TIMES) - eager]
    assert type(a.integrator) is type(b.integrator)
    assert a.t == b.t and a.times == b.times
    for x, y in [(a.u, b.u), (a.stress, b.stress), (a.reaction, b.reaction)]:
        close(x.data, y.data)
    # (the rates on the scale of u / dt: zero at a constant static load,
    # round-off of u then, e.g. of the GPU's sums)
    rate = float(np.abs(np.asarray(b.u.data)).max()) / TIMES[0]
    for x, y in [(a.v, b.v), (a.a, b.a)]:
        close(x.data, y.data, scale=rate)
    for x, y in zip(jax.tree_util.tree_leaves(a._states),
                    jax.tree_util.tree_leaves(b._states)):
        close(x, y)
    for n in rec:
        for x, y in zip(a.results[n], b.results[n]):
            close(x.data, y.data)
    for c, e in zip(a.constraints, b.constraints):
        close(c.reaction, e.reaction)
    # the next steps go on from the compiled end (eager and compiled)
    a.step(TIMES[-1] + 0.25)
    b.step(TIMES[-1] + 0.25)
    close(a.u.data, b.u.data)
    assert not {(id(h), t) for h in _HOSTS
                for t in h.__dict__.get("_kept", ())} - before


def test_kept_factorization_freed_of_each_trace(monkeypatch):
    """One structure compiled for two numbers of steps, the cached host
    solvers gone in between (as after those of other structures): each
    trace keeps its factorization in a solver of its own, and each run
    frees it there (the run of the first trace freed in the solver of the
    last one: its factorization stayed)."""
    import fempy.analysis
    from fempy import solvers
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    monkeypatch.setattr(_scan, "_RUNS", {})

    def kept():
        return {(id(h), t) for h in solvers._HOSTS
                for t in h.__dict__.get("_kept", ())}
    seen = spy(monkeypatch)
    before = kept()
    for n in (12, 11, 12, 11):
        CASES["auto-bdf1"]().run(TIMES[:n], record=["u"])
        assert not kept() - before
        monkeypatch.setattr(solvers, "_HOST", {})
    assert seen == [12, 11, 12, 11] and len(_scan._RUNS) == 1


def test_runs_of_equal_steps(monkeypatch):
    """Times of different steps: a compiled run per run of equal steps,
    lone steps eager; the same as eager."""
    seen = spy(monkeypatch)
    times = [0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.05, 1.5, 2.0, 2.5]
    a, b = both(CASES["alpha-visco"], times, ["u"], monkeypatch)
    # (0.2-0.4 (0.1 too unless the tiers are checked), 0.6-1.0,
    # 2.0-2.5; 1.05, 1.5)
    assert seen == [4 - lead(), 3, 2]
    close(a.u.data, b.u.data)
    for x, y in zip(a.results["u"], b.results["u"]):
        close(x.data, y.data)


def test_record_not_traced_eager(monkeypatch):
    """A record that needs t concrete: the run eager (the same records),
    its structure not tried again; a callback: eager."""
    seen = spy(monkeypatch)
    calls = []

    def tip(an):
        calls.append(float(an.t))       # (concrete t only)
        return an.u
    a, b = both(CASES["newmark"], TIMES, {"tip": tip}, monkeypatch)
    assert seen == []
    for x, y in zip(a.results["tip"], b.results["tip"]):
        close(x.data, y.data)
    n = len(_scan._REJECTED)
    calls.clear()
    tried = []
    plan = _scan._plan

    def planned(*args):
        got = plan(*args)
        tried.append(got is not None)
        return got
    monkeypatch.setattr(_scan, "_plan", planned)
    CASES["newmark"]().run(TIMES, record={"tip": tip})
    assert len(_scan._REJECTED) == n and calls == list(TIMES)
    assert not any(tried)               # (not traced again)
    CASES["newmark"]().run(TIMES, callback=lambda an: None)
    assert seen == []


def test_failed_run_eager_from_its_start(monkeypatch):
    """A compiled run that fails (a state not finite) sends the analysis
    back to its start, stepped eagerly: the same results, no step twice."""
    run = _scan._run

    def failing(an, plan, times, record, prepared=None):
        run(an, plan, times, record, prepared)  # (an changed, given back)
        raise _scan._Fallback
    monkeypatch.setattr(_scan, "_run", failing)
    a, b = both(CASES["alpha-visco"], TIMES, ["u"], monkeypatch)
    assert a.times == b.times == list(TIMES)
    close(a.u.data, b.u.data)
    for x, y in zip(a.results["u"], b.results["u"]):
        close(x.data, y.data)


def test_derivatives_through_compiled_run():
    """Forward and reverse derivatives through a compiled run (the kept
    factorization: tangent and adjoint solves) as through eager steps."""
    def tip(E, enabled):
        _scan._ENABLED = enabled
        try:
            Ct = M.isotropic(E, 0.25)
            a = bar(GeneralizedAlpha(0.8), M.Viscoelastic(
                Ct, [(2.0 * Ct, 0.4)], dt=1.0))
            res = a.run(TIMES, record={"x": lambda an: an.u.data[-1, 0]})
            return jnp.stack(res["x"])
        finally:
            _scan._ENABLED = True
    d1 = jax.jvp(lambda E: tip(E, True), (1.0,), (1.0,))[1]
    d0 = jax.jvp(lambda E: tip(E, False), (1.0,), (1.0,))[1]
    close(d1, d0, 1e-8)
    g1 = jax.grad(lambda E: tip(E, True).sum())(1.0)
    g0 = jax.grad(lambda E: tip(E, False).sum())(1.0)
    close(g1, g0, 1e-8)


class Wave(Application):
    """A viscoelastic bar under an end load: the tip per step, its peak."""

    name, version = "wave", "1"
    parameters = [Parameter("E", 1.0, (0.5, 2.0)),
                  Parameter("eta", 0.05, (0.01, 0.1))]
    outputs = [Output("tip", per="step"), Output("peak")]

    def setup(self):
        self.domain = shapes.rectangle(10.0, 1.0, nx=8, ny=3,
                                       etype="quad8")
        self.tip = int(np.asarray(self.domain.ngroup("right"))[0])
        self.times = TIMES

    def build(self, p):
        Ct = M.isotropic(p["E"], 0.25)
        mat = Material(rho=1.0, solid=M.KelvinVoigt(M.Elastic(Ct),
                                                    p["eta"] * Ct))
        return Analysis(self.domain, mat, integrator=GeneralizedAlpha(0.8),
                        constraints=[Dirichlet("left", comps=0),
                                     Dirichlet("bottom", comps=1)],
                        loads=[Load("right", [1.0, 0.0])])

    def record(self, an):
        return {"tip": an.u.data[self.tip, 0]}

    def final(self, an, result):
        return {"peak": jnp.nanmax(result.outputs["tip"])}


class Stretch(Wave):
    """Wave of length L (a geometric parameter: the nodes moved, the
    top load's vector of them) under loads of their own amplitudes."""

    name = "stretch"
    parameters = Wave.parameters + [Parameter("L", 10.0, (8.0, 12.0))]

    def build(self, p):
        x = self.domain.coors
        d = self.domain.replace(coors=x.at[:, 0].multiply(p["L"] / 10.0))
        Ct = M.isotropic(p["E"], 0.25)
        mat = Material(rho=1.0, solid=M.KelvinVoigt(M.Elastic(Ct),
                                                    p["eta"] * Ct))
        return Analysis(
            d, mat, integrator=GeneralizedAlpha(0.8),
            constraints=[Dirichlet("left", comps=0),
                         Dirichlet("bottom", comps=1)],
            loads=[Load("right", [1.0, 0.0], amplitude=([0, 1, 4],
                                                        [0, 1, 0.5])),
                   Load("top", [0.0, -0.05], amplitude=ramp)])


def test_load_table():
    """Model.load_table: the amplitudes and vectors whose sums are
    externals' (the same, in order); no loads: none."""
    an = CASES["alpha-amplitudes"]()
    ts = [0.0, 0.5, 1.7, 3.0]
    A, W = an.model.load_table(ts)
    assert A.shape == (4, 2) and W.shape == (2,) + an.u.shape
    F = an.model.externals(ts)
    np.testing.assert_array_equal(
        sum(A[:, i, None, None] * W[i] for i in range(2)) + 0.0, F)
    np.testing.assert_array_equal(A[:, 1], np.cos(ts))
    A, W = bar(Static(), loads=[]).model.load_table(ts)
    assert A.shape == (4, 0) and W.shape == (0,) + an.u.shape


class WaveCriterion(Wave):
    def failed(self, an):
        return bool(an.u.data[self.tip, 0] > 1e3)


def test_application_run_compiled(monkeypatch):
    """Application.run: the steps compiled (record traced), the outputs
    those of eager steps; with a failure criterion eager; derivatives
    unchanged."""
    seen = spy(monkeypatch)
    app = Wave()
    p = {"E": 1.3, "eta": 0.07}
    r = app.run(p)
    assert r.status == "ok" and seen == [len(TIMES) - lead()]
    with monkeypatch.context() as m:
        m.setattr(_scan, "_ENABLED", False)
        e = app.run(p)
    for n in ("tip", "peak"):
        close(r.outputs[n], e.outputs[n])
    r2 = app.run({"E": 0.8, "eta": 0.03})       # (the run compiled once)
    assert len(seen) == 2 and not np.allclose(r2.outputs["tip"],
                                              r.outputs["tip"])
    seen.clear()
    c = WaveCriterion().run(p)
    assert seen == [] and c.status == "ok"
    close(c.outputs["tip"], e.outputs["tip"])


def visco(E, **kw):
    """The bar of a viscoelastic law of modulus E (one structure for
    all E)."""
    Ct = M.isotropic(E, 0.25)
    return bar(GeneralizedAlpha(0.6), M.Viscoelastic(
        Ct, [(2.0 * Ct, 0.4), (Ct, 2.0)], dt=1.0), **kw)


def tip_record(an):
    return {"u": an.u.data, "tip": an.u.data[-1, 0]}


def batched(monkeypatch):
    """The sizes of the batches run (counted by _scan._run_batch)."""
    seen = []
    run = _scan._run_batch

    def counted(analyses, group, adef, record):
        seen.append(len(group))
        return run(analyses, group, adef, record)
    monkeypatch.setattr(_scan, "_run_batch", counted)
    return seen


def twinned(monkeypatch):
    """The sizes of the batches planned by twins (counted by
    _scan._run_twins: None where the preparation did not trace)."""
    seen = []
    run = _scan._run_twins

    def counted(analyses, plain, group, record):
        got = run(analyses, plain, group, record)
        seen.append(len(group) if got[0] is not None else None)
        return got
    monkeypatch.setattr(_scan, "_run_twins", counted)
    return seen


def grouped(monkeypatch):
    """The sizes of the batches run, either way: by _run_batch, or planned
    by twins (_run_twins; the first steps compiled too, as without
    analysis._CHECK_TIERS, which keeps them eager). A group of one is not
    a batch (as by single(), not _run_batch)."""
    seen = []
    run, twins = _scan._run_batch, _scan._run_twins

    def counted(analyses, group, adef, record):
        seen.append(len(group))
        return run(analyses, group, adef, record)

    def counted_twins(analyses, plain, group, record):
        got = twins(analyses, plain, group, record)
        if got[0] is not None and len(group) > 1:   # (None: run again)
            seen.append(len(group))
        return got
    monkeypatch.setattr(_scan, "_run_batch", counted)
    monkeypatch.setattr(_scan, "_run_twins", counted_twins)
    return seen


def eager_records(make, times):
    """(records, analysis) of the eager steps."""
    an = make()
    with pytest.MonkeyPatch.context() as m:
        m.setattr(_scan, "_ENABLED", False)
        recs = list(_scan.iterate(an, times, tip_record, tip_record))
    return recs, an


@pytest.mark.parametrize("start", [False, True])
def test_batch_equals_eager(start, monkeypatch):
    """_scan.batch: the members of one structure one jit(vmap) run (the
    first step too unless the tiers are checked), one of another
    structure alone; each member's records and end (u, v, a, state,
    reactions) those of its eager steps; the times not stacked; the
    kept factorizations freed."""
    import fempy.analysis
    from fempy.solvers import _HOSTS
    if start:
        monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    before = {(id(h), t) for h in _HOSTS
              for t in h.__dict__.get("_kept", ())}
    makes = [lambda: visco(0.8), lambda: visco(1.0), CASES["static-lift"],
             lambda: visco(1.3)]
    sizes, singles = batched(monkeypatch), spy(monkeypatch)
    ans = [mk() for mk in makes]
    its = _scan.batch(ans, TIMES, tip_record, tip_record)
    got = [list(it) for it in its]
    assert sizes == [3] and singles == [len(TIMES) - lead()]
    k = [k for k in _scan._RUNS if k[1] is not None][-1]
    assert None in k[1][0] and 0 in k[1][0]     # (shared, stacked)
    for mk, an, recs in zip(makes, ans, got):
        ref, b = eager_records(mk, TIMES)
        assert len(recs) == len(TIMES) and an.t == b.t
        for x, y in zip(recs, ref):
            close(x["u"], y["u"])
            close(x["tip"], y["tip"])
        for x, y in [(an.u, b.u), (an.v, b.v), (an.a, b.a)]:
            close(x.data, y.data)
        for x, y in zip(jax.tree_util.tree_leaves(an._states),
                        jax.tree_util.tree_leaves(b._states)):
            close(x, y)
        for c, e in zip(an.constraints, b.constraints):
            close(c.reaction, e.reaction)
        an.step(TIMES[-1] + 0.25)       # (on from the batch's end)
        b.step(TIMES[-1] + 0.25)
        close(an.u.data, b.u.data)
    assert not {(id(h), t) for h in _HOSTS
                for t in h.__dict__.get("_kept", ())} - before


def field_record(an):
    return {"u": an.u, "tip": an.u.data[-1, 0]}


def test_records_alike_in_all_steps(monkeypatch):
    """The leaves of a record not traced in the steps (the domain of a
    field) not stacked by the run: of one run, each step's record holds
    the domain's own arrays; of a batch, NumPy ones, broadcast in the
    records stacked by take(); the values those of the eager steps."""
    import fempy.analysis
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    an = visco(0.8)
    own = jax.tree_util.tree_leaves(an.domain)
    seen = spy(monkeypatch)
    recs = list(_scan.iterate(an, TIMES, field_record, field_record))
    assert seen == [len(TIMES)]
    ref, _ = eager_records(lambda: visco(0.8), TIMES)
    for x, y in zip(recs, ref):
        assert all(p is q for p, q in
                   zip(jax.tree_util.tree_leaves(x["u"].domain), own))
        close(x["u"].data, y["u"])
        close(x["tip"], y["tip"])
    sizes = batched(monkeypatch)
    ans = [visco(E) for E in (0.8, 1.3)]
    its = _scan.batch(ans, TIMES, field_record, field_record)
    assert sizes == [2]
    stacked, n = its[0].take()
    assert n == len(TIMES) and its[0].take() is None
    for x, y in zip(jax.tree_util.tree_leaves(stacked["u"].domain), own):
        assert isinstance(x, np.ndarray) and x.shape == (n,) + y.shape
        close(x[-1], y)
    close(stacked["u"].data, np.stack([r["u"] for r in ref]))
    ref, _ = eager_records(lambda: visco(1.3), TIMES)
    for x, y in zip(its[1], ref):
        assert all(isinstance(p, (np.ndarray, np.generic))
                   for p in jax.tree_util.tree_leaves(x))
        close(x["u"].data, y["u"])
        close(x["tip"], y["tip"])


def test_batch_fallback_and_errors(monkeypatch):
    """A member whose batched run is not finite: back to its start,
    stepped eagerly (the others kept); a member whose step fails: its
    iterator raises there, the others unaffected; no key: all eager."""
    runner = _scan._runner

    def patched(an, plan, record, static, batch=None):
        fn, layout = runner(an, plan, record, static, batch)
        if batch is None:
            return fn, layout

        def second_not_finite(*args):
            end, (recs, ok), rv, token = fn(*args)
            return end, (recs, ok.at[1].set(False)), rv, token
        return second_not_finite, layout
    monkeypatch.setattr(_scan, "_runner", patched)
    sizes = batched(monkeypatch)
    def boom(x):
        raise ValueError("boom")
    failing = visco(1.0)
    failing.model.constraints[0].value = boom
    Es = [0.8, 1.0, 1.3]
    ans = [visco(E) for E in Es] + [failing]
    its = _scan.batch(ans, TIMES, tip_record, tip_record)
    with pytest.raises(ValueError, match="boom"):
        next(its[3])
    assert sizes == [3]
    for E, an, it in zip(Es, ans, its):
        recs = list(it)
        ref, b = eager_records(lambda: visco(E), TIMES)
        assert len(recs) == len(TIMES)
        for x, y in zip(recs, ref):
            close(x["tip"], y["tip"])
        close(an.u.data, b.u.data)
    ans = [visco(E) for E in Es]
    sizes.clear()
    for E, it in zip(Es, _scan.batch(ans, TIMES, tip_record, None)):
        ref, _ = eager_records(lambda: visco(E), TIMES)
        for x, y in zip(it, ref):
            close(x["tip"], y["tip"])
    assert sizes == []


@pytest.mark.parametrize("precond", ["jacobi", "amg"])
def test_batch_iterative_solver_eager(precond, monkeypatch):
    """An iterative solver (CG on the device) keeps no factorization:
    the members are neither compiled nor batched, each stepped eagerly,
    its records and end those of its run alone."""
    from fempy.solvers import CG
    if precond == "amg":
        pytest.importorskip("pyamg")
    sizes, singles = batched(monkeypatch), spy(monkeypatch)
    Es = [0.8, 1.3]

    def make(E):
        return visco(E, solver=CG(symmetric=True, precond=precond))
    ans = [make(E) for E in Es]
    got = [list(it) for it in _scan.batch(ans, TIMES, tip_record,
                                          tip_record)]
    assert sizes == [] and singles == []
    for E, an, recs in zip(Es, ans, got):
        b = make(E)
        b.run(TIMES)
        assert len(recs) == len(TIMES) and an.t == b.t
        close(recs[-1]["u"], b.u.data, rtol=1e-8)
        close(an.u.data, b.u.data, rtol=1e-8)
        ref, _ = eager_records(lambda: visco(E), TIMES)    # (a direct one)
        close(recs[-1]["tip"], ref[-1]["tip"], rtol=1e-7)


class WaveBuild(Wave):
    """Wave whose build fails for E > 1.9."""

    def build(self, p):
        if p["E"] > 1.9:
            raise RuntimeError("no build")
        return super().build(p)


POINTS = [{"E": 1.3, "eta": 0.07}, {"E": 0.8, "eta": 0.03},
          {"E": 1.95, "eta": 0.05}, {"E": 1.1}]


def same_results(a, b):
    assert a.status == b.status and a.params == b.params
    np.testing.assert_array_equal(a.times, b.times)
    for n in b.outputs:
        close(a.outputs[n], b.outputs[n])


def test_application_run_batch(monkeypatch):
    """Application.run_batch: the points of one structure one batch, a
    build error that point's Result; each Result as run's; with a
    failure criterion run() of each."""
    sizes = grouped(monkeypatch)
    app = WaveBuild()
    got = app.run_batch(POINTS)
    assert sizes == [3]
    assert [r.status for r in got] == ["ok", "ok", "error", "ok"]
    assert "no build" in got[2].message
    for r, p in zip(got, POINTS):
        same_results(r, app.run(p))
        assert r.wall > 0
    sizes.clear()
    crit = WaveCriterion()
    for r, p in zip(crit.run_batch(POINTS[:2]), POINTS[:2]):
        same_results(r, crit.run(p))
    assert sizes == []
    assert app.run_batch([]) == []


def test_run_batch_by_twins(monkeypatch):
    """Application.run_batch, compiled steps from the start (the first
    step not checked eagerly): each member its own twin, planned without
    Newmark's initial acceleration, the group's start prepared in one
    compiled call; each Result as run's."""
    import fempy.analysis
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    sizes, twins = batched(monkeypatch), twinned(monkeypatch)
    app = WaveBuild()
    got = app.run_batch(POINTS)
    assert (twins, sizes) == ([3], [])
    assert [r.status for r in got] == ["ok", "ok", "error", "ok"]
    for r, p in zip(got, POINTS):
        same_results(r, app.run(p))


# (CI runners: one physical core, the workers share it)
share = pytest.mark.filterwarnings("ignore:Study.run.*share:UserWarning")


@share
def test_study_run_batch(tmp_path, monkeypatch):
    """Study.run(batch=B): B points at a time, stored as run's (the same
    arrays, resumed alike); by workers too, a batch a task."""
    sizes = grouped(monkeypatch)
    one = Study(Wave(), tmp_path / "one", free=["E", "eta"])
    two = Study(Wave(), tmp_path / "two", free=["E", "eta"])
    pts = one.sample(5, plan="lhs", seed=2)
    two.add(pts)
    res = two.run(batch=3)
    assert sizes == [3, 2] and [r.status for r in res] == ["ok"] * 5
    assert two.pending() == [] and two.run(batch=3) == []
    one.run()
    for out in ("tip", "peak"):
        X1, Y1 = one.arrays(out)
        X2, Y2 = two.arrays(out)
        close(X2, X1)
        close(Y2, Y1)
    w = Study(Wave(), tmp_path / "w", free=["E", "eta"])
    w.add(pts)
    res = w.run(batch=2, workers=2)
    assert [r.params for r in res] == [w.params(p) for p in pts]
    assert [r.status for r in res] == ["ok"] * 5 and w.pending() == []
    for out in ("tip", "peak"):
        X1, Y1 = one.arrays(out)
        X2, Y2 = w.arrays(out)
        close(X2, X1)
        close(Y2, Y1)
    with pytest.raises(ValueError, match="batch"):
        two.run(batch=0)


class WaveFail(Wave):
    """Wave whose build fails for E > 1.9, whose steps do not converge
    for E < 0.6 (a ConvergenceError of its constraint)."""

    def build(self, p):
        from fempy.solvers import ConvergenceError
        if p["E"] > 1.9:
            raise RuntimeError("no build")
        an = super().build(p)
        if p["E"] < 0.6:
            def stuck(x):
                raise ConvergenceError("stuck")
            an.model.constraints[0].value = stuck
        return an


JPOINTS = POINTS + [{"E": 0.55, "eta": 0.04}]


@pytest.mark.parametrize("mode", ["forward", "reverse"])
@pytest.mark.parametrize("output,at", [("peak", -1), ("tip", -1),
                                       ("tip", [2, 5]), ("tip", 4)])
def test_jacobian_batch(mode, output, at, monkeypatch):
    """Application.jacobian_batch: the points of one structure one
    traced batch, each Jacobian as jacobian()'s; a build error 'error',
    a run that does not converge 'failed', the others on; the Result
    of a whole run from the same pass as run()'s, none otherwise."""
    import fempy.analysis
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    sizes, twins = batched(monkeypatch), twinned(monkeypatch)
    app = WaveFail()
    got = app.jacobian_batch(output, JPOINTS, wrt=["E", "eta"], at=at,
                             mode=mode)
    # (the run up to the last step needed, compiled steps from the
    # start: planned by twins)
    assert (twins, sizes) == ([3], [])
    whole = output == "peak" or at == -1
    assert [r and r.status for _, _, r in got] == \
        ["ok", "ok", "error", "ok", "failed"] if whole else \
        [None, None, "error", None, "failed"]
    assert "no build" in got[2][2].message
    assert "stuck" in got[4][2].message and got[4][0] is None
    for (v, d, r), p in zip(got, JPOINTS):
        if v is None:
            continue
        v1, d1 = app.jacobian(output, ["E", "eta"], at, p, mode=mode)
        close(v, v1)
        assert set(d) == {"E", "eta"}
        for n in d1:
            close(d[n], d1[n], 1e-8)
        if r is not None:
            same_results(r, app.run(p))
    assert app.jacobian_batch(output, [], at=at) == []


def test_jacobian_batch_criterion(monkeypatch):
    """With a failure criterion: each point checked by a plain run
    first, one that meets it 'failed' (not in the batch)."""
    sizes = grouped(monkeypatch)
    app = WaveCriterion()
    pts = [{"E": 1.3, "eta": 0.07}, {"E": 0.8, "eta": 0.03},
           {"E": 1.1}]
    got = app.jacobian_batch("tip", pts, wrt=["E"])
    assert sizes == [3]
    for (v, d, r), p in zip(got, pts):
        v1, d1 = app.jacobian("tip", ["E"], -1, p)
        close(v, v1)
        close(d["E"], d1["E"], 1e-8)
    monkeypatch.setattr(WaveCriterion, "failed",
                        lambda self, an: bool(an.u.data[self.tip, 0] > 0.2))
    sizes.clear()
    got = app.jacobian_batch("tip", pts, wrt=["E"])
    assert all(v is None and r.status == "failed" and "criterion" in
               r.message for v, _, r in got) and sizes == []


@share
def test_study_jacobians_batch(tmp_path, monkeypatch):
    """Study.jacobians(batch=B): B points at a time, stored as the
    Jacobians one at a time (the same arrays, resumed alike), the whole
    runs of the same pass stored too (Study.run then has none to do);
    by workers too, a batch a task."""
    sizes = grouped(monkeypatch)
    one = Study(WaveFail(), tmp_path / "one", free=["E", "eta"])
    two = Study(WaveFail(), tmp_path / "two", free=["E", "eta"])
    pts = [{"E": 1.3, "eta": 0.07}, {"E": 0.8, "eta": 0.03},
           {"E": 1.1, "eta": 0.05}, {"E": 1.7, "eta": 0.02},
           {"E": 0.55, "eta": 0.05}]
    one.add(pts)
    two.add(pts)
    es = two.jacobians("peak", batch=3)
    assert sizes == [3] and [e["status"] for e in es] == \
        ["ok"] * 4 + ["failed"]
    assert two.jacobians("peak", batch=3) == []
    assert len(two.pending()) == 1          # (the failed one's run)
    sizes.clear()
    two.run()
    one.jacobians("peak")
    X1, Y1, J1 = one.jacobian_arrays("peak")
    X2, Y2, J2 = two.jacobian_arrays("peak")
    assert len(X1) == 4
    close(X2, X1)
    close(Y2, Y1)
    close(J2, J1, 1e-8)
    one.run()
    for out in ("tip", "peak"):
        X1, Y1 = one.arrays(out)
        X2, Y2 = two.arrays(out)
        close(X2, X1)
        close(Y2, Y1)
    w = Study(WaveFail(), tmp_path / "w", free=["E", "eta"])
    w.add(pts)
    es = w.jacobians("peak", batch=3, workers=2)
    assert [e["key"] for e in es] == [w.key(p) for p in pts]
    assert [e["status"] for e in es] == ["ok"] * 4 + ["failed"]
    assert len(w.pending()) == 1            # (the runs of the pass stored)
    for a, b in zip(two.jacobian_arrays("peak"), w.jacobian_arrays("peak")):
        close(b, a, 1e-8)


def ramp(t):
    return t


class Pull(Application):
    """A viscoelastic bar pulled at its end to d * t (prescribed) under
    generalized-alpha: the displacement at its middle per step, its
    peak; d and E parameters (the prescribed values traced)."""

    name, version = "pull", "1"
    parameters = [Parameter("E", 1.0, (0.5, 2.0)),
                  Parameter("d", 0.5, (0.1, 1.0))]
    outputs = [Output("force", per="step"), Output("peak")]

    def setup(self):
        self.times = TIMES
        x = np.asarray(D.coors)
        self.mid = int(np.argmin(np.abs(x[:, 0] - 5.0) + x[:, 1]))

    def build(self, p):
        Ct = M.isotropic(p["E"], 0.25)
        mat = Material(rho=1.0, solid=M.Viscoelastic(Ct, [(Ct, 0.7)],
                                                     dt=1.0))
        return Analysis(D, mat, integrator=GeneralizedAlpha(0.8),
                        constraints=[Dirichlet("left", comps=0),
                                     Dirichlet("bottom", comps=1),
                                     Dirichlet("right", p["d"], comps=0,
                                               amplitude=ramp)])

    def record(self, an):
        return {"force": an.u.data[self.mid, 0]}

    def final(self, an, result):
        return {"peak": jnp.nanmax(result.outputs["force"])}


@pytest.mark.parametrize("mode", ["forward", "reverse"])
@pytest.mark.parametrize("app,out,wrt", [(Wave, "tip", ["E", "eta"]),
                                         (Pull, "force", ["E", "d"]),
                                         (Stretch, "tip", ["E", "L"])])
def test_twin_equals_traced_setup(app, out, wrt, mode, monkeypatch):
    """The compiled steps planned and prepared by a twin at the plain
    values (the arguments by one jit(vmap) of the preparation from the
    traced model: the Newmark start, the prescribed values traced), as
    the traced setup of each member: values, derivatives, runs; with a
    geometric parameter (the loads' vectors traced)."""
    import fempy.analysis
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    a = app()
    pts = [{"E": 1.3, wrt[1]: 0.07}, {"E": 0.8, wrt[1]: 0.03},
           {"E": 1.1}]                  # (each its own values)
    if app is Pull:
        pts = [{"E": 1.3, "d": 0.3}, {"E": 0.8, "d": 0.7}, {"E": 1.1}]
    if app is Stretch:
        pts = [{"E": 1.3, "L": 9.0}, {"E": 0.8, "L": 11.5}, {"E": 1.1}]
    twins = twinned(monkeypatch)
    from fempy.solvers import _HOSTS

    def kept():
        return {(id(h), t) for h in _HOSTS
                for t in h.__dict__.get("_kept", ())}
    before = kept()
    got = a.jacobian_batch("peak", pts, wrt, mode=mode)
    one = [a.jacobian(out, wrt, -1, p, mode=mode) for p in pts]
    assert twins == [3, 1, 1, 1]
    assert not kept() - before          # (freed once computed)
    with monkeypatch.context() as m:
        m.setattr(_scan, "_twin_plan", lambda *args: None)
        ref = a.jacobian_batch("peak", pts, wrt, mode=mode)
        ref1 = [a.jacobian(out, wrt, -1, p, mode=mode) for p in pts]
    assert twins == [3, 1, 1, 1]
    for (v, d, r), (v0, d0, r0), (w, e), (w0, e0) in zip(got, ref, one,
                                                         ref1):
        close(v, v0)
        close(w, w0)
        for n in wrt:
            close(d[n], d0[n], 1e-8)
            close(e[n], e0[n], 1e-8)
        same_results(r, r0)
        same_results(r, a.run(r.params))


def test_twin_not_traced(monkeypatch):
    """A preparation that does not trace: the structure not tried
    again by twins, the members set up traced (the same results)."""
    import fempy.analysis
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    a = Wave()
    pts = [{"E": 1.3}, {"E": 0.8}]
    ref = a.jacobian_batch("peak", pts, ["E"])
    monkeypatch.setattr(_scan, "_NO_TWIN", set())
    monkeypatch.setattr(_scan, "_PREP", {})

    def broken(*args):
        raise jax.errors.ConcretizationTypeError(jnp.zeros(()), "test")
    monkeypatch.setattr(_scan, "_preparer", broken)
    twins, sizes = twinned(monkeypatch), batched(monkeypatch)
    got = a.jacobian_batch("peak", pts, ["E"])
    assert twins == [None] and sizes == [2] and len(_scan._NO_TWIN) == 1
    got2 = a.jacobian_batch("peak", pts, ["E"])
    assert twins == [None] and sizes == [2, 2]
    for (v, d, _), (v1, d1, _), (v0, d0, _) in zip(got, got2, ref):
        close(v, v0)
        close(v1, v0)
        close(d["E"], d0["E"], 1e-8)
        close(d1["E"], d0["E"], 1e-8)


def test_damped_from_structure():
    """Model._damped (the plan's damping, nothing assembled) is
    damping() is not None: dashpots, Rayleigh, capacity, none."""
    from fempy import Heat
    models = [CASES[c]().model for c in CASES] + [
        Wave().build(Wave().values()).model,
        Pull().build(Pull().values()).model,
        Heat(D, Material(rho=1.0, c=1.0, heat=M.Fourier(2.0))),
        Heat(D, M.Fourier(2.0)), bar(Static(), rayleigh=(0.0, 0.0)).model]
    got = [m._damped for m in models]
    assert got == [m.damping() is not None for m in models]
    assert True in got and False in got


def test_pullbacks_chunked(monkeypatch):
    """Reverse mode: the pullbacks batched, in chunks of at most
    _PULLS cotangents x points: the same Jacobians in small chunks."""
    import fempy.application
    a, pts = Wave(), [{"E": 1.3}, {"E": 0.8}]
    ref = a.jacobian_batch("tip", pts, ["E"], at=[2, 5, 7],
                           mode="reverse")
    one = a.jacobian("tip", ["E"], [2, 5, 7], pts[0], mode="reverse")
    monkeypatch.setattr(fempy.application, "_PULLS", 2)
    got = a.jacobian_batch("tip", pts, ["E"], at=[2, 5, 7],
                           mode="reverse")
    one2 = a.jacobian("tip", ["E"], [2, 5, 7], pts[0], mode="reverse")
    for (v, d, _), (v0, d0, _) in zip(got, ref):
        close(v, v0)
        close(d["E"], d0["E"], 1e-12)
    close(one2[1]["E"], one[1]["E"], 1e-12)
    close(got[0][1]["E"], one[1]["E"], 1e-8)


@pytest.mark.parametrize("case", ["static-lift", "alpha-lift", "bdf1-lift"])
def test_constraint_reaction_recorded(case, monkeypatch):
    """The reaction that a Dirichlet constraint holds, recorded in
    compiled steps: that of each step, as the eager ones' (it was the one
    before the compiled steps at all of them, or None); the constraint at
    the end holds the last one, plain."""
    make = CASES.get(case, lambda: bar(BDF(1), M.KelvinVoigt(
        M.Elastic(C), 0.5 * C), amp=lambda t: t))
    seen = spy(monkeypatch)
    got = []
    for compiled in (True, False):
        with monkeypatch.context() as m:
            m.setattr(_scan, "_ENABLED", compiled)
            a = make()
            pull = a.constraints[2]
            a.run([0.1] + TIMES, record={
                "held": lambda _: pull.reaction.sum(),
                "own": lambda an: an.constraints[2].reaction})
        got.append(a.results)
        assert type(pull.reaction) is np.ndarray
        close(pull.reaction, a.results["own"][-1])
    assert seen and max(seen) >= len(TIMES) - 1
    for n in ("held", "own"):
        for x, y in zip(got[0][n], got[1][n]):
            close(x, y, rtol=1e-9)
    f = np.array([float(x) for x in got[0]["held"]])
    assert np.abs(np.diff(f)).min() > 1e-6          # (it changes)


class Held(Wave):
    """Wave's bar pulled at its end: the force from the constraint that
    prescribes it, and from the analysis."""

    name = "held"
    outputs = [Output("held", per="step"), Output("force", per="step")]

    def build(self, p):
        return Analysis(D, M.Elastic(p["E"] * C), constraints=[
            Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
            Dirichlet("right", 0.5, comps=0, amplitude=ramp)])

    def record(self, an):
        return {"held": an.constraints[2].reaction.sum(),
                "force": an.reaction["right"][:, 0].sum()}

    def final(self, an, result):
        return {}


def test_constraint_reaction_of_an_application():
    """The same in an Application: the runs, alone and in a batch, and
    the derivatives in both modes."""
    app = Held()
    pts = [{"E": 1.3}, {"E": 0.8}]
    runs = [app.run(p) for p in pts] + app.run_batch(pts)
    for r in runs:
        assert r.status == "ok", r.message
        close(r.outputs["held"], r.outputs["force"])
    for mode in ("forward", "reverse"):
        v, d = app.jacobian("held", at=None, params=pts[0], mode=mode)
        close(v, runs[0].outputs["held"], rtol=1e-9)
        close(d["E"], v / 1.3, rtol=1e-9)           # (linear in E)
    for (v, d, _), r, p in zip(app.jacobian_batch("held", pts, at=None),
                               runs, pts):
        close(v, r.outputs["held"], rtol=1e-9)
        close(d["E"], v / p["E"], rtol=1e-9)
