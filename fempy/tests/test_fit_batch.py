"""
Application.fit_batch: many fits at once, their evaluations as one
jacobian_batch: the fits of fit, the problems' own data, starts and fixed
values; a failing problem kept to itself (bad data, runs that do not
converge); the batches padded (to powers of 2 or the number of threads),
the copies without check runs; the points in the problems' order; the
errors (of the common arguments: before any fit).
"""

import numpy as np
import pytest

from fempy.application import _NotConverged
from fempy.tests.test_application import Hot, Rod, Stuck

FREE = ["k0", "k1"]
SIGMA = np.array([0.5, 1.0, 2.0])


def problems(app, n, seed=0):
    """n problems: (own arguments of fit, the true values)."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        true = {"k0": float(rng.uniform(0.7, 1.8)),
                "k1": float(np.exp(rng.uniform(np.log(2e-3),
                                               np.log(5e-2))))}
        data = np.asarray(app.run(true).outputs["flow"], dtype=float)
        out.append(({"data": data, "x0": {"k0": 1.0, "k1": 0.01}}, true))
    return out


def recorded(app, monkeypatch, checks=None, points=None):
    """The sizes of the app's batches (_jacobian_batch calls); checks,
    points: lists to get their checks and points."""
    sizes = []
    orig = app._jacobian_batch

    def rec(output, wrt, at, ps, mode, c=None):
        sizes.append(len(ps))
        if checks is not None:
            checks.append(c)
        if points is not None:
            points.append(list(ps))
        return orig(output, wrt, at, ps, mode, c)
    monkeypatch.setattr(app, "_jacobian_batch", rec)
    return sizes


def test_fit_batch_equals_fit():
    """Each problem's fit as fit's (the same evaluations, the parameters
    and Jacobian to round-off), the true values recovered; a problem's own
    fixed values (params) and the common sigma."""
    app = Rod()
    probs = problems(app, 5)
    fits = app.fit_batch("flow", [p for p, _ in probs], FREE, batch=3,
                         sigma=SIGMA)
    for f, (p, true) in zip(fits, probs):
        g = app.fit("flow", p["data"], FREE, sigma=SIGMA, x0=p["x0"])
        assert f.success and f.evaluations == g.evaluations
        for n in FREE:
            np.testing.assert_allclose(f.x[n], g.x[n], rtol=1e-9)
            np.testing.assert_allclose(f.x[n], true[n], rtol=1e-7)
        np.testing.assert_allclose(f.J, g.J, rtol=1e-9)
    one = app.fit_batch("flow", [{"data": p["data"],
                                  "params": {"k0": t["k0"]}}
                                 for p, t in probs[:3]], ["k1"], batch=2)
    for f, (_, t) in zip(one, probs[:3]):
        assert f.free == ["k1"] and f.params["k0"] == t["k0"]
        np.testing.assert_allclose(f.x["k1"], t["k1"], rtol=1e-7)


def test_fit_batch_failures_and_padding(monkeypatch):
    """A problem of data of another shape: its ValueError, the others
    fitted; the batches padded to powers of 2 (at most the threads, 4)
    while fewer fit, not with pad=False; one problem: one thread, batches
    of one."""
    app = Rod()
    sizes = recorded(app, monkeypatch)
    probs = [p for p, _ in problems(app, 6)]
    probs.insert(1, {"data": probs[0]["data"][:2]})
    fits = app.fit_batch("flow", probs, FREE, batch=4)
    assert isinstance(fits[1], ValueError) and "shape" in str(fits[1])
    assert all(f.success for i, f in enumerate(fits) if i != 1)
    assert 4 in sizes and set(sizes) <= {1, 2, 4}
    sizes.clear()
    app.fit_batch("flow", probs, FREE, batch=4, pad=False)
    assert max(sizes) == 4
    sizes.clear()
    fits = app.fit_batch("flow", probs, FREE, batch=4, pad="full")
    assert all(f.success for i, f in enumerate(fits) if i != 1)
    assert set(sizes) == {4}
    sizes.clear()
    assert app.fit_batch("flow", probs[:1], FREE, batch=4)[0].success
    assert set(sizes) == {1}


def test_fit_batch_points_in_problems_order(monkeypatch):
    """Each batch's points in the order of the problems (each problem its
    own fixed k0: the points' problems), whatever the threads' order; the
    padding copies of the first; the same fits run to run (to round-off:
    the batches' sizes follow the threads, XLA's batched kernels round by
    size)."""
    app = Rod()
    probs = problems(app, 6)
    own = [{"data": p["data"], "params": {"k0": t["k0"]}}
           for p, t in probs]
    k0 = [t["k0"] for _, t in probs]
    checks, points = [], []
    recorded(app, monkeypatch, checks, points)
    fits = app.fit_batch("flow", own, ["k1"], batch=4)
    assert all(f.success for f in fits)
    assert any(len(ps) > 1 for ps in points)
    for ps, c in zip(points, checks):
        idx = [k0.index(p["k0"]) for p in ps]
        n = sum(c)
        assert idx[:n] == sorted(idx[:n])       # (the problems' order)
        assert idx[n:] == [idx[0]] * (len(ps) - n)  # (the copies)
    again = app.fit_batch("flow", own, ["k1"], batch=4)
    for f, g in zip(fits, again):
        assert f.evaluations == g.evaluations and f.x.keys() == g.x.keys()
        for n in f.x:
            np.testing.assert_allclose(f.x[n], g.x[n], rtol=1e-12)


def test_fit_batch_padding_without_check_runs(monkeypatch):
    """An application with a failure criterion: a check run per point of
    a fit, none for the padding copies (4 fits, one of data of another
    shape ends at its first evaluation: the other 3 padded to 4; the
    first two steps: failing from k0 ~ 1.9)."""
    app = Hot()
    data = [np.asarray(Rod().run({"k0": k0, "k1": 0.01}).outputs["flow"])
            [:2] for k0 in (0.6, 0.7, 0.8)]
    probs = [{"data": d} for d in data] + [{"data": data[0][:1]}]
    checks, runs = [], [0]
    sizes = recorded(app, monkeypatch, checks)
    orig = app._check_run

    def counted(p, last):
        runs[0] += 1
        return orig(p, last)
    monkeypatch.setattr(app, "_check_run", counted)
    fits = app.fit_batch("flow", probs, FREE, batch=4, at=[0, 1])
    assert isinstance(fits[3], ValueError) and "shape" in str(fits[3])
    assert all(f.success for f in fits[:3])
    assert set(sizes) <= {1, 2, 4} and checks[0] == [True] * 4
    assert checks[1] == [True] * 3 + [False]    # (3 fits padded)
    for c in checks:                    # (the points, then the copies)
        assert c == sorted(c, reverse=True)
    assert runs[0] == sum(sum(c) for c in checks)
    assert runs[0] == sum(f.evaluations for f in fits[:3]) + 1


def test_fit_batch_runs_not_converging():
    """Runs that do not converge: each problem's error (as fit's, a
    ValueError), no hang."""
    app = Stuck()
    data = np.asarray(Rod().run({"k0": 1.2, "k1": 0.02}).outputs["flow"])
    fits = app.fit_batch("flow", [{"data": data}] * 3, FREE, batch=2)
    assert len(fits) == 3
    assert all(isinstance(f, _NotConverged) for f in fits)


def test_fit_batch_errors():
    app = Rod()
    data = np.zeros(3)
    with pytest.raises(ValueError, match="own arguments"):
        app.fit_batch("flow", [{"data": data, "free": ["k0"]}], FREE)
    with pytest.raises(ValueError, match="data needed"):
        app.fit_batch("flow", [{"x0": {"k0": 1.0}}], FREE)
    with pytest.raises(ValueError, match="derivatives"):
        app.fit_batch("flow", [{"data": data}], FREE,
                      derivatives=lambda p, v: {})
    with pytest.raises(ValueError, match="batch"):
        app.fit_batch("flow", [{"data": data}], FREE, batch=0)
    with pytest.raises(ValueError, match="pad"):
        app.fit_batch("flow", [{"data": data}], FREE, pad="always")


@pytest.mark.parametrize("bad, match", [
    ({"free": []}, "free parameters"),
    ({"free": ["k0", "k0"]}, "free parameters"),
    ({"free": ["kx"]}, "unknown parameters"),
    ({"tie": {"k1": "k0"}}, "are free"),
    ({"output": "nothing"}, "no output"),
    ({"at": 99}, "step 99"),
    ({"mode": "bogus"}, "mode"),
    ({"bounds": {"kx": (0.1, 1.0)}}, "bounds of parameters not free"),
    ({"bounds": {"k0": (2.0, 1.0)}}, "lo < hi"),
    ({"xtoll": 1e-8}, "unknown arguments"),
    ({"args": (1,)}, "unknown arguments"),
])
def test_fit_batch_common_mistakes_raise(bad, match, monkeypatch):
    """A mistake in the common arguments raises before any fit (not as
    every problem's error)."""
    app = Rod()
    sizes = recorded(app, monkeypatch)
    kw = {"output": "flow", "free": FREE, **bad}
    output, free = kw.pop("output"), kw.pop("free")
    with pytest.raises(ValueError, match=match):
        app.fit_batch(output, [{"data": np.zeros(3)}] * 2, free, **kw)
    assert sizes == []


# ### By workers (fit_batch(gpus=...)): CPU workers here (fit_by_workers
# with GPUs None: the same dispatch), GPU ones where a GPU is free
share = pytest.mark.filterwarnings("ignore:.*share:UserWarning")


def _bad_loss(z):           # (a module-level function: pickles)
    return np.stack([z, np.ones_like(z), np.zeros_like(z)])


@share
def test_fit_batch_by_workers():
    """Problems dealt to two workers in turn: each problem's fit as in
    this process (the same batches: the same evaluations, x and J to
    round-off), in order; a failing problem's exception with the
    worker's traceback as a note."""
    from fempy._workers import fit_by_workers
    app = Rod()
    probs = [p for p, _ in problems(app, 5)]
    probs.insert(1, {"data": probs[0]["data"][:2]})
    here = app.fit_batch("flow", probs, FREE, batch=2, sigma=SIGMA)
    got = fit_by_workers(app, ("flow", FREE, 2, True, {"sigma": SIGMA}),
                         probs, [None, None])
    assert isinstance(got[1], ValueError) and "shape" in str(got[1])
    assert any("fit worker" in n for n in got[1].__notes__)
    for i, (f, g) in enumerate(zip(got, here)):
        if i == 1:
            continue
        assert f.success and f.evaluations == g.evaluations
        for n in FREE:
            np.testing.assert_allclose(f.x[n], g.x[n], rtol=1e-12)
        np.testing.assert_allclose(f.J, g.J, rtol=1e-12)


@share
def test_fit_batch_bounds():
    """Bounds common to the fits or a problem's own (in their place), in
    this process and by workers (made again from the class, with the
    bounds of the parameters): as fit's."""
    from fempy._workers import fit_by_workers
    app = Rod()
    y = np.asarray(app.run(k0=1.5, k1=0.02).outputs["flow"])
    probs = [{"data": y}, {"data": y, "bounds": {"k0": (0.5, 1.4)}},
             {"data": y, "bounds": {}}, {"data": y, "bounds": {
                 "k0": (1.1, 1.4)}}]
    common = {"bounds": {"k0": (0.5, 1.2)}, "params": {"k1": 0.02}}
    here = app.fit_batch("flow", probs, ["k0"], batch=2, **common)
    there = fit_by_workers(app, ("flow", ["k0"], 2, True, common), probs,
                           [None, None])
    for got in (here, there):
        np.testing.assert_allclose([f.x["k0"] for f in got[:3]],
                                   [1.2, 1.4, 1.5], rtol=1e-3)
        assert [f.bounds["k0"] for f in got[:3]] == [
            (0.5, 1.2), (0.5, 1.4), (0.5, 2.0)]
        assert [f.at_bound for f in got[:3]] == [["k0"], ["k0"], []]
        assert isinstance(got[3], ValueError)       # (the start: 1.0)
        assert "x0 outside" in str(got[3])
    one = app.fit("flow", y, ["k0"], params={"k1": 0.02},
                  bounds={"k0": (0.5, 1.4)})
    np.testing.assert_allclose(here[1].x["k0"], one.x["k0"], rtol=1e-9)


@share
def test_fit_batch_worker_dies():
    """A worker that dies (its first evaluation at k0 > 1.8: os._exit):
    an exception for each of its fits, the other worker's fitted; the
    arguments refused before any worker starts: a class not at module
    level, common arguments that do not pickle."""
    from fempy._workers import fit_by_workers
    from fempy.tests.test_study import Crashy
    app = Crashy()
    probs = [p for p, _ in problems(Rod(), 4)]
    probs[0]["x0"] = {"k0": 1.9, "k1": 0.01}
    got = fit_by_workers(app, ("flow", FREE, 2, True, {}), probs,
                         [None, None])
    for i in (0, 2):                    # (worker 0's)
        assert isinstance(got[i], RuntimeError)
        assert "worker died (exit code 3)" in str(got[i])
    assert got[1].success and got[3].success

    class Local(Rod):
        name = "local"
    with pytest.raises(ValueError, match="module level"):
        fit_by_workers(Local(), ("flow", FREE, 2, True, {}), probs,
                       [None, None])
    with pytest.raises(ValueError, match="must pickle"):
        fit_by_workers(Rod(), ("flow", FREE, 2, True,
                               {"loss": lambda z: _bad_loss(z)}), probs,
                       [None, None])
    with pytest.raises(ValueError, match="gpus"):
        Rod().fit_batch("flow", probs, FREE, gpus=0)
    assert fit_by_workers(Rod(), ("flow", FREE, 2, True, {}), [],
                          [None]) == []


@share
def test_fit_workers_kept_between_calls():
    """Application.workers: the same processes for the fit_batch calls
    in the block (started at the first), the fits as in this process;
    a worker that dies in a call (its fits errors) started again at the
    next; no gpus inside, no second block; stopped at its end."""
    from fempy.tests.test_study import Crashy
    app = Rod()
    probs = [p for p, _ in problems(app, 4)]
    here = app.fit_batch("flow", probs, FREE, batch=2)
    with app.workers(gpus=[None, None]) as pool:
        assert pool.pids() == [None, None]
        got = app.fit_batch("flow", probs, FREE, batch=2)
        pids = pool.pids()
        assert None not in pids
        again = app.fit_batch("flow", probs[:3], FREE, batch=2)
        assert pool.pids() == pids
        for f, g in zip(got + again, here + here[:3]):
            np.testing.assert_allclose([f.x[n] for n in FREE],
                                       [g.x[n] for n in FREE], rtol=1e-12)
        with pytest.raises(ValueError, match="no gpus here"):
            app.fit_batch("flow", probs, FREE, gpus=1)
        with pytest.raises(ValueError, match="open already"):
            with app.workers(gpus=1):
                pass
    assert pool.pids() == [None, None] and app._fit_pool is None
    cr = Crashy()
    bad = [dict(p) for p in probs]
    bad[0]["x0"] = {"k0": 1.9, "k1": 0.01}
    with cr.workers(gpus=[None, None]) as pool:
        got = cr.fit_batch("flow", bad, FREE, batch=2)
        assert "worker died (exit code 3)" in str(got[0])
        assert "worker died" in str(got[2]) and got[1].success
        first = pool.pids()
        assert first[0] is None and first[1] is not None
        got = cr.fit_batch("flow", probs, FREE, batch=2)
        assert all(f.success for f in got)
        assert pool.pids()[1] == first[1] and pool.pids()[0] is not None


def _gpus_free():
    from fempy.tests.test_study import _gpu_for_workers
    return _gpu_for_workers()


@pytest.mark.skipif(not _gpus_free(),
                    reason="no GPU for workers (or this process on it)")
def test_fit_batch_gpus():
    """fit_batch(gpus=[0, 0]): two workers on GPU 0, the fits those of
    this process (on the CPU) to round-off."""
    app = Rod()
    probs = [p for p, _ in problems(app, 4)]
    here = app.fit_batch("flow", probs, FREE, batch=2, sigma=SIGMA)
    got = app.fit_batch("flow", probs, FREE, batch=2, sigma=SIGMA,
                        gpus=[0, 0])
    for f, g in zip(got, here):
        assert f.success
        for n in FREE:
            np.testing.assert_allclose(f.x[n], g.x[n], rtol=1e-8)
