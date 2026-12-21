"""Study: plans in the bounds of the free parameters, runs stored as they
finish (resumable), the arrays and the table of the stored runs; process
workers (pinned, a dying or hanging run kept as an error)."""

import json
import os
import time

import numpy as np
import pytest

from fempy import _workers
from fempy._workers import (Pool, _affinity, _cpulist, _gpu_env,
                            core_sets, gpu_core_sets, gpu_sets)
from fempy.application import Output, Parameter, Study
from fempy.tests.test_application import (Endless, Free, Hot, Rod, Rough,
                                          Stuck, conductivity, ramp)


class Where(Rod):
    """Rod with the CPUs and threads of the process that ran it."""

    name = "where"
    outputs = Rod.outputs + [Output("ncpu"), Output("cpu"),
                             Output("threads")]

    def final(self, an, result):
        cpus = sorted(_affinity())
        return {**super().final(an, result), "ncpu": len(cpus),
                "cpu": cpus[0],
                "threads": float(os.environ.get("OMP_NUM_THREADS", -1))}


class OnDevice(Rod):
    """Rod with the JAX backend, the visible GPU (-1: none or several)
    and the memory fraction of the process that ran it."""

    name = "on_device"
    outputs = Rod.outputs + [Output("gpu"), Output("visible"),
                             Output("fraction")]

    def final(self, an, result):
        import jax
        env = os.environ
        visible = env.get("CUDA_VISIBLE_DEVICES", "").strip()
        return {**super().final(an, result),
                "gpu": float(jax.default_backend() == "gpu"),
                "visible": float(visible) if visible.isdigit() else -1.0,
                "fraction": float(env.get("XLA_PYTHON_CLIENT_MEM_FRACTION",
                                          -1))}


def _gpu_for_workers():
    """An NVIDIA GPU, JAX's CUDA plugin, and this process on the CPU
    (its JAX not holding the GPU's memory)."""
    import importlib.util
    import jax
    try:
        if not os.listdir("/proc/driver/nvidia/gpus"):
            return False
    except OSError:
        return False
    plugin = False
    for v in (12, 13):
        try:
            plugin = plugin or importlib.util.find_spec(
                f"jax_plugins.xla_cuda{v}") is not None
        except ImportError:
            pass
    return plugin and jax.default_backend() == "cpu"


class Crashy(Rod):
    """Rod whose process dies at k0 > 1.8 and hangs at k0 < 0.7."""

    name = "crashy"

    def build(self, p, **kw):
        if p["k0"] > 1.8:
            os._exit(3)
        if p["k0"] < 0.7:
            time.sleep(600)
        return super().build(p, **kw)


def test_sobol_study_stores_and_exports(tmp_path):
    """Sobol points in the bounds (k1 on a log scale), each run stored;
    the arrays = the runs of the points; provenance in the index."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0", "k1"])
    pts = st.sample(4, plan="sobol", seed=1)
    assert len(pts) == 4 and len(st.pending()) == 4
    for p in pts:
        assert 0.5 <= p["k0"] <= 2.0 and 1e-3 <= p["k1"] <= 1e-1
    res = st.run()
    assert [r.status for r in res] == ["ok"] * 4 and st.pending() == []
    X, Y = st.arrays("peak")
    assert X.shape == (4, 2) and Y.shape == (4,)
    np.testing.assert_allclose(X[2], [pts[2]["k0"], pts[2]["k1"]])
    np.testing.assert_allclose(Y[2], app.run(pts[2]).outputs["peak"],
                               rtol=1e-12)
    Z, F = st.arrays("flow", at=None, unit=True)
    assert F.shape == (4, 3) and np.all((Z >= 0) & (Z <= 1))
    np.testing.assert_allclose(F[:, -1], Y, rtol=1e-12)
    e = st.index()[st.key(pts[0])]
    assert {"fempy", "commit", "jax", "host", "time"} <= set(e)
    r = st.load(st.key(pts[0]))
    assert r.status == "ok" and r.outputs["flow"].shape == (3,)
    assert "4 stored" in repr(st)


def test_resume(tmp_path):
    """A study made again runs only the missing points: a damaged index
    line and a run without its outputs file do not count."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0"])
    st.sample(3, plan="lhs", seed=0)
    st.run()
    again = Study(app, tmp_path, free=["k0"])
    again.sample(3, plan="lhs", seed=0)
    assert again.pending() == [] and again.run() == []
    with open(tmp_path / "index.jsonl", "a", encoding="utf-8") as f:
        f.write('{"key": "trunc')                   # (killed while writing)
    os.remove(again._npz(again.key(again.points[1])))
    assert again.pending() == [again.points[1]]
    assert len(again.run()) == 1 and again.pending() == []
    assert len(again.index()) == 3


def test_plans_and_points(tmp_path):
    st = Study(Rod(), tmp_path, free=["k0", "k1"], fixed={})
    g = st.sample(3, plan="grid")
    assert len(g) == 9 and {p["k0"] for p in g} == {0.5, 1.25, 2.0}
    np.testing.assert_allclose(sorted({p["k1"] for p in g}),
                               [1e-3, 1e-2, 1e-1])
    s4 = Study(Rod(), tmp_path / "s", free=["k0"]).sample(4, seed=3)
    s8 = Study(Rod(), tmp_path / "s", free=["k0"]).sample(8, seed=3)
    assert s8[:4] == s4                             # (the sequence extends)
    st.add([{"k0": 1.0, "k1": 0.01}])
    assert len(st.points) == 10


def _other_platform(monkeypatch):
    """from_unit as on another platform (JAX on a GPU instead of the CPU):
    the values one ulp up."""
    from fempy.application import Parameter
    orig = Parameter.from_unit
    monkeypatch.setattr(Parameter, "from_unit", lambda self, z: np.nextafter(
        np.asarray(orig(self, z)), np.inf))


def test_plan_points_kept_across_platforms(tmp_path, monkeypatch):
    """A plan's points keep the values of their first sample (points.jsonl):
    sampled again where from_unit gives other last bits, the same points
    (their keys, the stored runs); a longer Sobol sample adds its new
    points (computed there) to the file."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0", "k1"])
    pts = st.sample(4, seed=1)
    st.run()
    lines = (tmp_path / "points.jsonl").read_text(encoding="utf-8")
    assert len(lines.splitlines()) == 4
    _other_platform(monkeypatch)
    again = Study(app, tmp_path, free=["k0", "k1"])
    assert again.sample(4, seed=1) == pts and again.pending() == []
    ext = Study(app, tmp_path, free=["k0", "k1"]).sample(8, seed=1)
    assert ext[:4] == pts
    lines = (tmp_path / "points.jsonl").read_text(encoding="utf-8")
    assert len(lines.splitlines()) == 8
    monkeypatch.undo()
    assert Study(app, tmp_path, free=["k0", "k1"]).sample(8, seed=1) == ext


def test_plan_points_of_a_study_without_the_file(tmp_path, monkeypatch):
    """A study stored before points.jsonl, sampled where from_unit gives
    other last bits: the points take the values of the stored runs
    (within 1e-12), so their keys, and go to the file; its first entry of
    a position counts (damaged lines skipped); an LHS of another size is
    another design."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0", "k1"])
    pts = st.sample(3, plan="lhs", seed=0)
    st.run()
    os.remove(tmp_path / "points.jsonl")
    _other_platform(monkeypatch)
    again = Study(app, tmp_path, free=["k0", "k1"])
    assert again.sample(3, plan="lhs", seed=0) == pts
    assert again.pending() == []
    with open(tmp_path / "points.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"plan": "lhs", "seed": 0, "n": 3, "i": 0,
                            "values": {"k0": 1.0, "k1": 0.01}}) + "\n")
        f.write('{"plan": "lh')                     # (killed while writing)
    assert Study(app, tmp_path, free=["k0", "k1"]).sample(
        3, plan="lhs", seed=0) == pts
    four = Study(app, tmp_path, free=["k0", "k1"]).sample(4, plan="lhs",
                                                          seed=0)
    assert len(four) == 4 and four[:3] != pts


def test_failed_runs_kept_not_exported(tmp_path):
    """Failed runs are stored (not run again) and left out of the arrays
    unless asked for."""
    st = Study(Stuck(), tmp_path, free=["k0"])
    st.add([{"k0": 1.0}])
    assert [r.status for r in st.run()] == ["failed"]
    assert st.pending() == []
    X, Y = st.arrays("peak")
    assert X.shape == (0, 1) and Y.shape == (0,)
    X, Y = st.arrays("flow", at=0, status=["ok", "failed"])
    assert X.shape == (1, 1)


def test_study_errors(tmp_path):
    app = Rod()
    Study(app, tmp_path, free=["k0"])
    with open(tmp_path / "study.json", encoding="utf-8") as f:
        assert json.load(f)["free"] == ["k0"]
    with pytest.raises(ValueError, match="another study"):
        Study(app, tmp_path, free=["k1"])
    with pytest.raises(ValueError, match="unknown parameters"):
        Study(app, tmp_path / "b", free=["E"])
    with pytest.raises(ValueError, match="both free and fixed"):
        Study(app, tmp_path / "c", free=["k0"], fixed={"k0": 1.0})
    st = Study(app, tmp_path / "d", free=["k0"])
    with pytest.raises(ValueError, match="plan"):
        st.sample(2, plan="random")
    with pytest.raises(ValueError, match="free parameters"):
        st.add([{"k1": 0.1}])
    with pytest.raises(ValueError, match="no output"):
        st.arrays("stress")


def test_table(tmp_path):
    pd = pytest.importorskip("pandas")
    st = Study(Rod(), tmp_path, free=["k1"], fixed={"k0": 1.5})
    st.sample(2, seed=0)
    st.run()
    t = st.table()
    assert isinstance(t, pd.DataFrame) and len(t) == 2
    assert (t["k0"] == 1.5).all() and (t["status"] == "ok").all()
    assert {"peak", "wall", "commit"} <= set(t.columns)


def test_evaluate_for_external_samplers(tmp_path):
    """evaluate(Z): the output at unit points in order, run once (stored);
    NaN where a run did not end ok."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0", "k1"])
    Z = np.array([[0.5, 0.5], [0.0, 1.0], [0.5, 0.5]])
    Y = st.evaluate(Z, "peak")
    assert Y.shape == (3,) and Y[0] == Y[2] and len(st.index()) == 2
    np.testing.assert_allclose(Y[1], app.run(k0=0.5, k1=0.1)
                               .outputs["peak"], rtol=1e-12)
    F = st.evaluate(Z[:1], "flow", at=None)
    assert F.shape == (1, 3) and len(st.index()) == 2
    sf = Study(Stuck(), tmp_path / "f", free=["k0"])
    assert np.isnan(sf.evaluate([[0.5]], "peak")).all()


def test_jacobians_stored_and_exported(tmp_path):
    """Jacobians of the free parameters at the points, stored as they
    finish: those of Application.jacobian; resumed (a damaged line
    skipped, an entry without its file computed again); specs side by
    side (the steps and wrt canonical); in the unit cube by the chain
    rule (= central differences in z, k1 on a log scale)."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0", "k1"])
    pts = st.sample(4, seed=4)
    es = st.jacobians("flow", at=None)
    assert [e["status"] for e in es] == ["ok"] * 4
    assert {"spec_key", "wrt", "at", "fempy", "commit", "host"} <= set(es[0])
    X, Y, J = st.jacobian_arrays("flow", at=None)
    assert X.shape == (4, 2) and Y.shape == (4, 3) and J.shape == (4, 3, 2)
    np.testing.assert_allclose(X[1], [pts[1]["k0"], pts[1]["k1"]])
    v, d = app.jacobian("flow", ["k0", "k1"], at=None, params=pts[1])
    np.testing.assert_allclose(Y[1], v, rtol=1e-12)
    np.testing.assert_allclose(J[1], np.stack([d["k0"], d["k1"]], -1),
                               rtol=1e-12)
    assert len(st.index()) == 0                 # (no runs: another store)
    again = Study(app, tmp_path, free=["k0", "k1"])
    again.sample(4, seed=4)
    assert again.jacobians("flow", at=None) == []
    with open(tmp_path / "jacobians.jsonl", "a", encoding="utf-8") as f:
        f.write('{"key": "trunc')               # (killed while writing)
    sk = again._jac_spec("flow", None, None)[1]
    os.remove(again._jac_npz(again.key(pts[2]), sk))
    assert len(again.jacobians("flow", at=None)) == 1
    assert len(again.jacobian_arrays("flow", at=None)[2]) == 4
    with open(tmp_path / "jacobians.jsonl", "a",
              encoding="utf-8") as f:     # (error, ok, file lost)
        for e in (dict(es[3], status="error"), es[3]):
            f.write(json.dumps(e) + "\n")
    os.remove(again._jac_npz(again.key(pts[3]), sk))
    assert len(again.jacobians("flow", at=None)) == 1
    assert len(again.jacobians("flow")) == 4      # at=-1: another spec
    assert again.jacobians("flow", at=2) == []    # (the same step)
    _, Yl, Jl = again.jacobian_arrays("flow", at=2)
    np.testing.assert_allclose(Jl, J[:, -1], rtol=1e-12)
    assert len(again.jacobians("peak", wrt=["k1", "k0"])) == 4
    assert again.jacobians("peak") == []          # (wrt as a set)
    _, P, JP = again.jacobian_arrays("peak", wrt=["k1", "k0"])
    v, d = app.jacobian("peak", ["k0", "k1"], params=pts[0])
    assert P.shape == (4,) and JP.shape == (4, 2)
    np.testing.assert_allclose(JP[0], [d["k1"], d["k0"]], rtol=1e-12)
    Z, _, Ju = again.jacobian_arrays("flow", at=None, unit=True)
    pars = {q.name: q for q in app.parameters}
    for j, n in enumerate(["k0", "k1"]):
        def flow(z):
            p = {**pts[0], n: float(pars[n].from_unit(z))}
            return app.run(p).outputs["flow"]
        fd = (flow(Z[0, j] + 1e-5) - flow(Z[0, j] - 1e-5)) / 2e-5
        np.testing.assert_allclose(Ju[0, :, j], fd, rtol=1e-6)


def test_jacobians_at_chosen_points(tmp_path):
    """Jacobians at chosen points only (computed, exported in the order
    of the study's points); then those of other points still missing; a
    point of other parameters or not in the study: an error."""
    st = Study(Rod(), tmp_path, free=["k0", "k1"])
    pts = st.sample(4, seed=4)
    es = st.jacobians("peak", points=pts[:2])
    assert [e["key"] for e in es] == [st.key(p) for p in pts[:2]]
    X, P, J = st.jacobian_arrays("peak")
    assert P.shape == (2,) and J.shape == (2, 2)
    np.testing.assert_allclose(X, [[p["k0"], p["k1"]] for p in pts[:2]])
    es = st.jacobians("peak", points=[pts[3], pts[1], pts[3]])
    assert [e["key"] for e in es] == [st.key(pts[3])]
    assert [e["key"] for e in st.jacobians("peak")] == [st.key(pts[2])]
    np.testing.assert_allclose(st.jacobian_arrays("peak")[0],
                               [[p["k0"], p["k1"]] for p in pts])
    with pytest.raises(ValueError, match="Study.jacobians: a point of"):
        st.jacobians("peak", points=[{"k0": 1.0}])
    off = {n: 1.01 * v for n, v in pts[0].items()}
    with pytest.raises(ValueError, match="not in the study"):
        st.jacobians("peak", points=[pts[0], off])


def test_jacobians_failed_and_errors(tmp_path):
    """A run that does not converge: a 'failed' entry (kept, not
    exported, not retried); wrong outputs, parameters and modes."""
    st = Study(Stuck(), tmp_path, free=["k0"])
    st.add([{"k0": 1.0}])
    es = st.jacobians("flow")
    assert [e["status"] for e in es] == ["failed"]
    assert "did not converge" in es[0]["message"]
    assert st.jacobians("flow", retry_errors=True) == []
    X, Y, J = st.jacobian_arrays("flow")
    assert X.shape == (0, 1) and J.shape == (0, 1)
    rt = Study(Rough(), tmp_path / "r", free=["k0"])
    for kw, match in (({"output": "stress"}, "no output"),
                      ({"output": "first"}, "not smooth"),
                      ({"output": "flow", "wrt": ["E"]}, "unknown"),
                      ({"output": "flow", "wrt": []}, "at least one"),
                      ({"output": "flow", "at": 7}, "step 7"),
                      ({"output": "flow", "mode": "central"}, "mode")):
        with pytest.raises(ValueError, match=match):
            rt.jacobians(**kw)


def test_jacobians_and_stored_runs(tmp_path):
    """A stored run that failed up to the last step needed: a 'failed'
    Jacobian, none computed; one that passed them: no check run of the
    failure criterion; no stored run: the check run."""
    st = Study(Hot(), tmp_path, free=["k0"])
    st.add([{"k0": 1.0}, {"k0": 1.9}, {"k0": 0.5}])
    assert [r.status for r in st.run()] == ["failed", "failed", "ok"]
    Hot.builds = 0
    es = st.jacobians("flow", at=1)
    assert [e["status"] for e in es] == ["ok", "failed", "ok"]
    assert "stored run failed (t = 0.5: the failure criterion)" in \
        es[1]["message"] and Hot.builds == 4   # (2 a Jacobian: twin)
    es = st.jacobians("peak")
    assert [e["status"] for e in es] == ["failed", "failed", "ok"]
    assert "(t = 1: the failure" in es[0]["message"] and Hot.builds == 6
    new = st.add([{"k0": 1.2}])         # (no stored run)
    assert st.jacobians("flow", at=1, points=new)[0]["status"] == "ok"
    assert Hot.builds == 9         # (and the check run)
    e, = st.jacobians("flow", points=new)
    assert e["status"] == "failed" and Hot.builds == 10
    assert "Hot: the failure criterion (t = 1)" in e["message"]
    X, Y, J = st.jacobian_arrays("flow", at=1)
    np.testing.assert_allclose(X[:, 0], [1.0, 0.5, 1.2])
    sk = Study(Stuck(), tmp_path / "stuck", free=["k0"])
    sk.add([{"k0": 1.0}])
    sk.run()
    e, = sk.jacobians("flow", at=0)
    assert e["status"] == "failed" and "stored run failed (t = 0.25: " \
        in e["message"]


# (CI runners: one physical core, the workers share it)
share = pytest.mark.filterwarnings("ignore:Study.run.*share:UserWarning")


@share
def test_workers_as_one_process(tmp_path):
    """Two workers: the same runs as in this process, each worker on one
    core of this process's mask with one thread; the Results in the
    order of the points; a resumed study runs only the new points."""
    one = Study(Where(), tmp_path / "one", free=["k0", "k1"])
    two = Study(Where(), tmp_path / "two", free=["k0", "k1"])
    pts = one.sample(4, seed=2)
    assert two.sample(4, seed=2) == pts
    r1 = one.run()
    r2 = two.run(workers=2)
    assert [r.params for r in r2] == [one.params(p) for p in pts]
    assert [r.status for r in r2] == ["ok"] * 4 and two.pending() == []
    for name in ("flow", "peak"):
        np.testing.assert_allclose(two.arrays(name, at=None)[1],
                                   one.arrays(name, at=None)[1], rtol=1e-12)
    np.testing.assert_allclose([r.outputs["flow"] for r in r2],
                               [r.outputs["flow"] for r in r1], rtol=1e-12)
    ncpu, cpu, threads = (two.arrays(n)[1] for n in ("ncpu", "cpu",
                                                     "threads"))
    assert (threads == 1).all()
    if hasattr(os, "sched_setaffinity"):        # (pinned: Linux only)
        mine = {c for s in core_sets(None, 1) for c in s}
        assert (ncpu == 1).all()
        assert set(cpu) <= mine and 1 <= len(set(cpu)) <= 2  # (CI: 1 core)
    again = Study(Where(), tmp_path / "two", free=["k0", "k1"])
    again.sample(8, seed=2)
    new = again.run(workers=2)
    assert [r.params for r in new] == [again.params(p) for p in
                                       again.points[4:]]
    assert len(again.index()) == 8


@share
def test_workers_kept_between_runs(tmp_path):
    """Study.workers: the same processes for the runs and evaluations in
    the block (started as points need them), stopped at its end; no
    second block, no run options inside."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0", "k1"])
    Z = np.array([[0.2, 0.3], [0.7, 0.9], [0.4, 0.1]])
    with st.workers(3) as pool:
        assert pool.pids() == [None] * 3
        st.add([{"k0": 1.0, "k1": 0.01}])
        assert [r.status for r in st.run()] == ["ok"]
        first = pool.pids()
        assert first[0] is not None and first[1:] == [None, None]
        Y = st.evaluate(Z, "peak")
        pids = pool.pids()
        assert pids[0] == first[0] and None not in pids
        assert st.evaluate(Z[:2], "peak").tolist() == Y[:2].tolist()
        st.add([{"k0": 1.5, "k1": 0.02}])
        st.run()
        assert pool.pids() == pids
        with pytest.raises(ValueError, match="open already"):
            with st.workers(2):
                pass
        with pytest.raises(ValueError, match="no workers"):
            st.run(workers=2)
    assert pool.pids() == [None] * 3 and st._pool is None
    np.testing.assert_allclose(Y[1], app.run(st.params(
        st.points[2])).outputs["peak"], rtol=1e-12)


@share
def test_worker_dies_or_hangs(tmp_path):
    """A worker that dies and a run past the timeout: 'error' entries
    (NaN outputs, the reason), the other points done by new workers;
    retry_errors takes them again."""
    st = Study(Crashy(), tmp_path, free=["k0"])
    pts = st.add([{"k0": v} for v in (1.0, 1.2, 0.6, 1.9, 1.5)])
    res = st.run(workers=2, timeout=15)
    assert [r.status for r in res] == ["ok", "ok", "error", "error", "ok"]
    assert "timeout after 15 s" in res[2].message
    assert "died (exit code 3)" in res[3].message
    idx = st.index()
    assert idx[st.key(pts[3])]["status"] == "error"
    assert np.isnan(st.load(st.key(pts[2])).outputs["flow"]).all()
    assert st.pending() == []
    assert st.pending(retry_errors=True) == [pts[2], pts[3]]


@share
def test_jacobians_by_workers(tmp_path):
    """Jacobians by two workers: those of this process (the entries in
    the order of the points); by the workers of an open block too; a
    worker that dies: an 'error' entry, computed again on retry; a
    timeout for the call in a block without one."""
    one = Study(Rod(), tmp_path / "one", free=["k0", "k1"])
    two = Study(Rod(), tmp_path / "two", free=["k0", "k1"])
    pts = one.sample(4, seed=5)
    two.sample(4, seed=5)
    one.jacobians("flow", at=None)
    es = two.jacobians("flow", at=None, workers=2)
    assert [e["key"] for e in es] == [two.key(p) for p in pts]
    for a, b in zip(one.jacobian_arrays("flow", at=None),
                    two.jacobian_arrays("flow", at=None)):
        np.testing.assert_allclose(b, a, rtol=1e-12)
    with two.workers(2) as pool:
        two.run()
        pids = pool.pids()
        assert len(two.jacobians("peak")) == 4 and pool.pids() == pids
        with pytest.raises(ValueError, match="no workers"):
            two.jacobians("flow", workers=2)
    cr = Study(Crashy(), tmp_path / "crashy", free=["k0"])
    cr.add([{"k0": 1.0}, {"k0": 1.9}])
    es = cr.jacobians("flow", workers=2)
    assert [e["status"] for e in es] == ["ok", "error"]
    assert "died (exit code 3)" in es[1]["message"]
    assert cr.jacobians("flow", workers=2) == []
    assert cr._pending(cr._jac_index(es[1]["spec_key"]), True) == \
        [cr.points[1]]
    with cr.workers(2) as pool:         # (its timeout for this call)
        cr.add([{"k0": 0.6}])
        es = cr.jacobians("flow", timeout=20)
        assert [e["status"] for e in es] == ["error"]
        assert "timeout after 20 s" in es[0]["message"]
        assert pool.timeout is None


def test_worker_errors(tmp_path):
    class Local(Rod):
        name = "local"
    st = Study(Local(), tmp_path, free=["k0"])
    st.sample(2)
    with pytest.raises(ValueError, match="module level"):
        st.run(workers=2)
    with pytest.warns(UserWarning, match="share the 4 cores"):
        assert core_sets(3, 2, cpus=[0, 1, 2, 3]) == [[0, 1], [2, 3],
                                                      [0, 1]]
    with pytest.warns(UserWarning, match="share"):
        assert core_sets(2, 3, cpus=[5, 6]) == [[5, 6], [5, 6]]
    with pytest.raises(ValueError, match="no cpus"):
        core_sets(1, 1, cpus=[])
    with pytest.raises(ValueError, match="repeated"):
        core_sets(2, 1, cpus=[0, 0])
    assert core_sets(2, 2, cpus=[4, 5, 6, 7]) == [[4, 5], [6, 7]]
    assert core_sets(None, 3, cpus=range(7)) == [[0, 1, 2], [3, 4, 5]]


def test_gpu_workers_plan(tmp_path, monkeypatch):
    """gpus: the GPU of each worker (the first k, a list with repeats, n
    workers in turn over them), its environment (that GPU alone visible,
    mapped through this process's CUDA_VISIBLE_DEVICES, JAX's memory
    fraction divided among the workers of a GPU, no JAX_PLATFORMS), an
    even share of the cores; no GPU needed."""
    assert gpu_sets(None) is None
    assert gpu_sets(2) == [0, 1] and gpu_sets([0, 0, 1]) == [0, 0, 1]
    assert gpu_sets(2, workers=3) == [0, 1, 0]
    assert gpu_sets([1, 1, 0], workers=4) == [1, 0, 1, 0]
    for bad in (0, [], [-1], True, [0.5], 1.5):
        with pytest.raises(ValueError, match="gpus"):
            gpu_sets(bad)
    with pytest.raises(ValueError, match="workers"):
        gpu_sets(2, workers=0)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    monkeypatch.delenv("XLA_PYTHON_CLIENT_MEM_FRACTION", raising=False)
    assert _gpu_env(1, 2) == {"CUDA_VISIBLE_DEVICES": "1",
                              "JAX_PLATFORMS": None,
                              "XLA_PYTHON_CLIENT_MEM_FRACTION": "0.375"}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setenv("XLA_PYTHON_CLIENT_MEM_FRACTION", "0.5")
    env = _gpu_env(1, 2)
    assert env["CUDA_VISIBLE_DEVICES"] == "3"
    assert env["XLA_PYTHON_CLIENT_MEM_FRACTION"] == "0.25"
    with pytest.raises(ValueError, match="sees 2"):
        _gpu_env(2, 1)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError, match="sees 0"):
        _gpu_env(0, 1)
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES")
    assert core_sets(2, None, cpus=range(8)) == [[0, 1, 2, 3],
                                                 [4, 5, 6, 7]]
    assert core_sets(None, None, cpus=range(3)) == [[0], [1], [2]]
    st = Study(Rod(), tmp_path, free=["k0"])
    monkeypatch.setattr(_workers, "_gpu_near_cpus", lambda gpus: {})
    pool = Pool(st, gpus=[0, 0, 1], cpus=range(6))
    assert [s.gpu for s in pool.slots] == [0, 0, 1]
    assert [s.cpus for s in pool.slots] == [[0, 1], [2, 3], [4, 5]]
    assert [s.env["XLA_PYTHON_CLIENT_MEM_FRACTION"] for s in pool.slots] \
        == ["0.25", "0.25", "0.5"]
    assert "GPUs [0, 0, 1]" in repr(pool)
    pool = Pool(st, 4, cpus=range(4))       # (CPU workers: a core each)
    assert [s.gpu for s in pool.slots] == [None] * 4 and \
        [s.cpus for s in pool.slots] == [[0], [1], [2], [3]]


def test_gpu_workers_near_cpus(monkeypatch):
    """The cores of GPU workers: first those near each one's GPU (its
    NUMA node), then free ones; in order where not known or shared."""
    assert _cpulist("0-3,8,10-11\n") == {0, 1, 2, 3, 8, 10, 11}
    near = {0: _cpulist("4-7,12-15"), 1: _cpulist("0-3,8-11")}
    monkeypatch.setattr(_workers, "_gpu_near_cpus",
                        lambda gpus: {g: near.get(g) for g in gpus})
    assert gpu_core_sets([0, 1], None, cpus=range(8)) == \
        [[4, 5, 6, 7], [0, 1, 2, 3]]
    assert gpu_core_sets([0, 0, 1, 1], None, cpus=range(8)) == \
        [[4, 5], [6, 7], [0, 1], [2, 3]]
    # (2 cores each, 6 of the 8 used: GPU 1's near ones among all 8)
    assert gpu_core_sets([0, 1, 1], None, cpus=range(8)) == \
        [[4, 5], [0, 1], [2, 3]]
    assert gpu_core_sets([1, 1, 0], None, cpus=range(8)) == \
        [[0, 1], [2, 3], [4, 5]]
    near[0] = _cpulist("6-7")
    assert gpu_core_sets([1, 1, 0], None, cpus=range(8)) == \
        [[0, 1], [2, 3], [6, 7]]
    near[0] = _cpulist("4-7,12-15")
    # (three on GPU 0, two of its CPUs here: the third takes free ones)
    assert gpu_core_sets([0, 0, 0, 1], None, cpus=[0, 1, 4, 5]) == \
        [[4], [5], [1], [0]]
    assert gpu_core_sets([0, 2], None, cpus=range(4)) == [[0, 1],
                                                          [2, 3]]
    with pytest.warns(UserWarning, match="share"):   # (in order)
        assert gpu_core_sets([0, 1, 0], 2, cpus=range(4)) == \
            [[0, 1], [2, 3], [0, 1]]
    monkeypatch.setattr(_workers, "_gpu_near_cpus", lambda gpus: {})
    assert gpu_core_sets([0, 1], None, cpus=range(4)) == [[0, 1], [2, 3]]


@pytest.mark.skipif(not _gpu_for_workers(),
                    reason="no GPU for workers (or this process on it)")
def test_gpu_workers(tmp_path):
    """Two workers on GPU 0, two points a task: each on the GPU (its
    memory fraction halved), the runs those of this process (on the
    CPU)."""
    one = Study(OnDevice(), tmp_path / "one", free=["k0", "k1"])
    two = Study(OnDevice(), tmp_path / "two", free=["k0", "k1"])
    pts = one.sample(4, seed=3)
    two.sample(4, seed=3)
    one.run()
    res = two.run(gpus=[0, 0], batch=2)
    assert [r.status for r in res] == ["ok"] * 4
    assert (two.arrays("gpu")[1] == 1).all()
    assert (two.arrays("fraction")[1] == 0.375).all()
    assert [r.params for r in res] == [two.params(p) for p in pts]
    for name in ("flow", "peak"):
        np.testing.assert_allclose(two.arrays(name, at=None)[1],
                                   one.arrays(name, at=None)[1], rtol=1e-9)


def test_worker_releases_memory():
    """After a task a worker gives the free memory of malloc back (glibc's
    malloc_trim, above a threshold of free bytes): ~100 MB of small
    blocks freed below one still in use (the heap cannot shrink by
    itself) leave the resident memory."""
    from fempy._workers import _malloc, _release_memory
    if _malloc() is None:
        assert _release_memory() is None
        pytest.skip("not glibc")

    def rss():
        with open("/proc/self/status") as f:
            for ln in f:
                if ln.startswith("VmRSS"):
                    return int(ln.split()[1]) << 10
    blocks = [bytes(1000) for _ in range(100_000)]     # (malloc: > 512 B)
    fence = bytes(1000)                                 # above them
    del blocks
    if _malloc()[1] is not None:                        # (mallinfo2)
        assert _release_memory(threshold=1 << 60) is False
    before = rss()
    assert _release_memory(threshold=1 << 20) is True
    assert before - rss() > 25 << 20       # (~46 MB seen in a big CI worker)
    del fence


@share
def test_study_cache(tmp_path):
    """cache=path: the runs (and a program compiled after them: JAX's
    cache state reset although this process compiled before) use that
    directory, the workers share it; cache=False leaves JAX as it is."""
    import jax
    import jax.numpy as jnp
    from fempy._jax import compilation_cache
    old = jax.config.jax_compilation_cache_dir
    path = str(tmp_path / "jax")
    try:
        st = Study(Rod(), tmp_path / "st", free=["k0"], cache=path)
        st.sample(1, seed=0)
        st.run()
        assert jax.config.jax_compilation_cache_dir == path
        f = jax.jit(lambda x: jnp.sin(x) * 1.2345)
        f(jnp.zeros(7)).block_until_ready()
        assert os.listdir(path)
        with st.workers(2) as pool:
            assert [s.cache for s in pool.slots] == [path, path]
        off = Study(Rod(), tmp_path / "off", free=["k0"], cache=False)
        compilation_cache(str(tmp_path / "other"))
        with off.workers(1):
            pass
        assert jax.config.jax_compilation_cache_dir == str(tmp_path / "other")
    finally:
        if old:
            compilation_cache(old)
        else:
            from jax.experimental.compilation_cache import compilation_cache \
                as cc
            jax.config.update("jax_compilation_cache_dir", None)
            cc.reset_cache()


class Wider(Rod):
    """Rod with other bounds of k0."""

    parameters = [Parameter("k0", 1.0, (0.5, 20.0)), Rod.parameters[1]]


def test_plan_points_of_other_bounds(tmp_path):
    """The bounds of a parameter changed: the plan's points are those of
    the new bounds (they were the stored ones of the old), in the same
    directory; the old bounds again: the first points, their runs kept."""
    old = Study(Rod(), tmp_path, free=["k0"])
    pts = old.sample(4)
    old.run()
    new = Study(Wider(), tmp_path, free=["k0"])
    got = new.sample(4)
    assert max(p["k0"] for p in got) > 2.0
    z = [(p["k0"] - 0.5) / 1.5 for p in pts]
    np.testing.assert_allclose([(p["k0"] - 0.5) / 19.5 for p in got], z,
                               atol=1e-12)
    assert len(new.pending()) == 4
    assert Study(Wider(), tmp_path, free=["k0"]).sample(4) == got
    again = Study(Rod(), tmp_path, free=["k0"])
    assert again.sample(4) == pts and again.pending() == []


class Optioned(Rod):
    """Rod with an option of any kind."""

    name = "optioned"

    def setup(self, q=None):
        super().setup()


def test_options_identify_the_runs(tmp_path):
    """Options that JSON does not take: arrays by their values (large ones
    that differ in one entry, small ones in the last digits had one key),
    functions of a module by name, others by an error."""
    def key(q):
        st = Study(Optioned(q=q), tmp_path / str(len(os.listdir(tmp_path))),
                   free=["k0"])
        return st.key({"k0": 1.0})
    a = np.zeros(5000)
    b = a.copy()
    b[2500] = 1.0
    assert key(a) == key(a.copy()) != key(b)
    assert key(np.array([0.1])) != key(np.array([0.1 + 1e-12]))
    assert key(np.zeros(4)) != key(np.zeros((2, 2)))
    assert key({"f": ramp, "x": [1, a]}) == key({"f": ramp, "x": [1, a]})
    assert key(ramp) != key(conductivity)
    for q in (lambda x: x, object()):
        with pytest.raises(ValueError, match="does not identify"):
            key(q)
    Study(Optioned(q=a), tmp_path / "one", free=["k0"])
    with pytest.raises(ValueError, match="holds another study"):
        Study(Optioned(q=b), tmp_path / "one", free=["k0"])


class Unnamed(Rod):
    name = None


class Clash(Rod):
    """An output named as a parameter, another as a column of the table."""

    name = "clash"
    outputs = [Output("flow", per="step"), Output("k0"), Output("wall")]

    def final(self, an, result):
        return {"k0": -1.0, "wall": -2.0}


def test_ambiguous_studies(tmp_path):
    """No name (two applications shared the runs of one directory), a free
    parameter twice, points of another width (the rest of a row was
    dropped): errors; columns of one name: an error of the table (one
    hid the other), the arrays as they are."""
    with pytest.raises(ValueError, match="no name"):
        Study(Unnamed(), tmp_path / "a", free=["k0"])
    with pytest.raises(ValueError, match="distinct"):
        Study(Rod(), tmp_path / "b", free=["k0", "k0"])
    with pytest.raises(ValueError, match="distinct"):
        Rod().objective("peak", ["k0", "k0"])
    st = Study(Rod(), tmp_path / "c", free=["k0", "k1"])
    for Z in ([[0.5]], [[0.5, 0.5, 0.5]], [0.5]):
        with pytest.raises(ValueError, match="a column for each"):
            st.evaluate(Z, "peak")
    assert st.points == []
    st = Study(Clash(), tmp_path / "d", free=["k0"])
    st.add([{"k0": 1.0}])
    st.run()
    assert st.arrays("wall")[1].tolist() == [-2.0]
    pytest.importorskip("pandas")
    with pytest.raises(ValueError, match=r"named \['k0', 'wall'\]"):
        st.table()


def test_study_bounds(tmp_path):
    """Bounds of a study in place of the declared ones, narrower or wider:
    its points, the unit coordinates (evaluate, arrays, the Jacobians);
    the others and the application keep theirs; another study of other
    bounds in the same directory, the runs of equal points shared."""
    app = Rod()
    st = Study(app, tmp_path, free=["k0", "k1"], bounds={"k0": (0.8, 1.2)})
    assert st.bounds == {"k0": (0.8, 1.2), "k1": (1e-3, 1e-1)}
    pts = st.sample(8)
    k0 = np.array([p["k0"] for p in pts])
    assert 0.8 <= k0.min() < 0.9 and 1.1 < k0.max() <= 1.2
    st.run()
    X, Y = st.arrays("peak")
    U, _ = st.arrays("peak", unit=True)
    np.testing.assert_allclose(U[:, 0], (X[:, 0] - 0.8) / 0.4, atol=1e-12)
    np.testing.assert_allclose(st.evaluate(U[:2], "peak"), Y[:2],
                               rtol=1e-10)
    st.jacobians("peak", points=pts[:2])
    J = st.jacobian_arrays("peak")[2]
    Ju = st.jacobian_arrays("peak", unit=True)[2]
    np.testing.assert_allclose(Ju[:, 0], 0.4 * J[:, 0], rtol=1e-12)
    wide = Study(app, tmp_path, free=["k0", "k1"], bounds={"k0": (0.5, 20)})
    assert max(p["k0"] for p in wide.sample(8)) > 2.0
    assert len(wide.pending()) == 8
    wide.add(pts)
    assert len(wide.pending()) == 8                 # (those are stored)
    own = Study(app, tmp_path, free=["k0", "k1"])
    assert own.bounds["k0"] == (0.5, 2.0) == app.parameters[0].bounds
    for bounds, match in (({"k1": (0.0, 1.0)}, "positive"),
                          ({"kx": (0.0, 1.0)}, "not free"),
                          ({"k0": (2.0, 1.0)}, "lo < hi"),
                          ({"k0": (0.5, np.inf)}, "not finite")):
        with pytest.raises(ValueError, match=match):
            Study(app, tmp_path, free=["k0", "k1"], bounds=bounds)


def test_study_infinite_bounds(tmp_path):
    """Declared infinite bounds: an error (its points were infinite), not
    with finite ones given."""
    with pytest.raises(ValueError, match="not finite"):
        Study(Endless(), tmp_path, free=["k0"])
    st = Study(Endless(), tmp_path, free=["k0"], bounds={"k0": (0.5, 3.0)})
    assert np.isfinite([p["k0"] for p in st.sample(4)]).all()


@share
def test_study_bounds_by_workers(tmp_path):
    """The workers, which make the study again, get its bounds: a
    parameter that declares none is sampled and run by them."""
    with pytest.raises(ValueError, match="no bounds"):
        Study(Free(), tmp_path, free=["k0"])
    st = Study(Free(), tmp_path, free=["k0"], bounds={"k0": (0.5, 1.5)})
    st.sample(4)
    assert [r.status for r in st.run(workers=2)] == ["ok"] * 4
    X, Y = st.arrays("peak")
    np.testing.assert_allclose(Y, 100.0 * X[:, 0] + 50.0, rtol=1e-8)
