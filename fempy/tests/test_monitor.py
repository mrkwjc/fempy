"""Monitor: a row per step (also of compiled steps), info per call, the
time limit, checkpoints and the history going on after Analysis.load."""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import Analysis, Monitor, shapes
from fempy.analysis import Static
from fempy.tests.test_analysis import bar
from fempy.tests.test_scan import bar as linear, spy


def reaction(a):
    """The pull of the bar: the sum of the reactions at its right end."""
    return float(np.sum(np.asarray(a.reaction["right"])[:, 0]))


def test_rows_and_info(capsys):
    a = bar(n=4)[0]
    m = Monitor(metrics={"R": reaction}, disp=True)
    a.run([0.25, 0.5, 0.75], record=["u", "reaction"], monitor=m)
    assert a.monitor is m and a.ended == "end"
    h = m.history
    assert list(h["step"]) == [0, 1, 2] and list(h["call"]) == [0, 0, 0]
    np.testing.assert_allclose(h["t"], [0.25, 0.5, 0.75])
    np.testing.assert_allclose(h["dt"], 0.25)
    assert h["iterations"][-1] > 0 and (np.diff(h["wall"]) >= 0).all()
    want = [float(np.sum(np.asarray(r["right"])[:, 0]))
            for r in a.results["reaction"]]
    np.testing.assert_allclose(h["R"], want)
    assert len(capsys.readouterr().out.splitlines()) == 3
    info = m.info[0]
    assert info["call"] == "run" and info["ended"] == "end"
    assert info["steps"] == 3 and info["t"] == 0.0 and info["t_end"] == 0.75
    assert {"start", "time", "fempy", "commit", "jax", "host"} <= set(info)
    # advance goes on in the attached monitor
    a.advance(1.0, 0.125, grow=1.0)
    h = m.history
    assert list(h["call"][3:]) == [1, 1] and m.info[1]["call"] == "advance"
    np.testing.assert_allclose(h["t"][3:], [0.875, 1.0])
    np.testing.assert_allclose(h["dt"][3:], 0.125)


def test_disp_every(capsys):
    """disp=n: every n-th row and the last of each call."""
    a = bar(n=4)[0]
    m = Monitor(metrics={"R": reaction}, disp=3)
    a.run([0.1 * k for k in range(1, 8)], record=[], monitor=m)
    out = capsys.readouterr().out.splitlines()
    assert [int(r.split()[1]) for r in out] == [0, 3, 6]
    assert all(" R " in r for r in out)
    a.run([0.75, 0.8], record=[])       # steps 7, 8: the last one only
    out = capsys.readouterr().out.splitlines()
    assert [int(r.split()[1]) for r in out] == [8]
    for bad in (0, -2, 1.5, "all"):
        with pytest.raises(ValueError, match="disp"):
            Monitor(disp=bad)


def test_initial(tmp_path, capsys):
    """initial=True: a first row of the starting state (not a step), once:
    not in a later call, nor after a load, nor for own steps."""
    a = bar(n=4)[0]
    m = Monitor(metrics={"R": reaction}, initial=True, disp=True)
    a.run([0.25, 0.5], record=[], monitor=m)
    h = m.history
    assert list(h["step"]) == [0, 1, 2]
    np.testing.assert_allclose(h["t"], [0.0, 0.25, 0.5])
    np.testing.assert_allclose(h["dt"], [0.0, 0.25, 0.25])
    assert h["iterations"][0] == 0 and h["iterations"][1] > 0
    assert h["R"][0] == 0.0 and h["R"][1] != 0.0
    assert m.info[0]["steps"] == 2
    assert len(capsys.readouterr().out.splitlines()) == 3
    a.advance(1.0, 0.25, grow=1.0)          # a later call: no start row
    np.testing.assert_allclose(m.history["t"], [0, 0.25, 0.5, 0.75, 1.0])
    assert list(m.history["step"]) == list(range(5))
    a.save(tmp_path / "a.npz")
    assert Monitor.load(tmp_path / "a.npz").initial
    b = bar(n=4)[0]
    b.monitor = Monitor(metrics={"R": reaction}, initial=True)
    b.load(tmp_path / "a.npz")
    b.run([1.25])                           # after a load: none either
    assert list(b.monitor.history["step"]) == list(range(6))
    c = bar(n=4)[0]
    c.monitor = Monitor(metrics={"R": reaction}, initial=True)
    c.step(0.5)
    c.monitor.record(c)                     # own steps: none
    np.testing.assert_allclose(c.monitor.history["t"], [0.5])
    # compiled steps: the start row eager, then theirs
    e = linear(Static(), amp=lambda t: t)
    e.run([0.1, 0.2], record=[], monitor=Monitor(
        metrics={"s": lambda a: jnp.sum(a.u.data)}, initial=True))
    h = e.monitor.history
    assert list(h["step"]) == [0, 1, 2] and h["s"][0] == 0.0
    np.testing.assert_allclose(h["t"], [0.0, 0.1, 0.2])


def test_compiled_steps(monkeypatch):
    """The rows of compiled steps (one iteration), the metrics traced in
    them = those of eager steps; a metric that does not trace: eager."""
    times = [0.1 * k for k in range(1, 7)]

    def total(a):
        return jnp.sum(a.u.data)
    seen = spy(monkeypatch)
    a = linear(Static(), amp=lambda t: t)
    a.run(times, record=[], monitor=Monitor(metrics={"s": total}))
    assert sum(seen) >= 5                   # (compiled)
    h = a.monitor.history
    assert list(h["step"]) == list(range(6))
    np.testing.assert_allclose(h["t"], times)
    assert (h["iterations"][1:] == a.iterations).all()
    assert (h["cuts"] == 0).all()
    b = linear(Static(), amp=lambda t: t)
    for t in times:
        b.step(t)
        np.testing.assert_allclose(h["s"][len(b.times)], total(b),
                                   rtol=1e-10)
        b.times.append(t)
    seen.clear()
    c = linear(Static(), amp=lambda t: t)
    c.run(times, record=[], monitor=Monitor(
        metrics={"s": lambda a: float(total(a))}))
    np.testing.assert_allclose(c.monitor.history["s"], h["s"], rtol=1e-10)


def test_tmax():
    a = bar(n=4)[0]
    a.run([0.25, 0.5, 0.75], monitor=Monitor(tmax=0.0))
    assert a.ended == "tmax" and a.times == [0.25]
    assert a.monitor.info[0]["ended"] == "tmax"
    a.advance(1.0, 0.25)
    assert a.ended == "tmax" and a.times == [0.25, 0.5]


def test_checkpoint_resume(tmp_path):
    """A run with checkpoints, stopped by its time limit, goes on from
    the checkpoint (the history of the monitor too) as without the stop."""
    path = tmp_path / "run.npz"
    times = [0.25, 0.5, 0.75, 1.0]
    whole = bar(n=4)[0]
    whole.run(times, monitor=Monitor(metrics={"R": reaction}))
    a = bar(n=4)[0]
    a.monitor = Monitor(metrics={"R": reaction}, checkpoint=path,
                        interval=0.0, tmax=0.0)
    a.run(times)
    assert a.times == [0.25] and path.exists()
    # the same script again: the monitor attached, then the load
    b = bar(n=4)[0]
    b.monitor = Monitor(metrics={"R": reaction}, checkpoint=path)
    b.load(path)
    assert len(b.monitor.rows) == 1 and b.monitor.info[0]["ended"] == "tmax"
    b.run(times[len(b.times):])
    h, w = b.monitor.history, whole.monitor.history
    assert list(h["step"]) == [0, 1, 2, 3]
    assert list(h["resume"]) == [0, 1, 1, 1]
    assert list(h["call"]) == [0, 1, 1, 1]
    np.testing.assert_allclose(h["t"], w["t"])
    np.testing.assert_allclose(h["R"], w["R"], rtol=1e-10)
    assert (np.diff(h["wall"]) >= 0).all()
    # loaded without a monitor: one from the file, its metrics to set
    c = bar(n=4)[0].load(path)
    assert c.monitor.metrics == {"R": None} and len(c.monitor.rows) == 4
    with pytest.raises(ValueError, match="no function"):
        c.run([1.25])
    c.monitor.metrics["R"] = reaction
    c.run([1.25])
    assert len(c.monitor.rows) == 5


def test_save_load_record(tmp_path):
    a = bar(n=4)[0]
    a.monitor = m = Monitor(metrics={"R": reaction})
    for t in (0.5, 1.0):                    # own steps
        a.step(t)
        assert m.record(a) is False
    assert len(m.info) == 1 and m.info[0]["call"] == "record"
    assert m.info[0]["steps"] == 2
    np.testing.assert_allclose(m.history["dt"], 0.5)
    a.run([1.5])                            # closes the own steps' call
    assert [i["call"] for i in m.info] == ["record", "run"]
    m.save(tmp_path / "m.mon")
    m2 = Monitor.load(tmp_path / "m.mon")
    assert m2.metrics == {"R": None} and m2.info == m.info
    for k, v in m.history.items():
        np.testing.assert_array_equal(m2.history[k], v)
    a.save(tmp_path / "a.npz")              # the monitor of a restart file
    assert len(Monitor.load(tmp_path / "a.npz").rows) == 3
    b = bar(n=4)[0]
    b.save(tmp_path / "b.npz")
    with pytest.raises(ValueError, match="no monitor"):
        Monitor.load(tmp_path / "b.npz")
    with pytest.raises(RuntimeError, match="inside a run"):
        a.run([2.0], callback=lambda an: an.monitor.record(an))
    with pytest.raises(ValueError, match="columns"):
        Monitor(metrics={"t": reaction})


def test_coupled(tmp_path):
    """A CoupledAnalysis: its sweeps; saved and loaded with the monitor."""
    from fempy.analysis import BDF
    from fempy.tests.test_consolidation import triaxial
    d = shapes.rectangle(0.5, 1.0, 1, 1, "quad8")

    def make():
        return Analysis(triaxial(d, "dp", "staggered"),
                        integrator={"p": BDF(1), "u": Static()})
    a = make()
    a.run(list(np.geomspace(1e-4, 1e-2, 3)), monitor=Monitor())
    assert (a.monitor.history["sweeps"] > 0).any()
    a.save(tmp_path / "c.npz")
    b = make().load(tmp_path / "c.npz")
    assert len(b.monitor.rows) == 3 and b.monitor._resume == 1


def test_plot():
    mpl = pytest.importorskip("matplotlib")
    mpl.use("Agg")
    a = bar(n=4)[0]
    a.run([0.25, 0.5], monitor=Monitor(metrics={"R": reaction}))
    fig = a.monitor.plot()
    labels = [x.get_ylabel() for x in fig.axes]
    assert labels == ["dt", "iterations", "cuts", "R"]
    fig = a.monitor.plot(x="t", y="R")
    assert len(fig.axes) == 1 and fig.axes[0].get_xlabel() == "t"
    with pytest.raises(ValueError, match="no 'x'"):
        a.monitor.plot(y="x")
