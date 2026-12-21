"""
Applications without steps (D10 step 3b): build gives a list of cells
(Models), final their apparent tensors and statistics. Runs, check() of
the parameters reaching the cells, derivatives of an output of shape
(n, ...) and of statistics (forward = reverse = central differences), a
Study of it (arrays, jacobians, workers), the errors.
"""

import numpy as np
import pytest

from fempy import Analysis, Mechanics, shapes
from fempy import materials as M
from fempy.application import Application, Output, Parameter, Study
from fempy.constraints import Generalized, Macro, Periodic
from fempy.homogenization import apparent
from fempy.solvers import ConvergenceError, dofs

N = 4                                   # (elements per side)


def voxels(seed):
    """A random two-phase cell [0, 1]^2, about 40% of phase 'two'."""
    d = shapes.rectangle(1, 1, N, N)
    two = np.random.default_rng(seed).random(len(d.conec)) < 0.4
    return d.with_groups(egroups={"one": np.flatnonzero(~two),
                                  "two": np.flatnonzero(two)})


def cell(d, E2, nu2, ell, conditions):
    """A cell (a Model) under the conditions, at zero mean strain."""
    E = Macro(strain=np.zeros((2, 2)))
    mats = {"one": M.Elastic(M.isotropic(1.0, 0.3)),
            "two": M.Elastic(M.isotropic(E2, nu2))}
    if conditions == "periodic":
        X = np.asarray(d.coors)
        corner = np.flatnonzero(np.all(X == 0, axis=1))
        m = Mechanics(d, mats)
        m = Mechanics(d, mats, fixed=dofs(m.zero(), corner))
        return m.with_constraints([Periodic("left", "right", macro=E),
                                   Periodic("bottom", "top", macro=E)])
    m = Mechanics(d, mats)
    return m.with_constraints([Generalized(d.boundary, E, C=m, ell=ell)])


class Cells(Application):
    """An ensemble of n random cells: their apparent tensors (n, 2, 2,
    2, 2), the mean and the scatter."""

    name, version = "cells", "1"
    parameters = [Parameter("E2", 10.0, (2.0, 20.0)),
                  Parameter("nu2", 0.2, (0.1, 0.4)),
                  Parameter("ell", 0.3, (0.1, 1.0))]
    outputs = [Output("C_app"), Output("C_mean"), Output("C_std")]

    def setup(self, n=3, seed=0, conditions="generalized"):
        self.domains = [voxels(seed + i) for i in range(n)]
        self.conditions = conditions

    def build(self, p):
        return [cell(d, p["E2"], p["nu2"], p["ell"], self.conditions)
                for d in self.domains]

    def final(self, cells, result):
        C = apparent(cells)
        return {"C_app": C, "C_mean": C.mean(0), "C_std": C.std(0)}


class One(Cells):
    """A single cell (a Model, not a list); fails to converge above E2
    = 15 (as a nonlinear cell would)."""

    name = "one"

    def build(self, p):
        return super().build(p)[0]

    def final(self, cell, result):
        if result.params["E2"] > 15.0:
            raise ConvergenceError("no convergence (E2 > 15)")
        C = apparent(cell)
        return {"C_app": C, "C_mean": C, "C_std": 0 * C}


def test_run_and_check():
    """A run: the tensors of the cells one by one, the statistics over
    them; no steps (times empty, t_end None); check() passes, and finds
    ell lost under periodic conditions (it does not reach the cells)."""
    app = Cells()
    assert app.stepless and app.times is None
    r = app.run(E2=12.0)
    assert r.status == "ok", r.message
    assert r.times.shape == (0,) and r.t_end is None
    C = r.outputs["C_app"]
    assert C.shape == (3, 2, 2, 2, 2)
    p = app.values(E2=12.0)
    for i, d in enumerate(app.domains):
        Ci = apparent(cell(d, 12.0, p["nu2"], p["ell"], "generalized"))
        np.testing.assert_allclose(C[i], Ci, atol=1e-13)
    np.testing.assert_allclose(r.outputs["C_mean"], C.mean(0), atol=1e-14)
    np.testing.assert_allclose(r.outputs["C_std"], C.std(0), atol=1e-14)
    assert r.outputs["C_std"][0, 0, 0, 0] > 1e-3      # (cells differ)
    assert app.check() is app
    with pytest.raises(ValueError, match=r"\['ell'\] do not reach"):
        Cells(conditions="periodic").check()
    one = One().run()
    assert one.status == "ok"
    np.testing.assert_allclose(one.outputs["C_app"],
                               app.run().outputs["C_app"][0], atol=1e-13)


@pytest.mark.parametrize("output", ["C_app", "C_std"])
def test_jacobian(output):
    """d output / d (E2, nu2, ell): forward = reverse = central
    differences, for the tensors of the cells (n, ...) and for their
    scatter."""
    app = Cells()
    wrt = ["E2", "nu2", "ell"]
    v, dF = app.jacobian(output, wrt)
    v2, dR = app.jacobian(output, wrt, mode="reverse")
    assert v.shape == app.run().outputs[output].shape
    np.testing.assert_allclose(v2, v, atol=1e-14)
    h = 1e-5
    for n in wrt:
        assert dF[n].shape == v.shape
        np.testing.assert_allclose(dR[n], dF[n], atol=1e-11)
        p = app.values()
        fd = (app.run({**p, n: p[n] + h}).outputs[output]
              - app.run({**p, n: p[n] - h}).outputs[output]) / (2 * h)
        np.testing.assert_allclose(dF[n], fd, rtol=1e-6, atol=1e-8)
    assert np.abs(dF["E2"]).max() > 1e-3


def test_failed_and_errors(tmp_path):
    """A ConvergenceError in final: status 'failed', no derivative (also
    from a Study); the kinds of build and outputs checked."""
    one = One()
    r = one.run(E2=16.0)
    assert r.status == "failed" and "E2 > 15" in r.message
    assert np.isnan(r.outputs["C_app"])
    with pytest.raises(ValueError, match="did not converge"):
        one.jacobian("C_mean", ["E2"], params={"E2": 16.0})
    st = Study(one, tmp_path, free=["E2"])
    st.add([{"E2": 16.0}, {"E2": 10.0}])
    st.run()
    es = st.jacobians("C_mean")
    assert [e["status"] for e in es] == ["failed", "ok"]
    assert "stored run failed (no convergence (E2 > 15))" in \
        es[0]["message"]

    class Steps(Cells):
        outputs = Cells.outputs + [Output("force", per="step")]
    with pytest.raises(ValueError, match="need the times of the steps"):
        Steps()

    class Stepping(Cells):                          # (an Analysis)
        def build(self, p):
            return Analysis(super().build(p)[0])
    r = Stepping().run()
    assert r.status == "error" and "builds a Model or a list" in r.message

    class Stepped(Cells):                           # (times, Models)
        def setup(self, **options):
            super().setup(**options)
            self.times = [1.0]
    r = Stepped().run()
    assert r.status == "error" and "builds an Analysis" in r.message
    with pytest.raises(TypeError, match="builds an Analysis"):
        Stepped().check()


# (CI runners: one physical core, the workers share it)
@pytest.mark.filterwarnings("ignore:Study.run.*share:UserWarning")
def test_study(tmp_path):
    """A Study over the materials: Y (m, n, ...) of the stored runs, the
    same by two workers; the stored jacobians of a statistic those of
    Application.jacobian (by workers: test_study)."""
    app = Cells(n=2)
    one = Study(app, tmp_path / "one", free=["E2", "nu2"])
    two = Study(app, tmp_path / "two", free=["E2", "nu2"])
    pts = one.sample(4, seed=0)
    two.sample(4, seed=0)
    assert [r.status for r in one.run()] == ["ok"] * 4
    assert [r.status for r in two.run(workers=2)] == ["ok"] * 4
    X, Y = one.arrays("C_app")
    assert X.shape == (4, 2) and Y.shape == (4, 2, 2, 2, 2, 2)
    np.testing.assert_allclose(Y[1], app.run(pts[1]).outputs["C_app"],
                               atol=1e-13)
    np.testing.assert_allclose(two.arrays("C_app")[1], Y, atol=1e-13)
    r = one.load(one.key(pts[0]))
    assert r.status == "ok" and r.outputs["C_std"].shape == (2, 2, 2, 2)
    es = one.jacobians("C_mean")
    assert [e["status"] for e in es] == ["ok"] * 4
    _, V, J = one.jacobian_arrays("C_mean")
    assert V.shape == (4, 2, 2, 2, 2) and J.shape == (4, 2, 2, 2, 2, 2)
    v, d = app.jacobian("C_mean", ["E2", "nu2"], params=pts[2])
    np.testing.assert_allclose(V[2], v, atol=1e-13)
    np.testing.assert_allclose(J[2], np.stack([d["E2"], d["nu2"]], -1),
                               atol=1e-12)
