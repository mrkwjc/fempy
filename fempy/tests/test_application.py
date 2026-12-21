"""Application: a fixed model with parameters and outputs; runs with a
status (ok, failed: a criterion or a limit point, error), check() of the
parameters reaching the model and of one structure."""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, Dirichlet, Heat, Load, Material, nField, of,
                   shapes)
from fempy import materials as M
from fempy.application import Application, Output, Parameter, Result

C = M.isotropic(200e3, 0.3)
TIMES = [0.25, 0.5, 1.0]


def plastic(x, sy, H):
    """A plastic law of traced parameters (defined once)."""
    return M.Plastic(C, M.Mises(sy), H=H)


class Bar(Application):
    """A necked bar pulled at its right end (0.02 at t = 1)."""

    name, version = "bar", "1"
    parameters = [Parameter("sy", 250.0, (200.0, 300.0), "MPa"),
                  Parameter("H", 2e3, (1e2, 1e4), "MPa", scale="log")]
    outputs = [Output("force", per="step", unit="N"), Output("peak")]

    def setup(self, n=6, times=TIMES):
        def neck(x):
            return x * np.c_[np.ones(len(x)),
                             1 - 0.2 * np.exp(-(x[:, 0] - 5) ** 2)]
        self.domain = shapes.rectangle(10, 1, nx=n, ny=2, etype="quad8",
                                       map=neck)
        self.times = times

    def constraints(self):
        return [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
                Dirichlet("right", 0.02, comps=0, amplitude=lambda t: t)]

    def build(self, p):
        return Analysis(self.domain, M.Plastic(C, M.Mises(p["sy"]), H=p["H"]),
                        constraints=self.constraints())

    def record(self, an):
        return {"force": an.reaction["right"][:, 0].sum()}

    def final(self, an, result):
        return {"peak": jnp.nanmax(result.outputs["force"])}


def test_run_as_analysis():
    """The outputs = the same Analysis run by hand; the defaults, given
    values, the Result."""
    app = Bar()
    r = app.run(sy=260.0)
    assert isinstance(r, Result) and r.status == "ok" and r.message == ""
    assert r.params == {"sy": 260.0, "H": 2e3}
    np.testing.assert_array_equal(r.times, TIMES)
    assert r.t_end == 1.0 and r.wall > 0
    an = app.build({"sy": 260.0, "H": 2e3})
    an.run(TIMES, record=())
    f = r.outputs["force"]
    assert f.shape == (3,)
    np.testing.assert_allclose(f[-1], an.reaction["right"][:, 0].sum(),
                               rtol=1e-12)
    np.testing.assert_allclose(r.outputs["peak"], f.max())
    assert app.run(sy=280.0).outputs["force"][-1] > f[-1]
    assert repr(app) == "Bar()" and "status='ok'" in repr(r)


class Criterion(Bar):
    def failed(self, an):
        return float(an.reaction["right"][:, 0].sum()) > 150.0


def test_failure_criterion_ends_the_run():
    """failed(an): 'failed', the outputs NaN after the step that failed
    (it is recorded), final still called."""
    r = Criterion().run()
    assert r.status == "failed" and r.message == "the failure criterion"
    f = r.outputs["force"]
    assert r.t_end == 0.5 and np.isfinite(f[:2]).all() and np.isnan(f[2])
    assert f[1] > 150.0 and r.outputs["peak"] == f[1]


class Pulled(Bar):
    """Perfectly plastic, pulled by a force beyond its capacity (the neck
    carries about 0.8 sy per unit height): no equilibrium."""

    parameters = [Parameter("sy", 250.0), Parameter("q", 300.0)]

    def setup(self):
        super().setup(times=[0.5, 1.0, 1.5])

    def build(self, p):
        return Analysis(
            self.domain, M.Plastic(C, M.Mises(p["sy"])), constraints=[
                Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)],
            loads=[Load("right", [p["q"], 0.0], amplitude=lambda t: t)],
            cutback=2)


def test_limit_point_is_a_failure():
    r = Pulled().run()
    assert r.status == "failed" and "no convergence" in r.message
    assert r.t_end == 0.5 and np.isnan(r.outputs["force"][1:]).all()


class Broken(Bar):
    def record(self, an):
        return {"strength": 1.0}


def test_errors():
    r = Broken().run()                  # (a bug: status 'error')
    assert r.status == "error" and "record gave ['strength']" in r.message
    assert np.isnan(r.outputs["peak"]) and r.t_end == 0.25
    with pytest.raises(ValueError, match="unknown parameters"):
        Bar().run(E=1.0)
    with pytest.raises(TypeError, match="unknown options"):
        Application(n=3)
    with pytest.raises(ValueError, match="self.times"):
        type("NoTimes", (Application,), {"outputs": [Output("f", "step")]})()
    with pytest.raises(ValueError, match="not empty"):
        Bar(times=[])
    with pytest.raises(ValueError, match="must increase"):
        Bar(times=[0.5, 0.25])
    with pytest.raises(ValueError, match="outside the bounds"):
        Parameter("a", 5.0, (0.0, 1.0))
    with pytest.raises(ValueError, match="positive"):
        Parameter("a", 1.0, (0.0, 2.0), scale="log")
    with pytest.raises(ValueError, match="per"):
        Output("a", per="cycle")
    with pytest.raises(ValueError, match="repeated"):
        type("Twice", (Bar,), {"parameters": [Parameter("a", 1.0)] * 2})()


class Closure(Bar):
    """H read from the instance, not from p: it never reaches the model."""

    def setup(self, **kw):
        super().setup(**kw)
        self.H = 2e3

    def build(self, p):
        return Analysis(self.domain, M.Plastic(C, M.Mises(p["sy"]), H=self.H),
                        constraints=self.constraints())


class NewFunction(Bar):
    """A function made in build: a new structure per run."""

    def build(self, p):
        law = of("x", lambda x, sy, H: M.Plastic(C, M.Mises(sy), H=H), p["sy"],
                 p["H"])
        return Analysis(self.domain, Material(solid=law),
                        constraints=self.constraints())


class OnceFunction(Bar):
    def build(self, p):
        return Analysis(self.domain,
                        Material(solid=of("x", plastic, p["sy"], p["H"])),
                        constraints=self.constraints())


def test_check():
    assert Bar().check() is not None
    assert OnceFunction().check() is not None
    with pytest.raises(ValueError, match=r"\['H'\] do not reach"):
        Closure().check()
    with pytest.raises(ValueError, match="differ in structure"):
        NewFunction().check()


class Cooling(Application):
    """A plate that cools through its left side from the temperature T0."""

    name = "cooling"
    parameters = [Parameter("T0", 10.0), Parameter("k", 1.0)]
    outputs = [Output("T", per="step")]

    def setup(self):
        self.domain = shapes.rectangle(1.0, 1.0, nx=2, ny=1)
        self.times = [0.1, 0.2]

    def build(self, p):
        T = nField(self.domain, p["T0"] * jnp.ones(self.domain.nnode))
        return Analysis(Heat(
            self.domain, Material(heat=M.Fourier(p["k"]), rho=1.0, c=1.0),
            constraints=[Dirichlet("left", 0.0)]), u=T)

    def record(self, an):
        return {"T": an.u["right"].mean()}


def test_check_initial_condition():
    """A parameter of the initial solution only reaches the analysis (an
    error before), and its derivative is right (T is linear in T0)."""
    app = Cooling()
    assert app.check() is app
    value, d = app.jacobian("T", ["T0"])
    np.testing.assert_allclose(d["T0"], value / 10.0, rtol=1e-9)


def conductivity(T, k0, k1):
    """Fourier with k = k0 + k1 T (defined once)."""
    return M.Fourier(k0 + k1 * T)


def ramp(t):
    return t


class Rod(Application):
    """Nonlinear steady heat conduction (k of T: newton iterates) in a
    plate, T from 0 to 100 t on its right side: the heat flow through
    it. Cheap to trace (the derivative tests; the derivatives through a
    plastic history: test_analysis, test_history)."""

    name = "rod"
    parameters = [Parameter("k0", 1.0, (0.5, 2.0)),
                  Parameter("k1", 0.01, (1e-3, 1e-1), scale="log")]
    outputs = [Output("flow", per="step"), Output("peak")]

    def setup(self):
        self.domain = shapes.rectangle(1.0, 1.0, nx=2, ny=1)
        self.times = TIMES

    def build(self, p, **kw):
        law = of("T", conductivity, p["k0"], p["k1"])
        return Analysis(Heat(self.domain, Material(heat=law), constraints=[
            Dirichlet("left", 0.0),
            Dirichlet("right", 100.0, amplitude=ramp)]), **kw)

    def record(self, an):
        return {"flow": an.reaction["right"].sum()}

    def final(self, an, result):
        return {"peak": jnp.nanmax(result.outputs["flow"])}


def conductivity2(T, k0, k1, k2):
    """k = k0 + (k1 + k2) T / 2: Rod's with k2 = k1."""
    return M.Fourier(k0 + 0.5 * (k1 + k2) * T)


class Rod2(Rod):
    """Rod with k1 the mean of k1 and k2: with k2 tied to k1 it is Rod."""

    name = "rod2"
    parameters = Rod.parameters + [Parameter("k2", 0.01, (1e-3, 1e-1),
                                             scale="log")]

    def build(self, p, **kw):
        law = of("T", conductivity2, p["k0"], p["k1"], p["k2"])
        return Analysis(Heat(self.domain, Material(heat=law), constraints=[
            Dirichlet("left", 0.0),
            Dirichlet("right", 100.0, amplitude=ramp)]), **kw)


def fd(app, output, name, h, at=-1, **p):
    """Central differences of an output of run (at a step or per run)."""
    p = app.values(p)

    def value(v):
        out = app.run({**p, name: v}).outputs[output]
        return out if at is None or out.ndim == 0 else out[at]
    return (value(p[name] + h) - value(p[name] - h)) / (2 * h)


def test_derivatives():
    """d flow / d (k0, k1) at the last step, forward = reverse = finite
    differences; the whole series; an output per run (the peak); the
    objective in the unit cube (k1 on a log scale) against differences
    in z. (One test: the derivative runs are traced once.)"""
    app = Rod()
    v, d = app.jacobian("flow", ["k0", "k1"])
    v2, d2 = app.jacobian("flow", ["k0", "k1"], mode="reverse")
    np.testing.assert_allclose(v, app.run().outputs["flow"][-1],
                               rtol=1e-12)
    for n, h in (("k0", 1e-4), ("k1", 1e-6)):
        np.testing.assert_allclose(d[n], d2[n], rtol=1e-10)
        np.testing.assert_allclose(d[n], fd(app, "flow", n, h), rtol=1e-6)
    assert abs(d["k0"]) > 0 and abs(d["k1"]) > 0
    v, d = app.jacobian("flow", ["k1"], at=None)
    assert v.shape == d["k1"].shape == (3,)
    np.testing.assert_allclose(d["k1"], fd(app, "flow", "k1", 1e-6,
                                           at=None), rtol=1e-6)
    v, d = app.grad("peak", ["k0"], mode="reverse")
    np.testing.assert_allclose(d["k0"], fd(app, "peak", "k0", 1e-4),
                               rtol=1e-6)
    f = app.objective("peak", ["k0", "k1"])
    z = f.to_unit({"k0": 1.25, "k1": 0.01})
    np.testing.assert_allclose(z, [0.5, 0.5])
    value, g = f(z)
    np.testing.assert_allclose(value, app.run(k0=1.25).outputs["peak"],
                               rtol=1e-12)
    pars = {q.name: q for q in app.parameters}

    def peak(z):                        # (the value alone: a run)
        return app.run({n: float(pars[n].from_unit(zi)) for n, zi in
                        zip(f.free, z)}).outputs["peak"]
    for i in range(2):
        e = np.eye(2)[i] * 1e-5
        np.testing.assert_allclose(g[i], (peak(z + e) - peak(z - e)) / 2e-5,
                                   rtol=1e-6)


class Rough(Rod):
    outputs = Rod.outputs + [Output("first", smooth=False)]

    def final(self, an, result):
        return {"peak": jnp.nanmax(result.outputs["flow"]),
                "first": result.times[0]}


class Stuck(Rod):
    """One newton iteration, no step cuts: no convergence."""

    def build(self, p):
        return super().build(p, maxiter=1, cutback=0)


class Hot(Rod):
    """Rod failing once the flow exceeds 105 (k0 = 1: at t = 1, k0 = 1.9:
    at t = 0.5, k0 = 0.5: never); its runs (builds) counted."""

    name = "hot"
    builds = 0

    def build(self, p, **kw):
        type(self).builds += 1
        return super().build(p, **kw)

    def failed(self, an):
        return float(an.reaction["right"].sum()) > 105.0


def test_derivatives_and_failure_criterion():
    """A plain run checks the criterion first (it cannot be evaluated
    under differentiation): no derivative once it is met, up to the last
    step needed (an output per run: all of them)."""
    app = Hot()
    Hot.builds = 0
    v, d = app.jacobian("flow", ["k0"], at=1)
    assert Hot.builds == 3      # (the check run, the twin, the traced)
    v0, d0 = Rod().jacobian("flow", ["k0"], at=1)
    assert v == v0 and d["k0"] == d0["k0"]
    for kw in ({"at": -1}, {"at": [0, 2]}, {"mode": "reverse"}):
        with pytest.raises(ValueError, match="failure criterion .t = 1."):
            app.jacobian("flow", ["k0"], **kw)
    with pytest.raises(ValueError, match="failure criterion .t = 0.5."):
        app.grad("peak", ["k0"], k0=1.9)
    app.grad("peak", ["k0"], k0=0.5)


def test_derivative_errors():
    with pytest.raises(ValueError, match="not a scalar"):
        Rod().grad("flow", at=None)     # (before any run)
    with pytest.raises(ValueError, match="not smooth"):
        Rough().grad("first")
    with pytest.raises(ValueError, match="no output"):
        Rod().grad("stress")
    with pytest.raises(ValueError, match="unknown parameters"):
        Rod().grad("peak", ["E"])
    assert Stuck().run().status == "failed"
    with pytest.raises(ValueError, match="did not converge"):
        Stuck().grad("flow", ["k0"])
    with pytest.raises(ValueError, match="no bounds"):
        Pulled().objective("peak", ["q"])
    with pytest.raises(ValueError, match="mode"):
        Rod().grad("peak", mode="central")


def test_steps_selected():
    """'at' an index array or a mask of the steps: those steps (the run
    up to the last); the derivatives of a run up to step 2 of 3."""
    app = Rod()
    flow = app.run().outputs["flow"]
    v, d = app.jacobian("flow", ["k1"], at=[0, 1])
    v2, d2 = app.jacobian("flow", ["k1"], at=np.array([True, True, False]))
    np.testing.assert_allclose(v, flow[:2], rtol=1e-12)
    np.testing.assert_allclose(v2, v, rtol=1e-12)
    np.testing.assert_allclose(d2["k1"], d["k1"], rtol=1e-9)
    np.testing.assert_allclose(d["k1"], fd(app, "flow", "k1", 1e-6,
                                           at=None)[:2], rtol=1e-6)
    with pytest.raises(ValueError, match="mask of the steps"):
        app.jacobian("flow", ["k1"], at=[True, False])
    with pytest.raises(ValueError, match="no steps"):
        app.jacobian("flow", ["k1"], at=[False] * 3)
    with pytest.raises(ValueError, match="steps"):
        app.jacobian("flow", ["k1"], at=[0, 3])


def test_fit():
    """Least squares: the parameters of noise-free data recovered from a
    start off by x2 (k1 on a log scale); J = the jacobian / sigma at the
    fit, cov = (J^T J)^-1; NaN data = those steps left out; one free
    parameter of an output per run; the errors."""
    app = Rod()
    true = {"k0": 1.6, "k1": 0.03}
    data = app.run(true).outputs["flow"]
    sigma = np.array([0.5, 1.0, 2.0])
    f = app.fit("flow", data, ["k0", "k1"], sigma=sigma,
                x0={"k0": 0.8, "k1": 0.015})
    assert f.success and f.free == ["k0", "k1"] and f.at_bound == []
    for n in true:
        np.testing.assert_allclose(f.x[n], true[n], rtol=1e-7)
        assert f.params[n] == f.x[n]
    assert f.m == 3 and f.dof == 1 and f.cost < 1e-12
    np.testing.assert_allclose(f.value, data, rtol=1e-9)
    _, d = app.jacobian("flow", ["k0", "k1"], at=None, params=f.params)
    np.testing.assert_allclose(f.J, np.c_[d["k0"], d["k1"]] / sigma[:, None],
                               rtol=1e-12)
    np.testing.assert_allclose(f.cov, np.linalg.inv(f.J.T @ f.J),
                               rtol=1e-8)
    np.testing.assert_allclose(np.diag(f.corr), 1.0)
    assert f.std["k0"] == pytest.approx(np.sqrt(f.cov[0, 0]))
    assert "k1" in f.summary() and "Fit('rod'" in repr(f)

    gap = data.copy()
    gap[1] = np.nan
    g = app.fit("flow", gap, ["k1"], params={"k0": 1.6})
    h = app.fit("flow", data[[0, 2]], ["k1"], at=[0, 2],
                params={"k0": 1.6})
    assert g.m == h.m == 2 and np.isnan(g.residuals[1])
    np.testing.assert_allclose([g.x["k1"], h.x["k1"]], 0.03, rtol=1e-7)
    p = app.fit("peak", data[-1], ["k1"], params={"k0": 1.6})
    np.testing.assert_allclose(p.x["k1"], 0.03, rtol=1e-7)

    with pytest.raises(ValueError, match="outside the bounds"):
        app.fit("flow", data, ["k0"], x0={"k0": 3.0})
    with pytest.raises(ValueError, match="not free"):
        app.fit("flow", data, ["k0"], x0={"k1": 0.02})
    with pytest.raises(ValueError, match="shape"):
        app.fit("flow", data[:2], ["k0"])
    with pytest.raises(ValueError, match="no bounds"):
        Pulled().fit("peak", 1.0, ["q"])
    with pytest.raises(ValueError, match="not smooth"):
        Rough().fit("first", 0.25, ["k0"])


def prior_sum_grad(app, output, data, free, sigma, prior, z, params=None,
                   h=1e-6):
    """Central differences in z of the sum minimized by fit with a prior:
    sum(((output - data) / sigma)^2) / 2 + |L (z - m)|^2 / 2 (prior:
    (mean, cov), L^T L = cov^-1, or {"mean": ..., "L": ...}); at the fit
    and 0.01 off it (the scale: the noise of the runs' newton tolerance
    ~1e-6 at the fit)."""
    pars = {q.name: q for q in app.parameters}
    base = app.values(params)
    if isinstance(prior, dict):
        mean, L = prior["mean"], np.asarray(prior["L"])
    else:
        mean, cov = prior
        L = np.linalg.inv(np.linalg.cholesky(cov))

    def total(z):
        p = {**base, **{n: float(pars[n].from_unit(zi))
                        for n, zi in zip(free, z)}}
        v = np.asarray(app.run(p).outputs[output])
        c = L @ (z - (mean(v)[0] if callable(mean) else mean))
        return 0.5 * np.sum(((v - data) / sigma) ** 2) + 0.5 * c @ c

    def grad(z):
        return np.array([(total(z + e) - total(z - e)) / (2 * h)
                         for e in np.eye(len(z)) * h])
    return np.abs(grad(z)).max(), np.abs(grad(z + 0.01)).max()


def test_fit_prior():
    """A Gaussian prior of z (MAP): the fit at the minimum of the data
    and prior sums (finite differences), also with an adaptive mean (a
    function of the output: its derivative through the output's
    Jacobian; an output per step and per run); the prior's residuals,
    cost and cov = (J^T J + J_prior^T J_prior)^-1; a weak prior = none, a
    strong one = its mean; variances = a diagonal cov; a constant
    adaptive mean = the fixed one; the errors."""
    app = Rod()
    free = ["k0", "k1"]
    data = app.run({"k0": 1.6, "k1": 0.03}).outputs["flow"] \
        + np.array([2.0, -3.0, 5.0])
    sigma, tol = 2.0, dict(xtol=1e-14, ftol=1e-14, gtol=1e-14)
    zm = np.array([0.4, 0.5])
    cov = np.array([[0.02, 0.006], [0.006, 0.03]])
    A = np.array([[1e-3, 0.0, 5e-4], [0.0, 1e-3, -2e-4]])
    b = np.array([0.2, 0.3])
    adaptive = (lambda v: (A @ v + b, A), cov)
    fits = {}
    for name, prior in (("fixed", (zm, cov)), ("adaptive", adaptive)):
        f = fits[name] = app.fit("flow", data, free, sigma=sigma,
                                 prior=prior, **tol)
        assert f.success and f.at_bound == []
        g, g_off = prior_sum_grad(app, "flow", data, free, sigma, prior,
                                  f.z)
        assert g < 1e-8 * g_off, (name, g, g_off)
        m = zm if name == "fixed" else A @ f.value + b
        L = np.linalg.inv(np.linalg.cholesky(cov))
        np.testing.assert_allclose(f.prior_mean, m, rtol=1e-12)
        np.testing.assert_allclose(f.prior_residuals, L @ (f.z - m),
                                   rtol=1e-10)
        assert f.cost_prior == pytest.approx(
            0.5 * (f.z - m) @ np.linalg.solve(cov, f.z - m), rel=1e-10)
        H = f.J.T @ f.J + f.J_prior.T @ f.J_prior
        np.testing.assert_allclose(f.cov, np.linalg.inv(H), rtol=1e-8)
        assert "prior" in f.summary()
    assert not np.allclose(fits["fixed"].z, fits["adaptive"].z, atol=1e-3)

    p = app.fit("peak", data[-1], ["k1"], params={"k0": 1.6}, sigma=sigma,
                prior=(lambda v: (np.array([0.3 + 1e-3 * v]),
                                  np.array([1e-3])), [0.01]), **tol)
    g, g_off = prior_sum_grad(
        app, "peak", data[-1], ["k1"], sigma,
        (lambda v: (np.array([0.3 + 1e-3 * v]),), [[0.01]]), p.z,
        params={"k0": 1.6})
    assert p.success and g < 1e-8 * g_off

    none = app.fit("flow", data, free, sigma=sigma, **tol)
    assert none.prior_mean is None and none.cost_prior == 0.0
    weak = app.fit("flow", data, free, sigma=sigma, prior=(zm, cov * 1e8),
                   **tol)
    np.testing.assert_allclose(weak.z, none.z, rtol=1e-5)
    strong = app.fit("flow", data, free, sigma=sigma,
                     prior=(zm, cov * 1e-10), **tol)
    np.testing.assert_allclose(strong.z, zm, atol=1e-6)
    diag = app.fit("flow", data, free, sigma=sigma, prior=(zm, [0.02, 0.03]),
                   **tol)
    full = app.fit("flow", data, free, sigma=sigma,
                   prior=(zm, np.diag([0.02, 0.03])), **tol)
    np.testing.assert_allclose(diag.z, full.z, rtol=1e-12)
    const = app.fit("flow", data, free, sigma=sigma,
                    prior=(lambda v: (zm, np.zeros((2,) + v.shape)), cov),
                    **tol)
    np.testing.assert_allclose(const.z, fits["fixed"].z, rtol=1e-10)

    with pytest.raises(ValueError, match="prior is"):
        app.fit("flow", data, free, prior=(zm, cov, 1))
    with pytest.raises(ValueError, match="prior cov of shape"):
        app.fit("flow", data, free, prior=(zm, np.ones(3)))
    with pytest.raises(ValueError, match="positive definite"):
        app.fit("flow", data, free, prior=(zm, [[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError, match="prior mean of shape"):
        app.fit("flow", data, free, prior=([0.5], cov))
    with pytest.raises(ValueError, match="mean.value."):
        app.fit("flow", data, free, prior=(lambda v: (zm, np.zeros(2)), cov))


def test_fit_prior_L():
    """A prior by L (c = L (z - m)): the cov form as a dict and as L =
    cov^-1/2 the same fit; L of fewer rows than parameters (a difference
    of z: no prior of their mean): the fit at the minimum of the sum
    (finite differences), cov = (J^T J + J_prior^T J_prior)^-1, a strong
    one: equal z; the errors."""
    app = Rod()
    free = ["k0", "k1"]
    data = app.run({"k0": 1.6, "k1": 0.03}).outputs["flow"] \
        + np.array([2.0, -3.0, 5.0])
    sigma, tol = 2.0, dict(xtol=1e-14, ftol=1e-14, gtol=1e-14)
    zm = np.array([0.4, 0.5])
    cov = np.array([[0.02, 0.006], [0.006, 0.03]])
    Lc = np.linalg.inv(np.linalg.cholesky(cov))
    zs = [app.fit("flow", data, free, sigma=sigma, prior=p, **tol).z
          for p in ((zm, cov), {"mean": zm, "cov": cov},
                    {"mean": zm, "L": Lc})]
    np.testing.assert_allclose(zs[1], zs[0], rtol=1e-12)
    np.testing.assert_allclose(zs[2], zs[0], rtol=1e-10)

    D = np.array([[1.0, -1.0]])
    prior = {"mean": np.zeros(2), "L": D / 0.05}
    f = app.fit("flow", data, free, sigma=sigma, prior=prior, **tol)
    g, g_off = prior_sum_grad(app, "flow", data, free, sigma, prior, f.z)
    assert f.success and g < 1e-6 * g_off, (g, g_off)
    assert f.J_prior.shape == (1, 2) and f.prior_residuals.shape == (1,)
    H = f.J.T @ f.J + f.J_prior.T @ f.J_prior
    np.testing.assert_allclose(f.cov, np.linalg.inv(H), rtol=1e-8)
    strong = app.fit("flow", data, free, sigma=sigma,
                     prior={"mean": np.zeros(2), "L": D / 1e-5}, **tol)
    assert abs(strong.z[0] - strong.z[1]) < 1e-4

    for bad in ({"mean": zm}, {"mean": zm, "cov": cov, "L": Lc},
                {"cov": cov, "L": Lc}):
        with pytest.raises(ValueError, match="prior is"):
            app.fit("flow", data, free, prior=bad)
    for L in (np.ones((1, 3)), np.ones(2), [[np.nan, 1.0]],
              np.ones((0, 2))):
        with pytest.raises(ValueError, match="prior L of shape"):
            app.fit("flow", data, free, prior={"mean": zm, "L": L})


def test_fit_tie():
    """A tied parameter = its free one: Rod2 with k2 tied to k1 = Rod (the
    fit, J: the derivatives summed, cov; also with a prior), its value in
    params, the summary; the errors."""
    data = Rod().run({"k0": 1.6, "k1": 0.03}).outputs["flow"] \
        + np.array([2.0, -3.0, 5.0])
    free, tie = ["k0", "k1"], {"k2": "k1"}
    kw = dict(sigma=2.0, x0={"k0": 0.8, "k1": 0.015}, xtol=1e-14,
              ftol=1e-14, gtol=1e-14)
    prior = (np.array([0.4, 0.5]), np.array([[0.02, 0.006],
                                             [0.006, 0.03]]))
    for pr in (None, prior):
        a = Rod().fit("flow", data, free, prior=pr, **kw)
        b = Rod2().fit("flow", data, free, prior=pr, tie=tie, **kw)
        assert b.success and b.tie == tie
        assert b.params["k2"] == b.x["k1"] != Rod2().values()["k2"]
        np.testing.assert_allclose(b.z, a.z, rtol=1e-10)
        np.testing.assert_allclose(b.J, a.J, rtol=1e-10)
        np.testing.assert_allclose(b.cov, a.cov, rtol=1e-8)
    assert "(= k1)" in b.summary()

    app = Rod2()
    with pytest.raises(ValueError, match="unknown"):
        app.fit("flow", data, free, tie={"k3": "k1"})
    with pytest.raises(ValueError, match="are free"):
        app.fit("flow", data, free, tie={"k1": "k0"})
    with pytest.raises(ValueError, match="not free"):
        app.fit("flow", data, ["k0"], tie={"k2": "k1"})
    with pytest.raises(ValueError, match="x0 of parameters not free"):
        app.fit("flow", data, free, tie=tie, x0={"k2": 0.02})


def test_fit_derivatives():
    """A model of the derivatives (defect correction): the exact ones
    (the jacobian) give fit's result; approximate ones (fixed at one point,
    their directions perturbed; no jacobian of the application called) the
    parameters of noise-free data, with noise a point where the
    approximate gradient J^T r vanishes, near the least squares; the
    errors."""
    app = Rod()
    true = {"k0": 1.6, "k1": 0.03}
    clean = app.run(true).outputs["flow"]
    noisy = clean + np.array([2.0, -3.0, 5.0])
    free = ["k0", "k1"]
    kw = dict(sigma=2.0, x0={"k0": 0.8, "k1": 0.015}, xtol=1e-14,
              ftol=1e-14, gtol=1e-14)

    def exact(p, v):
        value, d = app.jacobian("flow", free, at=None, params=p)
        np.testing.assert_allclose(v, value, rtol=1e-12)
        return d

    a = app.fit("flow", noisy, free, **kw)
    b = app.fit("flow", noisy, free, derivatives=exact, **kw)
    np.testing.assert_allclose(b.z, a.z, rtol=1e-8)
    np.testing.assert_allclose(b.J, a.J, rtol=1e-8)

    _, d0 = app.jacobian("flow", free, at=None, params=true)
    w = 1.0 + 0.3 * np.cos(np.arange(clean.size))

    def rough(p, v):
        return {"k0": 1.3 * d0["k0"] * w, "k1": 0.8 * d0["k1"] * w[::-1]}

    app.jacobian = None                         # (not called)
    c = app.fit("flow", clean, free, derivatives=rough, **kw)
    for n in true:
        np.testing.assert_allclose(c.x[n], true[n], rtol=1e-7)
    f = app.fit("flow", noisy, free, derivatives=rough, **kw)
    assert f.success
    # (on the scale of the columns of J and of the residuals)
    scale = np.linalg.norm(f.J, axis=0) * np.linalg.norm(f.residuals)
    assert np.all(np.abs(f.J.T @ f.residuals) <= 1e-10 * scale)
    np.testing.assert_allclose(f.z, a.z, rtol=0.05)
    assert not np.allclose(f.z, a.z, rtol=1e-6)

    with pytest.raises(ValueError, match="a callable"):
        Rod().fit("flow", clean, free, derivatives=d0)
    with pytest.raises(ValueError, match="without"):      # (tied k2)
        Rod2().fit("flow", clean, free, tie={"k2": "k1"},
                   derivatives=lambda p, v: d0)
    with pytest.raises(ValueError, match="shape"):
        Rod().fit("flow", clean, free,
                  derivatives=lambda p, v: {n: x[:2] for n, x in d0.items()})


class Layers(Bar):
    """Two element groups (two materials: subdomains of the domain)."""

    def setup(self, **kw):
        super().setup(**kw)
        x = np.asarray(self.domain.xe.data)[:, 0]
        self.domain = self.domain.with_groups(egroups={"a": x < 5,
                                                       "b": x > 5})

    def build(self, p):
        return Analysis(self.domain, {"a": M.Plastic(C, M.Mises(p["sy"]),
                                                     H=p["H"]),
                                      "b": M.Elastic(C)},
                        constraints=self.constraints())


def test_element_groups_keep_the_structure():
    """A subdomain of the same elements is the same topology (static
    data compared by identity): a model with element groups built again
    has one structure (one compilation for all runs)."""
    d = Layers().domain
    assert d.subdomain("a")._topo is d.subdomain("a")._topo
    assert d.subdomain("a")._topo is not d.subdomain("b")._topo
    Layers().check()


def test_fit_bounds():
    """Bounds given to a fit in place of the parameters': the fit stops at
    them (at_bound), the unit coordinates are theirs, the others and the
    application keep their own; wider ones reach what the parameters' do
    not; the prior in their coordinates; the start within them."""
    app = Rod()
    y = app.run(k0=1.5, k1=0.02).outputs["flow"]
    fit = app.fit("flow", y, ["k0", "k1"])
    assert fit.bounds == {"k0": (0.5, 2.0), "k1": (1e-3, 1e-1)}
    np.testing.assert_allclose(fit.x["k0"], 1.5, rtol=1e-6)
    low = app.fit("flow", y, ["k0", "k1"], bounds={"k0": (0.5, 1.2)})
    assert low.at_bound == ["k0"] and 1.199 < low.x["k0"] <= 1.2
    assert low.bounds == {"k0": (0.5, 1.2), "k1": (1e-3, 1e-1)}
    np.testing.assert_allclose(low.z[0], (low.x["k0"] - 0.5) / 0.7)
    assert low.x["k1"] > 0.0201                     # (it makes up for k0)
    assert [p.bounds for p in app.parameters] == [(0.5, 2.0), (1e-3, 1e-1)]
    far = app.run(k0=5.0).outputs["flow"]
    assert app.fit("flow", far, ["k0"]).at_bound == ["k0"]
    wide = app.fit("flow", far, ["k0"], bounds={"k0": (0.5, 10.0)})
    assert wide.at_bound == []
    np.testing.assert_allclose(wide.x["k0"], 5.0, rtol=1e-6)
    # a strong prior at the middle of the bounds given
    mid = app.fit("flow", y, ["k0"], params={"k1": 0.02},
                  bounds={"k0": (0.8, 1.6)}, prior=([0.5], [1e-12]))
    np.testing.assert_allclose(mid.x["k0"], 1.2, rtol=1e-4)
    # log scale: of the logarithm of the bounds given
    log = app.fit("flow", y, ["k1"], params={"k0": 1.5},
                  bounds={"k1": (5e-3, 5e-2)})
    np.testing.assert_allclose(log.z, np.log(0.02 / 5e-3) / np.log(10.0),
                               rtol=1e-6)
    for bounds, match in (({"k0": (1.1, 1.4)}, r"x0 outside .* k0 = 1 "),
                          ({"k1": (1e-3, 1.0)}, "not free"),
                          ({"k0": (2.0, 1.0)}, "lo < hi"),
                          ({"k0": 2.0}, "expected"),
                          ({"k0": (0.5, np.inf)}, "not finite")):
        with pytest.raises(ValueError, match=match):
            app.fit("flow", y, ["k0"], bounds=bounds)
    ok = app.fit("flow", y, ["k0"], x0={"k0": 1.3}, params={"k1": 0.02},
                 bounds={"k0": (1.1, 1.6)})
    np.testing.assert_allclose(ok.x["k0"], 1.5, rtol=1e-6)


class Free(Rod):
    """Rod with k0 without bounds of its own."""

    parameters = [Parameter("k0", 1.0), Rod.parameters[1]]


def test_bounds_of_a_parameter_without():
    """A parameter without bounds is fitted and optimized within those
    given; without them an error."""
    app = Free()
    y = app.run(k0=1.5).outputs["flow"]
    with pytest.raises(ValueError, match="no bounds"):
        app.fit("flow", y, ["k0"])
    fit = app.fit("flow", y, ["k0"], bounds={"k0": (0.1, 3.0)})
    np.testing.assert_allclose(fit.x["k0"], 1.5, rtol=1e-6)


class Endless(Rod):
    """Rod with k0 without an upper limit."""

    parameters = [Parameter("k0", 1.0, (0.5, np.inf)), Rod.parameters[1]]


def test_infinite_bounds():
    """Infinite bounds may be declared (the application runs), but not
    used: an error of the fit and the objective (a run that does not
    converge before), not with finite ones given."""
    app = Endless()
    r = app.run(k0=1.5)
    assert r.status == "ok"
    y = r.outputs["flow"]
    for use in (lambda: app.fit("flow", y, ["k0"]),
                lambda: app.objective("peak", ["k0"]),
                lambda: app.parameters[0].to_unit(1.0),
                lambda: app.parameters[0].from_unit(0.5)):
        with pytest.raises(ValueError, match="not finite"):
            use()
    fit = app.fit("flow", y, ["k0"], bounds={"k0": (0.5, 1e6)})
    np.testing.assert_allclose(fit.x["k0"], 1.5, rtol=1e-6)


def test_objective_bounds():
    """The objective in the unit coordinates of the bounds given: its
    value and gradient, to_unit and from_unit."""
    app = Rod()
    own = app.objective("peak", ["k0", "k1"])
    f = app.objective("peak", ["k0", "k1"], bounds={"k0": (0.0, 4.0)})
    p = {"k0": 1.3, "k1": 0.02}
    z = f.to_unit(p)
    np.testing.assert_allclose(z, [1.3 / 4.0, own.to_unit(p)[1]])
    assert f.from_unit(z) == pytest.approx(p)
    (v, g), (v0, g0) = f(z), own(own.to_unit(p))
    np.testing.assert_allclose(v, v0)
    np.testing.assert_allclose(g, g0 * [4.0 / 1.5, 1.0], rtol=1e-9)
    with pytest.raises(ValueError, match="not free"):
        app.objective("peak", ["k0"], bounds={"k1": (0.01, 0.1)})
