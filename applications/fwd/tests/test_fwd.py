"""The FWD application: its parameters reach the model, the example's
basin (examples/fwd.py), the Jacobian of the histories against finite
differences, fixed boundaries reflecting only after the P wave's return,
a measured load history, the fitting window."""

import numpy as np
import pytest

from applications.fwd import FWD


def coarse(**kw):
    return FWD(**{"refine": 0.5, "duration": 0.03, **kw})


def test_parameters_reach_the_model():
    app = coarse(duration=0.002)
    assert len(app.parameters) == 11
    app.check()


def test_the_example():
    """The basin and the delays of the peaks of examples/fwd.py."""
    app = FWD()
    assert app.domain.nelem == 943 and len(app.times) == 120
    r = app.run()
    assert r.status == "ok"
    np.testing.assert_allclose(
        r.outputs["basin"],
        [398.4, 322.7, 279.4, 228.2, 189.6, 136.8, 103.9, 82.8, 69.2],
        atol=0.05)
    np.testing.assert_allclose(
        (r.outputs["peak_time"] - 0.015) * 1e3,
        [4.5, 5.0, 5.0, 6.0, 6.5, 9.0, 11.0, 14.0, 17.0], atol=1e-9)


def test_jacobian():
    """d deflection / d parameters over all steps (forward mode: the four
    directions in one run) = central differences; E_subgrade and
    rho_subgrade also through the absorbing boundaries; the basin's
    derivative is that of its peak step."""
    app = coarse(duration=0.02)
    names = ["stiffness", "E_subgrade", "zeta", "rho_subgrade"]
    v, d = app.jacobian("deflection", names, at=None)
    for name in names:
        x = app.values()[name]
        h = 1e-3 * x
        fd = (app.run({name: x + h}).outputs["deflection"] -
              app.run({name: x - h}).outputs["deflection"]) / (2 * h)
        assert v.shape == d[name].shape == (len(app.times), 9)
        scale = np.abs(fd).max()
        assert scale > 0
        np.testing.assert_allclose(d[name], fd, rtol=0, atol=2e-5 * scale)
    b, db = app.jacobian("basin", ["stiffness"])
    i = np.argmax(v, axis=0)
    np.testing.assert_allclose(b, v[i, np.arange(9)])
    np.testing.assert_allclose(db["stiffness"],
                               d["stiffness"][i, np.arange(9)])


def test_fixed_boundaries_reflect_after_the_p_wave():
    """Fixed boundaries at 6 m: the histories as with absorbing ones until
    the P wave from the bottom returns (~38 ms: 2 x 6 m at ~300 m/s),
    then off; a stiff layer at 3 m: from ~20 ms."""
    times = coarse(duration=0.05).times
    h = {k: coarse(duration=0.05, **kw).run().outputs["deflection"]
         for k, kw in (("abs", {}), ("fixed", {"boundary": "fixed"}),
                       ("stiff", {"stiff_layer": 3.0}))}
    diff = np.abs(h["fixed"] - h["abs"]).max(1)
    assert diff[times <= 0.030].max() < 0.3
    assert diff[times > 0.045].max() > 5.0
    diff = np.abs(h["stiff"] - h["abs"]).max(1)
    assert diff[times <= 0.015].max() < 0.2
    assert diff[times > 0.025].max() > 5.0


def test_measured_load_and_window():
    """A force history sampled from the half-sine: the half-sine's
    histories (up to the linear interpolation); the window's steps."""
    t = np.linspace(0.0, 0.030, 121)
    F = 40e3 * np.sin(np.pi * t / 0.030)
    a = coarse(window=0.02)
    b = coarse(load=(t, F))
    ha, hb = (x.run().outputs["deflection"] for x in (a, b))
    assert np.abs(ha - hb).max() < 1e-3 * np.abs(ha).max()
    assert a.in_window.sum() == 40 and b.in_window.all()
    with pytest.raises(ValueError, match="boundary"):
        coarse(boundary="free")


def test_backcalculation():
    """The synthetic back-calculation (applications.fwd.backcalc) on a
    coarse mesh, 20 ms: the asphalt and the subgrade from a start off by
    x0.5 - x2, recovered within 4 standard deviations of the fit."""
    from applications.fwd.backcalc import report, study

    app = coarse(duration=0.02)
    truth = {"stiffness": 1.3, "E_subgrade": 100e6}
    res = study(app, truth, noise=1.0, n_starts=1, basin=False,
                log=lambda s: None)
    f = res["histories"][0]
    assert f.success and f.at_bound == [] and f.m == 40 * 9
    for n, v in truth.items():
        assert abs(f.x[n] - v) < 4 * f.std[n]
    assert 0.5 < f.chi2_dof < 1.5
    assert "histories" in report(app, truth, res)
