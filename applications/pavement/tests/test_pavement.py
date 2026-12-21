"""The pavement application: its parameters reach the model, three days
as examples/pavement_thermal.py gave them, a derivative through the run
(an exact identity: the stress is linear in the thermal expansion, the
temperatures do not depend on it)."""

import numpy as np

from applications.pavement import Pavement
from applications.pavement.model import DAY, HOUR


def test_parameters_reach_the_model():
    app = Pavement(days=1)
    assert len(app.parameters) == 12
    app.check()


def test_three_days():
    """The night tension on day 3 and the row of 4 h (4.5 h) of the
    example's table."""
    app = Pavement()
    r = app.run()
    assert r.status == "ok"
    s, T = r.outputs["stress"], r.outputs["T_surface"]
    np.testing.assert_allclose(r.outputs["max_tension"] / 1e6, 0.98,
                               atol=5e-3)
    i = len(app.times) - 48 + int(np.argmax(s[-48:]))
    assert (app.times[i] % DAY) / HOUR == 4.0
    j = len(app.times) - 48 + 8
    np.testing.assert_allclose([T[j], r.outputs["T_bottom"][j], s[j] / 1e6],
                               [6.6, 16.0, 0.98], atol=0.05)
    np.testing.assert_allclose(r.outputs["min_T_surface"], T[-48:].min())


def test_thermal_expansion_elasticity_is_one():
    """d max_tension / d alpha alpha / max_tension = 1 (reverse mode,
    through the viscoelastic history and the WLF shift)."""
    app = Pavement(days=1, steps=12)
    v, d = app.grad("max_tension", ["alpha"], mode="reverse")
    np.testing.assert_allclose(d["alpha"] * app.values()["alpha"] / v, 1.0,
                               rtol=1e-9)
    assert Pavement(days=1, steps=12, wlf=False).run().status == "ok"
