"""Derivatives of a coupled application through its run: heat with ice
(a storage law, BDF), the liquid pressure (FreezingStorage), mechanics;
staggered (fixed-stress) and monolithic."""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Coupled, Dirichlet, EffectiveStress, Flow, Heat,
                   Material, Mechanics, ThermalExpansion, nField, of, shapes)
from fempy import Analysis
from fempy import freezing as F
from fempy import materials as M
from fempy.application import Application, Output, Parameter


def cooling(t):
    return 2.0 - 8.0 * t


def liquid(s):
    return 1 - s


def ice(s):
    return s


class Frozen(Application):
    """A saturated element cooled from 2 to -6 C, undrained, free to
    expand: the liquid pressure."""

    name = "frozen"
    parameters = [Parameter("E", 30e9), Parameter("biot", 0.6),
                  Parameter("K_water", F.K_WATER), Parameter("dT", 10.0)]
    outputs = [Output("p", per="step")]

    def setup(self, scheme="monolithic"):
        self.domain = shapes.rectangle(1.0, 1.0, 2, 2)
        self.scheme, self.times = scheme, [0.5, 1.0]

    def build(self, p):
        d = self.domain
        heat = Heat(d, F.Freezing(2.0, 2e6, 1e8, dT=p["dT"]), constraints=[
            Dirichlet(np.arange(d.nnode), 1.0, amplitude=cooling)])
        m = Material(biot=p["biot"], porosity=0.12, alpha=1e-5, T0=2.0,
                     K_water=p["K_water"], flow=M.Darcy(1e-12),
                     solid=M.Elastic(M.isotropic(p["E"], 0.2)))
        mech = Mechanics(d, m, constraints=[Dirichlet("left", comps=0),
                                            Dirichlet("bottom", comps=1)])
        stg = self.scheme == "staggered"
        cpl = Coupled({"T": heat, "p": Flow(d, m), "u": mech}, effects=[
            F.FreezingStorage(fixed_stress=stg),
            EffectiveStress(p=[("p", of("T.ice", liquid)),
                               (of(("p", "T"), F.ice_pressure),
                                of("T.ice", ice))]),
            ThermalExpansion()], scheme=self.scheme, relax="aitken",
            maxiter=200, tol=1e-12)
        return Analysis(cpl, u={"T": nField(d, 2.0)})

    def record(self, an):
        return {"p": jnp.mean(an.field("p").data)}


def test_coupled_derivatives():
    """Monolithic (one structure: check), forward = reverse = finite
    differences of a material parameter (biot), the storage law's (dT)
    and the effect's (K_water)."""
    app = Frozen().check()
    p0 = app.values()
    wrt = ["biot", "K_water", "dT"]
    v, d = app.jacobian("p", wrt)
    v2, d2 = app.jacobian("p", wrt, mode="reverse")
    np.testing.assert_allclose(v2, v, rtol=1e-12)
    for n in wrt:
        h = 1e-5 * p0[n]
        r = [app.run({n: p0[n] + s * h}) for s in (1, -1)]
        assert all(x.status == "ok" for x in r)
        fdv = (r[0].outputs["p"][-1] - r[1].outputs["p"][-1]) / (2 * h)
        np.testing.assert_allclose(d[n], d2[n], rtol=1e-7)
        np.testing.assert_allclose(d[n], fdv, rtol=1e-4)


def test_staggered_cycle_not_differentiated():
    """Staggered (fixed-stress): runs (as monolithic: test_freezing_storage);
    derivatives through its iterations are refused (monolithic instead)."""
    app = Frozen(scheme="staggered")
    assert app.run().status == "ok"
    with pytest.raises(NotImplementedError, match="monolithic"):
        app.grad("p", ["E"])
