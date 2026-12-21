"""Content terms of other fields in a diffusion physics (BiotStorage,
Content): rates of other fields' quantities through the content (BDF on
it: exact for linear histories, conserved)."""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Content, Coupled, Dirichlet,
                   Flow, Heat, Load, Material, Mechanics, nField, of, shapes)
from fempy import freezing as F
from fempy import materials as M

S, B, RATE = 1e-3, 0.8, 1e-3           # storage 1/M, Biot b, strain rate


def plate():
    return shapes.rectangle(1.0, 1.0, 4, 4, "quad8")


def strain_history(d, rate=RATE):
    """u(t) = (rate t x, 0): uniaxial strain, tr eps = rate t."""
    x = np.asarray(d.coors)

    def u(t):
        return nField(d, jnp.asarray(np.c_[rate * t * x[:, 0],
                                           0.0 * x[:, 0]]))
    return u


@pytest.mark.parametrize("order", [1, 2])
def test_undrained_biot(order):
    """No drainage: S p + b tr eps stays 0, p = -b tr eps / S, at any
    step (BDF on the content)."""
    d = plate()
    flow = Flow(d, Material(storage=S, biot=B, flow=M.Darcy(1.0)))
    c = Coupled({"p": flow, "u": strain_history(d)},
                effects=[BiotStorage()])
    assert c.order == ["p"] and not c.cyclic
    a = Analysis(c, integrator=BDF(order))
    a.run([0.5, 1.0, 2.5, 3.0], record=["p"])
    for t, p in zip(a.times, a.results["p"]):
        np.testing.assert_allclose(p.data, -B * RATE * t / S, rtol=1e-10)
    np.testing.assert_allclose(a.field("content").data, 0.0, atol=1e-13)


@pytest.mark.parametrize("order", [1, 2])
def test_drained_biot_is_the_strain_rate_source(order):
    """Drained at the top: the Biot content of a linear strain history
    gives the source -b d(tr eps)/dt exactly."""
    d = plate()
    top = [Dirichlet("top", 0.0)]
    flow = Flow(d, Material(storage=S, biot=B, flow=M.Darcy(1e-2)),
                constraints=top)
    c = Coupled({"p": flow, "u": strain_history(d)},
                effects=[BiotStorage()])
    a = Analysis(c, integrator=BDF(order))
    ref = Analysis(Flow(d, Material(storage=S, flow=M.Darcy(1e-2)),
                        constraints=top, loads=[Load(d, -B * RATE)]),
                   integrator=BDF(order))
    times = [0.1, 0.3, 0.4, 0.8]
    a.run(times, record=["p"])
    ref.run(times, record=["u"])
    for p, q in zip(a.results["p"], ref.results["u"]):
        np.testing.assert_allclose(p.data, q.data, rtol=1e-10, atol=1e-14)


def test_water_expelled_by_ice():
    """Content('p', of('T.ice', ...)): closed pores, frozen at -5 C (ice
    saturation 1): the ice held only rho_i / rho_w of the water, the rest
    is pushed out: p = (1 - rho_i / rho_w) phi / S."""
    d = plate()
    phi, rho_i, rho_w = 0.15, F.RHO_ICE, F.RHO_WATER
    expel = (1 - rho_i / rho_w) * phi
    heat = Heat(d, F.Freezing(2.0, 2e6, 1e8, dT=1.0),
                constraints=[Dirichlet(np.arange(d.nnode), -5.0)])
    flow = Flow(d, Material(storage=S, flow=M.Darcy(1e-3)))
    c = Coupled({"T": heat, "p": flow},
                effects=[Content("p", of("T.ice", lambda s: -expel * s))])
    assert c.order == ["T", "p"]
    a = Analysis(c, u={"T": nField(d, 5.0)})
    a.run([600.0, 1200.0], record=["p", "ice"])
    np.testing.assert_allclose(a.results["ice"][-1].data, 1.0)
    np.testing.assert_allclose(a.field("p").data, expel / S,
                               rtol=1e-10)


def test_content_terms_keep_the_capacity():
    """A plain law with a content term: its capacity stays (a storage
    law's own content replaces it)."""
    d = plate()
    flow = Flow(d, Material(storage=S, biot=B, flow=M.Darcy(1.0)))
    m = flow.with_effects([BiotStorage()]).with_fields(
        u=strain_history(d)(1.0))
    assert m._storing == (True,)
    assert not m.materials[0].replaces
    assert m.damping() is not None
    p = nField(d, 2.0)
    np.testing.assert_allclose(m.content(p, m.initial_state()).data,
                               S * 2.0 + B * RATE, rtol=1e-12)


def test_content_effect_errors():
    d = plate()
    flow = Flow(d, Material(storage=S, flow=M.Darcy(1.0)))
    with pytest.raises(ValueError, match="no biot"):
        flow.with_effects([BiotStorage()])
    mech = Mechanics(d, Material(biot=B, solid=M.Elastic(M.isotropic(
        1.0, 0.3))))
    with pytest.raises(TypeError, match="acts on a diffusion"):
        mech.with_effects([BiotStorage()])
    with pytest.raises(ValueError, match="no field 'T'"):
        Coupled({"p": flow}, effects=[Content("p", of("T.ice", abs))])
    flow.with_effects(
        [BiotStorage(biot=B)])          # (biot given to the effect)
