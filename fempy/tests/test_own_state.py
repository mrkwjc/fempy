"""A law's own state read by its effects ('u.damage' in u's own pore
stress, 'p.saturation' in p's own content term): evaluated after the
law's update at the point, so the tangent includes it (AD)."""

import numpy as np
import pytest

from fempy import (Content, Dirichlet, EffectiveStress, Flow, Material,
                   Mechanics, ThermalExpansion, nField, of, shapes)
from fempy import materials as M

C1 = M.isotropic(1.0, 0.0)
K0, B, P = 1e-4, 0.8, 2e-5


def damaged(e, extra=()):
    """One element in uniaxial strain e, the pore pressure P acting on
    the undamaged part: sigma = (1 - d) E eps - b (1 - d) P I."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    mat = Material(biot=B, solid=M.Damage(C1, K0, beta=300.0))
    mech = Mechanics(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", comps=1), Dirichlet("right", e, comps=0)])
    eff = EffectiveStress(p={"p": of("u.damage", lambda dm: 1.0 - dm)})
    m = mech.named("u").with_effects([eff, *extra]).with_fields(
        p=nField(d, P))
    return d, m


def test_own_damage_in_the_pore_stress():
    """The stress with the damage of the step (the new state), the
    tangent through it."""
    e = 3 * K0
    d, m = damaged(e)
    x = np.asarray(d.coors)
    u = nField(d, np.c_[e * x[:, 0], 0 * x[:, 0]])
    st = m.initial_state()
    sig = np.asarray(m.field("stress", u, st).data)
    dm = float(M.Damage(C1, K0, beta=300.0).softening(e))
    np.testing.assert_allclose(sig[..., 0, 0], (1 - dm) * (e - B * P),
                               rtol=1e-10)
    np.testing.assert_allclose(sig[..., 1, 1], -(1 - dm) * B * P,
                               rtol=1e-10)
    f = m.zero()
    r0, K = m.system(u, st, f)
    rng = np.random.default_rng(0)
    du = rng.standard_normal(u.data.shape) * 1e-5
    h = 1e-3
    fd = (np.asarray(m.system(u._new(u.data + h * du), st, f)[0].data)
          - np.asarray(m.system(u._new(u.data - h * du), st, f)[0].data)) \
        / (2 * h)
    Kd = np.asarray(K @ du.reshape(-1)).reshape(u.data.shape)
    np.testing.assert_allclose(Kd, fd, atol=1e-8 * np.abs(fd).max())


def test_own_saturation_in_the_content():
    """VanGenuchten's saturation (its state) read by p's own content
    term: the content theta(Se) + c Se, its tangent by AD."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    vg = M.VanGenuchten(1e-5, alpha=3.6, n=1.56, theta_r=0.078,
                        theta_s=0.43)
    c = 0.05
    flow = Flow(d, vg).named("p").with_effects(
        [Content("p", of("p.saturation", lambda s: c * s))])
    p = nField(d, -0.4 + 0.1 * np.asarray(d.coors)[:, 0])
    st = flow.initial_state()
    Se = vg.saturation(p.ongauss.data)
    theta = 0.078 + (0.43 - 0.078) * Se
    np.testing.assert_allclose(flow.content(p, st).ongauss.data,
                               theta + c * Se, rtol=1e-10)
    vec, K = flow.storage(p, st)
    dp = np.random.default_rng(1).standard_normal(d.nnode)
    h = 1e-6
    fd = (np.asarray(flow.storage(p._new(p.data + h * dp), st)[0])
          - np.asarray(flow.storage(p._new(p.data - h * dp), st)[0])) \
        / (2 * h)
    np.testing.assert_allclose(np.asarray(K @ dp), fd, rtol=1e-6,
                               atol=1e-10)


def test_own_state_errors():
    """Only the effects after the update read the own state."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    with pytest.raises(ValueError, match="no state entry 'width'"):
        Mechanics(d, Material(biot=B, solid=M.Damage(C1, K0))).named(
            "u").with_effects([EffectiveStress(
                p={"p": of("u.width", lambda c: c)})]).with_fields(
            p=nField(d, P))
    with pytest.raises(ValueError, match="before the law's update"):
        Mechanics(d, Material(alpha=of("u.damage", lambda dm: 1e-5 * dm),
                              solid=M.Damage(C1, K0))).named(
            "u").with_effects([ThermalExpansion(T0=0.0)]).with_fields(
            T=nField(d, 1.0))
    with pytest.raises(ValueError, match="before its update"):
        Mechanics(d, of("u.damage", lambda dm: M.Elastic(C1)))
