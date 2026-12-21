"""Coupling blocks d r_i / d u_j (stage 2): the coupling inputs are
recipes computed at the Gauss points from the other field's nodal values
(materials.Input), so the block is the AD of the kernel through them;
each block against central differences of the residual (or content)."""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (BiotStorage, Content, Diffusion, Dirichlet,
                   EffectiveStress, Flow, Material, Mechanics, Reaction,
                   ThermalExpansion, gField, nField, of, shapes)
from fempy import freezing as F
from fempy import materials as M
from fempy.assembly import (Matrix, PointInput, cross_tangent, residual,
                            weak)

rng = np.random.default_rng(1)
H = 1e-6


def smooth(d, base, amp, k=1):
    """A smooth nField base + amp * (a mix of x and y) with k components."""
    x, y = np.asarray(d.coors).T
    cols = [base + amp * np.sin(1.3 * x + 0.7 * y + i) * (1 + 0.5 * x * y)
            for i in range(k)]
    return nField(d, np.stack(cols, -1) if k > 1 else cols[0])


def check(m, u, state, name, w, fields, t=0.0, content=False):
    """The block of 'name' against central differences in a random
    direction dw."""
    dw = nField(w.domain, rng.standard_normal(w.data.shape))
    h = H * float(np.abs(np.asarray(w.data)).max())    # (relative step)

    def r(wv):
        mm = m.with_fields(**{**fields, name: wv})
        if content:
            return np.asarray(mm.storage(u, state)[0]).reshape(-1)
        return np.asarray(mm.system(u, state, mm.external(t))[0].data
                          ).reshape(-1)
    fd = (r(w + h * dw) - r(w - h * dw)) / (2 * h)
    mm = m.with_fields(**{**fields, name: w})
    K = mm._cross_content(u, state, name) if content else \
        mm._cross_tangent(u, state, name, t)
    assert isinstance(K, Matrix)
    Kd = np.asarray(K @ np.asarray(dw.data).reshape(-1))
    scale = np.abs(fd).max()
    assert scale > 0
    np.testing.assert_allclose(Kd, fd, atol=1e-6 * scale)
    return K


def test_point_input_block():
    """The assembly: f = c(w) u v with c = w^2 at the point: d r / d w =
    int 2 w u N_i N_j."""
    d = shapes.rectangle(1.0, 1.0, 3, 2, "quad8")

    class Sq(PointInput):
        grad = False

        def at(self, w, gw, x):
            return w ** 2

    kern = weak(lambda v, gv, u, gu, x, c: c * u * v)
    u, w = smooth(d, 1.0, 0.3), smooth(d, 0.5, 0.2)
    K = cross_tangent(d, kern, u, Sq(w), wrt=(0,))
    assert K.shape == (d.nnode, d.nnode)
    dw = rng.standard_normal(d.nnode)

    def r(wv):
        return np.asarray(residual(d, kern, u, Sq(nField(d, wv))).data)
    fd = (r(w.data + H * dw) - r(w.data - H * dw)) / (2 * H)
    np.testing.assert_allclose(np.asarray(K @ dw), fd, atol=1e-8)


@pytest.mark.parametrize("axisym", [False, True])
def test_solid_blocks(axisym):
    """Mechanics with the Coussy pore stress (liquid and ice pressure of p
    and T), the thermal strain of T and a damage law of the nonlocal
    strain e: the blocks of p, T and e."""
    d = shapes.rectangle(1.0, 1.0, 3, 3, "quad8")
    if axisym:
        d = shapes.grid(np.linspace(0.2, 1.2, 4), np.linspace(0, 1, 4),
                        etype="quad8")
    C = M.isotropic(1.0, 0.25)
    mat = Material(biot=0.7, alpha=2e-4, solid=of(
        "e", lambda e: M.Damage(C, 1e-4, beta=300.0, e=e)))
    mech = Mechanics(d, mat, axisymmetric=axisym).named("u").with_effects([
        EffectiveStress(p=[("p", of("T.ice", lambda s: 1 - s)),
                           (of(("p", "T"), lambda p, T: F.ice_pressure(
                               p, T, ds=1e-3)), of("T.ice", lambda s: s))]),
        ThermalExpansion(T0=0.0)])
    ice = gField(d, jnp.full((d.nelem, d.ngauss), 0.3))
    fields = {"p": smooth(d, 0.2, 0.1), "T": smooth(d, -3.0, 1.0),
              "e": smooth(d, 2e-4, 5e-5), "T.ice": ice}
    m = mech.with_fields(**fields)
    u = smooth(d, 0.0, 1e-4, k=2)
    state = m.initial_state()
    for name in ("p", "T", "e"):
        K = check(m, u, state, name, fields[name], fields)
        assert K.data.shape[1:] == (2, 1)
    assert m._cross_tangent(u, state, "T.ice") is None  # (lagged)


def test_diffusion_blocks():
    """Flow: a permeability of T (the flux), BiotStorage and a Content
    term of the strain (the content of u): the blocks of T in the
    residual, of u in the content."""
    d = shapes.rectangle(1.0, 1.0, 3, 3, "quad8")
    mat = Material(biot=0.8, storage=1e-2,
                   flow=of("T", lambda T: M.Darcy(1.0 + 0.2 * T ** 2)))
    flow = Flow(d, mat).named("p").with_effects([
        BiotStorage(), Content("p", of("u.strain",
                                       lambda e: 3.0 * jnp.trace(e) ** 2))])
    fields = {"T": smooth(d, 1.0, 0.5), "u": smooth(d, 0.0, 0.05, k=2)}
    m = flow.with_fields(**fields)
    p = smooth(d, 0.5, 0.2)
    state = m.initial_state()
    check(m, p, state, "T", fields["T"], fields)
    K = check(m, p, state, "u", fields["u"], fields, content=True)
    assert K.data.shape[1:] == (1, 2)
    assert m._cross_content(p, state, "T") is None      # (flux only)


def test_load_block_of_the_reaction():
    """Diffusion e - l^2 lap e = eps_eq(u): the source is a load, its
    block -d f / d u through the strain."""
    d = shapes.rectangle(1.0, 0.5, 4, 2, "quad8")
    nl = Diffusion(d, M.Fick(0.01), loads=[
        Reaction(1.0, of("u.strain", M.equivalent_strain))],
        constraints=[Dirichlet("left", 0.0)])
    fields = {"u": smooth(d, 0.0, 1e-3, k=2)}
    m = nl.with_fields(**fields)
    e = smooth(d, 1e-3, 1e-4)
    check(m, e, m.initial_state(), "u", fields["u"], fields)
    assert m._cross_tangent(e, m.initial_state(), "T") is None
