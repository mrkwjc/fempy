"""The measure of a body on its Domain (dV = m dA): a thickness, the
circle 2 pi r of an axisymmetric body, the area of a bar; inherited by
the domains derived from it and taken by every integral."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, Coupled, Dirichlet, Heat, Load, Mechanics,
                   Model, shapes)
from fempy import materials as M
from fempy.assembly import energy, functional, load, tangent, weak
from fempy.domain import Domain
from fempy.fields import eField, nField

LAW = M.Elastic(M.isotropic(100.0, 0.25))


def plate(etype="quad4"):
    return shapes.rectangle(2.0, 1.0, 8, 4, etype)


# ### The Domain
def test_inherited_by_derived_domains():
    d = plate("quad8").with_groups(egroups={"a": [0, 1, 2]})
    t = 0.1
    dt = d.with_measure(thickness=t)
    assert dt.thickness is not None and dt.area is None
    assert not dt.axisymmetric and d.thickness is None
    assert "thickness" in repr(dt)
    for a, b in ((dt, d), (dt.boundary, d.boundary), (dt.faces, d.faces),
                 (dt["a"], d["a"]), (dt.boundary["right"],
                                     d.boundary["right"]),
                 (dt.linear(), d.linear())):
        assert a._mkind == "thickness"
        np.testing.assert_allclose(a.vol, t * b.vol, rtol=1e-13)
        np.testing.assert_allclose(a.measure.data, t)
        f = eField(a, 1.0).ongauss
        np.testing.assert_allclose(f.integrate(), a.vol, rtol=1e-13)
    assert dt.linear() is dt.linear() and dt.linear() is not d.linear()
    np.testing.assert_allclose(dt.vol, 2.0 * t)
    np.testing.assert_allclose(dt.boundary.vol, 6.0 * t)
    assert d.with_measure(thickness=t).with_measure()._mkind is None
    # node values: interpolated like the coordinates (exact for linear)
    x = np.asarray(d.coors)[:, 0]
    tn = d.with_measure(thickness=0.1 * (1.0 + x))
    np.testing.assert_allclose(tn.measure.data,
                               0.1 * (1.0 + d.xg.data[..., 0]), rtol=1e-13)
    np.testing.assert_allclose(tn.vol, 0.1 * (2.0 + 2.0), rtol=1e-13)
    np.testing.assert_allclose(tn.boundary["right"].vol, 0.3, rtol=1e-13)
    tf = d.with_measure(thickness=nField(d, 0.1 * (1.0 + x)))
    np.testing.assert_allclose(tf.vol, tn.vol, rtol=1e-15)


def test_axisymmetric_measure():
    R, H = 0.5, 2.0
    d = shapes.rectangle(R, H, 3, 4, "quad8")
    da = d.with_measure(axisymmetric=True)
    assert da.axisymmetric and da.boundary.axisymmetric
    np.testing.assert_allclose(da.vol, np.pi * R ** 2 * H, rtol=1e-13)
    np.testing.assert_allclose(da.boundary["top"].vol, np.pi * R ** 2,
                               rtol=1e-13)
    np.testing.assert_allclose(da.boundary["right"].vol, 2 * np.pi * R * H,
                               rtol=1e-13)
    # a user integrand gets dV = 2 pi r dA without writing it
    u = nField(da, 0.0)
    np.testing.assert_allclose(functional(da, lambda u, gu, x: 1.0, u),
                               da.vol, rtol=1e-13)
    r = weak(lambda v, gv, u, gu, x: v)
    from fempy.assembly import residual
    np.testing.assert_allclose(residual(da, r, u).data.sum(), da.vol,
                               rtol=1e-13)


def test_measure_errors():
    d = plate()
    with pytest.raises(ValueError, match="not both"):
        d.with_measure(thickness=1.0, axisymmetric=True)
    with pytest.raises(ValueError, match="thickness or area"):
        d.with_measure(thickness=1.0, area=1.0)
    with pytest.raises(ValueError, match="an area is of bars"):
        d.with_measure(area=1.0)
    with pytest.raises(ValueError, match="must be > 0"):
        d.with_measure(thickness=-1.0)
    with pytest.raises(ValueError, match="node values"):
        d.with_measure(thickness=np.ones(3))
    with pytest.raises(TypeError, match="per element"):
        d.with_measure(thickness=eField(d, 1.0).ongauss)
    with pytest.raises(ValueError, match="plane bodies"):
        shapes.box(1, 1, 1, 1).with_measure(thickness=0.1)
    with pytest.raises(ValueError, match="2D domain"):
        shapes.box(1, 1, 1, 1).with_measure(axisymmetric=True)
    da = d.with_measure(axisymmetric=True)
    with pytest.raises(ValueError, match="axisymmetric=False"):
        Mechanics(da, LAW, axisymmetric=False)
    with pytest.raises(ValueError, match="axisym=False"):
        M.residual(da, LAW, nField(da, [0.0, 0.0]), axisym=False)
    with pytest.raises(ValueError, match="with a thickness"):
        Mechanics(d.with_measure(thickness=0.1), LAW, axisymmetric=True)


# ### Thickness
def test_plate_thickness():
    """Loads per area (a traction, the weight) and a point load per unit
    thickness: u independent of t, the reactions proportional to it."""
    d = plate()
    n = int(np.flatnonzero((np.asarray(d.coors) == [2.0, 1.0]).all(1))[0])
    tip = Domain(d.coors, [[n]], "point")   # (made apart: takes the body's)

    def run(t):
        dt = d if t is None else d.with_measure(thickness=t)
        sup = Dirichlet("left")
        an = Analysis(dt, LAW, constraints=[sup], loads=[
            Load("right", [1.0, 0.5]), Load(dt, [0.0, -2.0]),
            Load(tip, [0.0, -0.3])])
        an.step(1.0)
        return np.asarray(an.u.data), np.asarray(sup.reaction)

    u1, r1 = run(None)
    for t in (1.0, 0.05):
        ut, rt = run(t)
        np.testing.assert_allclose(ut, u1, rtol=1e-10, atol=1e-14)
        np.testing.assert_allclose(rt, t * r1, rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(r1.sum(0), [-1.0, 3.8], rtol=1e-10)


def test_tapered_fin_closed_form_and_grad():
    """Conduction along a strip of thickness t0 (1 + s x / L) (node
    values), T0 at x = 0, the flux q per area into the end x = L: k t T'
    = Q, Q = q t(L), T(L) = T0 + Q L ln(1 + s) / (k t0 s); the
    derivative in s (traced node values) that of the closed form, in t0
    zero (all terms scale with t)."""
    L, k, q, T0 = 2.0, 3.0, 1.5, 10.0
    d = shapes.rectangle(L, 0.25, 32, 1, "quad8")
    x = jnp.asarray(d.coors)[:, 0]
    right = np.asarray(d.ngroup("right"))

    def TL(t0, s):
        dt = d.with_measure(thickness=t0 * (1.0 + s * x / L))
        m = Heat(dt, M.Fourier(k), constraints=[Dirichlet("left", T0)],
                 loads=[Load("right", q)])
        return m.solve(m.zero(), m.initial_state()).data[right].mean()

    def exact(t0, s):
        Q = q * t0 * (1.0 + s)
        return T0 + Q * L * jnp.log1p(s) / (k * t0 * s)

    t0, s = 0.2, 1.5
    np.testing.assert_allclose(TL(t0, s), exact(t0, s), rtol=1e-6)
    g = jax.grad(TL, argnums=(0, 1))(t0, s)
    ge = jax.grad(exact, argnums=1)(t0, s)
    np.testing.assert_allclose(g[1], ge, rtol=1e-5)
    np.testing.assert_allclose(g[0], 0.0, atol=1e-9)


def test_bar_area_closed_form():
    """A bar of area A0 (1 + s x / L) (node values) under the end stress
    P / A(L), fixed at x = 0 (a weak kernel, 1D): u(L) = P L ln(1 + s) /
    (E A0 s)."""
    L, E, A0, s, P = 1.0, 200.0, 0.01, 1.0, 3.0
    d = shapes.line(L, 64)
    x = np.asarray(d.coors)[:, 0]
    da = d.with_measure(area=A0 * (1 + s * x / L))
    kern = weak(lambda v, gv, u, gu, x: E * jnp.dot(gu[0], gv[0]))
    u0 = nField(da, jnp.zeros((d.nnode, 1)))
    K = np.asarray(tangent(da, kern, u0).todense())
    f = np.asarray(load(da.boundary["right"], [P / (A0 * (1 + s))]).data)
    f = f.reshape(-1)
    fixed = int(np.asarray(d.ngroup("left"))[0])
    free = np.setdiff1d(np.arange(d.nnode), [fixed])
    u = np.zeros(d.nnode)
    u[free] = np.linalg.solve(K[np.ix_(free, free)], f[free])
    np.testing.assert_allclose(f.sum(), P, rtol=1e-13)
    np.testing.assert_allclose(u.max(), P * L * np.log1p(s) / (E * A0 * s),
                               rtol=1e-4)


# ### Axisymmetric bodies through the domain's flag
def test_axisymmetric_negative_radii():
    d = shapes.rectangle(1.0, 1.0, nx=2, origin=(-0.5, 0.0))
    for make in (lambda: d.with_measure(axisymmetric=True),
                 lambda: Domain(d.coors, d.conec, "quad4",
                                axisymmetric=True),
                 lambda: Heat(d, M.Fourier(1.0), axisymmetric=True)):
        with pytest.raises(ValueError, match="node 0 has x = -0.5"):
            make()
    # of the elements only: a part at r >= 0; round-off at the axis
    right = d[d.xe[:, 0] > 0].with_measure(axisymmetric=True)
    assert np.isclose(right.vol, np.pi / 4)
    e = shapes.rectangle(1.0, 1.0, nx=2)
    e.replace(coors=e.coors - 1e-16).with_measure(axisymmetric=True)

    def vol(shift, d):
        d = d.replace(coors=d.coors + jnp.array([1.0, 0.0]) * shift)
        return d.with_measure(axisymmetric=True).vol
    # the values known under jax.grad, not under jax.jit (not checked)
    assert np.isclose(jax.grad(vol)(0.0, e), 2 * np.pi)
    with pytest.raises(ValueError, match="r = x >= 0"):
        jax.grad(vol)(-0.1, e)
    assert np.isclose(jax.jit(vol)(0.0, e), np.pi)


def test_axisymmetric_by_the_domain():
    """Model(axisymmetric=True) and a domain with the flag: the same
    results; a Load on a domain of the plain mesh takes the model's
    measure (the pressure over pi R^2)."""
    R, H, q = 0.5, 1.0, 2.0
    d = shapes.rectangle(R, H, 3, 4, "quad8")
    da = d.with_measure(axisymmetric=True)

    def run(dom, **kw):
        base = Dirichlet("bottom", comps=1)
        an = Analysis(dom, LAW, constraints=[Dirichlet("left", comps=0),
                                             base],
                      loads=[Load(d.boundary["top"], [0.0, -q])], **kw)
        an.step(1.0)
        assert an.model.axisymmetric and an.domain.axisymmetric
        return np.asarray(an.u.data), float(base.reaction.sum())

    u1, r1 = run(d, axisymmetric=True)
    u2, r2 = run(da)
    np.testing.assert_allclose(u2, u1, rtol=1e-14, atol=1e-16)
    np.testing.assert_allclose(r1, q * np.pi * R ** 2, rtol=1e-12)
    np.testing.assert_allclose(r2, r1, rtol=1e-14)


def test_axisymmetric_user_kernel():
    """Radial conduction through a thick cylinder a <= r <= b, T1 and T2
    on the faces: a user energy kernel on the axisymmetric domain (no 2 pi
    r written) equals the Heat model and T = T1 + (T2 - T1) ln(r / a) /
    ln(b / a)."""
    a, b, k, T1, T2 = 0.5, 1.5, 2.0, 100.0, 20.0
    d = shapes.rectangle(b - a, 0.2, 16, 1, "quad8", origin=(a, 0.0))
    da = d.with_measure(axisymmetric=True)
    ends = [Dirichlet("left", T1), Dirichlet("right", T2)]
    psi = energy(lambda u, gu, x: 0.5 * k * jnp.dot(gu, gu))
    m = Model(da, psi, constraints=ends, vshape=())
    Tk = m.solve(m.zero(), m.initial_state())
    h = Heat(d, M.Fourier(k), constraints=ends, axisymmetric=True)
    Th = h.solve(h.zero(), h.initial_state())
    np.testing.assert_allclose(Tk.data, Th.data, rtol=1e-12)
    r = np.asarray(d.coors)[:, 0]
    np.testing.assert_allclose(
        Tk.data, T1 + (T2 - T1) * np.log(r / a) / np.log(b / a), rtol=1e-5)


def test_coupled_measures_agree():
    d = plate()
    heat = Heat(d, M.Fourier(1.0), constraints=[Dirichlet("left", 0.0)],
                axisymmetric=True)
    mech = Mechanics(d, LAW, constraints=[Dirichlet("left")])
    with pytest.raises(ValueError, match="different measures"):
        Analysis(Coupled({"u": mech, "T": heat}))
