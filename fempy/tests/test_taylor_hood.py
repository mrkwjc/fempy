"""Fields of different interpolations on one mesh (Taylor-Hood): a
linear field on d.linear(), the corner nodes of a quadratic domain d,
coupled with quadratic ones on d (u quad8, p quad4): the inputs on their
own domains at the same Gauss points, rectangular element blocks."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Coupled, Dirichlet,
                   EffectiveStress, Flow, Load, Material, Mechanics, Static,
                   nField, of, shapes)
from fempy import materials as M
from fempy.tests.test_cross import check, smooth


def test_linear_domain():
    d = shapes.rectangle(1.0, 2.0, 3, 4, "quad8")
    lin = d.linear()
    assert lin is d.linear() and lin.etype.name == "quad4"
    assert lin.nnode == d.nnode and lin.ngauss == d.ngauss
    np.testing.assert_allclose(lin.xg.data, d.xg.data, atol=1e-14)
    corners = np.unique(np.asarray(d.conec)[:, :4])
    np.testing.assert_array_equal(lin.nodes, corners)
    assert sorted(lin.fgroups) == sorted(d.fgroups)
    assert set(lin.boundary["top"].nodes) <= set(corners)
    assert lin.compatible(d) and d.compatible(lin) and d.compatible(d)
    assert not d.compatible(shapes.rectangle(1.0, 2.0, 3, 4, "quad8"))
    x, y = np.asarray(d.coors).T
    f = 1 + 2 * x - 3 * y + x * y                   # (bilinear: exact)
    u = nField(lin, np.where(np.isin(np.arange(d.nnode), corners), f, 0))
    np.testing.assert_allclose(lin.complete(u).data, f, atol=1e-13)
    with pytest.raises(ValueError, match="quadratic"):
        shapes.rectangle(1.0, 1.0, 2, 2, "quad4").linear()


def test_linear_under_jit():
    """linear() of traced coordinates keeps nothing of them, and the
    linear mesh is one for all the coordinates: not compiled again."""
    d = shapes.rectangle(1.0, 2.0, 3, 4, "quad8")
    lin = d.linear()

    def vol(x):
        return d.replace(coors=x).linear().vol
    with jax.checking_leaks():
        np.testing.assert_allclose(jax.jit(vol)(d.coors), 2.0)
    np.testing.assert_allclose(jax.grad(vol)(d.coors).sum(0), 0, atol=1e-14)
    assert d.linear() is lin
    count = []

    @jax.jit
    def f(e):
        count.append(1)
        return e.vol
    for a in (1.0, 2.0, 3.0):
        e = d.replace(coors=a * d.coors).linear()
        assert e.compatible(d) and e.compatible(lin)
        np.testing.assert_allclose(f(e), 2 * a ** 2)
    assert len(count) == 1


def test_flow_on_the_linear_domain():
    """A Flow on d.linear() = the Flow on the quad4 mesh of the corner
    nodes (the midside nodes unused)."""
    d = shapes.rectangle(1.0, 1.0, 4, 3, "quad8")
    q4 = shapes.rectangle(1.0, 1.0, 4, 3, "quad4")

    def solve(dom):
        m = Flow(dom, M.Darcy(2.0), loads=[Load(dom, 1.0)],
                 constraints=[Dirichlet("left", 0.0),
                              Dirichlet("right", 1.0)])
        return Analysis(m).step(1.0).field("u")
    p, ref = solve(d.linear()), solve(q4)
    x, xr = np.asarray(d.coors), np.asarray(q4.coors)
    idx = [int(np.argmin(np.linalg.norm(x - c, axis=1))) for c in xr]
    np.testing.assert_allclose(np.asarray(p.data)[idx], ref.data, atol=1e-12)


def test_mixed_blocks():
    """The coupling blocks between quad8 u and quad4 p (8 x 4 element
    blocks) against central differences."""
    d = shapes.rectangle(1.0, 1.0, 3, 3, "quad8")
    lin = d.linear()
    mat = Material(biot=0.7, storage=1e-2, flow=M.Darcy(1.0),
                   solid=M.Elastic(M.isotropic(1.0, 0.25)))
    p = smooth(lin, 0.3, 0.1)
    u = smooth(d, 0.0, 1e-2, k=2)
    mech = Mechanics(d, mat).named("u").with_effects([EffectiveStress()])
    K = check(mech.with_fields(p=p), u, mech.with_fields(p=p)
              .initial_state(), "p", p, {"p": p})
    assert K.data.shape[1:] == (2, 1)
    flow = Flow(lin, mat).named("p").with_effects([BiotStorage()])
    m = flow.with_fields(u=u)
    K = check(m, p, m.initial_state(), "u", u, {"u": u}, content=True)
    assert K.data.shape[1:] == (1, 2)


def footing(pair, n, scheme="monolithic"):
    """A strip load on a drained block, the first step in the undrained
    limit (incompressible constituents): the pressure at points under
    and beside the load."""
    d = shapes.rectangle(1.0, 1.0, n, n, "quad8")
    mat = Material(biot=1.0, solid=M.Elastic(M.isotropic(1.0, 0.3)),
                   flow=M.Darcy(1.0))
    mech = Mechanics(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("right", comps=0),
        Dirichlet("bottom")], loads=[Load("top", of(
            "x", lambda x: jnp.array([0.0, -1.0]) * (x[0] < 0.3)))])
    dp = d.linear() if pair == "taylor-hood" else d
    flow = Flow(dp, mat, constraints=[Dirichlet("top", 0.0)])
    a = Analysis(Coupled({"u": mech, "p": flow}, scheme=scheme,
                         effects=[BiotStorage(fixed_stress=True),
                                  EffectiveStress()]),
                 integrator={"p": BDF(1), "u": Static()})
    a.step(1e-6)
    p = a.field("p")
    x = np.asarray(d.coors)
    pts = [(0.0, 0.5), (0.0, 0.25), (0.25, 0.5), (0.5, 0.5), (1.0, 0.5)]
    return np.array([p.data[np.argmin(np.linalg.norm(x - q, axis=1))]
                     for q in pts]), p, d


def test_footing_in_the_undrained_limit():
    """Taylor-Hood is converged on the coarse mesh; equal order is not
    (the pressure of an incompressible mixture: not inf-sup stable);
    monolithic = staggered; the result filled in at the midsides."""
    th12, p, d = footing("taylor-hood", 12)
    th24, *_ = footing("taylor-hood", 24)
    eq12, *_ = footing("equal", 12)
    np.testing.assert_allclose(th12, th24, rtol=0.03)
    assert abs(eq12[0] - th24[0]) > 0.5 * th24[0]
    st12, ps, _ = footing("taylor-hood", 12, "staggered")
    np.testing.assert_allclose(ps.data, p.data, atol=1e-6)
    e = np.asarray(d.conec)[0]          # (quad8: midside 4 between 0, 1)
    np.testing.assert_allclose(p.data[e[4]],
                               0.5 * (p.data[e[0]] + p.data[e[1]]))
