"""A thickness per element (Domain.with_measure: an eField or a dict
element group -> number): steps between parts of different thickness,
carried by the derived domains (subdomains t[ids], faces t[parent]) and
taken by every integral."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, Coupled, Dirichlet, Heat, Load, Material,
                   Mechanics, OutOfPlane, shapes)
from fempy import materials as M
from fempy.domain import Domain
from fempy.fields import eField, nField

E = 100.0
LAW = M.Elastic(M.isotropic(E, 0.0))
T1, T2 = 0.1, 0.3


def two_parts(etype="quad4", nx=8):
    """A 2 x 1 strip, the element groups "a" (x < 1) and "b" (x > 1)."""
    d = shapes.rectangle(2.0, 1.0, nx, 2, etype)
    xc = np.asarray(d.xg.data[..., 0].mean(1))
    return d.with_groups(egroups={"a": xc < 1.0, "b": xc > 1.0})


def node_at(d, x, y):
    return int(np.flatnonzero((np.asarray(d.coors) == [x, y]).all(1))[0])


# ### The Domain
def test_per_element_forms_and_derived_domains():
    d = two_parts("quad8")
    dt = d.with_measure(thickness={"a": T1, "b": T2})
    assert dt._mform == "element" and "per element" in repr(dt)
    ids_b = np.asarray(d.egroup("b"))
    te = np.full(d.nelem, T1)
    te[ids_b] = T2
    np.testing.assert_array_equal(np.asarray(dt.thickness), te)
    de = d.with_measure(thickness=eField(d, te))
    assert de._same_measure(dt) and not de._same_measure(d)
    np.testing.assert_allclose(dt.vol, T1 + T2, rtol=1e-13)
    np.testing.assert_allclose(dt.measure.data,
                               np.broadcast_to(te[:, None],
                                               (d.nelem, d.ngauss)))
    # subdomains, faces and the boundary: the values of their elements
    for key, t in (("a", T1), ("b", T2)):
        s = dt[key]
        np.testing.assert_allclose(s.measure.data, t)
        np.testing.assert_allclose(s.vol, t, rtol=1e-13)
        np.testing.assert_allclose(s.boundary.vol, 4.0 * t, rtol=1e-13)
    np.testing.assert_allclose(dt.boundary["left"].vol, T1, rtol=1e-13)
    np.testing.assert_allclose(dt.boundary["right"].vol, T2, rtol=1e-13)
    np.testing.assert_allclose(dt.boundary.vol, 2 * T1 + 2 * T2 + T1 + T2,
                               rtol=1e-13)
    f = dt.faces            # (each copy of an interior face: its parent)
    np.testing.assert_allclose(np.asarray(f.thickness),
                               te[np.asarray(f.pelem)])
    np.testing.assert_allclose(dt.linear().vol, dt.vol, rtol=1e-13)
    # a part made apart (on the body's elements): its own elements found
    part = Domain(d.coors, d.conec[ids_b], d.etype)
    np.testing.assert_allclose(part._with_measure_of(dt).vol, T2,
                               rtol=1e-13)
    np.testing.assert_allclose(d.boundary._with_measure_of(dt).vol,
                               dt.boundary.vol, rtol=1e-13)
    # per element values equal: the constant thickness
    one = d.with_measure(thickness=eField(d, T1))
    np.testing.assert_allclose(one.vol, d.with_measure(thickness=T1).vol,
                               rtol=1e-14)


def test_point_on_a_step():
    """A point domain takes the thickness of the elements holding it: one
    value, or an error at a step."""
    d = two_parts()
    dt = d.with_measure(thickness={"a": T1, "b": T2})
    inner = Domain(d.coors, [[node_at(d, 0.5, 0.5)]], "point")
    np.testing.assert_allclose(inner._with_measure_of(dt).thickness, [T1])
    step = Domain(d.coors, [[node_at(d, 1.0, 0.5)]], "point")
    with pytest.raises(ValueError, match="different thickness"):
        step._with_measure_of(dt)
    # interior faces at the step, given apart (no parent): ambiguous
    fc = np.asarray(d.faces.conec)
    x = np.asarray(d.coors)[fc, 0]
    on = np.flatnonzero(np.all(x == 1.0, axis=1))
    with pytest.raises(ValueError, match="ambiguous"):
        Domain(d.coors, fc[on], d.faces.etype)._with_measure_of(dt)


def test_errors():
    d = two_parts()
    with pytest.raises(ValueError, match="overlap"):
        d.with_groups(egroups={"c": [0]}).with_measure(
            thickness={"a": T1, "b": T2, "c": 1.0})
    with pytest.raises(ValueError, match="in none of the groups"):
        d.with_measure(thickness={"a": T1})
    with pytest.raises(ValueError, match="empty"):
        d.with_measure(thickness={})
    with pytest.raises(ValueError, match="must be > 0"):
        d.with_measure(thickness={"a": T1, "b": 0.0})
    with pytest.raises(ValueError, match="a number"):
        d.with_measure(thickness={"a": T1, "b": [1.0, 2.0]})
    with pytest.raises(ValueError, match="elements on a domain"):
        d.with_measure(thickness=eField(d["a"], T1))
    with pytest.raises(ValueError, match="a scalar field"):
        d.with_measure(thickness=eField(d, [T1, T2]))
    dt = d.with_measure(thickness={"a": T1, "b": T2})
    with pytest.raises(ValueError, match="values per element"):
        Mechanics(dt, M.Elastic(M.isotropic(E, 0.3)),
                  plane=OutOfPlane())
    line = Domain(d.coors, [[node_at(d, 1.5, 0.0), node_at(d, 1.75, 0.0)]],
                  "line2")      # (in part b, not in part a)
    with pytest.raises(ValueError, match="no element of the body"):
        line._with_measure_of(dt["a"])


# ### Models
def series_tip(dt):
    """u_x at the loaded end of the strip: clamped at x = 0, the traction
    p (per area) at x = 2, nu = 0 (uniaxial: exact for linear
    elements)."""
    m = Mechanics(dt, {"a": LAW, "b": LAW}, constraints=[Dirichlet("left")],
                  loads=[Load("right", [1.0, 0.0])])
    u = m.solve(m.zero(), m.initial_state())
    return u.data[node_at(dt, 2.0, 1.0), 0], m, u


def test_bars_in_series_closed_form():
    """The force p t2 through both parts: u = p (L2 + L1 t2 / t1) / E;
    the reaction p t2. Node values (one value at the step's nodes) smear
    the step and miss it."""
    d = two_parts()
    dt = d.with_measure(thickness={"a": T1, "b": T2})
    u, m, uu = series_tip(dt)
    np.testing.assert_allclose(u, (1.0 + T2 / T1) / E, rtol=1e-12)
    r = m.system(uu, m.initial_state(), m.external(0.0))[0]
    left = np.asarray(d.ngroup("left"))
    np.testing.assert_allclose(r.data[left, 0].sum(), -T2, rtol=1e-12)
    # the element groups of the model: their own thickness
    np.testing.assert_allclose([g.vol for g in m.gdomains], [T1, T2],
                               rtol=1e-13)
    # node values: the step's nodes one value, a different (wrong) answer
    tn = np.where(np.asarray(d.coors)[:, 0] < 1.0, T1, T2)
    tn[np.asarray(d.coors)[:, 0] == 1.0] = 0.5 * (T1 + T2)
    un, _, _ = series_tip(d.with_measure(thickness=tn))
    assert abs(un - u) > 1e-3 * abs(u)


def test_grad_per_element():
    """d u / d t1 and d u / d t2 of the closed form, through the slicing
    of the derived domains (traced values per element)."""
    d = two_parts()

    def tip(t):
        return series_tip(d.with_measure(thickness={"a": t[0],
                                                    "b": t[1]}))[0]

    t = jnp.array([T1, T2])
    g = jax.grad(tip)(t)
    np.testing.assert_allclose(g, [-T2 / T1**2 / E, 1.0 / (T1 * E)],
                               rtol=1e-8)


def test_heat_mass_and_points():
    """The conduction through a step: the flux q per area at x = 2 into
    the part t2, k t1 T' = q t2 in part a; the total mass rho (t1 +
    t2); a point load inside a part."""
    k, q = 2.0, 1.5
    d = two_parts("quad8")
    dt = d.with_measure(thickness={"a": T1, "b": T2})
    m = Heat(dt, M.Fourier(k), constraints=[Dirichlet("left", 0.0)],
             loads=[Load("right", q)])
    T = m.solve(m.zero(), m.initial_state())
    exact = q * T2 / (k * T1) + q / k
    np.testing.assert_allclose(T.data[node_at(d, 2.0, 1.0)], exact,
                               rtol=1e-12)
    rho = 3.0                   # (the mass: of both components)
    mm = Mechanics(dt, Material(rho=rho, solid=LAW))
    Mm = mm.mass()
    np.testing.assert_allclose((Mm @ jnp.ones(Mm.shape[0])).sum(),
                               2 * rho * (T1 + T2),
                               rtol=1e-12)
    # a Load on a node group's point domain inside part b
    p = Domain(d.coors, [[node_at(d, 1.5, 0.5)]], "point")
    mp = Heat(dt, M.Fourier(k), constraints=[Dirichlet("left", 0.0)],
              loads=[Load(p, 1.0)])
    np.testing.assert_allclose(np.asarray(mp.external(0.0).data).sum(), T2,
                               rtol=1e-12)
    with pytest.raises(ValueError, match="different thickness"):
        Heat(dt, M.Fourier(k), loads=[Load(Domain(
            d.coors, [[node_at(d, 1.0, 0.5)]], "point"), 1.0)])


def test_coupled_forms_must_agree():
    d = two_parts()
    dt = d.with_measure(thickness=eField(d, T1))
    dn = d.with_measure(thickness=nField(d, T1))
    assert not dt._same_measure(dn)
    heat = Heat(dn, M.Fourier(1.0), constraints=[Dirichlet("left", 0.0)])
    mech = Mechanics(dt, LAW, constraints=[Dirichlet("left")])
    with pytest.raises(ValueError, match="different measures"):
        Analysis(Coupled({"u": mech, "T": heat}))
