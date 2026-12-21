"""The terms without derivatives (mass, capacity, dashpots, springs,
convection, reaction, the body forces of the density) on the rule exact
for them, of the degree 2p, not on that of the elements, which is two
degrees short in lines and simplices and on the faces of quad4, quad8 and
quad9 (the mass of tria3 was singular); Domain.with_quadrature and
Element.order."""
import warnings

import numpy as np
import pytest

from fempy import (Convection, Dashpot, Diffusion, Domain, Gravity, Heat,
                   Load, Material, Model, Reaction, Springs, element,
                   gField, nField, shapes)
from fempy import materials as M

SOLID = Material(rho=1.0, solid=M.Elastic(M.isotropic(1.0, 0.3)))
LINE3 = np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]]) / 30  # (x order)


def dense(A):
    return np.asarray(A.to_scipy().todense())


def tangent(m):
    u = m.zero()
    return dense(m.system(u, m.initial_state(), np.zeros(u.data.shape))[1])


ORDER = {"line2": 1, "line3": 2, "line4": 3, "tria3": 1, "tria6": 2,
         "tria10": 3, "quad4": 1, "quad8": 2, "quad9": 2, "tetr4": 1,
         "tetr10": 2, "tetr20": 3, "hexa8": 1, "hexa20": 2, "hexa27": 2}


@pytest.mark.parametrize("name", sorted(ORDER))
def test_order_gives_the_exact_degree(name):
    """The products of the shape functions are of the degree 2p: the rule
    of that degree integrates them as one of a much higher one."""
    e = element(name)
    assert e.order == ORDER[name]

    def mass(e):
        return np.einsum("g,gi,gj->ij", e.gweights, e.gshp, e.gshp)
    exact = mass(element(name, degree=2 * e.order))
    np.testing.assert_allclose(exact, mass(element(name, degree=12)),
                               atol=1e-13)
    assert element("point").order == 0


def test_mass_of_tria3_is_consistent():
    """One triangle: (A / 12) (1 + delta), not A / 9 everywhere."""
    d = Domain([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0, 1, 2]], "tria3")
    Mm = dense(Model(d, SOLID).mass())[::2, ::2]
    np.testing.assert_allclose(Mm, (np.ones((3, 3)) + np.eye(3)) / 24,
                               atol=1e-15)


@pytest.mark.parametrize("etype, mesh", [
    ("line2", lambda e: shapes.line(1.0, 8, e)),
    ("line3", lambda e: shapes.line(1.0, 8, e)),
    ("tria3", lambda e: shapes.rectangle(1, 1, 4, etype=e)),
    ("tria6", lambda e: shapes.rectangle(1, 1, 3, etype=e)),
    ("tria10", lambda e: shapes.rectangle(1, 1, 2, etype=e)),
    ("tetr4", lambda e: shapes.box(1, 1, 1, 2, etype=e)),
    ("tetr10", lambda e: shapes.box(1, 1, 1, 1, etype=e)),
    ("quad8r", lambda e: shapes.rectangle(1, 1, 2, etype=element(e)))])
def test_mass_of_a_mesh_is_regular(etype, mesh):
    """The mass of a mesh of lines and simplices (and of reduced quad8)
    is of full rank, that of the rule of the degree 2p of the elements
    (it was singular)."""
    d = mesh(etype)
    Mm = dense(Model(d, SOLID).mass())
    assert np.linalg.matrix_rank(Mm) == len(Mm)
    e = d.etype
    ref = Model(d.with_quadrature(2 * e.order), SOLID).mass()
    np.testing.assert_allclose(Mm, dense(ref), atol=1e-14)


def test_mass_and_gravity_balance():
    """Under a uniform acceleration a free body moves rigidly: M (g 1)
    equals the weight, also of a density that varies (axisymmetric, so
    that the radius adds a degree), both on the same rule."""
    d = shapes.rectangle(1.0, 2.0, nx=2, ny=3, etype="tria6")
    rho = M.of("x", lambda x: 1.0 + 2.0 * x[0])
    m = Model(d, Material(rho=rho, solid=M.Elastic(M.isotropic(1.0, 0.3))),
              axisymmetric=True, loads=[Gravity(10.0)])
    a = np.zeros((d.nnode, 2))
    a[:, 1] = -10.0
    weight = np.asarray(m.load_vectors()[-1]).ravel()
    np.testing.assert_allclose(dense(m.mass()) @ a.ravel(), weight,
                               rtol=1e-12, atol=1e-12)
    assert m.summary().count("degree 5") == 1   # 2p + 1 for the radius


def test_dashpots_on_quad8_faces():
    """The dashpot matrix of a face of quad8 (line3) is the exact one,
    c L / 30 [[4, 2, -1], [2, 16, 2], [-1, 2, 4]] (two points were short),
    the same from Dashpot.matrix and from the model's damping."""
    d = shapes.rectangle(2.0, 1.0, nx=1, ny=1, etype="quad8")
    dp = Dashpot("bottom", 3.0)
    m = Model(d, SOLID, dampers=[dp])
    bottom = d.ngroups["bottom"]
    bottom = bottom[np.argsort(np.asarray(d.coors)[bottom, 0])]
    y = 2 * bottom + 1
    C = dense(dp.matrix(d, m.zero()))
    np.testing.assert_allclose(C[np.ix_(y, y)], 3.0 * 2.0 * LINE3,
                               atol=1e-14)
    np.testing.assert_allclose(dense(m.damping()), C, atol=1e-14)


def test_springs_on_quad4_faces():
    """Springs on a face of quad4 (line2): k L / 6 [[2, 1], [1, 2]] (one
    point was short)."""
    d = shapes.rectangle(2.0, 1.0, nx=1, ny=1, etype="quad4")
    K0 = tangent(Model(d, SOLID))
    K = tangent(Model(d, SOLID, loads=[Springs("bottom", 3.0)]))
    y = 2 * d.ngroups["bottom"] + 1
    np.testing.assert_allclose((K - K0)[np.ix_(y, y)],
                               3.0 * 2.0 / 6 * np.array([[2, 1], [1, 2]]),
                               atol=1e-14)


def test_convection_and_reaction_exact():
    """Convection on a face of quad8 (h L / 30 [...]) and its load h T_inf
    on the same rule (a uniform T = T_inf: no flux); a reaction in tria3
    (the consistent mass)."""
    d = shapes.rectangle(2.0, 1.0, nx=1, ny=1, etype="quad8")
    law = Material(rho=1.0, c=1.0, heat=M.Fourier(1.0))
    K0 = tangent(Heat(d, law))
    m = Heat(d, law, loads=[Convection("bottom", 5.0, 20.0)])
    bottom = d.ngroups["bottom"]
    bottom = bottom[np.argsort(np.asarray(d.coors)[bottom, 0])]
    np.testing.assert_allclose((tangent(m) - K0)[np.ix_(bottom, bottom)],
                               5.0 * 2.0 * LINE3, atol=1e-13)
    T = nField(d, 20.0)
    r = m.residual(T, m.initial_state())
    np.testing.assert_allclose(np.asarray(r.data), 0.0, atol=1e-12)

    d = Domain([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0, 1, 2]], "tria3")
    K0 = tangent(Diffusion(d, M.Fick(1.0)))
    K = tangent(Diffusion(d, M.Fick(1.0), loads=[Reaction(2.0)]))
    np.testing.assert_allclose(K - K0, 2.0 * (np.ones((3, 3)) + np.eye(3))
                               / 24, atol=1e-15)


def test_values_at_gauss_points():
    """A coefficient given at the Gauss points of the elements keeps its
    term on their rule, with a warning and a note in the summary; a field
    given at them for an `of` of a capacity is an error that says so (at
    the nodes it is evaluated on the exact rule)."""
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=1, etype="tria6")
    top = d.boundary["top"]
    law = Material(rho=1.0, c=1.0, heat=M.Fourier(1.0))
    with pytest.warns(UserWarning, match="on the rule of the elements"):
        m = Heat(d, law, loads=[Convection(top, gField(top, 5.0), 20.0)])
    assert m.bterm_where[0].etype is top.etype
    assert "of the elements (it reads a gField)" in m.summary()

    law = Material(rho=1.0, c=M.of("p", lambda p: 1.0 + p),
                   heat=M.Fourier(1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = Heat(d, law)
    C = dense(m.with_fields(p=nField(d, 1.0)).damping())
    ref = Heat(d.with_quadrature(4), Material(rho=1.0, c=2.0,
                                              heat=M.Fourier(1.0)))
    np.testing.assert_allclose(C, dense(ref.damping()), atol=1e-14)
    with pytest.raises(ValueError, match="given at the Gauss points"):
        m.with_fields(p=gField(d, 1.0)).damping()


def test_with_quadrature():
    """The same mesh, groups and measure on another rule; of faces their
    degree (from the elements they belong to: the same normals), not
    bdegree; the domain itself for its own degrees; the repr names a
    rule other than the default."""
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=1, etype="tria3")
    d = d.with_groups(egroups={"a": [0, 1]}).with_measure(thickness=2.0)
    d2 = d.with_quadrature(2)
    assert d2.etype is element("tria3", degree=2) and d2.ngauss == 3
    assert d2.nnode == d.nnode and np.array_equal(d2.conec, d.conec)
    assert np.array_equal(d2.egroups["a"], d.egroups["a"])
    assert float(d2.vol) == pytest.approx(float(d.vol)) == 4.0
    assert d.with_quadrature() is d and d.with_quadrature(1) is d
    assert repr(d2) == "Domain(tria3 degree 2, nelem=4, ndime=2, thickness)"
    top = d.boundary["top"]
    t4 = top.with_quadrature(4)
    assert t4.ngauss == 3 and t4.etype is element("line2", degree=4)
    np.testing.assert_allclose(np.asarray(t4.normal.data),
                               np.broadcast_to([0.0, 1.0], (2, 3, 2)),
                               atol=1e-14)
    assert float(t4.vol) == pytest.approx(4.0)
    with pytest.raises(ValueError, match="not bdegree"):
        top.with_quadrature(4, bdegree=2)
    with pytest.raises(ValueError, match="non-negative"):
        d.with_quadrature(-1)
    q = shapes.rectangle(etype="quad8r")
    assert repr(q) == "Domain(quad8r, nelem=1, ndime=2)"
    assert q.with_quadrature(4).etype._label == "quad8 degree 4"


def test_loads():
    """The value f of a load is on the exact rule (of values at the nodes
    the mass times them, also from Load.vector, of an `of` reading another
    field at the nodes the same), F and values at the Gauss points on the
    rule of the elements (without a warning: they define the load); the
    summary shows the rule of f."""
    d = Domain([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0, 1, 2]], "tria3")
    Mf = (np.ones((3, 3)) + np.eye(3)) / 24 @ np.array([1.0, 0.0, 0.0])
    f = nField(d, [1.0, 0.0, 0.0])
    m = Heat(d, M.Fourier(1.0), loads=[Load(d, f)])
    np.testing.assert_allclose(np.asarray(m.load_vectors()[0]), Mf,
                               atol=1e-15)
    np.testing.assert_allclose(np.asarray(Load(d, f).vector(d, 0.0).data),
                               Mf, atol=1e-15)
    assert "Load(Domain(tria3, nelem=1, ndime=2)): degree 2" in \
        " ".join(m.summary().split())
    m = Heat(d, M.Fourier(1.0), loads=[Load(d, M.of("p", lambda p: p))])
    m = m.with_fields(p=f)
    np.testing.assert_allclose(np.asarray(m.load_vectors()[0]), Mf,
                               atol=1e-15)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        m = Heat(d, M.Fourier(1.0), loads=[Load(d, gField(d, 1.0))])
    np.testing.assert_allclose(np.asarray(m.load_vectors()[0]), 1 / 6,
                               atol=1e-15)  # (one point: A/3 each)
    # f at the nodes on the exact rule and F (a flux) on the elements'
    F = gField(d, np.array([1.0, 0.0]))
    m = Heat(d, M.Fourier(1.0), loads=[Load(d, f, F)])
    gradN = np.array([-1.0, 1.0, 0.0]) * 0.5    # dN/dx times the area
    np.testing.assert_allclose(np.asarray(m.load_vectors()[0]),
                               Mf + gradN, atol=1e-15)
