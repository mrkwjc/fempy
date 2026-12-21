import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import shapes, tensor as T
from fempy.domain import Domain
from fempy.fields import (eField, gField, nField, div, grad, onboundary,
                          onnodes)
from fempy.tests.test_domain import COORS, CONEC, EGROUPS, NGROUPS, single

allc = np.allclose


@pytest.fixture
def d2():
    return Domain(COORS, CONEC, "tria3", ngroups=NGROUPS, egroups=EGROUPS)


def grid(n=4, etype="quad4"):
    """Unit square, n x n quad4 elements (or split into tria3)."""
    return shapes.rectangle(1, 1, n, n, etype)


def linear(x):
    return 1.0 + 2.0 * x[..., 0] - 3.0 * x[..., 1]


def test_construction(d2):
    f = nField(d2)
    assert f.shape == (10,) and f.vshape == () and f.pshape == (10,)
    v = nField(d2, [1.0, 2.0])
    assert v.shape == (10, 2) and allc(v.data[3], [1, 2])
    e = eField(d2, np.arange(8.0))
    assert e.vshape == () and allc(e.data, np.arange(8))
    g = gField(d2, np.eye(2))
    assert g.shape == (8, d2.ngauss, 2, 2)
    assert nField(d2, 1, dtype=int).dtype == jnp.int64
    with pytest.raises(TypeError):
        nField(d2, g)
    assert "nField" in repr(v)


def test_indexing(d2):
    u = nField(d2, np.arange(10.0))
    assert allc(u["l"], [0, 3, 6])
    assert allc(u["q2"], [1, 2, 4, 5])  # nodes of element group
    assert allc(u[2:4], [2, 3])
    v = nField(d2, np.arange(20.0).reshape(10, 2))
    assert allc(v["l", 1], [1, 7, 13])
    e = eField(d2, np.arange(8.0))
    assert allc(e["q3"], [4, 5])
    assert allc(e["cross"], [])  # no element has all nodes in 'cross'
    g = gField(d2, e.ongauss.data)
    assert g["q4"].shape == (2, d2.ngauss)


def test_at(d2):
    u = nField(d2, 1.0)
    w = u.at["l"].set(0.0)
    assert allc(w.data, [0, 1, 1, 0, 1, 1, 0, 1, 1, 1])
    assert allc(u.data, 1)  # immutable
    assert allc(u.at["l"].add(2.0)["l"], 3)
    assert allc(u.at["l"].get(), 1)
    v = nField(d2, [1.0, 1.0]).at["l", 0].multiply(5.0)
    assert allc(v.data[:, 0], [5, 1, 1, 5, 1, 1, 5, 1, 1, 1])
    assert allc(v.data[:, 1], 1)
    e = eField(d2, 0.0).at["q1"].set(1.0)
    assert allc(e.data, [1, 1, 0, 0, 0, 0, 0, 0])


def test_subfield(d2):
    u = nField(d2, np.arange(10.0))
    s = u.subfield("q2")
    assert s.domain.nelem == 2 and s.data is u.data
    e = eField(d2, np.arange(8.0)).subfield("q3")
    assert e.domain.nelem == 2 and allc(e.data, [4, 5])
    g = gField(d2, 1.0).subfield([0, 7])
    assert g.shape == (2, d2.ngauss)


def test_arithmetic(d2):
    t = gField(d2, np.eye(2))
    s = gField(d2, 2.0)
    assert allc((t * s).data, 2 * np.eye(2))  # leading alignment
    assert allc((s * t).data, 2 * np.eye(2))
    assert allc((t + [[0, 1], [0, 0]]).data[0, 0], [[1, 1], [0, 1]])
    assert allc((1 - t).data[3, 0], [[0, 1], [1, 0]])
    assert allc((2 / s).data, 1)
    assert allc((s ** 2).data, 4) and allc((2 ** s).data, 4)
    assert allc((-s).data, -2) and allc(abs(-s).data, 2)
    assert (s > 1).dtype == bool and bool((s == 2).data.all())
    r = jnp.array([[0.0, -1.0], [1.0, 0.0]])
    assert allc((r @ t @ r).data, -np.eye(2))
    v = gField(d2, [1.0, 2.0])
    assert allc((t @ v).data, [1, 2])
    assert allc((v @ v).data, 5)
    with pytest.raises(ValueError):
        t + gField(d2[[0]], 1.0)


def test_mixed_kinds(d2):
    n = nField(d2, linear(d2.coors))
    e = eField(d2, np.arange(8.0))
    g = gField(d2, 2.0)
    for r in (n * g, g * n):
        assert isinstance(r, gField) and allc(r.data, 2 * n.ongauss.data)
    r = e + g
    assert isinstance(r, gField) and allc(r.data, e.ongauss.data + 2)
    r = n - e  # both to the Gauss points
    assert isinstance(r, gField)
    assert allc(r.data, n.ongauss.data - e.ongauss.data)
    # node field on a boundary: interpolated on the boundary elements
    b = d2.boundary
    q = -n * b.normal
    assert isinstance(q, gField) and q.domain is b
    assert allc(q.data, -n.onboundary.ongauss.data[..., None]
                * b.normal.data)
    # map and tensor functions
    t = gField(d2, np.eye(2))
    assert isinstance(T.dot(t, nField(d2, [1.0, 2.0])), gField)
    assert allc(t.map(lambda a, s: s * a, e).data[3], 3 * np.eye(2))
    # not exact or other domains: explicit
    with pytest.raises(ValueError):
        g + eField(d2[[0, 1]], 1.0)
    with pytest.raises(ValueError):
        g + nField(grid(2), 1.0)


def test_map(d2):
    eps = gField(d2, np.array([[1.0, 2.0], [0.0, 1.0]]))
    mu = gField(d2, np.arange(8.0)[:, None] * np.ones(d2.ngauss))

    def stress(e, mu, lam, scale=1.0):
        assert e.shape == (2, 2) and mu.shape == ()
        es = 0.5 * (e + e.T)
        return scale * (lam * jnp.trace(es) * jnp.eye(2) + 2 * mu * es)

    s = eps.map(stress, mu, 1.0, scale=2.0)
    assert isinstance(s, gField) and s.shape == eps.shape
    assert allc(s.data[3, 0], 2 * (2 * np.eye(2) + 6 * np.array(
        [[1, 1], [1, 1]])))
    w, v = s.map(jnp.linalg.eigh)  # pytree output
    assert w.shape == eps.shape[:2] + (2,) and v.shape == eps.shape
    s1 = eps.map(stress, nField(d2, 1.0), 1.0)  # converted to gField
    assert allc(s1.data, eps.map(stress, gField(d2, 1.0), 1.0).data)
    with pytest.raises(ValueError):
        eps.map(stress, gField(d2[[0]], 1.0), 1.0)


def test_map_keywords(d2):
    """Fields given by keyword are mapped as those by position."""
    s = nField(d2, d2.x[:, 0])
    e = eField(d2, np.arange(8.0))

    def fn(a, b, c=0.0, k=1.0):
        return a * b + k * c
    ref = s.map(fn, 2.0, s, 3.0)
    assert allc(s.map(fn, 2.0, c=s, k=3.0).data, ref.data)
    assert allc(s.map(fn, b=2.0, k=3.0, c=s).data, ref.data)
    r = s.map(fn, 2.0, c=e)                     # (mixed kinds: promoted)
    assert isinstance(r, gField) and r.domain.ndime == 2
    assert allc(r.data, (2.0 * s + e).data)
    # the functions of fempy.tensor
    lam, mu = eField(d2, 1.0 + np.arange(8.0)), 2.0
    C = T.isotropic(lam, mu, 2)
    for D in (T.isotropic(lam=lam, mu=mu, d=2), T.isotropic(mu, mu=lam, d=2)):
        assert isinstance(D, eField) and D.vshape == (2, 2, 2, 2)
    assert allc(T.isotropic(lam=lam, mu=mu, d=2).data, C.data)
    assert allc(T.isotropic(mu, mu=lam, d=2).data,
                T.isotropic(mu, lam, 2).data)


def test_loops_and_truth(d2):
    s = nField(d2, d2.x[:, 0])
    assert len(list(s)) == d2.nnode and allc(list(s), s.data)
    assert 2.0 in s and 5.0 not in s            # (both end)
    for test in (lambda: bool(s == s), lambda: s in [s + 1, s]):
        with pytest.raises(ValueError, match="truth value of a field"):
            test()
    assert bool((s == s)[:].all()) and not bool((s == s + 1)[:].any())


def test_ongauss_linear(d2):
    u = nField(d2, linear(d2.coors))
    g = u.ongauss
    assert allc(g.data, linear(d2._gcoors))
    assert allc(eField(d2, np.arange(8.0)).ongauss.data[:, -1], np.arange(8))


def test_onelems(d2):
    u = nField(d2, linear(d2.coors))
    centroids = d2._ecoors.mean(1)
    assert allc(u.onelems.data, linear(centroids))
    assert allc(gField(d2, 3.0).onelems.data, 3)


@pytest.mark.parametrize("etype", ["tria3", "quad4", "tria6", "quad8",
                                   "quad9"])
def test_onnodes_constant(etype):
    d = grid(3, "quad4" if etype.startswith("quad") else "tria3")
    if etype not in ("tria3", "quad4"):
        d = _to_quadratic(d, etype)
    g = gField(d, [2.0, -1.0])
    n = onnodes(g)
    assert allc(n.data, [2, -1])


def _to_quadratic(d, etype):
    """Mesh of the same cells with midside (and center) nodes."""
    from fempy.elements import element
    e1, e2 = d.etype, element(etype)
    xi = np.asarray(e2.ncoors)
    N = np.asarray(jax.vmap(e1)(jnp.asarray(xi)))  # (n2, n1)
    x = np.einsum("an,enk->eak", N, np.asarray(d._ecoors)).reshape(-1, 2)
    xr = np.round(x, 12)
    u, inv = np.unique(xr, axis=0, return_inverse=True)
    return Domain(u, inv.reshape(d.nelem, -1), etype)


def test_onnodes_linear(d2):
    # exact at nodes with point-symmetric patches
    u = nField(d2, linear(d2.coors))
    n = u.ongauss.onnodes
    assert allc(n.data[4], u.data[4])
    d = grid(4)
    u = nField(d, linear(d.coors))
    n = u.ongauss.onnodes
    inner = (np.abs(np.asarray(d.coors) - 0.5) < 0.4).all(1)
    assert allc(n.data[inner], u.data[inner])
    # unused nodes get 0
    assert eField(d2, 1.0).onnodes.data[9] == 0
    assert allc(eField(d2, 1.0).onnodes.data[:9], 1)


def test_grad_div(d2):
    u = nField(d2, linear(d2.coors))
    g = grad(u)
    assert isinstance(g, gField) and g.shape == (8, d2.ngauss, 2)
    assert allc(g.data, [2, -3])
    v = nField(d2, d2.coors @ jnp.array([[1.0, 2.0], [3.0, 4.0]]).T)
    assert grad(v).shape == (8, d2.ngauss, 2, 2)
    assert allc(grad(v).data, [[1, 2], [3, 4]])
    assert allc(div(v).data, 5)
    with pytest.raises(TypeError):
        grad(g)
    with pytest.raises(ValueError):
        div(u)


@pytest.mark.parametrize("name", ["tria6", "quad9", "tetr10", "hexa8"])
def test_integrate(name):
    d = single(name, shift=0.3)
    x = nField(d, d.coors)
    assert allc(x.integrate(), d._gcoors.reshape(-1, d.ndime).T
                @ d._gvol.ravel())
    assert allc(nField(d, 1.0).integrate(), d.vol)
    assert allc(eField(d, 2.0).integrate(), 2 * d.vol)


def test_integrate_centroid(d2):
    x = nField(d2, d2.coors)
    assert allc(x.integrate(), [4, 4])  # centroid (1, 1), area 4
    assert allc(x.average, [1, 1])


def test_reductions():
    d = grid(4, "quad8")
    x = np.asarray(d.coors)
    d = d.with_groups(egroups={"left": np.asarray(d.xe)[:, 0] < 0.5})
    f = nField(d, np.c_[x[:, 0] + 2.0, -x[:, 1] - 1.0])
    for name in ("min", "max", "sum", "mean"):
        op = getattr(np, name)
        r = getattr(f, name)()
        assert r.shape == (2,) and allc(r, op(np.asarray(f.data), axis=0))
        # parts: the nodes of their elements only, not the zeros or the
        # values elsewhere
        for part in (d["left"], d.boundary["right"], d.linear()):
            g = nField(part, f.data)
            assert allc(getattr(g, name)(),
                        op(np.asarray(f.data)[part.nodes], axis=0))
        e = f.onelems
        assert allc(getattr(e, name)(), op(np.asarray(e.data), axis=0))
        assert allc(getattr(e.subfield("left"), name)(),
                    op(np.asarray(e["left"]), axis=0))
        s = grad(f)
        assert allc(getattr(s, name)(), op(np.asarray(s.data), axis=(0, 1)))
        assert getattr(f.map(lambda v: v[0]), name)().shape == ()
        # compiled, and the derivative
        part = nField(d["left"], f.data)
        assert allc(jax.jit(lambda q: getattr(q, name)())(part),
                    getattr(part, name)())
    # projected to nodes: zeros outside of the domain, not counted
    p = eField(d["left"], 3.0).onnodes
    assert allc(p.data.min(), 0) and allc(p.min(), 3) and allc(p.mean(), 3)
    # the points where a condition holds
    assert int((f.map(lambda v: v[0]) > 2.5).sum()) == \
        int((x[:, 0] > 0.5).sum())
    g = jax.grad(lambda a: nField(d["left"], a).sum().sum())(f.data)
    assert allc(g[:, 0], np.isin(np.arange(d.nnode), d["left"].nodes))
    # mean: of the points; average: by the volume
    q = shapes.grid([0.0, 1.0, 4.0], [0.0, 1.0])
    v = eField(q, [0.0, 1.0])
    assert allc(v.mean(), 0.5) and allc(v.average, 0.75)


def test_faces_boundary(d2):
    u = nField(d2, linear(d2.coors))
    b = onboundary(u)
    assert b.domain.nelem == 8 and b.data is u.data
    assert allc(b.ongauss.data, linear(b.domain._gcoors))
    e = eField(d2, np.arange(8.0))
    f = e.onfaces
    assert f.shape == (24,) and allc(f.data, np.repeat(np.arange(8), 3))
    eb = e.onboundary
    assert allc(eb.data, np.arange(8)[d2.boundary.pelem])
    gb = gField(d2, np.arange(8.0)[:, None] * np.ones(d2.ngauss)).onboundary
    assert isinstance(gb, gField)
    assert allc(gb.data[:, 0], np.arange(8)[d2.boundary.pelem])
    # flux of a constant vector through a closed boundary vanishes
    n = d2.boundary.normal
    assert allc((n * 1.0).integrate(), 0)
    p = Domain(np.zeros((1, 2)), [[0]], "point")
    with pytest.raises(ValueError):
        nField(p, 1.0).onboundary


def test_jit_and_grad(d2):
    @jax.jit
    def energy(u):
        e = grad(u)
        return (e * e).map(jnp.sum).integrate()

    u = nField(d2, linear(d2.coors))
    assert allc(energy(u), 13 * 4)
    du = jax.grad(energy)(u)
    assert isinstance(du, nField) and du.shape == u.shape

    # shape derivative of the domain volume: through the field's domain
    def area(c):
        return nField(d2.replace(coors=c), 1.0).integrate()

    dA = jax.grad(area)(d2.coors)
    assert allc(dA.sum(0), 0)
    assert allc(dA[4], 0)  # interior node


def test_coordinate_fields(d2):
    x = d2.x
    assert isinstance(x, nField) and x.data is d2.coors
    assert x.vshape == (2,) and x.domain is d2
    xg = d2.xg
    assert isinstance(xg, gField) and allc(xg.data, d2._gcoors)
    xe = d2.xe
    assert isinstance(xe, eField)
    assert allc(xe.data, d2._ecoors.mean(1))  # tria3: centroid = node mean
    q = grid(2, "quad4")
    assert allc(q.xe.data, [[.25, .25], [.25, .75], [.75, .25], [.75, .75]])
    f = x.map(lambda p: p[0] * p[1])
    assert allc(f.data, d2.coors[:, 0] * d2.coors[:, 1])
    # connectivity for indexing JAX data
    assert np.array_equal(d2.jconec, d2.conec)
    assert allc(jax.jit(lambda c: c[d2.jconec])(d2.coors), d2._ecoors)
    # geometry fields
    assert isinstance(d2.dv, gField) and allc(d2.dv.data, d2._gvol)
    assert isinstance(d2.evol, eField) and allc(d2.evol.data.sum(), d2.vol)
    n = d2.boundary.normal
    assert isinstance(n, gField) and n.vshape == (2,)
    assert allc(T.norm(n).data, 1)
    # subdomain: shared root numbering
    s = d2.subdomain("q2")
    assert s.x.shape == x.shape


def test_move(d2):
    u = nField(d2, [1.0, -2.0])
    m = d2.move(u)
    assert allc(m.coors, d2.coors + np.array([1, -2])) and allc(m.vol, d2.vol)
    assert allc(d2.move(np.asarray(u.data)).coors, m.coors)
    assert d2.coors is not m.coors and allc(d2.x.data, COORS)
    assert allc(d2.move(d2.coors).vol, 4 * d2.vol)  # u = x: scale by 2
    with pytest.raises(TypeError):
        d2.move(eField(d2, [1.0, 0.0]))
    with pytest.raises(ValueError):
        d2.move(nField(d2, 1.0))

    def area(u):
        return d2.move(u).vol

    # d area / du = boundary normal measure; uniform shift -> 0
    g = jax.grad(area)(u)
    assert isinstance(g, nField) and allc(g.data.sum(0), 0)
