import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import elements
from fempy.elements import element

NAMES = ["point", "line2", "line3", "tria3", "tria6", "tetr4", "tetr10",
         "quad4", "quad4r", "quad8", "quad8r", "quad9", "quad9r",
         "hexa8", "hexa8r", "hexa20", "hexa20r", "hexa27", "hexa27r",
         "line4", "tria10", "tetr20"]

OLD = np.load(os.path.join(os.path.dirname(__file__), "data",
                           "old_elems.npz"))

TABLES = ["ncoors", "gcoors", "gweights", "nshp", "nshpd", "gshp", "gshpd",
          "gshpd2", "bncoors", "bgcoors", "bgshp", "bgshpd", "bgshpd2"]


@pytest.mark.parametrize("name", NAMES)
def test_same_as_old_fempy(name):
    e = element(name)
    for t in TABLES:
        key = f"{name}/{t}"
        if key not in OLD:
            continue
        assert np.allclose(getattr(e, t), OLD[key], atol=1e-12), t
    if f"{name}/faces" in OLD:
        assert np.array_equal(e.faces, OLD[f"{name}/faces"])


@pytest.mark.parametrize("name", NAMES)
def test_basic_identities(name):
    e = element(name)
    assert np.allclose(e.nshp, np.eye(e.nnode))         # Kronecker delta
    assert np.allclose(e.gshp.sum(1), 1.)                # partition of unity
    assert np.allclose(e.gshpd.sum(1), 0.)
    assert e.gshp.shape == (e.ngauss, e.nnode)
    assert e.gshpd.shape == (e.ngauss, e.nnode, e.ndime)
    assert e.gshpd2.shape == (e.ngauss, e.nnode, e.ndime, e.ndime)
    if e.btype is not None:
        nf, nbg = e.nfaces, e.btype.ngauss
        assert e.bgshpd.shape == (nf, nbg, e.nnode, e.ndime)


def test_call_and_transforms():
    e = element("quad4")
    x = jnp.array([0.2, -0.3])
    assert e(x).shape == (4,)
    assert np.allclose(e.d(x), jax.jacfwd(e)(x))
    assert np.allclose(jax.vmap(e)(e.gcoors), e.gshp)
    # element passed through jit as a pytree
    f = jax.jit(lambda el, x: el.d(x))
    assert np.allclose(f(e, x), e.d(x))
    assert np.allclose(jax.jit(lambda el: el.gweights.sum())(e), 4.)


def test_pytree_structure():
    e = element("quad4")
    leaves = jax.tree_util.tree_leaves(e)
    assert all(isinstance(v, jax.Array) for v in leaves)
    e2 = jax.tree_util.tree_map(lambda v: v, e)
    assert type(e2) is type(e) and e2.degree == e.degree
    assert isinstance(e2.btype, elements.Line2)


def test_registry():
    assert element("quad4") is element("quad4")
    assert elements.tria3 is element("tria3")
    assert element("quad4", 5).ngauss == 9
    with pytest.raises(ValueError):
        element("nope")
    with pytest.raises(ValueError):
        element("line2r")  # no reduced version


def test_names_and_degrees_checked():
    """A name of no reduced version says so (it was an unknown type), an
    unknown one lists the types; a degree that is not a non-negative
    integer is an error (-1 was taken, 2.5 truncated to 2)."""
    with pytest.raises(ValueError, match="tria6 has no reduced version"):
        element("tria6r")
    with pytest.raises(ValueError, match="'point1'.* point, line2"):
        element("point1")
    for bad in (-1, 2.5, 2.0, True, "2"):
        with pytest.raises(ValueError, match="degree must be a non-neg"):
            element("quad4", degree=bad)
        with pytest.raises(ValueError, match="bdegree must be a non-neg"):
            element("quad4", bdegree=bad)
    assert element("quad4", degree=np.int64(1)) is element("quad4r")
    assert element("quad4", degree=0).ngauss == 1


def test_reduced():
    e = element("hexa8r")
    assert e is element("hexa8", reduced=True) is element("hexa8", 1, 1)
    assert e is elements.hexa8r
    assert (e.degree, e.bdegree, e.ngauss, e.btype.ngauss) == (1, 1, 1, 1)
    h = elements.Hexa8(reduced=True)
    assert (h.degree, h.bdegree) == (1, 1)
    q = element("quad4r")
    assert (q.degree, q.bdegree, q.ngauss) == (1, 1, 1)  # line2 default
    assert element("hexa20r").bdegree == 3
    assert element("hexa8").bdegree == 3                  # actual, not None
    assert element("point").bdegree is None
    # explicit degrees override reduced
    assert element("hexa8", bdegree=3, reduced=True).btype.ngauss == 4
    with pytest.raises(ValueError):
        elements.Line2(reduced=True)
    with pytest.raises(AttributeError):
        elements.nope


# polynomial degree each element reproduces exactly
COMPLETE = {"line2": 1, "line3": 2, "line4": 3, "tria3": 1, "tria6": 2,
            "tria10": 3, "tetr4": 1, "tetr10": 2, "tetr20": 3, "quad4": 1,
            "quad8": 2, "quad9": 2, "hexa8": 1, "hexa20": 2, "hexa27": 2}


@pytest.mark.parametrize("name", sorted(COMPLETE))
def test_reproduces_polynomials(name):
    # sum_i N_i(x) p(x_i) = p(x) for every polynomial p of total degree
    # up to COMPLETE[name]
    from itertools import product
    e = element(name)
    deg = COMPLETE[name]
    rng = np.random.default_rng(0)
    x = jnp.asarray(rng.uniform(0, 0.3, (5, e.ndime)))
    N = jax.vmap(e)(x)
    for k in product(range(deg + 1), repeat=e.ndime):
        if sum(k) > deg:
            continue
        pn = np.prod(e.ncoors**np.array(k), axis=1)
        px = np.prod(np.asarray(x)**np.array(k), axis=1)
        assert np.allclose(N @ pn, px, atol=1e-12), k


@pytest.mark.parametrize("name", ["tria3", "tria6", "tria10",
                                  "tetr4", "tetr10", "tetr20"])
def test_simplex_face_nodes(name):
    # face nodes lie where the face element puts them on the face spanned
    # by its corner nodes
    e = element(name)
    b = e.btype
    for f in e.bncoors:
        c = np.asarray(f[:e.ndime])
        if e.ndime == 2:  # line faces, local coordinate in [-1, 1]
            s = b.ncoors[:, 0]
            x = np.outer((1 - s)/2, c[0]) + np.outer((1 + s)/2, c[1])
        else:  # triangle faces
            x = c[0] + b.ncoors @ (c[1:] - c[0])
        assert np.allclose(f, x)


@pytest.mark.parametrize("name,gtype", [("line2", 1), ("line3", 8),
                                        ("line4", 26), ("tria3", 2),
                                        ("tria6", 9), ("tria10", 21),
                                        ("quad4", 3), ("quad8", 16),
                                        ("quad9", 10), ("tetr4", 4),
                                        ("tetr10", 11), ("tetr20", 29),
                                        ("hexa8", 5), ("hexa20", 17),
                                        ("hexa27", 12)])
def test_gmsh_node_order(name, gtype):
    gmsh = pytest.importorskip("gmsh")
    gmsh.initialize()
    try:
        props = gmsh.model.mesh.getElementProperties(gtype)
    finally:
        gmsh.finalize()
    nn, dim = props[3], props[1]
    gc = np.array(props[4]).reshape(nn, dim)
    assert np.allclose(element(name).ncoors, gc)


# ### Geometry methods
GEOM = [n for n in NAMES if n != "point"]


@pytest.mark.parametrize("name", GEOM)
def test_geometry_on_reference(name):
    # element on its own reference coordinates: identity mapping
    e = element(name)
    xe = jnp.asarray(e.ncoors)
    assert np.allclose(e.interp(xe), e.gcoors)
    assert np.allclose(e.jac(xe), np.eye(e.ndime))
    assert np.allclose(e.det(xe), 1)
    assert np.allclose(e.ijac(xe), np.eye(e.ndime))
    assert np.allclose(e.gvol(xe), e.gweights)
    assert np.allclose(e.gnk(xe), e.gshpd)


@pytest.mark.parametrize("name", GEOM)
def test_reference_normals(name):
    e = element(name)
    n = e.bnormals
    assert n.shape == (e.nfaces, e.ndime)
    assert np.allclose(np.linalg.norm(n, axis=1), 1)
    nc = np.asarray(e.ncoors)
    for f, nf in zip(np.asarray(e.faces), n):
        fc = nc[f]
        assert np.allclose((fc - fc[0]) @ nf, 0)  # normal to the face
        assert (fc.mean(0) - nc.mean(0)) @ nf > 0  # outward
    # bnormal on reference coordinates gives the reference normals
    xe = jnp.asarray(nc)
    for f in range(e.nfaces):
        assert np.allclose(e.bnormal(xe, f), n[f])


def test_manifold_geometry():
    # tria3 lying in a tilted plane in 3D
    e = element("tria3")
    xe = jnp.array([[0.0, 0, 0], [1, 0, 1], [0, 1, 0]])
    assert np.allclose(e.det(xe), np.sqrt(2))
    assert np.allclose(e.normal(xe), [-1 / np.sqrt(2), 0, 1 / np.sqrt(2)])
    # ijac is a left inverse of the Jacobian
    assert np.allclose(e.ijac(xe) @ e.jac(xe), np.eye(2))
    with pytest.raises(ValueError):
        element("tetr4").normal(jnp.asarray(element("tetr4").ncoors))


def test_first_made_inside_jit(monkeypatch):
    """Elements are kept by name: made first inside jax.jit, their tables
    are arrays, those of elements made outside."""
    import functools

    from fempy import elements
    monkeypatch.setattr(elements, "_element", functools.cache(
        elements._element.__wrapped__))         # (an empty cache)
    made = {}

    @jax.jit
    def f(x):
        for name in elements._ELEMENTS:
            made[name] = elements.element(name)
        return x
    f(1.0)
    for name, e in made.items():
        assert elements.element(name) is e
        a, b = jax.tree.leaves(e), jax.tree.leaves(type(e)())
        assert len(a) == len(b)
        for x, y in zip(a, b):
            assert not isinstance(x, jax.core.Tracer)
            np.testing.assert_allclose(x, y, atol=1e-14)
