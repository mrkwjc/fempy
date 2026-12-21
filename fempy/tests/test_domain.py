import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy.domain import Domain
from fempy.elements import _ELEMENTS, element

allc = np.allclose

NAMES = sorted(n for n in _ELEMENTS if n != "point")

# reference element volumes and boundary measures
REF = {"line": (2.0, 2.0), "quad": (4.0, 8.0), "hexa": (8.0, 24.0),
       "tria": (0.5, 2 + np.sqrt(2)), "tetr": (1 / 6, 1.5 + np.sqrt(3) / 2)}


def single(name, A=None, shift=0.0):
    """Domain of one reference element mapped by x -> A x + shift."""
    e = element(name)
    x = np.asarray(e.ncoors)
    if A is not None:
        x = x @ np.asarray(A).T
    return Domain(x + shift, np.arange(e.nnode)[None], name)


def affine(ndime, seed=0):
    rng = np.random.default_rng(seed)
    A = np.eye(ndime) + 0.3 * rng.uniform(-1, 1, (ndime, ndime))
    assert np.linalg.det(A) > 0
    return A


@pytest.mark.parametrize("name", NAMES)
def test_reference_volumes(name):
    d = single(name)
    vol, bvol = REF[name[:4]]
    assert allc(d.vol, vol)
    assert allc(d.boundary.vol, bvol)
    assert allc(d.faces.vol, bvol)  # single element: faces == boundary


@pytest.mark.parametrize("name", NAMES)
def test_divergence_theorem(name):
    # int_dV n dS = 0,  int_dV x (x) n dS = V I  on a mapped element
    A = affine(element(name).ndime)
    d = single(name, A, shift=0.7)
    b = d.boundary
    n, w = b._normal, b._gvol
    assert allc(jnp.linalg.norm(n, axis=-1), 1)
    assert allc(jnp.einsum("egi,eg->i", n, w), 0)
    xn = jnp.einsum("egi,egj,eg->ij", b._gcoors, n, w)
    assert allc(xn, d.vol * np.eye(d.ndime))
    assert allc(d.vol, REF[name[:4]][0] * np.linalg.det(A))


@pytest.mark.parametrize("name", [n for n in NAMES
                                  if n[:4] in ("tetr", "hexa")])
def test_surface_edge_normals(name):
    # edges of the faces of a 3D element: in-plane outward normals
    d = single(name, affine(3, 1))
    b = d.boundary
    for f in range(b.nelem):
        face = b[f]
        nf = face._normal[0, 0]  # faces are flat
        edges = face.boundary
        n, w = edges._normal, edges._gvol
        assert allc(n @ nf, 0)
        assert allc(jnp.einsum("egi,eg->i", n, w), 0)
        xn = jnp.einsum("egi,egj,eg->ij", edges._gcoors, n, w)
        assert allc(xn, face.vol * (np.eye(3) - np.outer(nf, nf)))


def test_tetr4_normals():
    # values from old fempy
    d = single("tetr4")
    n = d.boundary._normal[:, 0]
    s3 = 1 / np.sqrt(3)
    assert allc(n, [[0, -1, 0], [s3, s3, s3], [-1, 0, 0], [0, 0, -1]])
    e = d.boundary[0].boundary
    s2 = 1 / np.sqrt(2)
    assert allc(e._normal[:, 0], [[0, 0, -1], [s2, 0, s2], [-1, 0, 0]])
    assert allc(e.evol.data, [1, np.sqrt(2), 1])


def test_negative_determinant():
    with pytest.raises(ValueError, match="determinant"):
        Domain([[0, 0], [1, 0], [0, 1]], [[0, 2, 1]], "tria3")


def test_validation():
    with pytest.raises(ValueError, match="shape"):
        Domain([[0, 0], [1, 0], [0, 1]], [[0, 1]], "tria3")
    with pytest.raises(ValueError, match="nodes"):
        Domain([[0, 0], [1, 0], [0, 1]], [[0, 1, 3]], "tria3")
    with pytest.raises(ValueError, match="3D elements in 2D"):
        Domain(np.zeros((4, 2)), [[0, 1, 2, 3]], "tetr4")
    with pytest.raises(ValueError, match="unknown"):
        Domain(np.zeros((4, 2)), [[0, 1, 2, 3]], "foo4")


@pytest.mark.parametrize("name", NAMES)
def test_gradient_of_linear_function(name):
    d = single(name, affine(element(name).ndime, 2))
    a = np.arange(1.0, d.ndime + 1)
    u = d.coors @ a
    grad = jax.vmap(d.etype.grad)(d._ecoors, u[d.conec])
    assert allc(grad, a)


# ### Simple 2D mesh (as in old fempy tests)
#
#   6 __7__ 8
#    |\ |\ |
#   3|_\4_\|5
#    |\ |\ |
#    |_\|_\|__
#   0   1  2  9
COORS = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1],
                  [0, 2], [1, 2], [2, 2], [3, 0]], dtype=float)
CONEC = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4],
                  [3, 4, 6], [4, 7, 6], [4, 5, 7], [5, 8, 7]])
EDGES = np.array([[0, 1], [1, 2], [2, 5], [5, 8], [8, 7], [7, 6],
                  [6, 3], [3, 0]])
EGROUPS = {"q1": [0, 1], "q2": [2, 3], "q3": [4, 5], "q4": [6, 7]}
NGROUPS = {"l": [0, 3, 6], "cpoint": [4], "opoint": [9],
           "cross": [6, 4, 2]}


@pytest.fixture
def d2():
    return Domain(COORS, CONEC, "tria3", ngroups=NGROUPS, egroups=EGROUPS)


def sorted_rows(c):
    c = np.sort(c, axis=1)
    return c[np.lexsort(c.T[::-1])]


def test_simple2d(d2):
    assert d2.nnode == 10  # node 9 is not used, numbering is global
    assert allc(d2.nodes, np.arange(9))
    assert allc(d2.vol, 4)
    assert d2.faces.nelem == 24
    assert allc(sorted_rows(d2.boundary.conec), sorted_rows(EDGES))
    assert allc(d2.boundary.vol, 8)
    assert d2.boundary.boundary.nelem == 0  # closed curve


def test_groups(d2):
    assert allc(d2.egroup("q2"), [2, 3])
    assert allc(d2.ngroup("q2"), [1, 2, 4, 5])
    assert allc(d2.ngroup("cross"), [2, 4, 6])
    assert allc(d2.egroup(None), np.arange(8))
    assert allc(d2.egroup(slice(None, None, 3)), [0, 3, 6])
    assert allc(d2.egroup(np.arange(8) > 5), [6, 7])
    with pytest.raises(KeyError):
        d2.egroup("nothing")
    with pytest.raises(IndexError):
        d2.egroup([8])
    # element groups from node groups: all nodes in the group
    assert allc(d2.boundary.egroup("l"), np.sort(d2.boundary.find([[6, 3], [3, 0]])))
    # groups are read-only
    with pytest.raises(TypeError):
        d2.egroups["x"] = [0]
    with pytest.raises(ValueError):
        d2.egroups["q1"][0] = 5


def test_ngroup_sort():
    # the node numbers shuffled, the coordinates with round-off
    from fempy import shapes
    rng = np.random.default_rng(0)
    d = shapes.box(3.0, 2.0, 1.0, nx=3, ny=2, nz=1)
    perm = rng.permutation(d.nnode)
    x = np.zeros((d.nnode, 3))
    x[perm] = np.asarray(d.coors) + 1e-14 * rng.uniform(-1, 1, (d.nnode, 3))
    d = Domain(x, perm[d.conec], "hexa8",
               ngroups={k: perm[v] for k, v in d.ngroups.items()},
               egroups={"first": [0]})
    top = np.flatnonzero(x[:, 2] > 0.5)
    for key in ("back", "front", "top", "left", "first", None, top,
                x[:, 2] > 0.5):
        ids = d.ngroup(key)
        r = x[ids].round(6)
        for sort in ("x", "xy", "yx", "zxy", 1, (2, 0, 1), [1, 0]):
            s = d.ngroup(key, sort=sort)
            assert allc(np.sort(s), ids)
            axes = ["xyz".index(c) for c in sort] if isinstance(sort, str) \
                else np.atleast_1d(sort)
            v = x[s].round(6)[:, axes]
            assert allc(v, r[np.lexsort(r[:, axes].T[::-1])][:, axes])
    # a structured surface as arrays
    g = x[d.ngroup(top, sort="xy")].reshape(4, 3, 3)
    assert allc(g[:, :, 0], np.arange(4)[:, None])
    assert allc(g[:, :, 1], np.arange(3))
    # exactly equal coordinates: by id; the result is read-only
    e = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
    s = e.ngroup(None, sort="y")
    assert allc(s[:3], e.ngroup("bottom")) and allc(s[3:], e.ngroup("top"))
    with pytest.raises(ValueError):
        s[0] = 1
    assert len(e.ngroup([], sort="xy")) == 0
    for sort in ("", "z", "xx", "r", 2, -1, (0, 0), 0.0, True, [[0]], ()):
        with pytest.raises(ValueError, match="different axes of 'xy'"):
            e.ngroup(None, sort=sort)


def test_ngroup_sort_traced():
    from fempy import shapes
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)

    def length(a):
        e = d.replace(coors=d.coors * a)
        x = e.coors[e.ngroup("top", sort="x"), 0]
        return x[-1] - x[0]
    assert allc(jax.grad(length)(1.5), 2)
    assert allc(jax.jacfwd(length)(1.5), 2)
    with pytest.raises(ValueError, match="sort needs the values"):
        jax.jit(length)(1.5)


def test_with_groups(d2):
    d = d2.with_groups(ngroups={"top": COORS[:, 1] == 2},
                       egroups={"q1": [7]})
    assert allc(d.ngroup("top"), [6, 7, 8])
    assert allc(d.egroup("q1"), [7])
    assert allc(d2.egroup("q1"), [0, 1])  # original unchanged
    assert d.coors is d2.coors


def test_subdomain(d2):
    q4 = d2["q4"]
    assert allc(q4.conec, CONEC[6:])
    assert allc(q4.vol, 1)
    assert allc(q4.boundary.vol, 4)
    assert q4.coors is d2.coors
    assert allc(q4.egroup("q4"), [0, 1])
    assert len(q4.egroup("q1")) == 0
    assert allc(q4.ngroup("q4"), [4, 5, 7, 8])
    # boundary of a subdomain includes the cut faces
    assert q4.boundary.nelem == 4
    # face groups are inherited from elements
    b = d2.boundary
    assert allc(sorted_rows(b.conec[b.egroup("q4")]), [[5, 8], [7, 8]])
    assert allc(sorted_rows(d2.faces["q1"].conec),
                sorted_rows(d2.faces.conec[:6]))


def test_find(d2):
    b = d2.boundary
    ids = b.find([[3, 6], [1, 0]])
    assert allc(sorted_rows(b.conec[ids]), [[0, 1], [3, 6]])
    with pytest.raises(KeyError):
        b.find([[0, 4]])
    # rows of another width are not taken apart
    with pytest.raises(ValueError, match="rows of 4 nodes"):
        d2.boundary.find([[0, 1, 2, 5]])
    with pytest.raises(IndexError):
        d2.boundary.find([[0, 99]])
    assert len(d2.boundary.find([])) == 0


def test_face_groups(d2):
    # boundary segment 'left' and interior edges 'diag', node order ignored
    d = d2.with_groups(fgroups={"left": [[3, 0], [6, 3]],
                                "diag": [[3, 1], [6, 4]]})
    assert set(d.fgroups) == {"left", "diag"} and not d2.fgroups
    b = d.boundary
    assert allc(b.egroup("left"), np.sort(b.find([[0, 3], [3, 6]])))
    assert len(b.egroup("diag")) == 0  # interior: not on the boundary
    f = d.faces
    assert len(f.egroup("diag")) == 4  # both copies of each interior edge
    assert allc(sorted_rows(f["diag"].conec), [[1, 3], [1, 3], [4, 6], [4, 6]])
    # shared by subdomains (root node numbering)
    q1 = d["q1"]
    assert allc(sorted_rows(q1.boundary["left"].conec), [[0, 3]])
    assert allc(sorted_rows(q1.boundary["diag"].conec), np.empty((0, 2)))
    assert allc(sorted_rows(q1.faces["diag"].conec), [[1, 3], [1, 3]])
    # rows of another width are ignored; empty groups are fine
    d = d2.with_groups(fgroups={"tri": [[0, 1, 3]], "none": np.empty((0, 2), int)})
    assert len(d.boundary.egroup("none")) == 0
    for dom in (d, d.boundary):  # not a group of elements or edges
        with pytest.raises(KeyError):
            dom.egroup("tri")


def test_face_groups_precedence(d2):
    # node group 'l' selects both left edges, face group 'l' only one;
    # face groups also override element groups inherited by the faces
    d = d2.with_groups(fgroups={"l": [[0, 3]], "q1": [[0, 1]]})
    b = d.boundary
    assert allc(sorted_rows(b["l"].conec), [[0, 3]])
    assert allc(sorted_rows(d2.boundary["l"].conec), [[0, 3], [3, 6]])
    assert allc(sorted_rows(b["q1"].conec), [[0, 1]])
    assert allc(d.egroup("q1"), [0, 1])  # elements keep their group


def test_face_groups_3d():
    # bottom face (width 4) and edge 0-1 (width 2) of a hexa8
    d = single("hexa8").with_groups(fgroups={"bottom": [[0, 1, 2, 3]],
                                             "e01": [[1, 0]]})
    assert d.boundary["bottom"].nelem == 1
    assert allc(d.boundary["bottom"].vol, 4)
    edges = d.boundary.faces
    assert edges["e01"].nelem == 2  # edge of two faces
    assert allc(sorted_rows(edges["e01"].conec), [[0, 1], [0, 1]])
    assert edges["bottom"].nelem == 4  # inherited: edges of 'bottom'
    assert d.boundary["bottom"].boundary.nelem == 4


def test_face_groups_errors(d2):
    with pytest.raises(IndexError):
        d2.with_groups(fgroups={"x": [[0, 10]]})
    with pytest.raises(IndexError):
        d2.with_groups(fgroups={"x": [[0.0, 1.0]]})
    with pytest.raises(IndexError):
        d2.with_groups(fgroups={"x": np.zeros((1, 2, 2), int)})
    with pytest.raises(TypeError):
        d2.fgroups["x"] = [[0, 1]]
    d = Domain(COORS, CONEC, "tria3", fgroups={"x": [0, 1]})  # one row
    assert d.fgroups["x"].shape == (1, 2)
    with pytest.raises(ValueError):
        d.fgroups["x"][0, 0] = 5


def test_parent_maps(d2):
    b = d2.boundary
    faces = np.asarray(element("tria3").faces)
    assert allc(b.conec, CONEC[b.pelem][np.arange(b.nelem)[:, None],
                                        faces[b.pface]])


def test_empty_subdomain(d2):
    e = d2[[]]
    assert e.nelem == 0
    assert allc(e.vol, 0)
    assert e.boundary.nelem == 0


# ### Manifolds
def test_surface_in_3d(d2):
    R = np.linalg.qr(np.random.default_rng(3).normal(size=(3, 3)))[0]
    x = np.c_[COORS, np.zeros(len(COORS))] @ R.T
    s = Domain(x, CONEC, "tria3")
    assert allc(s.vol, 4)
    assert allc(s._normal, np.sign(np.linalg.det(R)) * R[:, 2])
    assert allc(s.boundary.vol, 8)
    # boundary normals lie in the plane and point out
    b, b2 = s.boundary, d2.boundary
    assert allc(b._normal, b2._normal @ R[:, :2].T)
    # tangential gradient of a linear function
    a = np.array([1.0, 2.0, 3.0])
    g = jax.vmap(s.etype.grad)(s._ecoors, (s.coors @ a)[s.conec])
    n = R[:, 2]
    assert allc(g, a - (a @ n) * n)


def test_curve_in_2d():
    t = np.linspace(0, 2 * np.pi, 201)[:-1]
    x = np.c_[np.cos(t), np.sin(t)]
    conec = np.c_[np.arange(200), np.roll(np.arange(200), -1)]
    c = Domain(x, conec, "line2")
    assert allc(c.vol, 200 * 2 * np.sin(np.pi / 200))
    # counterclockwise curve: outward normal
    assert allc(jnp.einsum("egi,egi->eg", c._normal, c._gcoors),
                np.cos(np.pi / 200))
    assert c.boundary.nelem == 0


def test_points():
    p = Domain(np.zeros((3, 2)), [[0], [2]], "point")
    assert allc(p.vol, 2)
    assert p.faces is None and p.boundary is None
    with pytest.raises(ValueError):
        p.normal


# ### JAX
def test_pytree_and_jit(d2):
    leaves, treedef = jax.tree_util.tree_flatten(d2)
    assert any(leaf is d2.coors for leaf in leaves)
    traces = []

    @jax.jit
    def vol(d):
        traces.append(1)
        return d.vol, d.boundary.vol

    assert allc(vol(d2), (4, 8))
    assert allc(vol(d2.replace(coors=2 * d2.coors)), (16, 16))
    assert len(traces) == 1  # topology is static, coors are traced


def test_shape_derivative(d2):
    # d(area)/d(coors) of a boundary node moved outwards
    g = jax.grad(lambda x: d2.replace(coors=x).vol)(d2.coors)
    assert allc(g[8], [0.5, 0.5])
    assert allc(g[4], [0, 0])  # interior node


def test_made_inside_transformations(d2):
    """A domain made of traced coordinates: checked with their values
    under jax.grad, not under jax.jit."""
    def vol(x):
        return Domain(x, CONEC, "tria3").vol
    x = d2.coors
    assert allc(jax.jit(vol)(x), 4)
    ref = jax.grad(lambda x: d2.replace(coors=x).vol)(x)
    assert allc(jax.grad(vol)(x), ref) and allc(jax.jit(jax.grad(vol))(x), ref)
    assert allc(jax.vmap(vol)(jnp.stack([x, 2 * x])), [4, 16])
    flip = jnp.array([-1.0, 1.0])
    with pytest.raises(ValueError, match="determinant"):
        jax.grad(vol)(x * flip)
    assert allc(jax.jit(vol)(x * flip), -4)
