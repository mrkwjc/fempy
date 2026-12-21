import numpy as np
import pytest

from fempy import nField, shapes

allc = np.allclose

SIDES = ("left", "right", "bottom", "top", "back", "front")


def measure(d):
    return float(nField(d, 1.0).integrate())


def check_sides(d, lengths, origin):
    """Side groups: nodes on the planes, faces covering them."""
    dim = len(lengths)
    x = np.asarray(d.coors)
    size = np.prod(lengths)
    for k in range(dim):
        for name, at in zip(SIDES[2 * k:2 * k + 2],
                            (origin[k], origin[k] + lengths[k])):
            on = np.flatnonzero(np.isclose(x[:, k], at))
            assert np.array_equal(d.ngroups[name], on)
            if dim > 1:
                assert allc(measure(d.boundary[name]), size / lengths[k])


@pytest.mark.parametrize("etype", ["line2", "line3", "line4"])
def test_line(etype):
    d = shapes.line(2.0, 3, etype, origin=-1.0)
    p = d.nenod - 1
    assert d.nelem == 3 and d.nnode == 3 * p + 1
    assert allc(np.sort(np.asarray(d.coors[:, 0])),
                np.linspace(-1, 1, 3 * p + 1))
    assert allc(measure(d), 2.0)
    check_sides(d, [2.0], [-1.0])


@pytest.mark.parametrize("etype, nnode, nsub", [
    ("quad4", 12, 1), ("quad8", 29, 1), ("quad9", 35, 1), ("quad4r", 12, 1),
    ("tria3", 12, 2), ("tria6", 35, 2), ("tria10", 70, 2)])
def test_rectangle(etype, nnode, nsub):
    d = shapes.rectangle(2.0, 3.0, 2, 3, etype, origin=(1.0, -1.0))
    assert d.nelem == 6 * nsub and d.nnode == nnode
    assert np.array_equal(d.nodes, np.arange(d.nnode))  # no unused nodes
    assert allc(measure(d), 6.0)
    assert allc(measure(d.boundary), 10.0)              # conforming mesh
    check_sides(d, [2.0, 3.0], [1.0, -1.0])


@pytest.mark.parametrize("etype, nnode, nsub", [
    ("hexa8", 27, 1), ("hexa20", 81, 1), ("hexa27", 125, 1),
    ("tetr4", 27, 6), ("tetr10", 125, 6), ("tetr20", 343, 6)])
def test_box(etype, nnode, nsub):
    d = shapes.box(1.0, 2.0, 3.0, 2, etype=etype)
    assert d.nelem == 8 * nsub and d.nnode == nnode
    assert np.array_equal(d.nodes, np.arange(d.nnode))
    assert allc(measure(d), 6.0)
    assert allc(measure(d.boundary), 22.0)
    check_sides(d, [1.0, 2.0, 3.0], [0.0, 0.0, 0.0])


def test_defaults():
    assert shapes.line().etype.name == "line2"
    d = shapes.rectangle(nx=3)
    assert d.etype.name == "quad4" and d.nelem == 9
    d = shapes.box(nx=2, nz=1)
    assert d.etype.name == "hexa8" and d.nelem == 4


def test_node_numbering():
    # lattice order, last axis fastest; quad4 corners counterclockwise
    d = shapes.rectangle(1, 1, 2, 1)
    assert allc(d.coors, [[0, 0], [0, 1], [.5, 0], [.5, 1], [1, 0], [1, 1]])
    assert np.array_equal(d.conec, [[0, 2, 3, 1], [2, 4, 5, 3]])


def test_graded():
    x = np.geomspace(1, 8, 4)
    d = shapes.grid(x, [0, 1], etype="quad8")
    xs = np.unique(np.asarray(d.coors[:, 0]))
    mid = (x[:-1] + x[1:]) / 2
    assert allc(xs, np.sort(np.r_[x, mid]))
    assert allc(measure(d), 7.0)


def polar(x):
    r, t = x[:, 0], x[:, 1]
    return np.c_[r * np.cos(t), r * np.sin(t)]


@pytest.mark.parametrize("etype, tol", [
    ("quad4", 1e-2), ("quad9", 1e-5), ("tria6", 1e-5), ("tria10", 1e-6)])
def test_map(etype, tol):
    d = shapes.rectangle(1, np.pi / 2, 4, 8, etype, origin=(1, 0),
                         map=polar)
    assert np.isclose(measure(d), 3 * np.pi / 4, rtol=tol)
    r = np.linalg.norm(np.asarray(d.coors), axis=1)
    assert allc(r[d.ngroups["left"]], 1) and allc(r[d.ngroups["right"]], 2)
    assert np.isclose(measure(d.boundary["left"]), np.pi / 2, rtol=tol)


def test_map_adds_dimension():
    d = shapes.line(np.pi / 2, 8, "line3",
                    map=lambda x: np.c_[np.cos(x), np.sin(x)])
    assert d.ndime == 2 and d.nedim == 1
    assert np.isclose(measure(d), np.pi / 2, rtol=1e-5)


def test_errors():
    with pytest.raises(ValueError, match="increasing"):
        shapes.grid([0, 0, 1])
    with pytest.raises(ValueError, match="increasing"):
        shapes.grid([0])
    with pytest.raises(ValueError, match="give grid lines"):
        shapes.grid([0, 1], None, [0, 1])
    with pytest.raises(ValueError, match="on a 2D grid"):
        shapes.rectangle(etype="hexa8")
    with pytest.raises(ValueError, match="positive integers"):
        shapes.rectangle(nx=0)
    with pytest.raises(ValueError, match="map must return"):
        shapes.line(map=lambda x: x[:1])
    with pytest.raises(ValueError, match="Jacobian"):
        shapes.rectangle(map=lambda x: x * [-1, 1])  # mirror


@pytest.mark.parametrize("etype", ["quad4", "quad9", "tria6"])
def test_merge_ring(etype):
    kw = dict(origin=(1, 0), map=polar)
    cut = shapes.rectangle(1, 2 * np.pi, 4, 16, etype, **kw)
    d = shapes.rectangle(1, 2 * np.pi, 4, 16, etype, merge=True, **kw)
    seam = cut.ngroups["bottom"].size
    assert d.nnode == cut.nnode - seam and d.nelem == cut.nelem
    # closed: the boundary is the two circles only
    exact = measure(d.boundary["left"]) + measure(d.boundary["right"])
    assert allc(measure(d.boundary), exact)
    assert np.isclose(exact, 6 * np.pi, rtol=1e-2)
    assert allc(measure(cut.boundary), exact + 2)
    # the seam groups now coincide
    assert np.array_equal(d.ngroups["bottom"], d.ngroups["top"])


def test_merge_noop():
    d = shapes.rectangle(1, 1, 3, merge=True)
    assert d.nnode == 16


def test_join():
    a = shapes.rectangle(1, 1, 2, 2, "quad8")
    b = shapes.rectangle(1, 1, 2, 2, "quad8", origin=(1, 0))
    d = shapes.join(a, b)
    ref = shapes.rectangle(2, 1, 4, 2, "quad8")
    assert d.nnode == ref.nnode and d.nelem == 8
    assert allc(measure(d.boundary), 6.0)
    # groups united: 'left' of b is the interface, 'right' of a too
    assert np.array_equal(d.ngroups["left"], np.union1d(
        np.flatnonzero(np.isclose(d.coors[:, 0], 0)),
        np.flatnonzero(np.isclose(d.coors[:, 0], 1))))
    assert allc(measure(d.boundary["bottom"]), 2.0)
    with pytest.raises(ValueError, match="same element type"):
        shapes.join(a, shapes.rectangle())
    with pytest.raises(ValueError, match="collapse"):
        shapes.rectangle(1, 1e-12, merge=True)  # flat: nodes merge


def test_join_errors():
    """Coincident elements (a mesh twice, a ring wound twice) and domains
    with a measure (it would be lost): errors."""
    a = shapes.rectangle(1, 1, 2)
    with pytest.raises(ValueError, match="coincide"):
        shapes.join(a, a)
    with pytest.raises(ValueError, match="coincide"):
        shapes.rectangle(1, 4 * np.pi, 2, 16, origin=(1, 0), map=polar,
                         merge=True)
    for m in (a.with_measure(thickness=2.0),
              a.with_measure(axisymmetric=True)):
        with pytest.raises(ValueError, match="measure"):
            shapes.join(m, shapes.rectangle(1, 1, 2, origin=(1, 0)))
    with pytest.raises(ValueError, match="measure"):
        shapes.join(shapes.line(1, 2).with_measure(area=0.1))


@pytest.mark.parametrize("etype", ["quad4", "quad8", "quad9", "tria3",
                                   "tria6", "tria10"])
def test_disk(etype):
    d = shapes.disk(2.0, 8, etype, center=(1.0, -1.0))
    order = 1 if etype in ("quad4", "tria3") else 2
    tol = (1e-2, 1e-5)[order - 1]
    assert np.isclose(measure(d), 4 * np.pi, rtol=tol)
    assert allc(measure(d.boundary), measure(d.boundary["outer"]))
    r = np.linalg.norm(np.asarray(d.coors) - [1, -1], axis=1)
    assert allc(r[d.ngroups["outer"]], 2.0)
    assert np.all(r <= 2.0 + 1e-12)
    J = np.asarray(d._gdet)
    assert J.min() > 0.2 * J.max()             # no degenerate elements


@pytest.mark.parametrize("etype", ["hexa8", "hexa20"])
def test_cylinder(etype):
    d = shapes.cylinder(1.0, 2.0, 4, etype=etype, center=(0, 0, 1))
    tol = 3e-2 if etype == "hexa8" else 1e-4
    assert np.isclose(measure(d), 2 * np.pi, rtol=tol)
    b = d.boundary
    assert allc(measure(b), sum(measure(b[k])
                                for k in ("outer", "back", "front")))
    z = np.asarray(d.coors[:, 2])
    assert allc(z[d.ngroups["back"]], 1) and allc(z[d.ngroups["front"]], 3)
    with pytest.raises(ValueError, match="only hexahedra"):
        shapes.cylinder(etype="tetr4")
    with pytest.raises(ValueError, match="core"):
        shapes.disk(core=0.8)
    with pytest.raises(ValueError, match="center of a disk must be 2"):
        shapes.disk(center=(0, 0, 0))
    with pytest.raises(ValueError, match="center of a cylinder must be 3"):
        shapes.cylinder(center=(0, 0))
