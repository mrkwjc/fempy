import importlib
import json
import xml.etree.ElementTree as ET

import numpy as np
import pytest

import fempy.io as fio
from fempy import Analysis, Dirichlet, element, shapes
from fempy import materials as M
from fempy.elements import _ELEMENTS
from fempy.fields import eField, gField, nField

allc = np.allclose


def curved(x):
    """A smooth non-affine map of (N, ndime) points (mid-nodes off the
    straight lines: a wrong node order shows)."""
    x = np.asarray(x, dtype=float)
    out = x + 0.0
    out[:, 0] += 0.2 * x[:, -1] ** 2
    if x.shape[1] > 1:
        out[:, 1] += 0.1 * np.sin(3 * x[:, 0])
    if x.shape[1] > 2:
        out[:, 2] += 0.15 * x[:, 0] * x[:, 1]
    return out


def domain(name, n=1):
    """A curved mesh of elements 'name'."""
    dim = _ELEMENTS[name].ncoors.shape[1]
    if dim == 1:
        return shapes.line(1.0, nx=n, etype=name,
                           map=lambda x: np.c_[x, 0.3 * x[:, 0] ** 2])
    if dim == 2:
        return shapes.rectangle(1.0, 1.0, nx=n, etype=name, map=curved)
    return shapes.box(1.0, 1.0, 1.0, nx=n, etype=name, map=curved)


NAMES = [k for k in fio._VTK if k != "point"]


# ### VTK node order
@pytest.mark.parametrize("name", NAMES)
def test_vtk_node_order(name):
    """fempy's local node coordinates permuted = VTK's parametric ones
    (an affine map fitted on the corners, which come first in both)."""
    dm = pytest.importorskip("vtkmodules.vtkCommonDataModel")
    e = _ELEMENTS[name]
    nc = np.asarray(e.ncoors, dtype=float)
    n, dim = nc.shape
    cell = dm.vtkGenericCell.InstantiateCell(fio._VTK[name])
    cell.GetPointIds().SetNumberOfIds(n)
    cell.GetPoints().SetNumberOfPoints(n)
    for i in range(n):
        cell.GetPointIds().SetId(i, i)
    if isinstance(cell, (dm.vtkHigherOrderTriangle, dm.vtkHigherOrderTetra)):
        cell.Initialize()  # (the degree from the number of points)
    assert cell.GetNumberOfPoints() == n
    pc = cell.GetParametricCoords()
    pc = np.array([pc[i] for i in range(3 * n)]).reshape(n, 3)[:, :dim]
    perm = fio._PERM.get(name, list(range(n)))
    assert sorted(perm) == list(range(n))
    ncorner = dim + 1 if name[:4] in ("tria", "tetr") else 2 ** dim
    a = np.c_[nc[:ncorner], np.ones(ncorner)]
    A = np.linalg.lstsq(a, pc[:ncorner], rcond=None)[0]
    assert allc(np.c_[nc[perm], np.ones(n)] @ A, pc)


def _read_vtu(path):
    from vtkmodules.vtkIOXML import vtkXMLUnstructuredGridReader
    r = vtkXMLUnstructuredGridReader()
    r.SetFileName(str(path))
    r.Update()
    return r.GetOutput()


def _arrays(data):
    from vtkmodules.util.numpy_support import vtk_to_numpy
    return {data.GetArrayName(i): vtk_to_numpy(data.GetArray(i))
            for i in range(data.GetNumberOfArrays())}


@pytest.mark.parametrize("name", NAMES)
def test_vtu_geometry(tmp_path, name):
    """Points of curved elements as VTK interpolates them from the file
    = fempy's interpolation at the same local points."""
    pytest.importorskip("vtkmodules.vtkIOXML")
    d = domain(name)
    fio.write(tmp_path / "x.vtu", d)
    out = _read_vtu(tmp_path / "x.vtu")
    e = d.etype
    nc = np.asarray(e.ncoors, dtype=float)
    n, dim = nc.shape
    assert out.GetNumberOfCells() == d.nelem
    rng = np.random.default_rng(0)
    for c in range(d.nelem):
        cell = out.GetCell(c)
        assert cell.GetCellType() == fio._VTK[name]
        xc = np.array([cell.GetPoints().GetPoint(i) for i in range(n)])
        xe = np.zeros((n, 3))
        xe[:, :d.ndime] = np.asarray(d.coors)[np.asarray(d.conec)[c]]
        # VTK's parametric coordinates of fempy's local ones (affine,
        # from the nodes: the order is checked in test_vtk_node_order)
        pc = cell.GetParametricCoords()
        pc = np.array([pc[i] for i in range(3 * n)]).reshape(n, 3)
        perm = fio._PERM.get(name, list(range(n)))
        A = np.linalg.lstsq(np.c_[nc[perm], np.ones(n)], pc,
                            rcond=None)[0]
        for _ in range(3):
            xi = rng.uniform(0.05, 0.3, dim)
            w = [0.0] * n
            cell.InterpolateFunctions(np.r_[xi, 1.0] @ A, w)
            assert allc(np.asarray(w) @ xc, np.asarray(e(xi)) @ xe)


@pytest.mark.parametrize("binary", [True, False])
def test_vtu_data(tmp_path, binary):
    pytest.importorskip("vtkmodules.vtkIOXML")
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=1, etype="quad8")
    d = d.with_groups(egroups={"a": [0]})
    u = nField(d, d.coors)                             # vector, 2D
    s = eField(d, np.arange(d.nelem))                  # integers
    T = np.array([[1.0, 2.0], [3.0, 4.0]])
    g = gField(d, np.broadcast_to(T, (d.nelem, d.ngauss, 2, 2)))
    b = eField(d, np.array([True, False]))
    v6 = nField(d, np.arange(6.0))                     # flattened as is
    path = tmp_path / "x.vtu"
    fio.write(path, d, {"u": u, "s": s, "g": g, "b": b, "v6": v6},
              binary=binary)
    assert (path.read_bytes().find(b"AppendedData") > 0) == binary
    out = _read_vtu(path)
    pts = _arrays(out.GetPointData())
    cells = _arrays(out.GetCellData())
    assert list(pts) == ["group:left", "group:right", "group:bottom",
                         "group:top", "u", "v6"]
    assert list(cells) == ["group:a", "s", "g", "b"]
    assert allc(pts["u"], np.c_[d.coors, np.zeros(d.nnode)])
    assert allc(pts["v6"], np.arange(6.0))
    left = np.zeros(d.nnode)
    left[d.ngroups["left"]] = 1
    assert np.array_equal(pts["group:left"], left)
    assert np.array_equal(cells["group:a"], [1, 0])
    assert cells["s"].dtype.kind == "i" and np.array_equal(cells["s"], [0, 1])
    assert allc(cells["g"], [1, 2, 0, 3, 4, 0, 0, 0, 0])
    assert np.array_equal(cells["b"], [1, 0])
    assert out.GetFieldData().GetArray("TimeValue") is None
    # a single step with its time; without groups
    fio.write(path, d, {"u": [u]}, times={"u": [2.5]}, groups=False,
              binary=binary)
    out = _read_vtu(path)
    assert list(_arrays(out.GetPointData())) == ["u"]
    assert not _arrays(out.GetCellData())
    assert out.GetFieldData().GetArray("TimeValue").GetValue(0) == 2.5


def test_steps():
    d = shapes.rectangle(1.0, 1.0, etype="quad4")
    u, v, w = nField(d, 1.0), nField(d, 2.0), nField(d, 3.0)
    E = eField(d, 1.0)
    ts, steps, static = fio._steps({"E": E, "x": []}, None)
    assert ts == [None] and steps == [[("E", E)]] and static == ["E"]
    # by position, repeated times allowed; static E in every step
    ts, steps, static = fio._steps({"E": E, "u": [u, v]}, {"u": [1, 1]})
    assert ts == [1, 1] and steps == [[("E", E), ("u", u)],
                                      [("E", E), ("u", v)]]
    # by time: other times; a single field with a time is a step
    ts, steps, static = fio._steps({"u": [u, v], "w": w, "E": E},
                                   {"u": [0, 2], "w": 1})
    assert ts == [0, 1, 2] and static == ["E"]
    assert steps == [[("u", u), ("E", E)], [("w", w), ("E", E)],
                     [("u", v), ("E", E)]]
    with pytest.raises(ValueError, match="repeated"):
        fio._steps({"u": [u, v], "w": w}, {"u": [0, 0], "w": 1})
    with pytest.raises(ValueError, match="2 steps, 3 times"):
        fio._steps({"u": [u, v]}, {"u": [0, 1, 2]})
    with pytest.raises(TypeError, match="dict"):
        fio._steps({"u": [u, v]}, [0, 1])


def test_pvd(tmp_path):
    pytest.importorskip("vtkmodules.vtkIOXML")
    d = shapes.box(1.0, 1.0, 2.0, nx=1, nz=2, etype="hexa20")
    us = [nField(d, k * d.coors) for k in (1, 2, 3)]
    E = eField(d, np.array([1.0, 2.0]))
    path = tmp_path / "out" / "res.pvd"
    path.parent.mkdir()
    fio.write(path, d, {"u": us, "E": E}, times={"u": [0.1, 0.2, 0.3]})
    root = ET.parse(path).getroot()
    sets = root.find("Collection").findall("DataSet")
    assert [float(s.get("timestep")) for s in sets] == [0.1, 0.2, 0.3]
    assert [s.get("file") for s in sets] == [f"res/res_000{k}.vtu"
                                             for k in range(3)]
    for k, s in enumerate(sets):
        out = _read_vtu(path.parent / s.get("file"))
        assert allc(_arrays(out.GetPointData())["u"], (k + 1) * d.coors)
        assert allc(_arrays(out.GetCellData())["E"], [1, 2])  # static
        t = out.GetFieldData().GetArray("TimeValue").GetValue(0)
        assert t == [0.1, 0.2, 0.3][k]
    # no lists: one step at time 0
    fio.write(path, d, {"E": E})
    sets = ET.parse(path).getroot().find("Collection").findall("DataSet")
    assert len(sets) == 1 and float(sets[0].get("timestep")) == 0.0


def _xdmf_grids(path):
    """The grids of an XDMF file: (time, {name: array}) with the mesh as
    'points' and 'cells'."""
    import h5py
    root = ET.parse(path).getroot()
    grids = []
    for g in root.iter("Grid"):
        if g.get("GridType") != "Uniform":
            continue
        out = {}
        for tag, key in (("Geometry", "points"), ("Topology", "cells")):
            out[key] = g.find(tag).find("DataItem")
        for at in g.findall("Attribute"):
            out[at.get("Name")] = at.find("DataItem")
        for k, item in out.items():
            file, ds = item.text.split(":")
            with h5py.File(path.parent / file) as h5:
                out[k] = (h5[ds][()], ds)
        t = g.find("Time")
        grids.append((None if t is None else float(t.get("Value")), out))
    return grids


def test_xdmf(tmp_path):
    pytest.importorskip("h5py")
    d = domain("hexa27", n=2)
    us = [nField(d, k * d.coors) for k in (1, 2)]
    g = gField(d, np.broadcast_to(np.eye(3), (d.nelem, d.ngauss, 3, 3)))
    path = tmp_path / "res.xdmf"
    fio.write(path, d, {"u": us, "g": g}, times={"u": [0.5, 1.5]})
    grids = _xdmf_grids(path)
    assert [t for t, _ in grids] == [0.5, 1.5]
    left = np.isin(np.arange(d.nnode), d.ngroups["left"])
    for k, (_, data) in enumerate(grids):
        assert allc(data["points"][0], d.coors)
        assert np.array_equal(data["cells"][0],
                              np.asarray(d.conec)[:, fio._PERM["hexa27"]])
        assert allc(data["u"][0], (k + 1) * d.coors)
        assert allc(data["g"][0], np.eye(3).ravel())
        assert np.array_equal(data["group:left"][0], left)
        # stored once: the mesh, groups and 'g'; u per step
        for name in ("points", "cells", "g", "group:left", "u"):
            same = data[name][1] == grids[0][1][name][1]
            assert same == (k == 0 or name != "u")
    # one step without lists: one grid, no time
    fio.write(path, d, {"g": g}, groups=False)
    grids = _xdmf_grids(path)
    assert len(grids) == 1 and grids[0][0] is None
    assert set(grids[0][1]) == {"points", "cells", "g"}
    # VTK's XDMF reader (ParaView): the same cells as from a .vtu
    try:
        from vtkmodules.vtkIOXdmf2 import vtkXdmfReader
        importlib.import_module("vtkmodules.vtkIOXML")    # (_read_vtu)
    except ImportError:
        vtkXdmfReader = None
    if vtkXdmfReader is not None:
        from vtkmodules.vtkCommonExecutionModel import \
            vtkStreamingDemandDrivenPipeline as SDDP
        fio.write(path, d, {"u": us, "g": g}, times={"u": [0.5, 1.5]})
        fio.write(tmp_path / "res.vtu", d)
        a = _read_vtu(tmp_path / "res.vtu")
        r = vtkXdmfReader()
        r.SetFileName(str(path))
        r.UpdateInformation()
        assert r.GetOutputInformation(0).Get(SDDP.TIME_STEPS()) == (0.5, 1.5)
        r.UpdateTimeStep(1.5)
        b = r.GetOutputDataObject(0)
        if b.IsA("vtkMultiBlockDataSet"):
            b = b.GetBlock(0)
        assert allc(_arrays(b.GetPointData())["u"], 2 * d.coors)
        for c in range(d.nelem):
            ca, cb = a.GetCell(c), b.GetCell(c)
            assert cb.GetCellType() == ca.GetCellType()
            assert allc([a.GetPoint(ca.GetPointId(i)) for i in range(27)],
                        [b.GetPoint(cb.GetPointId(i)) for i in range(27)])
    with pytest.raises(ValueError, match="XDMF has no tetr20"):
        fio.write(path, shapes.box(etype="tetr20"))


def _same_domain(d, d2):
    assert d2.etype is d.etype
    assert np.array_equal(d2.coors, d.coors)
    assert np.array_equal(d2.conec, d.conec)
    for k in ("ngroups", "egroups", "fgroups"):
        a, b = getattr(d, k), getattr(d2, k)
        assert list(a) == list(b)
        assert all(np.array_equal(a[n], b[n]) for n in a)
    assert (d2._mkind, d2._mform) == (d._mkind, d._mform)
    if d._measure is None:
        assert d2._measure is None
    else:
        assert np.array_equal(d2._measure, d._measure)


def test_save_load(tmp_path):
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=2, etype="quad4r")
    a = np.asarray(d.xe.data)[:, 0] < 1
    d = d.with_groups(egroups={"a": a, "b": ~a})
    d = d.with_measure(thickness={"a": 0.1, "b": 0.2})
    u = nField(d, d.coors)
    s = eField(d, np.arange(d.nelem, dtype=np.int32))
    g = gField(d, np.arange(d.nelem * d.ngauss * 4.0).reshape(
        d.nelem, d.ngauss, 2, 2))
    path = tmp_path / "x.npz"
    fields = {"u": [u, 2 * u], "s": s, "g": g, "r": [np.arange(3)] * 2}
    fio.save(path, d, fields, times={"u": [0.5, 1.0], "r": [0.5, 1.0]})
    assert fio.load(path).etype.degree == element("quad4r").degree
    d2, f2, t2 = fio.load(path, fields=True, times=True)
    _same_domain(d, d2)
    assert d2.boundary["left"].nelem == 2           # face groups
    assert allc(d2.vol, d.vol) and allc(d2.vol, 0.3)
    assert list(f2) == list(fields)
    assert isinstance(f2["u"], list) and len(f2["u"]) == 2
    for name, f in fields.items():
        fs = f if isinstance(f, list) else [f]
        gs = f2[name] if isinstance(f, list) else [f2[name]]
        for a, b in zip(fs, gs):
            assert type(a) is type(b)
            if isinstance(a, np.ndarray):
                assert np.array_equal(a, b)
                continue
            assert b.domain is d2 and b.dtype == a.dtype
            assert np.array_equal(a.data, b.data)
    assert t2 == {"u": [0.5, 1.0], "s": [0.0], "g": [0.0],
                  "r": [0.5, 1.0]}
    d3, f3 = fio.load(path, fields=True)
    assert set(f3) == set(fields)
    # the other measures
    for dm in (d.with_measure(axisymmetric=True),
               d.with_measure(thickness=nField(d, 1 + d.coors[:, 0])),
               d.with_measure()):
        fio.save(path, dm)
        _same_domain(dm, fio.load(path))
    # errors
    with pytest.raises(ValueError, match="does not fit"):
        fio.save(path, d, {"g": gField(d["a"], 1.0)})
    with pytest.raises(TypeError, match="numeric"):
        fio.save(path, d, {"x": ["a", "b"]})
    with pytest.raises(ValueError, match="needs fields"):
        fio.load(path, times=True)
    np.savez(tmp_path / "other.npz", x=np.zeros(2))
    with pytest.raises(ValueError, match="not a file of fempy"):
        fio.load(tmp_path / "other.npz")
    with np.load(path) as z:
        meta = json.loads(str(z["__meta__"]))
    assert meta["format"] == "fempy.fields" and meta["version"] == 1


def test_write_errors(tmp_path):
    d = shapes.rectangle(etype="tria3")
    with pytest.raises(ValueError, match="unknown format"):
        fio.write(tmp_path / "x.vtk", d)
    with pytest.raises(ValueError, match="one step"):
        fio.write(tmp_path / "x.vtu", d, {"u": [nField(d), nField(d)]})
    with pytest.raises(ValueError, match="does not fit"):
        fio.write(tmp_path / "x.pvd", shapes.rectangle(nx=2),
                  {"s": [eField(d, 1.0)]})
    assert not (tmp_path / "x.pvd").exists()     # checked before writing
    with pytest.raises(TypeError, match="need a field"):
        fio.write(tmp_path / "x.vtu", d, {"s": np.zeros(d.nnode)})
    with pytest.raises(ValueError, match="fempy.io.save"):
        fio.write(tmp_path / "x.npz", d)
    with pytest.raises(ValueError, match="fempy.io.load"):
        fio.read(tmp_path / "x.npz")


def test_analysis_model_write(tmp_path):
    pytest.importorskip("vtkmodules.vtkIOXML")
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=1, etype="quad8")
    soft = np.asarray(d.xe.data)[:, 0] < 1
    d = d.with_groups(egroups={"soft": soft, "hard": ~soft})
    a = Analysis(d, {"soft": M.Elastic(M.isotropic(1.0, 0.3)),
                     "hard": M.Elastic(M.isotropic(2.0, 0.3))},
                 constraints=[Dirichlet("left", comps=0),
                              Dirichlet("bottom", comps=1),
                              Dirichlet("right", 0.01, comps=0,
                                        amplitude=lambda t: t)])
    # the model as preview shows it
    a.model.write(tmp_path / "m.vtu", {"x": nField(d, d.coors)})
    out = _read_vtu(tmp_path / "m.vtu")
    cells, pts = _arrays(out.GetCellData()), _arrays(out.GetPointData())
    assert np.array_equal(cells["group (0 soft, 1 hard)"], [0, 1])
    assert allc(cells["C_1111"][1], 2 * cells["C_1111"][0])
    fixed = np.zeros(d.nnode)
    for k in ("left", "bottom", "right"):    # one component each
        fixed[d.ngroups[k]] += 1
    assert np.array_equal(pts["fixed"], fixed) and "x" in pts
    # nothing recorded: the current u
    a.write(tmp_path / "u.vtu")
    assert "u" in _arrays(_read_vtu(tmp_path / "u.vtu").GetPointData())
    a.run([0.5, 1.0], record={"u": None, "stress": None,
                              "umax": lambda an: np.max(an.u.data)})
    a.write(tmp_path / "a.pvd")
    sets = ET.parse(tmp_path / "a.pvd").getroot().find("Collection")
    out = _read_vtu(tmp_path / sets[1].get("file"))
    assert allc(_arrays(out.GetPointData())["u"][:, :2], a.u.data)
    assert _arrays(out.GetCellData())["stress"].shape == (d.nelem, 9)
    assert "umax" not in _arrays(out.GetCellData())
    with pytest.raises(ValueError, match="one step"):
        a.write(tmp_path / "a.vtu")
    with pytest.raises(ValueError, match="fempy.io.save"):
        a.write(tmp_path / "a.npz")
    # exactly, also results that are not fields
    fio.save(tmp_path / "a.npz", a.domain, a.results,
             {k: a.times for k in a.results})
    d2, f, t = fio.load(tmp_path / "a.npz", fields=True, times=True)
    assert t["u"] == [0.5, 1.0] and allc(f["u"][1].data, a.u.data)
    assert allc(f["stress"][1].data, a.field("stress").data)
    assert allc(f["umax"], [0.005, 0.01])


def test_read_gmsh(tmp_path):
    gmsh = pytest.importorskip("gmsh")
    import fempy.mesh as fm
    with fm.model() as g:
        g.model.occ.addRectangle(0, 0, 0, 2, 1)
        g.model.occ.synchronize()
        g.model.addPhysicalGroup(2, [1], name="plate")
        g.model.addPhysicalGroup(1, [4], name="left")
        g.option.setNumber("Mesh.MeshSizeMax", 0.5)
        g.model.mesh.generate(2)
        d = fm.from_gmsh()
        gmsh.write(str(tmp_path / "plate.unv"))
    d2 = fio.read(tmp_path / "plate.unv")
    assert d2.nelem == d.nelem and set(d2.egroups) == {"plate"}
    assert d2.boundary["left"].nelem == d.boundary["left"].nelem
    fio.write(tmp_path / "plate.msh", d, {"u": nField(d, d.coors)})
    d3, f = fio.read(tmp_path / "plate.msh", fields=True)
    assert allc(f["u"].data, d.coors)
