import numpy as np
import pytest

gmsh = pytest.importorskip("gmsh")

import fempy.mesh as fm  # noqa: E402
from fempy import element, nField, eField, gField  # noqa: E402

allc = np.allclose


@pytest.fixture
def session():
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    gmsh.option.setNumber("General.Verbosity", 2)
    yield gmsh
    gmsh.finalize()


def _box(x0, y0, z0, x1, y1, z1, dim, eps=1e-6):
    return [t for _, t in gmsh.model.getEntitiesInBoundingBox(
        x0 - eps, y0 - eps, z0 - eps, x1 + eps, y1 + eps, z1 + eps, dim)]


def plate(order=1, recombine=False, size=0.25):
    """
    2 x 1 plate of surfaces 'a' (x < 1) and 'b' (x > 1) with curves
    'left', 'bottom' (two curves), 'interface' (x = 1) and point 'corner'.
    """
    occ = gmsh.model.occ
    r = occ.addRectangle(0, 0, 0, 2, 1)
    line = occ.addLine(occ.addPoint(1, 0, 0), occ.addPoint(1, 1, 0))
    occ.fragment([(2, r)], [(1, line)])
    occ.synchronize()
    add = gmsh.model.addPhysicalGroup
    add(2, _box(0, 0, 0, 1, 1, 0, 2), name="a")
    add(2, _box(1, 0, 0, 2, 1, 0, 2), name="b")
    add(1, _box(0, 0, 0, 0, 1, 0, 1), name="left")
    add(1, _box(0, 0, 0, 2, 0, 0, 1), name="bottom")
    add(1, _box(1, 0, 0, 1, 1, 0, 1), name="interface")
    add(0, _box(0, 0, 0, 0, 0, 0, 0), name="corner")
    gmsh.option.setNumber("Mesh.MeshSizeMax", size)
    gmsh.option.setNumber("Mesh.RecombineAll", int(recombine))
    gmsh.option.setNumber("Mesh.ElementOrder", order)
    gmsh.option.setNumber("Mesh.SecondOrderIncomplete", 0)
    gmsh.model.mesh.generate(2)


@pytest.mark.parametrize("order, recombine, name",
                         [(1, False, "tria3"), (2, False, "tria6"),
                          (1, True, "quad4"), (2, True, "quad9")])
def test_plate(session, order, recombine, name):
    plate(order, recombine)
    d = fm.from_gmsh()
    assert d.etype.name == name and d.ndime == 2
    assert set(d.egroups) == {"a", "b"}
    assert set(d.fgroups) == set(d.ngroups) == {"left", "bottom",
                                                 "interface", "corner"}
    assert allc(d.vol, 2) and allc(d["a"].vol, 1) and allc(d["b"].vol, 1)
    b = d.boundary
    assert allc(b.vol, 6)
    assert allc(b["left"].vol, 1) and allc(b["bottom"].vol, 2)
    assert allc(b["left"].xg.data[..., 0], 0)
    assert len(b.egroup("interface")) == 0
    # interior curve: both copies in faces, one side via the materials
    assert allc(d.faces["interface"].vol, 2)
    for side, n in (("a", 1), ("b", -1)):
        s = d[side].boundary["interface"]
        assert allc(s.vol, 1)
        assert allc(s.normal.data, [n, 0])
    x = np.asarray(d.coors)
    assert allc(x[d.ngroup("corner")], [[0, 0]])
    assert allc(x[d.ngroup("left"), 0], 0)
    assert len(d.ngroup("left")) == len(np.flatnonzero(x[:, 0] == 0))


def test_entities(session):
    plate(size=0.5)
    assert "surface1" not in fm.from_gmsh().egroups  # opt-in
    gmsh.model.setEntityName(2, 1, "left_part")
    gmsh.model.setEntityName(2, 2, "a")  # taken by a physical group
    d = fm.from_gmsh(entities=True)
    assert set(d.egroups) == {"a", "b", "left_part", "surface2"}
    assert np.all(d.egroup("left_part") == d.egroup("a"))
    assert allc(d["surface2"].vol, 1)
    curves = {f"curve{t}" for _, t in gmsh.model.getEntities(1)}
    points = {f"point{t}" for _, t in gmsh.model.getEntities(0)}
    assert curves | points <= set(d.fgroups)
    assert allc(d.faces["curve5"].vol, 2)  # interface (both copies)
    assert allc(d.boundary["curve6"].vol, 1)  # x = 0
    assert len(d.ngroup("point1")) == 1


def test_box(session):
    occ = gmsh.model.occ
    occ.addBox(0, 0, 0, 1, 2, 3)
    occ.synchronize()
    gmsh.model.addPhysicalGroup(3, [1], name="box")
    gmsh.model.addPhysicalGroup(2, _box(0, 0, 0, 1, 2, 0, 2), name="bottom")
    gmsh.model.addPhysicalGroup(1, _box(0, 0, 0, 1, 0, 0, 1), name="edge")
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.5)
    gmsh.model.mesh.generate(3)
    d = fm.from_gmsh()
    assert d.etype.name == "tetr4" and d.ndime == 3
    assert allc(d.vol, 6) and allc(d["box"].vol, 6)
    assert allc(d.boundary["bottom"].vol, 2)
    assert allc(d.boundary["bottom"].normal.data, [0, 0, -1])
    edges = d.boundary.faces
    assert allc(edges["edge"].vol, 2)  # edge of two faces
    # inherited: edges of the faces of 'bottom'
    assert edges["bottom"].nelem == 3 * d.boundary["bottom"].nelem


def test_options_and_errors(session):
    with pytest.raises(ValueError, match="no mesh"):
        fm.from_gmsh()
    # mixed mesh: quads in x < 1, triangles in x > 1
    occ = gmsh.model.occ
    a = occ.addRectangle(0, 0, 0, 1, 1)
    b = occ.addRectangle(1, 0, 0, 1, 1)
    occ.fragment([(2, a)], [(2, b)])
    occ.synchronize()
    gmsh.model.addPhysicalGroup(2, [a, b], name="all")
    gmsh.model.addPhysicalGroup(2, [a], name="quads")
    gmsh.model.mesh.setRecombine(2, a)
    gmsh.option.setNumber("Mesh.MeshSizeMax", 0.25)
    gmsh.model.mesh.generate(2)
    with pytest.raises(ValueError, match="one element type"):
        fm.from_gmsh()
    d = fm.from_gmsh("quad4r", ndime=3)
    assert d.etype is element("quad4r") and d.ndime == 3
    assert allc(d.vol, 1)
    assert len(d.egroup("quads")) == len(d.egroup("all")) == d.nelem
    with pytest.raises(ValueError, match="no hexa8"):
        fm.from_gmsh("hexa8")


def test_not_initialized():
    if gmsh.isInitialized():
        pytest.skip("gmsh initialized elsewhere")
    with pytest.raises(RuntimeError):
        fm.from_gmsh()


@pytest.mark.parametrize("binary", [True, False])
def test_write_read(session, tmp_path, binary):
    plate(order=2, recombine=True, size=0.5)
    d = fm.from_gmsh()
    path = tmp_path / "plate.msh"
    u = nField(d, d.coors)  # vector
    s = eField(d, np.arange(d.nelem, dtype=float))  # scalar
    g = gField(d, np.broadcast_to(np.diag([1.0, 2.0]),
                                  (d.nelem, d.ngauss, 2, 2)))  # tensor
    fields = {"u": u, "s": s, "g": g, "steps": [u, 2 * u]}
    gmsh.model.add("user")
    fm.write(path, d, fields, times=None, binary=binary)
    assert gmsh.model.getCurrent() == "user"  # caller's state restored
    d2 = fm.read(path)
    assert gmsh.model.getCurrent() == "user"
    assert len(gmsh.view.getTags()) == 0  # the file's views are dropped
    assert allc(d2.coors, d.coors) and np.all(d2.conec == d.conec)
    assert not d2.egroups  # groups are not written
    # views
    gmsh.model.add("check")
    gmsh.merge(str(path))
    views = {gmsh.view.option.getString(v, "Name"): v
             for v in gmsh.view.getTags()}
    assert set(views) == set(fields)

    def data(name, step=0):
        kind, tags, v, t, nc = gmsh.view.getHomogeneousModelData(
            views[name], step)
        return kind, np.asarray(tags), np.asarray(v).reshape(len(tags), nc), t

    kind, tags, v, _ = data("u")
    assert kind == "NodeData"
    assert allc(v[:, :2], np.asarray(d.coors)[tags - 1]) and allc(v[:, 2], 0)
    kind, tags, v, _ = data("s")
    assert kind == "ElementData" and allc(v[:, 0], tags - 1)
    kind, tags, v, _ = data("g")
    assert allc(v, [1, 0, 0, 0, 2, 0, 0, 0, 0])
    _, tags, v, t = data("steps", 1)
    assert t == 1 and allc(v[:, :2], 2 * np.asarray(d.coors)[tags - 1])


@pytest.mark.parametrize("binary", [True, False])
def test_read_fields(tmp_path, binary):
    gmsh.initialize(readConfigFiles=False, interruptible=False)
    gmsh.option.setNumber("General.Verbosity", 2)
    plate(order=2, recombine=False, size=0.5)
    d = fm.from_gmsh()
    gmsh.finalize()
    path = tmp_path / "plate.msh"
    u = nField(d, d.coors)
    s = eField(d, np.arange(d.nelem, dtype=float))
    T = np.array([[1.0, 2.0], [3.0, 4.0]])
    g = gField(d, np.broadcast_to(T, (d.nelem, d.ngauss, 2, 2)))
    fm.write(path, d, {"u": u, "s": s, "g": g, "steps": [u, 2 * u]},
             times={"steps": [0.5, 1.5], "s": 2.0}, binary=binary)
    d2 = fm.read(path)
    f, t = fm.read_fields(path, d2, times=True)
    assert set(f) == {"u", "s", "g", "steps"}
    assert isinstance(f["u"], nField) and f["u"].domain is d2
    assert allc(f["u"].data, d.coors)
    assert isinstance(f["s"], eField) and allc(f["s"].data, s.data)
    assert isinstance(f["g"], eField) and allc(f["g"].data, T)  # means
    assert isinstance(f["steps"], list) and len(f["steps"]) == 2
    assert allc(f["steps"][1].data, 2 * d.coors)
    assert t == {"u": [0], "s": [2], "g": [0], "steps": [0.5, 1.5]}
    assert set(fm.read_fields(path, d)) == set(f)  # same numbering
    d3, f3 = fm.read(path, fields=True)
    assert allc(d3.coors, d.coors) and set(f3) == set(f)
    assert f3["u"].domain is d3 and allc(f3["s"].data, s.data)
    assert not isinstance(fm.read(path), tuple)  # fields=False default
    _, _, t3 = fm.read(path, fields=True, times=True)
    assert t3 == t
    with pytest.raises(ValueError, match="needs fields"):
        fm.read(path, times=True)
    assert not gmsh.isInitialized()
    # a file without views; a domain of another mesh
    fm.write(tmp_path / "mesh.msh", d)
    assert fm.read_fields(tmp_path / "mesh.msh", d) == {}
    with pytest.raises(ValueError, match="does not match"):
        fm.read_fields(path, d["a"])


def test_write_errors(session, tmp_path):
    plate(size=0.5)
    d = fm.from_gmsh()
    with pytest.raises(ValueError, match="does not fit"):
        fm.write(tmp_path / "x.msh", d["a"], {"s": eField(d, 1.0)})
    with pytest.raises(ValueError, match="not supported"):
        fm.write(tmp_path / "x.msh", d, {"s": nField(d, np.zeros((4, 4)))})
    with pytest.raises(ValueError, match="times"):
        fm.write(tmp_path / "x.msh", d, {"s": [nField(d)]},
                 times={"s": [0, 1]})
    with pytest.raises(TypeError):
        fm.write(tmp_path / "x.msh", d, {"s": np.zeros(d.nnode)})
    with pytest.raises(TypeError, match="dict"):
        fm.write(tmp_path / "x.msh", d, {"s": [nField(d)]}, times=[0])


def test_preview(session, monkeypatch):
    plate(size=0.5)
    d = fm.from_gmsh()
    seen = []

    def run():  # instead of the GUI loop
        v = gmsh.view.getTags()
        seen.append((gmsh.model.getCurrent(),
                     [gmsh.view.option.getString(t, "Name") for t in v]))

    monkeypatch.setattr(gmsh.fltk, "run", run)
    current = gmsh.model.getCurrent()
    fm.preview(d, {"u": d.x})
    assert seen and seen[0][0] != current and seen[0][1] == ["u"]
    assert gmsh.model.getCurrent() == current
    assert len(gmsh.view.getTags()) == 0


def test_preview_methods(monkeypatch):
    calls = []
    monkeypatch.setattr(fm, "preview", lambda *a: calls.append(a))
    from fempy import Domain
    d = Domain(np.array([[0, 0], [1, 0], [0, 1.0]]), [[0, 1, 2]], "tria3")
    u, g = nField(d, d.coors), gField(d, 1.0)
    d.preview()
    d.preview({"u": u}, {"u": [0.5]})
    u.preview()
    g.preview("g")
    assert calls[0] == (d, None, None)
    assert calls[1][0] is d and calls[1][1]["u"] is u
    assert calls[1][2] == {"u": [0.5]}
    assert calls[2][0] is d and calls[2][1] == {"nField": u}
    assert calls[3][1] == {"g": g}


class FakeGUI:
    """gmsh.fltk/graphics without a window; a blocking wait() means the
    user closes the window."""

    def __init__(self, monkeypatch):
        self.window, self.draws, self.blocking = False, 0, 0
        self.polls = 0           # waits that do not block (events)
        self.on_block = None     # called before a blocking wait
        for name in ("initialize", "update", "wait", "isAvailable",
                     "finalize"):
            monkeypatch.setattr(gmsh.fltk, name, getattr(self, name))
        monkeypatch.setattr(gmsh.graphics, "draw", self.draw)

    def initialize(self):
        self.window = True

    def update(self):
        pass

    def wait(self, time=-1.0):
        if time < 0:
            if self.on_block is not None:
                self.on_block()
            self.blocking += 1
            self.window = False
        else:
            self.polls += 1

    def isAvailable(self):
        return int(self.window)

    def finalize(self):
        self.window = False

    def draw(self):
        self.draws += 1


def _view_data(name, step=0):
    v = [t for t in gmsh.view.getTags()
         if gmsh.view.option.getString(t, "Name") == name][0]
    kind, tags, data, t, nc = gmsh.view.getHomogeneousModelData(v, step)
    return v, np.asarray(data).reshape(len(tags), nc), t


def test_live(session, monkeypatch):
    gui = FakeGUI(monkeypatch)
    plate(size=0.5)
    d = fm.from_gmsh()
    current = gmsh.model.getCurrent()
    with fm.live(d, interval=0) as view:
        assert view.open and gmsh.model.getCurrent() != current
        for i in range(3):
            u = nField(d, (i + 1) * d.coors)
            assert view.update({"u": u, "s": eField(d, float(i))})
        v, data, t = _view_data("u")
        assert allc(data[:, :2], 3 * d.coors) and t == 2  # replaced
        assert gmsh.view.option.getNumber(v, "NbTimeStep") == 1
        assert gmsh.view.option.getNumber(v, "RangeType") == 3
        assert allc(_view_data("s")[1], 2)
    assert gui.blocking == 1 and not gui.window  # held until closed
    assert gmsh.model.getCurrent() == current
    assert len(gmsh.view.getTags()) == 0
    assert gui.draws == 4  # opening + 3 updates


def test_live_keep(session, monkeypatch):
    gui = FakeGUI(monkeypatch)
    plate(size=0.5)
    d = fm.from_gmsh()
    view = fm.live(d, keep=True, hold=False, interval=0)
    for t in (0.5, 1.5):
        view.update({"u": nField(d, t)}, time=t)
    v, data, t = _view_data("u", 1)
    assert gmsh.view.option.getNumber(v, "NbTimeStep") == 2
    assert gmsh.view.option.getNumber(v, "TimeStep") == 1  # newest shown
    assert t == 1.5 and allc(data, 1.5)
    assert _view_data("u", 0)[2] == 0.5
    view.close()
    assert gui.blocking == 0  # not held
    assert len(gmsh.view.getTags()) == 0
    assert not view.open and not view.update({"u": nField(d, 1.0)})
    view.close()  # again: nothing


def test_live_closed_and_errors(monkeypatch):
    gui = FakeGUI(monkeypatch)
    from fempy import Domain
    d = Domain(np.array([[0, 0], [1, 0], [0, 1.0]]), [[0, 1, 2]], "tria3")
    with fm.live(d) as view:
        assert view.update({"u": d.x})
        gui.window = False  # the user closes the window
        assert not view.update({"u": d.x})
    assert gui.blocking == 0 and not gmsh.isInitialized()
    with pytest.raises(ValueError):  # no hold after an exception
        with fm.live(d) as view:
            view.update({"u": nField(d, np.zeros((3, 4, 4)))})
    assert gui.blocking == 0 and not gmsh.isInitialized()


class Clock:
    """monotonic() of fempy.mesh, set by the test."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        monkeypatch.setattr(fm, "monotonic", lambda: self.now)


def test_live_interval(session, monkeypatch):
    """Frames at least 'interval' apart, from the end of the last one: the
    updates between held back (the latest of each name shown next, with
    its time; nothing copied or drawn), the window's events handled at
    most every _POLL seconds; the last ones shown when close holds."""
    gui, clock = FakeGUI(monkeypatch), Clock(monkeypatch)
    plate(size=0.5)
    d = fm.from_gmsh()
    seen = []
    gui.on_block = lambda: seen.append(_view_data("u")[1:])
    x = np.asarray(d.coors)
    with fm.live(d, interval=1.0) as view:
        assert view.interval == 1.0 and gui.draws == 1     # opened
        assert view.update({"u": nField(d, x)})            # the first: shown
        assert gui.draws == 2 and _view_data("u")[2] == 0
        clock.now = 0.5
        polls = gui.polls
        assert view.update({"u": nField(d, 2 * x)})        # held back
        clock.now = 0.51
        assert view.update({"s": eField(d, 7.0)})          # held, new name
        assert gui.draws == 2 and gui.polls == polls + 1   # events once
        assert allc(_view_data("u")[1][:, :2], x)
        assert "s" not in [gmsh.view.option.getString(t, "Name")
                           for t in gmsh.view.getTags()]
        clock.now = 1.0
        assert view.update({"u": nField(d, 3 * x)})        # 1 s: shown
        assert gui.draws == 3
        _, data, t = _view_data("u")
        assert allc(data[:, :2], 3 * x) and t == 2         # its 3rd update
        assert allc(_view_data("s")[1], 7) and _view_data("s")[2] == 0
        clock.now = 1.5
        assert view.update({"u": nField(d, 4 * x)}, time=9.5)
        assert gui.draws == 3
    assert gui.draws == 4 and gui.blocking == 1            # shown on close
    data, t = seen[0]
    assert allc(data[:, :2], 4 * x) and t == 9.5


def test_live_interval_keep_and_errors(session, monkeypatch):
    """With keep, only the frames shown are steps; a field that does not
    fit is an error at once, also when it would be held back; a negative
    interval is an error; after an exception nothing held is shown."""
    from fempy import shapes
    gui, clock = FakeGUI(monkeypatch), Clock(monkeypatch)
    plate(size=0.5)
    d = fm.from_gmsh()
    view = fm.live(d, keep=True, hold=False, interval=1.0)
    for now in (0.0, 0.5, 1.0, 1.2):
        clock.now = now
        view.update({"u": nField(d, now)})
    v, data, t = _view_data("u", 1)
    assert gmsh.view.option.getNumber(v, "NbTimeStep") == 2
    assert t == 2 and allc(data, 1.0)                      # the update at 1
    with pytest.raises(ValueError, match="does not fit"):
        view.update({"u": nField(shapes.rectangle(), 1.0)})
    with pytest.raises(TypeError, match="need a field"):
        view.update({"u": np.zeros(d.nnode)})
    view.close()
    assert gui.draws == 3                                  # not held: none
    with pytest.raises(ValueError, match="interval"):
        fm.live(d, interval=-1)
    with pytest.raises(ValueError):
        with fm.live(d, interval=10.0) as view:
            view.update({"u": nField(d, 1.0)})
            clock.now = 1.0
            view.update({"u": nField(d, 2.0)})            # held back
            draws = gui.draws
            raise ValueError("the computation failed")
    assert gui.draws == draws and gui.blocking == 0


def test_read_geo(tmp_path):
    path = tmp_path / "square.geo"
    path.write_text("""
        SetFactory("OpenCASCADE");
        Rectangle(1) = {0, 0, 0, 1, 1};
        Physical Surface("plate") = {1};
        Physical Curve("bottom") = {1};
        Mesh.MeshSizeMax = 0.3;
    """)
    d = fm.read(path)
    assert not gmsh.isInitialized()  # finalized when not the caller's
    assert d.etype.name == "tria3" and allc(d.vol, 1)
    assert allc(d.boundary["bottom"].vol, 1)
    assert allc(d.boundary["bottom"].xg.data[..., 1], 0)


def test_missing_file(tmp_path):
    """A file that does not exist: FileNotFoundError (gmsh raised a bare
    Exception), gmsh left as it was."""
    import fempy.io
    from fempy import shapes
    path = tmp_path / "none.msh"
    d = shapes.rectangle()
    for read in (fm.read, fempy.io.read, lambda p: fm.read_fields(p, d)):
        with pytest.raises(FileNotFoundError, match="none.msh"):
            read(path)
    assert not gmsh.isInitialized()


def test_model():
    # own session: initialized and finalized
    assert not gmsh.isInitialized()
    with fm.model() as g:
        assert g is gmsh and gmsh.isInitialized()
        plate()
        d = fm.from_gmsh()
    assert not gmsh.isInitialized()
    assert allc(d.vol, 2) and "left" in d.ngroups
    # cleanup after an error
    with pytest.raises(RuntimeError, match="boom"):
        with fm.model():
            raise RuntimeError("boom")
    assert not gmsh.isInitialized()


def test_model_in_session(session):
    gmsh.model.add("mine")
    gmsh.option.setNumber("General.Verbosity", 3)
    with fm.model(verbose=True) as g:
        assert g.model.getCurrent() != "mine"
        assert g.option.getNumber("General.Verbosity") == 5
        g.model.occ.addDisk(0, 0, 0, 1, 1)
        g.model.occ.synchronize()
        g.model.mesh.generate(2)
        d = fm.from_gmsh()
    assert d.etype.name == "tria3" and np.isclose(d.vol, np.pi, rtol=3e-2)
    assert gmsh.model.getCurrent() == "mine"
    assert gmsh.option.getNumber("General.Verbosity") == 3
    assert sorted(gmsh.model.list()) == ["", "mine"]  # temporary removed
