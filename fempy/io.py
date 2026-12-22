"""
Files: meshes and fields for other programs, and exact saves.

Two kinds of files are kept apart:

- Files for viewing and for other programs, such as ParaView, VisIt,
  PyVista or gmsh. :func:`write` writes the mesh of a domain and fields to
  such files. :func:`read` reads the meshes of other programs, by gmsh.
  These files are views of the data. What they hold is converted to their
  formats and does not come back exactly.
- Exact saves. :func:`save` keeps a domain and fields exactly, in a NumPy
  archive. :func:`load` gives them back. It also loads the files of
  :meth:`Analysis.save`.

The format of a written file follows from its extension:

- ".vtu": the VTK XML format of an unstructured grid, for one step.
- ".pvd": a series of steps. Each step is one ".vtu" file in a directory
  next to the ".pvd" file, named as this file without the extension. The
  ".pvd" file lists the steps with their times.
- ".xdmf": a series in the XDMF format. The data are in an HDF5 file of
  the same name with the extension ".h5". The mesh and what is the same in
  all the steps are stored once. This format needs h5py (``pip install
  "fempy[xdmf]"``) and does not take cubic elements.
- ".msh": a file of gmsh. It needs gmsh (``pip install "fempy[mesh]"``)
  and opens in the window of gmsh (see :mod:`fempy.mesh`).

:func:`read` reads, by gmsh, the following files:

- The ".msh" files of gmsh.
- Geometry files, such as ".geo" and CAD files such as ".step". They are
  meshed if they hold no mesh.
- The meshes of other programs, such as ".unv", ".med", ".bdf", ".vtk"
  and ".mesh".

An analysis writes its recorded results in the same formats, by
:meth:`Analysis.write`.
"""

from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np

# VTK node k of an element is fempy node _PERM[k] (fempy order = gmsh's)
_HEXA20 = [0, 1, 2, 3, 4, 5, 6, 7, 8, 11, 13, 9, 16, 18, 19, 17, 10, 12,
           14, 15]
_PERM = {"tetr10": [0, 1, 2, 3, 4, 5, 6, 7, 9, 8],
         "tetr20": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 10, 15, 14, 13, 12,
                    17, 19, 18, 16],
         "hexa20": _HEXA20,
         "hexa27": _HEXA20 + [22, 23, 21, 24, 20, 25, 26]}
# fempy element -> VTK cell type (cubic: VTK_CUBIC_LINE and the Lagrange
# cells, whose degree follows from the number of nodes)
_VTK = {"point": 1, "line2": 3, "line3": 21, "line4": 35,
        "tria3": 5, "tria6": 22, "tria10": 69,
        "quad4": 9, "quad8": 23, "quad9": 28,
        "tetr4": 10, "tetr10": 24, "tetr20": 71,
        "hexa8": 12, "hexa20": 25, "hexa27": 29}
# fempy element -> XDMF topology and its NodesPerElement (node order: VTK's)
_XDMF = {"point": ("Polyvertex", 1), "line2": ("Polyline", 2),
         "line3": ("Edge_3", None), "tria3": ("Triangle", None),
         "tria6": ("Triangle_6", None), "quad4": ("Quadrilateral", None),
         "quad8": ("Quadrilateral_8", None),
         "quad9": ("Quadrilateral_9", None),
         "tetr4": ("Tetrahedron", None), "tetr10": ("Tetrahedron_10", None),
         "hexa8": ("Hexahedron", None), "hexa20": ("Hexahedron_20", None),
         "hexa27": ("Hexahedron_27", None)}
_FORMAT, _VERSION = "fempy.fields", 1  # of save / load


def _vtk_conec(d):
    """Connectivity of domain d in VTK node order and the VTK cell type."""
    name = d.etype.name
    if name not in _VTK:  # pragma: no cover (all fempy elements are)
        raise ValueError(f"no VTK cell for {name} elements")
    conec = np.asarray(d.conec)
    if name in _PERM:
        conec = conec[:, _PERM[name]]
    return conec, _VTK[name]


# ### Field data
def _check(f, d, name, general=True):
    """Whether field f is point data (an nField) or cell data (eField,
    gField) of domain d; errors if it is not a field, does not fit d or
    (not general: gmsh) its values are not scalars, vectors or tensors
    up to 3D."""
    from fempy.fields import Field, nField
    if not isinstance(f, Field):
        raise TypeError(f"{name}: need a field, got {type(f).__name__}")
    point = isinstance(f, nField)
    n = d.nnode if point else d.nelem
    if f.pshape[:1] != (n,):
        raise ValueError(f"{name}: {type(f).__name__} of shape {f.shape} "
                         f"does not fit the domain ({n} "
                         f"{'nodes' if point else 'elements'})")
    vs = f.vshape
    if not (general or len(vs) < 2 and sum(vs) <= 3
            or len(vs) == 2 and max(vs) <= 3):
        raise ValueError(f"{name}: values of shape {vs} are not supported "
                         "(scalars, vectors and tensors up to 3D)")
    return point


def _values(f, d, name, general=True):
    """
    (point, values): whether field f on domain d is point data (an
    nField) or cell data (eField; gField: element means), and its values
    (n, ncomp): scalars 1, vectors up to 3 components padded to 3,
    tensors up to 3 x 3 padded to 9; other values flattened (general) or
    an error (gmsh).
    """
    from fempy.fields import gField
    point = _check(f, d, name, general)
    if isinstance(f, gField):
        f = f.onelems  # element means
    v = np.asarray(f.data)
    n, vs = len(v), f.vshape
    if vs == ():
        return point, v.reshape(n, 1)
    if len(vs) == 1 and vs[0] <= 3:
        out = np.zeros((n, 3), dtype=v.dtype)
        out[:, :vs[0]] = v
        return point, out
    if len(vs) == 2 and max(vs) <= 3:
        out = np.zeros((n, 3, 3), dtype=v.dtype)
        out[:, :vs[0], :vs[1]] = v
        return point, out.reshape(n, 9)
    return point, v.reshape(n, -1)


def _groups(d):
    """The groups of d as 0/1 masks: (point data, cell data) lists of
    (name, (n, 1) uint8)."""
    def masks(groups, n):
        out = []
        for k, ids in groups.items():
            m = np.zeros((n, 1), dtype=np.uint8)
            m[np.asarray(ids)] = 1
            out.append((f"group:{k}", m))
        return out
    return masks(d.ngroups, d.nnode), masks(d.egroups, d.nelem)


def _times(name, n, times):
    """The n times of field 'name' (default 0, 1, ...) as a 1D array."""
    ts = np.atleast_1d(np.asarray(times.get(name, range(n)), dtype=float))
    if ts.ndim != 1 or len(ts) != n:
        raise ValueError(f"{name}: {n} steps, {ts.size} times")
    return ts


def _steps(fields, times):
    """
    (times, steps, static): the times of the steps (None: no lists, one
    step), for each a list of (name, field): the fields of the lists at
    that step and the fields 'static', which are not lists and have no
    time (in every step); see the module. Empty lists are left out.
    """
    if times is not None and not isinstance(times, dict):
        raise TypeError("times must be a dict: field name -> times")
    times = times or {}
    fields = {k: f for k, f in (fields or {}).items()
              if not isinstance(f, (list, tuple)) or len(f)}
    series = {}  # name -> (times, fields)
    for name, f in fields.items():
        if isinstance(f, (list, tuple)) or name in times:
            fs = list(f) if isinstance(f, (list, tuple)) else [f]
            series[name] = (_times(name, len(fs), times), fs)
    static = [k for k in fields if k not in series]
    if not series:
        return [None], [list(fields.items())], static
    tss = [t for t, _ in series.values()]
    if all(np.array_equal(t, tss[0]) for t in tss):
        ts = tss[0].tolist()  # by position (repeated times allowed)
        at = {name: fs for name, (_, fs) in series.items()}
    else:
        for name, (t, _) in series.items():
            if len(np.unique(t)) != len(t):
                raise ValueError(f"{name}: repeated times (series of "
                                 "different times are matched by time)")
        ts = sorted({x for t in tss for x in t.tolist()})
        at = {name: [dict(zip(t.tolist(), fs)).get(x) for x in ts]
              for name, (t, fs) in series.items()}
    steps = []
    for k in range(len(ts)):
        step = [(name, at[name][k] if name in at else f)
                for name, f in fields.items()]
        steps.append([(name, f) for name, f in step if f is not None])
    return ts, steps, static


def _data(d, step, groups):
    """Point and cell data of a step (list of (name, field)): lists of
    (name, (n, ncomp))."""
    pdata, cdata = _groups(d) if groups else ([], [])
    for name, f in step:
        point, v = _values(f, d, name)
        (pdata if point else cdata).append((name, v))
    return pdata, cdata


# ### VTU and PVD
def _vtk_type(a):
    """VTK type name and the array as little-endian data VTK reads."""
    a = np.asarray(a)
    if a.dtype == bool:
        a = a.astype(np.uint8)
    kind = a.dtype.kind
    if kind == "f" and a.dtype.itemsize not in (4, 8):
        a = a.astype(float)
    elif kind not in "fiu":
        raise TypeError(f"data of type {a.dtype} cannot be written")
    a = np.ascontiguousarray(a, dtype=a.dtype.newbyteorder("<"))
    name = {"f": "Float", "i": "Int", "u": "UInt"}[a.dtype.kind]
    return f"{name}{8 * a.dtype.itemsize}", a


class _VTU:
    """XML of a VTK file with its data arrays: appended raw binary data
    (binary) or text in the XML."""

    def __init__(self, binary):
        self.binary = binary
        self.blocks = []
        self.offset = 0

    def array(self, a, name=None, ncomp=None, ntuples=None):
        typ, a = _vtk_type(a)
        attrs = f'type="{typ}"'
        if name is not None:
            attrs += f" Name={quoteattr(name)}"
        if ncomp is not None:
            attrs += f' NumberOfComponents="{ncomp}"'
        if ntuples is not None:
            attrs += f' NumberOfTuples="{ntuples}"'
        if self.binary:
            data = a.tobytes()
            self.blocks.append(data)
            xml = (f'<DataArray {attrs} format="appended" '
                   f'offset="{self.offset}"/>')
            self.offset += 8 + len(data)  # UInt64 byte count + data
            return xml
        rows = a.reshape(len(a), -1).tolist() if a.ndim else [[a.item()]]
        text = "\n".join(" ".join(map(str, r)) for r in rows)
        return f'<DataArray {attrs} format="ascii">\n{text}\n</DataArray>'

    def write(self, path, xml):
        with open(path, "wb") as fh:
            fh.write(xml.encode())
            if self.binary:
                fh.write(b'<AppendedData encoding="raw">\n_')
                for data in self.blocks:
                    fh.write(np.uint64(len(data)).astype("<u8").tobytes())
                    fh.write(data)
                fh.write(b"\n</AppendedData>\n")
            fh.write(b"</VTKFile>\n")


def _write_vtu(path, d, pdata, cdata, time=None, binary=True):
    """One .vtu file: the mesh of d with point and cell data (lists of
    (name, (n, ncomp))) and the time (as field data 'TimeValue')."""
    conec, code = _vtk_conec(d)
    x = np.zeros((d.nnode, 3))
    x[:, :d.ndime] = np.asarray(d.coors)
    nelem, nenod = conec.shape
    w = _VTU(binary)

    def arrays(data):
        return "".join(f"\n        {w.array(v, name, v.shape[1])}"
                       for name, v in data)

    # (the arrays in the order of the XML: appended offsets ascend)
    field = "" if time is None else (
        "\n    <FieldData>\n      " +
        w.array(np.array([float(time)]), "TimeValue", ntuples=1) +
        "\n    </FieldData>")
    pd, cd = arrays(pdata), arrays(cdata)
    xml = (
        '<?xml version="1.0"?>\n'
        '<VTKFile type="UnstructuredGrid" version="1.0" '
        'byte_order="LittleEndian" header_type="UInt64">\n'
        f'  <UnstructuredGrid>{field}\n'
        f'    <Piece NumberOfPoints="{d.nnode}" NumberOfCells="{nelem}">\n'
        f'      <PointData>{pd}\n      </PointData>\n'
        f'      <CellData>{cd}\n      </CellData>\n'
        '      <Points>\n'
        f'        {w.array(x, ncomp=3)}\n'
        '      </Points>\n'
        '      <Cells>\n'
        f'        {w.array(conec.astype(np.int64), "connectivity")}\n'
        f'        {w.array(np.arange(1, nelem + 1) * nenod, "offsets")}\n'
        f'        {w.array(np.full(nelem, code, np.uint8), "types")}\n'
        '      </Cells>\n'
        '    </Piece>\n'
        '  </UnstructuredGrid>\n')
    w.write(path, xml)


def _write_pvd(path, d, ts, steps, groups, binary):
    """A .pvd and its .vtu files in the directory <stem>/ next to it."""
    path = Path(path)
    folder = path.with_suffix("")
    folder.mkdir(parents=True, exist_ok=True)
    width = max(4, len(str(len(ts) - 1)))
    rows = []
    for k, (t, step) in enumerate(zip(ts, steps)):
        t = 0.0 if t is None else t
        name = f"{folder.name}_{k:0{width}d}.vtu"
        _write_vtu(folder / name, d, *_data(d, step, groups), time=t,
                   binary=binary)
        rows.append(f'    <DataSet timestep="{t!r}" group="" part="0" '
                    f'file={quoteattr(f"{folder.name}/{name}")}/>\n')
    path.write_text(
        '<?xml version="1.0"?>\n'
        '<VTKFile type="Collection" version="0.1" '
        'byte_order="LittleEndian">\n'
        '  <Collection>\n' + "".join(rows) +
        '  </Collection>\n'
        '</VTKFile>\n', encoding="utf-8")


# ### XDMF
class _H5:
    """Arrays to an HDF5 file and their XDMF DataItems."""

    def __init__(self, h5, path):
        self.h5, self.name, self.ids = h5, Path(path).name, {}

    def item(self, a, key=None):
        """The DataItem of array a (n, ncomp), stored once per key."""
        if key is not None and key in self.ids:
            return self.ids[key]
        _, a = _vtk_type(a)
        if a.ndim == 2 and a.shape[1] == 1:
            a = a[:, 0]
        ds = f"/a{len(self.h5)}"
        self.h5.create_dataset(ds, data=a)
        typ = {"f": "Float", "i": "Int", "u": "UInt"}[a.dtype.kind]
        dims = " ".join(map(str, a.shape))
        xml = (f'<DataItem DataType="{typ}" Precision="{a.dtype.itemsize}" '
               f'Dimensions="{dims}" Format="HDF">{self.name}:{ds}'
               '</DataItem>')
        if key is not None:
            self.ids[key] = xml
        return xml


def _write_xdmf(path, d, ts, steps, static, groups):
    """An XDMF file (a temporal collection of grids, or one grid) with the
    data in <stem>.h5; the mesh, the groups and the fields 'static' (the
    same in all steps) are stored once."""
    try:
        import h5py
    except ImportError as e:  # pragma: no cover
        raise ImportError("writing .xdmf needs h5py: pip install h5py") \
            from e
    name = d.etype.name
    if name not in _XDMF:
        raise ValueError(f"XDMF has no {name} cells (write a .vtu or .pvd)")
    path = Path(path)
    conec, _ = _vtk_conec(d)
    x = np.zeros((d.nnode, 3))
    x[:, :d.ndime] = np.asarray(d.coors)
    topo, nodes = _XDMF[name]
    nodes = "" if nodes is None else f' NodesPerElement="{nodes}"'
    kinds = {1: "Scalar", 3: "Vector", 9: "Tensor"}
    grids = []
    # (readable by HDF5 1.10 on, e.g. of older ParaView versions)
    with h5py.File(path.with_suffix(".h5"), "w",
                   libver=("earliest", "v110")) as h5:
        w = _H5(h5, path.with_suffix(".h5"))
        mesh = (f'<Geometry GeometryType="XYZ">{w.item(x)}</Geometry>'
                f'<Topology TopologyType="{topo}"{nodes} '
                f'NumberOfElements="{len(conec)}">'
                f'{w.item(conec.astype(np.int64))}</Topology>')
        ng = (len(d.ngroups), len(d.egroups)) if groups else (0, 0)
        for k, (t, step) in enumerate(zip(ts, steps)):
            pdata, cdata = _data(d, step, groups)  # (groups first)
            attrs = []
            for center, data, ngc in (("Node", pdata, ng[0]),
                                      ("Cell", cdata, ng[1])):
                for i, (n, v) in enumerate(data):
                    key = (center, i) if i < ngc else n if n in static \
                        else None
                    kind = kinds.get(v.shape[1], "Matrix")
                    attrs.append(f'<Attribute Name={quoteattr(n)} '
                                 f'AttributeType="{kind}" '
                                 f'Center="{center}">{w.item(v, key)}'
                                 '</Attribute>')
            time = "" if t is None else f'<Time Value="{t!r}"/>'
            grids.append(f'<Grid Name="step{k}" GridType="Uniform">{time}'
                         + mesh + "".join(attrs) + "</Grid>")
    body = grids[0] if ts == [None] else (
        '<Grid Name="series" GridType="Collection" '
        'CollectionType="Temporal">' + "".join(grids) + "</Grid>")
    path.write_text('<?xml version="1.0"?>\n<Xdmf Version="3.0"><Domain>'
                    + body + "</Domain></Xdmf>\n", encoding="utf-8")


# ### Saving and loading (NPZ)
def _numeric(x):
    """x as a numeric NumPy array, or None."""
    try:
        a = np.asarray(x)
    except Exception:
        return None
    return a if a.dtype.kind in "biufc" else None


def _pack(x, d, name):
    """A field of domain d or numeric data as plain data: {"kind": the
    field's class or "array", "data": its array}."""
    from fempy.fields import Field, gField, nField
    if isinstance(x, Field):
        pshape = (d.nelem, d.ngauss) if isinstance(x, gField) \
            else (d.nnode,) if isinstance(x, nField) else (d.nelem,)
        if x.pshape != pshape:
            raise ValueError(f"{name}: {type(x).__name__} of shape {x.shape} "
                             f"does not fit the domain (points {pshape})")
        return {"kind": type(x).__name__, "data": x.data}
    a = _numeric(x)
    if a is None:
        raise TypeError(f"{name}: need a field or numeric data, got "
                        f"{type(x).__name__}")
    return {"kind": "array", "data": a}


def _unpack(s, d):
    """Inverse of _pack: the field on domain d, or the array."""
    from fempy.fields import eField, gField, nField
    cls = {"nField": nField, "eField": eField, "gField": gField}
    return cls[s["kind"]](d, s["data"]) if s["kind"] in cls else s["data"]


def _domain_plain(d):
    """Domain d as plain data (exact: element type and quadrature
    degrees, coordinates, connectivity, groups, measure)."""
    e = d.etype
    return {"etype": e.name, "degree": e.degree, "bdegree": e.bdegree,
            "coors": d.coors, "conec": d.conec, "ngroups": dict(d.ngroups),
            "egroups": dict(d.egroups), "fgroups": dict(d.fgroups),
            "measure": d._measure, "mkind": d._mkind, "mform": d._mform}


def _domain_from(m):
    """Inverse of _domain_plain."""
    import jax.numpy as jnp
    from fempy.domain import Domain
    from fempy.elements import element
    d = Domain(m["coors"], m["conec"],
               element(m["etype"], m["degree"], m["bdegree"]),
               ngroups=m["ngroups"], egroups=m["egroups"],
               fgroups=m["fgroups"])
    if m["mkind"] is not None:
        d = d.replace(_measure=None if m["measure"] is None
                      else jnp.asarray(m["measure"]),
                      _mkind=m["mkind"], _mform=m["mform"])
    return d


def _domain_diff(m, d):
    """What of domain d differs from the saved one m (of _domain_plain),
    None if nothing."""
    e = d.etype

    def same(a, b):
        return np.shape(a) == np.shape(b) and np.array_equal(a, b)
    if (m["etype"], m["degree"], m["bdegree"]) != \
            (e.name, e.degree, e.bdegree):
        return (f"another element ({m['etype']}, degrees {m['degree']}, "
                f"{m['bdegree']}; here {e.name}, {e.degree}, {e.bdegree})")
    if not (same(m["conec"], d.conec)
            and same(m["coors"], np.asarray(d.coors))):
        return "another mesh"
    for k in ("ngroups", "egroups", "fgroups"):
        g = getattr(d, k)
        if list(m[k]) != list(g) or not all(same(m[k][n], g[n]) for n in g):
            return f"other {k} ({', '.join(m[k])}; here {', '.join(g)})"
    if (m["mkind"], m["mform"]) != (d._mkind, d._mform) or \
            (m["measure"] is None) != (d._measure is None) or \
            m["measure"] is not None and not same(m["measure"],
                                                  np.asarray(d._measure)):
        return f"another measure ({m['mkind'] or 'none'}; here " \
            f"{d._mkind or 'none'})"
    return None


def save(path, d, fields=None, times=None):
    """
    Save a domain and fields exactly to a file.

    The file is a NumPy archive. It keeps the domain as it is, that is, its
    coordinates, connectivity, element with the degrees of its quadrature,
    groups and measure. It keeps the fields as they are, also those at the
    Gauss points, of any data type. It keeps numeric arrays too.
    :func:`load` gives them back.

    Parameters
    ----------
    path : str or path-like
        Path of the file. A NumPy archive is written under the name given.
    d : Domain
        Domain of the fields.
    fields : dict, optional
        Fields by name. Each is a field of the domain or a numeric array, or
        a list of them, one per step.
    times : dict, optional
        Times of the steps of the fields by name. Each is a list of times,
        or a number for a field that is not a list. By default, the steps
        are at 0, 1, ...

    Raises
    ------
    ValueError
        If a field does not fit the domain, or if the number of its times
        differs from that of its steps.
    TypeError
        If a field is neither a field nor numeric data, or if ``times`` is
        not a dict.

    See Also
    --------
    load : Load the domain and the fields from the file.
    write : Write files for other programs.
    fempy.analysis.Analysis.save : Save the state of an analysis, to resume
        from it.

    Examples
    --------
    A temperature at the nodes of a plate is saved in two steps, together
    with the height at the Gauss points:

    >>> import fempy.io
    >>> from fempy import gField, nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> T = nField(d, 20 + 10 * d.x[:, 0])
    >>> y = gField(d, d.xg[..., 1])
    >>> fempy.io.save("plate.npz", d, {"T": [T, 2 * T], "y": y},
    ...               times={"T": [0.5, 1.0]})

    The fields come back as they were, on the saved domain:

    >>> d2, fields, times = fempy.io.load("plate.npz", fields=True,
    ...                                   times=True)
    >>> times
    {'T': [0.5, 1.0], 'y': [0.0]}
    >>> type(fields["y"]).__name__, bool((fields["y"].data == y.data).all())
    ('gField', True)
    """
    from fempy import _archive
    if times is not None and not isinstance(times, dict):
        raise TypeError("times must be a dict: field name -> times")
    times = times or {}
    out = []
    for name, f in (fields or {}).items():
        many = isinstance(f, (list, tuple))
        fs = list(f) if many else [f]
        out.append({"name": name, "list": many,
                    "steps": [_pack(x, d, name) for x in fs],
                    "times": _times(name, len(fs), times)})
    arrays = {}
    meta = {"domain": _archive.encode(_domain_plain(d), arrays),
            "fields": _archive.encode(out, arrays)}
    _archive.save(path, _FORMAT, _VERSION, meta, arrays)


def load(path, fields=False, times=False):
    """
    Load a domain and fields saved by :func:`save`.

    The domain is the saved one, and the fields are on it. A file of
    :meth:`Analysis.save` can be loaded as well, also one of a
    :class:`~fempy.coupling.CoupledAnalysis`. It gives the domain of the
    analysis and its recorded results, as lists at its times.

    Parameters
    ----------
    path : str or path-like
        Path of a file saved by :func:`save` or by :meth:`Analysis.save`.
    fields : bool, default False
        Whether the fields are returned too.
    times : bool, default False
        Whether the times of their steps are returned too. It applies only
        together with ``fields``.

    Returns
    -------
    Domain or tuple
        Domain. With ``fields``, a dict of the fields by name is returned
        too. Each is a field or an array, or a list of them, as saved. With
        ``times``, a dict of the lists of their times by name is returned
        as well.

    Raises
    ------
    ValueError
        If the file is not one of :func:`save` or of an analysis, if it is
        of a newer version of fempy, or if ``times`` is given without
        ``fields``.

    See Also
    --------
    save : Save a domain and fields, with an example.
    read : Read the meshes of other programs.

    Examples
    --------
    The results of an analysis are read from its file, without the script:

    >>> import fempy.io
    >>> from fempy import Analysis, Dirichlet, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> an = Analysis(d, M.Elastic(M.isotropic(200e3, 0.3)), constraints=[
    ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
    ...     Dirichlet("right", 0.001, comps=0, amplitude=lambda t: t)])
    >>> results = an.run([0.5, 1.0], record=["u", "stress"])
    >>> an.save("bar.npz")
    >>> d2, results, times = fempy.io.load("bar.npz", fields=True,
    ...                                    times=True)
    >>> times["stress"], type(results["stress"][-1]).__name__
    ([0.5, 1.0], 'gField')
    """
    from fempy import _archive
    from fempy.analysis import Analysis
    from fempy.coupling import CoupledAnalysis
    if times and not fields:
        raise ValueError("times=True needs fields=True")
    arrays, meta = _archive.load(path, {
        _FORMAT: _VERSION, Analysis._FORMAT: Analysis._VERSION,
        CoupledAnalysis._FORMAT: CoupledAnalysis._VERSION})
    d = _domain_from(_archive.decode(meta["domain"], arrays))
    if not fields:
        return d
    out, tout = {}, {}
    if meta["format"] != _FORMAT:       # (a restart file)
        ts = _archive.decode(meta["times"], arrays)
        for k, v in _archive.decode(meta["results"], arrays).items():
            out[k], tout[k] = [_unpack(s, d) for s in v], list(ts)
    else:
        for f in _archive.decode(meta["fields"], arrays):
            fs = [_unpack(s, d) for s in f["steps"]]
            out[f["name"]] = fs if f["list"] else fs[0]
            tout[f["name"]] = f["times"].tolist()
    return (d, out, tout) if times else (d, out)


# ### Reading and writing
_WRITERS = (".vtu", ".pvd", ".xdmf", ".msh")


def write(path, d, fields=None, times=None, binary=True, groups=True):
    """
    Write the mesh of a domain and fields to a file for other programs.

    The format follows from the extension of ``path`` (see the module). The
    file is meant for viewing and for other programs. To keep the fields
    exactly, use :func:`save`.

    Parameters
    ----------
    path : str or path-like
        Path of the file, ".vtu", ".pvd", ".xdmf" or ".msh".
    d : Domain
        Domain whose mesh is written.
    fields : dict, optional
        Fields by name. Each is a field of the domain, or a list of them,
        one per step.
    times : dict, optional
        Times of the steps of the fields by name. Each is a list of times,
        or a number for a field that is not a list. By default, the steps
        are at 0, 1, ...
    binary : bool, default True
        Whether the data are written in binary rather than as text. It
        applies to the ".vtu", ".pvd" and ".msh" formats.
    groups : bool, default True
        Whether the groups of the domain are written, as masks. It applies
        to the ".vtu", ".pvd" and ".xdmf" formats.

    Raises
    ------
    ValueError
        If the extension is not one of the above, if a field does not fit
        the domain, if the number of the times of a field differs from that
        of its steps, if a ".vtu" file is given more than one step, or if
        XDMF has no cells of the element.
    TypeError
        If a field is not a field, or if ``times`` is not a dict.
    ImportError
        If h5py (".xdmf") or gmsh (".msh") is not installed.

    See Also
    --------
    save : Keep the domain and the fields exactly.
    fempy.analysis.Analysis.write : Write the results of an analysis.

    Notes
    -----
    The fields given as lists are series of steps. A field that is neither a
    list nor has a time is the same in all the steps. If all the series have
    the same times, their steps are matched by position. Otherwise, the
    steps are at the distinct times of all the series, in order, and each
    series is in the steps at its own times.

    An nField is written as point data, and an eField as cell data. A gField
    is written as cell data too, as its means over the elements, because the
    formats have no data at the Gauss points. Vectors of up to 3 components
    are padded to 3. Thus, for example, the displacements of a plane problem
    warp the mesh in ParaView. Tensors of up to 3 x 3 are padded to 9
    components, row by row. Other values are flattened.

    With ``groups``, each group of the domain is written as a mask of 0 and
    1 named "group:<name>". An element group is written as cell data, and a
    node group as point data. All the nodes of the root domain are written.
    The nodes of the elements are in the order of VTK. It differs from that
    of fempy (and gmsh) for tetr10, tetr20, hexa20 and hexa27.

    Examples
    --------
    A temperature that grows along a plate is written for ParaView, first to
    one file and then as a series of two steps:

    >>> import os
    >>> import fempy.io
    >>> from fempy import nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> T = nField(d, 20 + 10 * d.x[:, 0])
    >>> fempy.io.write("plate.vtu", d, {"T": T})
    >>> fempy.io.write("plate.pvd", d, {"T": [T, 2 * T]},
    ...                times={"T": [0.5, 1.0]})
    >>> sorted(os.listdir("plate"))
    ['plate_0000.vtu', 'plate_0001.vtu']
    """
    path = Path(path)
    ext = path.suffix.lower()
    if ext == ".msh":
        import fempy.mesh
        return fempy.mesh.write(path, d, fields, times, binary)
    if ext not in _WRITERS:
        hint = " (exactly: fempy.io.save)" if ext == ".npz" else ""
        raise ValueError(f"{path.name}: unknown format, write one of "
                         f"{', '.join(_WRITERS)}{hint}")
    ts, steps, static = _steps(fields, times)
    for step in steps:  # all checked before anything is written
        for name, f in step:
            _check(f, d, name)
    if ext == ".vtu":
        if len(ts) > 1:
            raise ValueError(f"{path.name}: a .vtu holds one step, the "
                             f"fields have {len(ts)} (write a .pvd or "
                             ".xdmf)")
        _write_vtu(path, d, *_data(d, steps[0], groups), time=ts[0],
                   binary=binary)
    elif ext == ".pvd":
        _write_pvd(path, d, ts, steps, groups, binary)
    else:
        _write_xdmf(path, d, ts, steps, static, groups)


def read(path, etype=None, ndime=None, entities=False, fields=False,
         times=False):
    """
    Read the mesh of a file of another program, by gmsh.

    Gmsh reads its own ".msh" files, geometry files and the meshes of other
    programs (see the module). It meshes a geometry file if the file holds
    no mesh. The domain is made of the elements of the highest dimension,
    which must be of one type. The physical groups of the file become groups
    of the domain (see :mod:`fempy.mesh`). The files of fempy are read by
    :func:`load`.

    Parameters
    ----------
    path : str or path-like
        Path of the file.
    etype : str or Element, optional
        Element of the domain. It selects the elements of its type, such as
        "quad4" of a mixed mesh. It may also set the degrees of the
        quadrature, such as "quad4r". By default, the elements are those of
        the one type of the highest dimension.
    ndime : int, optional
        Dimension of the space. By default, trailing coordinates that are
        all zero, such as z of a plane mesh, are dropped, but not below the
        dimension of the elements.
    entities : bool, default False
        Whether the elementary entities of gmsh give groups too. The groups
        are named by the names of the entities in gmsh, if they have them,
        or as "surface1", "curve5" and so on.
    fields : bool, default False
        Whether the fields stored in the file are returned too, such as
        those of a ".msh" file written by :func:`write`.
    times : bool, default False
        Whether the times of their steps are returned too. It applies only
        together with ``fields``.

    Returns
    -------
    Domain or tuple
        Domain. With ``fields``, a dict of the fields by name is returned
        too. Each is a field or, for several steps, a list of fields. With
        ``times``, a dict of the lists of their times by name is returned
        as well.

    Raises
    ------
    ValueError
        If the file is one of fempy, or if ``times`` is given without
        ``fields``.
    FileNotFoundError
        If the file does not exist.
    ImportError
        If gmsh is not installed.

    See Also
    --------
    load : Load the files of fempy.
    fempy.mesh.from_gmsh : Domain of a model built by gmsh.

    Notes
    -----
    The node data of the file become nFields, and its element data become
    eFields. Values of 3 and 9 components become vectors and tensors of the
    dimension of the domain.

    Examples
    --------
    A temperature that grows along a plate is written to a file of gmsh and
    read back with the mesh:

    >>> import fempy.io
    >>> from fempy import nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> T = nField(d, 20 + 10 * d.x[:, 0])
    >>> fempy.io.write("plate.msh", d, {"T": T})
    >>> d2, fields = fempy.io.read("plate.msh", fields=True)
    >>> d2.etype.name, d2.nnode, float(fields["T"].max())
    ('quad4', 15, 40.0)
    """
    import zipfile
    path = Path(path)
    if path.suffix.lower() == ".npz" or zipfile.is_zipfile(path):
        raise ValueError(f"{path.name}: a file of fempy (NPZ), read by "
                         "fempy.io.load")
    import fempy.mesh
    return fempy.mesh.read(path, etype, ndime, entities, fields, times)


__all__ = ["read", "write", "save", "load"]
