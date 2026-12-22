"""
Meshes made by gmsh, and its window for the results.

The shapes that :mod:`fempy.shapes` does not make are built and meshed by gmsh,
through its Python API, inside :func:`model`. The mesh then becomes a domain by
:func:`from_gmsh`. The files of gmsh and of other programs are read by
:func:`fempy.io.read`, by gmsh too, and written by :func:`fempy.io.write`.
Fields are shown in the window of gmsh by :func:`preview`, and while they are
computed by :func:`live`. The module needs gmsh (``pip install
"fempy[mesh]"``), and the window needs a display.

A domain is made of the elements of the highest dimension of the mesh, which
are of one type, unless one type is chosen. Its nodes are all the nodes of the
mesh, numbered from 0 in the order of their tags in gmsh. The nodes of an
element are in the order of gmsh, which is that of fempy.

The physical groups of the mesh become groups of the domain:

- A group of the highest dimension, such as of the surfaces of a plane mesh, is
  a group of elements, such as ``d["steel"]``.
- A group of a lower dimension, such as of curves, is a group of nodes, as for
  ``Dirichlet("left")``. It is also a group of faces, whose elements are those
  of the group, such as ``d.boundary["left"]``.

A group without a name is named by its dimension and its tag, such as
``"physical1_3"``. One name is not given to groups of two dimensions. With
``entities=True``, the elementary entities give groups too (see
:func:`from_gmsh`).

In three dimensions, the elements of a group of curves are edges, that is,
faces of the faces of the elements. Such a group gives the nodes along an edge,
for example to fix them. Its segments are the elements of
``d.boundary.faces[name]`` as well. Each of them, however, is there twice, once
for each face of the boundary that has it (see :attr:`Domain.faces`). An
integral over them is thus doubled.

Gmsh has one state for the whole program. The functions that build or read a
mesh work in a temporary model, which they remove at the end. They leave gmsh
as they found it: not initialized, or initialized by the caller, with the
caller's model current.
"""

from contextlib import ExitStack, contextmanager
from math import inf
from pathlib import Path
from time import monotonic

import numpy as np

from fempy.domain import Domain
from fempy.elements import Element, element

# gmsh element type -> fempy element name (node orders agree)
_TYPES = {15: "point", 1: "line2", 8: "line3", 26: "line4",
          2: "tria3", 9: "tria6", 21: "tria10",
          3: "quad4", 16: "quad8", 10: "quad9",
          4: "tetr4", 11: "tetr10", 29: "tetr20",
          5: "hexa8", 17: "hexa20", 12: "hexa27"}
_CODES = {v: k for k, v in _TYPES.items()}
_KINDS = ("point", "curve", "surface", "volume")  # entity names by dimension

# importable, not on the page: read and write, the gmsh part of
# fempy.io.read and write (documented there), and read_fields (fields of a
# file onto a domain given; fempy.io.read gives them on the file's domain)
__all__ = ["model", "from_gmsh", "preview", "live", "Live"]


def _import():
    try:
        import gmsh
    except ImportError as e:  # pragma: no cover
        raise ImportError("fempy.mesh needs gmsh: pip install gmsh") from e
    return gmsh


@contextmanager
def _session(model=None):
    """
    Gmsh initialized (if needed) and, for model='', a new temporary model
    made current; the previous state is restored on exit.
    """
    gmsh = _import()
    own = not gmsh.isInitialized()
    if own:
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        gmsh.option.setNumber("General.Verbosity", 2)  # errors, warnings
    current = gmsh.model.getCurrent()
    tmp = None
    if model == "":
        tmp = "fempy" + str(id(object()))
        gmsh.model.add(tmp)
    try:
        yield gmsh
    finally:
        if own:
            gmsh.finalize()
        elif tmp is not None:
            gmsh.model.setCurrent(tmp)
            gmsh.model.remove()
            if current in gmsh.model.list():
                gmsh.model.setCurrent(current)


def model(verbose=False):
    """
    Return a temporary model of gmsh, to build a mesh in.

    In a ``with`` statement, it gives the module ``gmsh``, initialized, with a
    new model current. At the end, also after an error, the model is removed
    and gmsh is left as it was. It is finalized if it was not initialized
    before. Otherwise, the caller's model is current again.

    Parameters
    ----------
    verbose : bool, default False
        Whether gmsh prints its information too, besides the errors and the
        warnings.

    Returns
    -------
    context manager
        Context, which gives the module ``gmsh``.

    Raises
    ------
    ImportError
        If gmsh is not installed. It is raised at the start of the ``with``
        statement.

    See Also
    --------
    from_gmsh : Return the domain of the mesh.

    Examples
    --------
    A disk of the radius 1 is meshed by linear triangles:

    >>> import numpy as np
    >>> import fempy.mesh
    >>> with fempy.mesh.model() as gmsh:
    ...     _ = gmsh.model.occ.addDisk(0, 0, 0, 1, 1)
    ...     gmsh.model.occ.synchronize()
    ...     gmsh.option.setNumber("Mesh.MeshSizeMax", 0.1)
    ...     gmsh.model.mesh.generate(2)
    ...     d = fempy.mesh.from_gmsh()
    >>> d.etype.name
    'tria3'
    >>> bool(np.isclose(d.vol, np.pi, rtol=1e-2))
    True
    """
    return _model(verbose)


@contextmanager
def _model(verbose):
    with _session("") as gmsh:
        level = gmsh.option.getNumber("General.Verbosity")
        gmsh.option.setNumber("General.Verbosity", 5 if verbose else 2)
        try:
            yield gmsh
        finally:
            if gmsh.isInitialized():
                gmsh.option.setNumber("General.Verbosity", level)


# ### Reading
def _nodes(gmsh):
    """Sorted gmsh node tags and coordinates, (nnode, 3)."""
    tags, x, _ = gmsh.model.mesh.getNodes()
    order = np.argsort(tags)
    return tags[order], x.reshape(-1, 3)[order]


def _elements(gmsh, code, ntags, nenod):
    """Sorted gmsh tags and connectivity of the elements of one type."""
    etags, enodes = gmsh.model.mesh.getElementsByType(code)
    order = np.argsort(etags)
    conec = np.searchsorted(ntags, enodes).reshape(-1, nenod)[order]
    return etags[order], conec


@contextmanager
def _merged(path):
    """Gmsh with the file merged into a temporary model and the ids of the
    views before; the file's views are removed on exit (views are global
    in gmsh)."""
    if not Path(path).is_file():  # gmsh raises a bare Exception
        raise FileNotFoundError(f"no such file: {str(path)!r}")
    with _session("") as gmsh:
        views = set(gmsh.view.getTags())
        try:
            gmsh.merge(str(path))
            yield gmsh, views
        finally:
            for v in set(gmsh.view.getTags()) - views:
                gmsh.view.remove(v)


def read(path, etype=None, ndime=None, entities=False, fields=False,
         times=False):
    """
    The domain of the mesh of a file read by gmsh, and its fields: the
    part of :func:`fempy.io.read` done by gmsh, documented there.
    """
    if times and not fields:
        raise ValueError("times=True needs fields=True")
    with _merged(path) as (gmsh, views):
        if not any(len(gmsh.model.mesh.getElements(dim)[0])
                   for dim in range(4)):
            gmsh.model.mesh.generate(gmsh.model.getDimension())
        d = from_gmsh(etype, ndime, entities)
        if fields:
            f, t = _fields(gmsh, d, views, path)
            return (d, f, t) if times else (d, f)
        return d


def from_gmsh(etype=None, ndime=None, entities=False):
    """
    Return the domain of the mesh of the current model of gmsh.

    The mesh is made by the API of gmsh, usually inside :func:`model`. The
    physical groups become groups of the domain (see the module).

    Parameters
    ----------
    etype : str or Element, optional
        Element of the domain. It selects the elements of its type, such as
        "quad4" of a mesh of triangles and quadrilaterals. It may also set the
        degrees of the quadrature, such as "quad4r". By default, the elements
        are those of the one type of the highest dimension.
    ndime : int, optional
        Dimension of the space. By default, the trailing coordinates that are
        all zero, such as z of a plane mesh, are dropped, but not below the
        dimension of the elements.
    entities : bool, default False
        Whether the elementary entities of gmsh give groups too, as the
        physical groups do. A group is named as its entity in gmsh, if the
        entity has a name that no physical group has taken. Otherwise, it is
        named by its dimension and its tag, such as "point3", "curve5",
        "surface1" or "volume2".

    Returns
    -------
    Domain
        Domain of the mesh.

    Raises
    ------
    RuntimeError
        If gmsh is not initialized.
    ValueError
        In the following cases:

        - The model has no mesh.
        - The elements of the highest dimension are of several types, and none
          is chosen.
        - There are no elements of the chosen type.
        - One name is given to groups of two dimensions.
        - A group of a lower dimension has elements of several types.
    TypeError
        If ``etype`` is neither the name of an element nor an
        :class:`~fempy.elements.Element`.

    See Also
    --------
    model : Return a temporary model of gmsh to build the mesh in.
    fempy.io.read : Read the mesh of a file.

    Notes
    -----
    Of a mesh of several types, the nodes of the other types stay in the
    domain, unused. A group of elements holds those of the chosen type only. A
    plane mesh off the plane ``z = 0`` keeps its three coordinates, unless
    ``ndime=2``.

    Examples
    --------
    A plate with a hole is meshed by quadratic triangles, with its left side a
    group:

    >>> import numpy as np
    >>> import fempy.mesh
    >>> with fempy.mesh.model() as gmsh:
    ...     occ = gmsh.model.occ
    ...     plate = occ.addRectangle(0, 0, 0, 4, 2)
    ...     hole = occ.addDisk(2, 1, 0, 0.5, 0.5)
    ...     _ = occ.cut([(2, plate)], [(2, hole)])
    ...     occ.synchronize()
    ...     left = gmsh.model.getEntitiesInBoundingBox(
    ...         -0.1, -0.1, -0.1, 0.1, 2.1, 0.1, dim=1)
    ...     _ = gmsh.model.addPhysicalGroup(
    ...         1, [tag for dim, tag in left], name="left")
    ...     gmsh.option.setNumber("Mesh.MeshSizeMax", 0.2)
    ...     gmsh.model.mesh.generate(2)
    ...     gmsh.model.mesh.setOrder(2)
    ...     d = fempy.mesh.from_gmsh()
    >>> d.etype.name, d.ndime
    ('tria6', 2)
    >>> round(float(d.vol), 3), round(8 - np.pi / 4, 3)
    (7.215, 7.215)
    >>> round(float(d.boundary["left"].vol), 6)
    2.0
    """
    gmsh = _import()
    if not gmsh.isInitialized():
        raise RuntimeError("gmsh is not initialized")
    mesh = gmsh.model.mesh
    # nodes: gmsh tags -> 0, 1, ...
    tags, coors = _nodes(gmsh)

    def nodes(t):
        return np.searchsorted(tags, t)

    # elements of the highest dimension
    dim = max((d for d in range(4) if len(mesh.getElements(d)[0])),
              default=None)
    if dim is None:
        raise ValueError("gmsh model has no mesh")
    if isinstance(etype, str):
        etype = element(etype)
    types = [t for t in mesh.getElementTypes(dim) if t in _TYPES]
    if etype is None:
        if len(types) != 1:
            names = [mesh.getElementProperties(t)[0] for t in
                     mesh.getElementTypes(dim)]
            raise ValueError(f"need one element type of dimension {dim}, "
                             f"got {names}; select one with 'etype'")
        etype = element(_TYPES[types[0]])
    elif not isinstance(etype, Element):
        raise TypeError("etype must be an element name or an Element")
    code = _CODES.get(etype.name)
    if code not in types:
        raise ValueError(f"no {etype.name} elements of dimension {dim}")
    etags, conec = _elements(gmsh, code, tags, etype.nnode)

    # coordinates
    if ndime is None:
        used = np.flatnonzero(np.any(coors != 0, axis=0))
        ndime = max(dim, used[-1] + 1 if used.size else 1)
    coors = coors[:, :ndime]

    # groups: physical groups, then (optionally) elementary entities
    egroups, fgroups, ngroups = {}, {}, {}

    def add(name, gdim, ents):
        gtags, rows = [], []
        for ent in ents:
            ts, ets, ens = mesh.getElements(gdim, ent)
            for et, en in zip(ets, ens):
                gtags.append(et)
                rows.append(nodes(en).reshape(len(et), -1))
        if gdim == dim:
            # positions of the group's elements (other types are skipped)
            gt = np.concatenate(gtags) if gtags else np.empty(0, int)
            ids = np.minimum(np.searchsorted(etags, gt), len(etags) - 1)
            egroups[name] = ids[etags[ids] == gt]
        else:
            if len({r.shape[1] for r in rows}) > 1:
                raise ValueError(f"group {name!r} has elements of more "
                                 "than one type")
            rows = np.concatenate(rows) if rows else np.empty((0, 1), int)
            fgroups[name] = rows
            ngroups[name] = np.unique(rows)

    def taken(name):
        return name in egroups or name in ngroups

    for gdim, gtag in gmsh.model.getPhysicalGroups():
        name = gmsh.model.getPhysicalName(gdim, gtag) or \
            f"physical{gdim}_{gtag}"
        if taken(name):
            raise ValueError(f"physical group name {name!r} is used "
                             "for more than one dimension")
        add(name, gdim, gmsh.model.getEntitiesForPhysicalGroup(gdim, gtag))
    if entities:
        for gdim, gtag in gmsh.model.getEntities():
            if gdim > dim:
                continue
            name = gmsh.model.getEntityName(gdim, gtag)
            if not name or taken(name):
                name = f"{_KINDS[gdim]}{gtag}"
            if taken(name):
                raise ValueError(f"entity group name {name!r} is taken")
            add(name, gdim, [gtag])
    return Domain(coors, conec, etype, ngroups=ngroups, egroups=egroups,
                  fgroups=fgroups)


def read_fields(path, d, times=False):
    """
    Read the fields of a file of gmsh onto the domain of its mesh.

    Parameters
    ----------
    path : str or path-like
        The file, e.g. a ".msh" file written by :func:`fempy.io.write`.
    d : Domain
        The domain of the mesh of the file, with the same nodes and
        elements in the same order, e.g. the domain written to it or
        that of :func:`fempy.io.read`.
    times : bool, default False
        Whether the times of the steps are returned too.

    Returns
    -------
    dict or tuple
        The fields by name, each a field or, for several steps, a list
        of fields. With ``times``, also a dict of the lists of their
        times by name.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If the mesh of the file is not that of the domain, two views
        have one name, or the data of a view are neither at all the
        nodes nor at all the elements, or are not of 1, 3 or 9
        components.
    ImportError
        If gmsh is not installed.

    See Also
    --------
    fempy.io.read : The mesh of a file and its fields.
    fempy.io.load : The fields of a file of fempy, exactly.

    Notes
    -----
    The node data become nFields and the element data eFields. Values of
    3 and 9 components become vectors and tensors of the dimension of the
    domain. A file of gmsh has no data at the Gauss points: a gField
    written by :func:`fempy.io.write` comes back as its means over the
    elements.

    Examples
    --------
    A temperature on a plate in two steps, written to a file of gmsh and
    read back onto the plate:

    >>> import fempy.io
    >>> import fempy.mesh
    >>> from fempy import nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> T = nField(d, 20 + 10 * d.x[:, 0])
    >>> fempy.io.write("plate.msh", d, {"T": [T, 2 * T]},
    ...                times={"T": [0.5, 1.0]})
    >>> fields, times = fempy.mesh.read_fields("plate.msh", d, times=True)
    >>> len(fields["T"]), times
    (2, {'T': [0.5, 1.0]})
    >>> float(fields["T"][1].max())
    80.0
    """
    with _merged(path) as (gmsh, views):
        fields, tsteps = _fields(gmsh, d, views, path)
    return (fields, tsteps) if times else fields


def _fields(gmsh, d, views, path):
    """Fields and step times of the views not in 'views', on domain d."""
    from fempy.fields import nField, eField
    ntags, _ = _nodes(gmsh)
    etags, conec = _elements(gmsh, _CODES[d.etype.name], ntags, d.nenod)
    if len(ntags) != d.nnode or conec.shape != d.conec.shape or \
            np.any(conec != d.conec):
        raise ValueError(f"mesh of {path} does not match the domain")
    fields, tsteps = {}, {}
    for v in sorted(set(gmsh.view.getTags()) - views):
        name = gmsh.view.option.getString(v, "Name")
        if name in fields:
            raise ValueError(f"more than one view named {name!r}")
        nsteps = int(gmsh.view.option.getNumber(v, "NbTimeStep"))
        steps, ts = [], []
        for step in range(nsteps):
            kind, tags, data, t, nc = \
                gmsh.view.getHomogeneousModelData(v, step)
            if kind == "NodeData":
                cls, all_tags = nField, ntags
            elif kind == "ElementData":
                cls, all_tags = eField, etags
            else:
                raise ValueError(f"{name}: {kind} is not supported")
            n = len(all_tags)
            ids = np.minimum(np.searchsorted(all_tags, tags), n - 1)
            if len(tags) != n or n == 0 or np.any(all_tags[ids] != tags):
                what = "nodes" if cls is nField else "elements"
                raise ValueError(f"{name}: data do not cover all {what}")
            values = np.empty((n, nc))
            values[ids] = np.asarray(data).reshape(-1, nc)
            steps.append(cls(d, _shaped(values, d.ndime, name)))
            ts.append(t)
        fields[name] = steps[0] if nsteps == 1 else steps
        tsteps[name] = ts
    return fields, tsteps


def _shaped(values, ndime, name):
    """Gmsh components (n, ncomp) as scalars, vectors or tensors."""
    n, nc = values.shape
    if nc == 1:
        return values[:, 0]
    if nc == 3:
        return values[:, :ndime]
    if nc == 9:
        return values.reshape(n, 3, 3)[:, :ndime, :ndime]
    raise ValueError(f"{name}: {nc} components are not supported")


# ### Writing
def _values(f, d, name):
    """Gmsh data type and values (n, ncomp) of a field on domain d: 1, 3
    or 9 components (gmsh has no Gauss point data: element means)."""
    from fempy.io import _values
    point, v = _values(f, d, name, general=False)
    return ("NodeData" if point else "ElementData"), v.astype(float)


def _add_mesh(gmsh, d):
    """Mesh of d added to the current model: (model, tags by data type)."""
    model = gmsh.model.getCurrent()
    dim = d.nedim
    ent = gmsh.model.addDiscreteEntity(dim)
    x = np.zeros((d.nnode, 3))
    x[:, :d.ndime] = np.asarray(d.coors)
    ntags = np.arange(1, d.nnode + 1)
    gmsh.model.mesh.addNodes(dim, ent, ntags, x.ravel())
    etags = np.arange(1, d.nelem + 1)
    gmsh.model.mesh.addElementsByType(ent, _CODES[d.etype.name], etags,
                                      (np.asarray(d.conec) + 1).ravel())
    return model, {"NodeData": ntags, "ElementData": etags}


def _add_step(gmsh, view, step, model, tags, d, name, f, t):
    """Field f as step 'step' (time t) of a view; replaces existing data."""
    kind, data = _values(f, d, name)
    gmsh.view.addHomogeneousModelData(view, step, model, kind, tags[kind],
                                      data.ravel(), float(t), data.shape[1])


def _add(gmsh, d, fields, times):
    """Mesh of d and views of fields added to the current model."""
    model, tags = _add_mesh(gmsh, d)
    if times is not None and not isinstance(times, dict):
        raise TypeError("times must be a dict: field name -> times")
    views = []
    for name, f in (fields or {}).items():
        steps = list(f) if isinstance(f, (list, tuple)) else [f]
        ts = (times or {}).get(name, range(len(steps)))
        ts = np.atleast_1d(np.asarray(ts, dtype=float))
        if len(ts) != len(steps):
            raise ValueError(f"{name}: {len(steps)} steps, "
                             f"{len(ts)} times")
        v = gmsh.view.add(name)
        views.append(v)
        for step, (fi, t) in enumerate(zip(steps, ts)):
            _add_step(gmsh, v, step, model, tags, d, name, fi, t)
    return views


def write(path, d, fields=None, times=None, binary=True):
    """
    Write the mesh of a domain and fields to a ".msh" file: the part of
    :func:`fempy.io.write` done by gmsh, documented there. All the nodes
    of the root are written, and the groups are not.
    """
    with _session("") as gmsh:
        views = _add(gmsh, d, fields, times)
        opts = {"Mesh.Binary": int(binary), "PostProcessing.SaveMesh": 0}
        old = {k: gmsh.option.getNumber(k) for k in opts}
        try:
            for k, v in opts.items():
                gmsh.option.setNumber(k, v)
            gmsh.write(str(path))
            for v in views:  # data only, the mesh is written once
                gmsh.view.write(v, str(path), append=True)
        finally:
            for k, v in old.items():
                gmsh.option.setNumber(k, v)
            for v in views:
                gmsh.view.remove(v)


def preview(d, fields=None, times=None):
    """
    Show a domain and fields in the window of gmsh.

    The window opens with the mesh and the fields, and the call returns when
    the user closes it. It needs gmsh with its graphical interface, and a
    display.

    Parameters
    ----------
    d : Domain
        Domain whose mesh is shown.
    fields : dict, optional
        Fields, by name. Each is a field of the domain, or a list of them, one
        per step.
    times : dict, optional
        Times of the steps of the fields, by name. Each is a list of times, or
        a number for a field that is not a list. By default, the steps are at
        0, 1, ...

    Raises
    ------
    ValueError
        If a field does not fit the domain, or the number of its times differs
        from that of its steps.
    TypeError
        If a field is not a field, or ``times`` is not a dict.
    ImportError
        If gmsh is not installed.

    See Also
    --------
    live : Show fields while they are computed.
    fempy.io.write : Write the same to a ".msh" file, which gmsh opens.
    fempy.analysis.Analysis.preview : Show the results of an analysis.

    Notes
    -----
    The fields are shown as :func:`fempy.io.write` writes them to a file of
    gmsh:

    - An nField at the nodes.
    - An eField per element.
    - A gField by its means over the elements.

    The vectors and the tensors are padded to three dimensions. Domains, fields
    and models have their own ``preview`` too, such as :meth:`Domain.preview
    <fempy.domain.Domain.preview>`.

    Examples
    --------
    A temperature growing along a plate is shown::

        import fempy.mesh
        from fempy import nField, shapes
        d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
        fempy.mesh.preview(d, {"T": nField(d, 20 + 10 * d.x[:, 0])})
    """
    with _session("") as gmsh:
        views = _add(gmsh, d, fields, times)
        try:
            gmsh.fltk.run()
        finally:
            for v in views:
                if v in gmsh.view.getTags():
                    gmsh.view.remove(v)


class Live:
    """
    View of fields in the window of gmsh, made by :func:`live`.

    The window opens when the view is made. It responds to the user only during
    :meth:`update`, and while :meth:`close` holds it. In a ``with`` statement,
    the view is closed at the end.

    Parameters
    ----------
    d : Domain
        Domain of the fields.
    keep : bool, default False
        Whether each update is kept as a step, to be replayed in gmsh, instead
        of replacing the data shown.
    hold : bool, default True
        Whether :meth:`close` waits by default until the user closes the
        window.
    interval : float, default 0.2
        Least number of seconds between the frames shown (see :meth:`update`).
        With 0, each update is shown.

    Attributes
    ----------
    domain : Domain
        Domain of the fields.
    keep : bool
        Whether the frames are kept as steps.
    hold : bool
        Whether :meth:`close` waits for the user by default.
    interval : float
        Least number of seconds between the frames.

    Raises
    ------
    ValueError
        If ``interval`` is negative.
    """

    _POLL = 0.02  # seconds between the handlings of the window's events

    def __init__(self, d, keep=False, hold=True, interval=0.2):
        interval = float(interval)
        if not interval >= 0:
            raise ValueError(f"interval: seconds >= 0, not {interval}")
        self.domain, self.keep, self.hold = d, keep, hold
        self.interval = interval
        self._stack = ExitStack()
        self._gmsh = gmsh = self._stack.enter_context(_session(""))
        try:
            self._model, self._tags = _add_mesh(gmsh, d)
            self._views = {}  # name -> [view tag, number of steps shown]
            self._count = {}  # name -> number of updates
            self._held = {}   # name -> (field, time), not shown yet
            self._shown = self._polled = -inf  # monotonic(), the last ones
            self._own_gui = not gmsh.fltk.isAvailable()
            gmsh.fltk.initialize()
            self._refresh()
        except BaseException:
            self._stack.close()
            raise
        self._closed = False

    @property
    def open(self):
        """Whether the window is open, that is, closed neither by the user
        nor by :meth:`close`."""
        return not self._closed and bool(self._gmsh.fltk.isAvailable())

    def _refresh(self):
        gmsh = self._gmsh
        gmsh.graphics.draw()
        gmsh.fltk.update()
        gmsh.fltk.wait(0)  # handle pending events, do not block

    def update(self, fields, time=None):
        """
        Show fields, and let the window respond to the user.

        The fields are shown at once if the last frame was shown at least
        ``interval`` seconds ago. Otherwise, they are held back, without any
        work. The latest fields are then shown by an update after the interval,
        or by :meth:`close`.

        Parameters
        ----------
        fields : dict
            Fields, by name, each a field of the domain. A name that is new is
            shown in a view of its own. For the other names, the data shown are
            replaced or, with ``keep``, a step is added.
        time : float, optional
            Time of the fields. By default, the number of the update of the
            field: 0, 1, ...

        Returns
        -------
        bool
            Whether the window is still open. Once it is closed, the update
            does nothing and returns False, which can be used, for example, to
            stop the computation.

        Raises
        ------
        ValueError
            If a field does not fit the domain.
        TypeError
            If a field is not a field.

        Notes
        -----
        A frame copies the fields to the host, and gmsh draws them. For a large
        mesh, or for fast steps, this takes longer than the steps. The interval
        keeps it to a part of the computation. The interval runs from the end
        of the drawing, so that at least ``interval`` seconds of the
        computation pass between the frames.

        The fields held back are kept as they are, not copied, and the latest
        of each name is shown. The colours of a view span the values of the
        step shown.
        """
        if not self.open:
            return False
        from fempy.io import _check
        for name, f in fields.items():
            _check(f, self.domain, name, general=False)  # shapes only
        for name, f in fields.items():
            n = self._count.get(name, 0)
            self._held[name] = (f, n if time is None else time)
            self._count[name] = n + 1
        now = monotonic()
        if now - self._shown >= self.interval:
            self._show()
        elif now - self._polled >= self._POLL:
            self._gmsh.fltk.wait(0)  # the window responds meanwhile
            self._polled = now
        return self.open

    def _show(self):
        """The fields held back shown, as a frame (a step with keep)."""
        gmsh = self._gmsh
        held, self._held = self._held, {}
        for name, (f, t) in held.items():
            if name not in self._views:
                v = gmsh.view.add(name)
                gmsh.view.option.setNumber(v, "RangeType", 3)  # per step
                self._views[name] = [v, 0]
            v, n = self._views[name]
            step = n if self.keep else 0
            _add_step(gmsh, v, step, self._model, self._tags, self.domain,
                      name, f, t)
            if self.keep:
                gmsh.view.option.setNumber(v, "TimeStep", step)
            self._views[name][1] = n + 1
        self._refresh()
        # from the end of the drawing: at least 'interval' of computation
        # between the frames, however long the drawing takes
        self._shown = self._polled = monotonic()

    def close(self, hold=None):
        """
        End the view.

        Parameters
        ----------
        hold : bool, optional
            Whether to wait first until the user closes the window. By default,
            ``hold``. At the end of a ``with`` statement after an exception,
            False.

        Notes
        -----
        If it waits for the user, it first shows the fields held back by the
        interval, so that the window ends with the last ones. The views of the
        fields are then removed, and gmsh is left as it was before the view was
        made. Closing a closed view does nothing.
        """
        if self._closed:
            return
        gmsh = self._gmsh
        hold = self.hold if hold is None else hold
        try:
            if hold and self._held and gmsh.fltk.isAvailable():
                self._show()  # the last fields, held back by the interval
            if hold:
                while gmsh.fltk.isAvailable():
                    gmsh.fltk.wait()
            elif self._own_gui and gmsh.fltk.isAvailable():
                gmsh.fltk.finalize()
        finally:
            self._closed = True
            for v, _ in self._views.values():
                if v in gmsh.view.getTags():
                    gmsh.view.remove(v)
            self._stack.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        self.close(hold=None if exc_type is None else False)
        return False


def live(d, keep=False, hold=True, interval=0.2):
    """
    Return a view of fields in the window of gmsh, updated as they change.

    It needs gmsh with its graphical interface, and a display.

    Parameters
    ----------
    d : Domain
        Domain of the fields.
    keep : bool, default False
        Whether each update is kept as a step, to be replayed in gmsh, instead
        of replacing the data shown.
    hold : bool, default True
        Whether the end of the view waits until the user closes the window.
        After an exception in a ``with`` statement, it does not.
    interval : float, default 0.2
        Least number of seconds between the frames shown. The updates between
        them are held back, and only the latest fields are shown. With 0, each
        update is shown.

    Returns
    -------
    Live
        View, open. It is updated by :meth:`Live.update` and ended by
        :meth:`Live.close` or at the end of a ``with`` statement.

    Raises
    ------
    ValueError
        If ``interval`` is negative.
    ImportError
        If gmsh is not installed.

    See Also
    --------
    preview : Show fields that are already computed.

    Notes
    -----
    The window responds to the user only during the updates, and while it is
    held at the end. A view is therefore updated regularly, for example at each
    step. The interval keeps the cost of the frames to a part of the
    computation. A frame copies the fields to the host, and gmsh draws them
    (see :meth:`Live.update`).

    Examples
    --------
    A loop stops when the user closes the window::

        with fempy.mesh.live(d) as view:
            for t in times:
                u = ...                       # the field at the time t
                if not view.update({"u": u}, time=t):
                    break

    An analysis is shown after each of its steps, at most twice a second::

        with fempy.mesh.live(an.domain, interval=0.5) as view:
            an.run(times, callback=lambda a: view.update({"u": a.u},
                                                         time=a.t))

    The example :ref:`sphx_glr_examples_live_wave.py` shows a travelling wave
    in this way.
    """
    return Live(d, keep, hold, interval)

