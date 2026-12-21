"""
Meshes of basic shapes: lines, rectangles, boxes, disks and cylinders.

The meshes are structured. They are built by NumPy, without gmsh:

- :func:`line`, :func:`rectangle` and :func:`box` divide an interval, a
  rectangle or a box into cells of one size.
- :func:`grid` takes the grid lines themselves, such as lines graded towards a
  load or a boundary.
- :func:`disk` and :func:`cylinder` are O-grids, of a square core and four
  curved blocks around it.
- :func:`join` makes one mesh of several, such as of blocks graded in different
  ways.

The cells are filled by elements of any type of :mod:`fempy.elements`:

- In one dimension: line2, line3 and line4.
- In two dimensions: tria3, tria6, tria10, quad4, quad8 and quad9.
- In three dimensions: tetr4, tetr10, tetr20, hexa8, hexa20 and hexa27.
- The versions of reduced integration, such as "quad8r".

A cell is one element of the lines, the quadrilaterals and the hexahedra. A
cell of the simplex types is split into two triangles, along the diagonal from
its lowest corner, or into six tetrahedra around its main diagonal. The nodes
of higher order lie at equal distances on the straight lines between the
corners of the cell.

The sides of a grid are groups of nodes and of faces, named by the axes:

====  ============  ============
axis  lower side    upper side
====  ============  ============
x     ``"left"``    ``"right"``
y     ``"bottom"``  ``"top"``
z     ``"back"``    ``"front"``
====  ============  ============

The constraints and the loads are thus given on them by name, such as
``Dirichlet("left")``, ``dofs(u, "left")`` and ``d.boundary["right"]``. The
O-grids have the group ``"outer"``, the circle or the side surface of the
cylinder.

A map, a function of the coordinates of the nodes, bends a grid into a curved
shape. It moves all the nodes, so that the elements of higher order are curved
too. The groups keep the names of the sides of the grid. For example, the polar
coordinates of a rectangle give a ring, whose inner circle is ``"left"``. The
nodes that coincide after the map are merged with ``merge=True``, which closes
a full ring at its seam (see the examples of :func:`rectangle`).

The coordinates are computed by NumPy, so that a mesh is not made inside a
transformation of JAX. For the derivatives with respect to the shape, the
coordinates of a mesh are changed instead, by ``d.replace(coors=...)`` (see
:class:`~fempy.domain.Domain`).

Other shapes are meshed by gmsh (:mod:`fempy.mesh`). The meshes of other
programs are read by :func:`fempy.io.read`.
"""

from itertools import permutations

import numpy as np

from fempy.domain import Domain
from fempy.elements import Element, element

__all__ = ["line", "rectangle", "box", "grid", "disk", "cylinder", "join"]

_SIDES = (("left", "right"), ("bottom", "top"), ("back", "front"))


def line(lx=1.0, nx=1, etype="line2", origin=0.0, map=None, merge=False):
    """
    Return the mesh of an interval divided into elements of one length.

    Parameters
    ----------
    lx : float, default 1.0
        Length of the interval.
    nx : int, default 1
        Number of the elements.
    etype : str or Element, default "line2"
        Type of the elements, of one dimension.
    origin : float, default 0.0
        Coordinate of the left end.
    map : callable, optional
        Function that moves the nodes, such as onto a curve in the plane (see
        :func:`grid`).
    merge : bool, default False
        Whether the nodes that coincide after the map are merged, such as those
        of the ends of a closed curve.

    Returns
    -------
    Domain
        Mesh of the interval ``[origin, origin + lx]``, with the groups
        ``"left"`` and ``"right"``, its ends.

    Raises
    ------
    ValueError
        If the length is not positive, the number of the elements is not a
        positive integer, or the elements are not of one dimension. For the
        errors of the map, see :func:`grid`.

    See Also
    --------
    grid : Return a structured mesh on given grid lines.

    Examples
    --------
    Four quadratic elements are placed on ``[-1, 1]``:

    >>> from fempy import shapes
    >>> d = shapes.line(2.0, nx=4, etype="line3", origin=-1.0)
    >>> d.nelem, d.nnode, float(d.vol)
    (4, 9, 2.0)

    A quarter of the unit circle in the plane is made by a map of the angle:

    >>> import numpy as np
    >>> arc = shapes.line(np.pi / 2, nx=8, etype="line3",
    ...                   map=lambda t: np.c_[np.cos(t), np.sin(t)])
    >>> arc
    Domain(line3, nelem=8, ndime=2)
    >>> round(float(arc.vol), 5)          # pi / 2
    1.5708
    """
    return grid(_axis(origin, lx, nx), etype=etype, map=map, merge=merge)


def rectangle(lx=1.0, ly=1.0, nx=1, ny=None, etype="quad4",
              origin=(0.0, 0.0), map=None, merge=False):
    """
    Return the mesh of a rectangle divided into cells of one size.

    Parameters
    ----------
    lx, ly : float, default 1.0
        Lengths of the sides along x and y.
    nx, ny : int, optional
        Numbers of the cells along x and y. By default, ``nx = 1`` and ``ny =
        nx``.
    etype : str or Element, default "quad4"
        Type of the elements, of two dimensions. A cell holds one element or
        two triangles.
    origin : array_like, optional
        Lower left corner, ``(x, y)``. By default, ``(0, 0)``.
    map : callable, optional
        Function that moves the nodes, such as the polar coordinates of a ring
        (see :func:`grid`).
    merge : bool, default False
        Whether the nodes that coincide after the map are merged, such as those
        of the seam of a full ring.

    Returns
    -------
    Domain
        Mesh of ``nx * ny`` cells, with the groups ``"left"``, ``"right"``,
        ``"bottom"`` and ``"top"``, its sides.

    Raises
    ------
    ValueError
        If a length is not positive, a number of the cells is not a positive
        integer, or the elements are not of two dimensions. For the errors of
        the map, see :func:`grid`.

    See Also
    --------
    grid : Return a structured mesh on given grid lines.
    disk : Return the mesh of a disk, without degenerate elements.

    Examples
    --------
    A plate of 4 x 2 elements is made:

    >>> from fempy import shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> d
    Domain(quad4, nelem=8, ndime=2)
    >>> d.nnode, float(d.vol), float(d.boundary["top"].vol)
    (15, 2.0, 2.0)

    The same cells are split into two triangles each:

    >>> shapes.rectangle(2.0, 1.0, nx=4, ny=2, etype="tria6").nelem
    16

    A quarter of the ring of the radii 1 and 2 is made by the polar coordinates
    ``(r, theta)`` of a rectangle. The inner circle is the side ``"left"``:

    >>> import numpy as np
    >>> def polar(x):
    ...     r, t = x[:, 0], x[:, 1]
    ...     return np.c_[r * np.cos(t), r * np.sin(t)]
    >>> d = shapes.rectangle(1.0, np.pi / 2, nx=4, ny=8, etype="quad9",
    ...                      origin=(1.0, 0.0), map=polar)
    >>> round(float(d.vol), 4), round(3 * np.pi / 4, 4)
    (2.3562, 2.3562)
    >>> round(float(d.boundary["left"].vol), 4)    # pi / 2
    1.5708

    The full ring is closed at the seam ``theta = 0, 2 pi``, where the 9 nodes
    of the last grid line are merged with those of the first. Its boundary is
    then the two circles only:

    >>> d = shapes.rectangle(1.0, 2 * np.pi, nx=4, ny=24, etype="quad9",
    ...                      origin=(1.0, 0.0), map=polar, merge=True)
    >>> d.nnode                     # of the 9 x 49 nodes of the grid
    432
    >>> bool(np.isclose(d.boundary.vol, 6 * np.pi, rtol=1e-5))
    True
    """
    ny = nx if ny is None else ny
    return grid(_axis(origin[0], lx, nx), _axis(origin[1], ly, ny),
                etype=etype, map=map, merge=merge)


def box(lx=1.0, ly=1.0, lz=1.0, nx=1, ny=None, nz=None, etype="hexa8",
        origin=(0.0, 0.0, 0.0), map=None, merge=False):
    """
    Return the mesh of a box divided into cells of one size.

    Parameters
    ----------
    lx, ly, lz : float, default 1.0
        Lengths of the edges along x, y and z.
    nx, ny, nz : int, optional
        Numbers of the cells along x, y and z. By default, ``nx = 1`` and ``ny
        = nz = nx``.
    etype : str or Element, default "hexa8"
        Type of the elements, of three dimensions. A cell holds one element or
        six tetrahedra.
    origin : array_like, optional
        Lowest corner, ``(x, y, z)``. By default, ``(0, 0, 0)``.
    map : callable, optional
        Function that moves the nodes (see :func:`grid`).
    merge : bool, default False
        Whether the nodes that coincide after the map are merged.

    Returns
    -------
    Domain
        Mesh of ``nx * ny * nz`` cells, with the groups ``"left"``,
        ``"right"``, ``"bottom"``, ``"top"``, ``"back"`` and ``"front"``, its
        sides.

    Raises
    ------
    ValueError
        If a length is not positive, a number of the cells is not a positive
        integer, or the elements are not of three dimensions. For the errors of
        the map, see :func:`grid`.

    See Also
    --------
    grid : Return a structured mesh on given grid lines.
    cylinder : Return the mesh of a cylinder, without degenerate elements.

    Examples
    --------
    A block of 2 x 2 x 2 cells of six tetrahedra each is made:

    >>> from fempy import shapes
    >>> d = shapes.box(1.0, 2.0, 3.0, nx=2, etype="tetr10")
    >>> d.nelem
    48
    >>> round(float(d.vol), 10), round(float(d.boundary.vol), 10)
    (6.0, 22.0)
    >>> sorted(d.ngroups)
    ['back', 'bottom', 'front', 'left', 'right', 'top']
    """
    ny = nx if ny is None else ny
    nz = nx if nz is None else nz
    return grid(_axis(origin[0], lx, nx), _axis(origin[1], ly, ny),
                _axis(origin[2], lz, nz), etype=etype, map=map, merge=merge)


def grid(x, y=None, z=None, etype=None, map=None, merge=False):
    """
    Return a structured mesh on given grid lines.

    Parameters
    ----------
    x, y, z : array_like
        Coordinates of the grid lines along x, y and z, each increasing and of
        at least two values. A grid of one dimension takes x, a grid of two x
        and y, and a grid of three all of them.
    etype : str or Element, optional
        Type of the elements, of the dimension of the grid. By default, line2,
        quad4 or hexa8.
    map : callable, optional
        Function that moves the nodes. It takes their coordinates on the grid,
        a NumPy array ``(nnode, ndim)``, and returns those in the mesh,
        ``(nnode, ndime)``, of as many dimensions or more. The elements must
        keep their orientation, that is, their Jacobians must stay positive.
        This is not checked for the elements of fewer dimensions than the
        space, such as of a line on a curve in the plane.
    merge : bool, default False
        Whether the nodes that coincide after the map are merged, as by
        :func:`join`, such as those of the seam of a full ring.

    Returns
    -------
    Domain
        Mesh, with the groups of nodes and of faces of its sides:

        - ``"left"`` and ``"right"`` at the first and the last of x.
        - ``"bottom"`` and ``"top"`` at the first and the last of y.
        - ``"back"`` and ``"front"`` at the first and the last of z.

    Raises
    ------
    ValueError
        In the following cases:

        - The grid lines are not increasing arrays of at least two coordinates.
        - The coordinates z are given without y.
        - The elements are not of the dimension of the grid.
        - The map returns the coordinates of another number of nodes, or it
          turns an element inside out (a Jacobian is not positive).
        - With ``merge``, the nodes of one element are merged, or two elements
          are on the same nodes.
    TypeError
        If ``etype`` is neither the name of an element nor an
        :class:`~fempy.elements.Element`.

    See Also
    --------
    join : Return one mesh of several.

    Notes
    -----
    The nodes are numbered along the grid lines, those of the last axis
    changing the fastest. The elements are numbered cell by cell in the same
    order, the triangles or the tetrahedra of a cell one after another.

    A map must not collapse a grid line to a point. For example, the polar
    coordinates of a rectangle from ``r = 0`` put two nodes of each element of
    the first column at the centre. These elements are degenerate, and with
    ``merge`` they are an error. A disk is meshed by :func:`disk` instead.

    Examples
    --------
    A graded mesh is made, of the cells doubled along x:

    >>> import numpy as np
    >>> from fempy import shapes
    >>> x = np.geomspace(1.0, 8.0, 4)       # 1, 2, 4, 8
    >>> d = shapes.grid(x, [0.0, 0.5, 1.0])
    >>> d
    Domain(quad4, nelem=6, ndime=2)
    >>> float(d.vol), float(d.boundary["left"].vol)
    (7.0, 1.0)

    The same grid lines are used in three dimensions:

    >>> shapes.grid(x, [0.0, 0.5, 1.0], [0.0, 1.0], etype="hexa20")
    Domain(hexa20, nelem=6, ndime=3)
    """
    if y is None and z is not None:
        raise ValueError("give grid lines x, (x, y) or (x, y, z)")
    axes = [a for a in (x, y, z) if a is not None]
    d = _grid(axes, etype, map, _SIDES)
    return join(d) if merge else d


def disk(r=1.0, n=4, etype="quad4", nr=None, center=(0.0, 0.0), core=0.5):
    """
    Return the mesh of a disk by an O-grid.

    Parameters
    ----------
    r : float, default 1.0
        Radius.
    n : int, default 4
        Number of the elements along a side of the square core, and thus along
        a quarter of the circle.
    etype : str or Element, default "quad4"
        Type of the elements, of two dimensions.
    nr : int, optional
        Number of the elements from the core to the circle. By default, ``n //
        2``, at least 1. With the default core, the elements are then of about
        one size.
    center : array_like, optional
        Centre, ``(x, y)``. By default, ``(0, 0)``.
    core : float, default 0.5
        Half of the side of the core, as a fraction of the radius. It lies
        between 0 and ``1 / sqrt(2)``, where the corners of the core would
        reach the circle.

    Returns
    -------
    Domain
        Mesh of ``n**2 + 4 * n * nr`` cells, with the group of nodes and of
        faces ``"outer"``, the circle.

    Raises
    ------
    ValueError
        If the radius is not positive, ``core`` is not between 0 and ``1 /
        sqrt(2)``, the centre is not of 2 coordinates, a number of the elements
        is not a positive integer, or the elements are not of two dimensions.

    See Also
    --------
    cylinder : Return the mesh of a cylinder, the disk extruded.

    Notes
    -----
    The core is a grid of ``n x n`` cells. Each of the four blocks around it is
    a grid of ``nr x n`` cells, mapped between a side of the core and a quarter
    of the circle. They are joined by :func:`join`. No element degenerates, as
    those of the polar coordinates do at the centre (see :func:`grid`).

    The nodes on the circle lie on it. The edges between them are straight in
    the linear elements, so that the area is that of a polygon of ``4 n``
    sides. In the elements of higher order, these edges are curved.

    Examples
    --------
    A disk of quadratic elements is made. Its area and its circumference are
    compared with the exact ones:

    >>> import numpy as np
    >>> from fempy import shapes
    >>> d = shapes.disk(r=2.0, n=8, etype="quad9")
    >>> d.nelem                    # 8 x 8 in the core, 4 x 8 x 4 around
    192
    >>> bool(np.isclose(d.vol, 4 * np.pi, rtol=1e-5))
    True
    >>> bool(np.isclose(d.boundary["outer"].vol, 4 * np.pi, rtol=1e-5))
    True

    The linear elements give a polygon of 16 sides:

    >>> d = shapes.disk(r=1.0, n=4)
    >>> round(float(d.vol), 6), round(8 * float(np.sin(np.pi / 8)), 6)
    (3.061467, 3.061467)
    """
    return _ogrid(r, n, nr, core, etype, _center(center, 2, "disk"), None)


def cylinder(r=1.0, h=1.0, n=4, nz=None, etype="hexa8", nr=None,
             center=(0.0, 0.0, 0.0), core=0.5):
    """
    Return the mesh of a cylinder along z, by the O-grid of a disk extruded.

    Parameters
    ----------
    r : float, default 1.0
        Radius.
    h : float, default 1.0
        Height.
    n : int, default 4
        Number of the elements along a side of the square core, and thus along
        a quarter of the circle (see :func:`disk`).
    nz : int, optional
        Number of the layers of the elements along the height. By default,
        ``round(h * n / (2 * core * r))``, at least 1, that is, layers of about
        the size of the elements of the core.
    etype : str or Element, default "hexa8"
        Type of the elements, hexahedra.
    nr : int, optional
        Number of the elements from the core to the circle. By default, ``n //
        2``, at least 1.
    center : array_like, optional
        Centre of the lower base, ``(x, y, z)``. By default, ``(0, 0, 0)``.
    core : float, default 0.5
        Half of the side of the core, as a fraction of the radius, between 0
        and ``1 / sqrt(2)``.

    Returns
    -------
    Domain
        Mesh of ``(n**2 + 4 * n * nr) * nz`` cells, with the groups of nodes
        and of faces ``"outer"``, the side surface, and ``"back"`` and
        ``"front"``, the lower and the upper base.

    Raises
    ------
    ValueError
        If the elements are not hexahedra, the height is not positive or the
        centre is not of 3 coordinates. Also in the cases of :func:`disk`.

    See Also
    --------
    disk : Return the O-grid of the cross-section.

    Notes
    -----
    Tetrahedra are not made, since those of the blocks would not conform where
    the blocks meet. A cylinder of tetrahedra is meshed by gmsh
    (:mod:`fempy.mesh`).

    Examples
    --------
    A cylinder of hexa20 elements is made, of 8 layers:

    >>> import numpy as np
    >>> from fempy import shapes
    >>> d = shapes.cylinder(r=1.0, h=2.0, n=4, etype="hexa20")
    >>> d.nelem                    # 48 in a layer, 8 layers
    384
    >>> sorted(d.ngroups)
    ['back', 'front', 'outer']
    >>> bool(np.isclose(d.vol, 2 * np.pi, rtol=1e-4))
    True
    """
    center = _center(center, 3, "cylinder")
    if nz is None:
        nz = max(1, round(h / r * n / 2 / core))
    return _ogrid(r, n, nr, core, etype, center[:2],
                  center[2] + _axis(0.0, h, nz))


def join(*domains, tol=1e-8):
    """
    Return one mesh of several, with their coinciding nodes merged.

    Parameters
    ----------
    *domains : Domain
        Meshes, of one element type and of one dimension of the space, without
        a measure. With one mesh, its own coinciding nodes are merged.
    tol : float, default 1e-8
        Distance below which nodes coincide, as a fraction of the size of all
        the meshes. This size is the diagonal of the box that bounds them.

    Returns
    -------
    Domain
        Mesh of the elements of all the domains, in their order, and of their
        nodes, each of the merged ones once. The groups of one name are united.

    Raises
    ------
    ValueError
        In the following cases:

        - No domain is given.
        - The domains differ in the type of the elements (also in its
          quadrature, as quad4 and quad4r) or in the dimension of the space.
        - A domain is of faces or has a measure.
        - The nodes of one element are merged, or two elements are on the same
          nodes, such as of a mesh joined with itself.

    See Also
    --------
    grid : Return a structured mesh; its ``merge`` joins the nodes of a grid.

    Notes
    -----
    The nodes are merged, and the elements are not changed. The meshes must
    therefore conform where they meet, with the nodes of one at those of the
    other. At a hanging node, they are not connected, and their sides stay a
    boundary.

    The nodes keep their order. Of the merged ones, the first gives its number
    and its coordinates. The groups of one name are united, also those of the
    sides of the shapes. A side that is inside the mesh may thus be in a group
    (see the examples). A measure is given to the joined mesh by
    :meth:`Domain.with_measure`.

    Examples
    --------
    Two squares are joined side by side:

    >>> import numpy as np
    >>> from fempy import shapes
    >>> a = shapes.rectangle(1.0, 1.0, nx=2)
    >>> b = shapes.rectangle(1.0, 1.0, nx=2, origin=(1.0, 0.0))
    >>> d = shapes.join(a, b)
    >>> d
    Domain(quad4, nelem=8, ndime=2)
    >>> a.nnode + b.nnode, d.nnode       # the 3 nodes at x = 1 merged
    (18, 15)
    >>> float(d.boundary.vol)            # the sides of the 2 x 1 rectangle
    6.0

    The group ``"left"`` holds the left side of ``b`` too, at ``x = 1``. A
    group of the left side of the whole is given by the coordinates:

    >>> np.unique(d.coors[d.ngroups["left"], 0]).tolist()
    [0.0, 1.0]
    >>> d = d.with_groups(ngroups={"wall": np.isclose(d.coors[:, 0], 0.0)})
    >>> d.ngroups["wall"].tolist()
    [0, 1, 2]
    """
    if not domains:
        raise ValueError("nothing to join")
    etype = domains[0].etype
    ndime = domains[0].ndime
    for d in domains:
        if d.etype is not etype or d.ndime != ndime:
            raise ValueError("domains must have the same element type "
                             "and space dimension")
        if d.pelem is not None:
            raise ValueError("domains of faces cannot be joined")
        if d._mkind is not None:
            raise ValueError(f"a domain with a measure ({d._mkind}) "
                             "cannot be joined: join the meshes, then "
                             "give it with with_measure")
    coors = np.concatenate([np.asarray(d.coors) for d in domains])
    offsets = np.cumsum([0] + [d.nnode for d in domains])
    eoffsets = np.cumsum([0] + [d.nelem for d in domains])

    # merge: connected components of the pairs of close nodes
    from scipy.sparse import coo_array
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    size = np.linalg.norm(coors.max(0) - coors.min(0)) if coors.size else 0
    pairs = cKDTree(coors).query_pairs(tol * size, output_type="ndarray")
    n = coors.shape[0]
    graph = coo_array((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])),
                      shape=(n, n))
    count, label = connected_components(graph, directed=False)
    first = np.zeros(count, int)
    first[label[::-1]] = np.arange(n)[::-1]  # first node of each component

    conec = np.concatenate([label[d.conec + o]
                            for d, o in zip(domains, offsets)])
    srt = np.sort(conec, axis=1)
    if np.any(srt[:, 1:] == srt[:, :-1]):
        raise ValueError("elements collapse: nodes of one element merged")
    if np.unique(srt, axis=0).shape[0] < srt.shape[0]:
        raise ValueError("elements coincide: two elements on the same "
                         "nodes")
    ngroups, egroups, fgroups = {}, {}, {}
    for d, o, eo in zip(domains, offsets, eoffsets):
        for name, ids in d.ngroups.items():
            ngroups.setdefault(name, []).append(label[ids + o])
        for name, ids in d.egroups.items():
            egroups.setdefault(name, []).append(ids + eo)
        for name, rows in d.fgroups.items():
            fgroups.setdefault(name, []).append(label[rows + o])
    ngroups = {k: np.unique(np.concatenate(v)) for k, v in ngroups.items()}
    egroups = {k: np.concatenate(v) for k, v in egroups.items()}
    fgroups = {k: _unique_rows(np.concatenate(v))
               for k, v in fgroups.items()}
    return Domain(coors[first], conec, etype, ngroups=ngroups,
                  egroups=egroups, fgroups=fgroups)


def _unique_rows(rows):
    """Rows with distinct node sets (first ones kept, order kept)."""
    if not rows.size:
        return rows
    _, i = np.unique(np.sort(rows, axis=1), axis=0, return_index=True)
    return rows[np.sort(i)]


def _center(center, n, shape):
    """The centre as an array of n coordinates, checked."""
    c = np.asarray(center, dtype=float)
    if c.shape != (n,):
        raise ValueError(f"the center of a {shape} must be {n} "
                         f"coordinates, not of the shape {c.shape}")
    return c


def _ogrid(r, n, nr, core, etype, center, z):
    """Disk O-grid (z None) or its extrusion along the grid lines z."""
    if not 0 < core < 1 / np.sqrt(2):
        raise ValueError("core must be in (0, 1/sqrt(2))")
    if nr is None:
        nr = max(1, n // 2)
    if isinstance(etype, str):
        etype = element(etype)
    if z is not None and etype.ncoors.min() >= 0:
        raise ValueError(f"cylinder of {etype.name}: only hexahedra")
    a = core * r
    s = _axis(-1.0, 2.0, n)                   # along the core side
    t = _axis(0.0, 1.0, nr)                   # from the core to the circle
    zs = [] if z is None else [z]
    names = [(None, None)] * 2 + [("back", "front")]

    def block(k):
        c, si = np.cos(k * np.pi / 2), np.sin(k * np.pi / 2)

        def m(x):
            t, s = x[:, 0:1], x[:, 1:2]
            q = s * np.pi / 4
            p = (1 - t) * np.c_[np.full_like(s, a), a * s] + \
                t * r * np.c_[np.cos(q), np.sin(q)]
            p = p @ np.array([[c, si], [-si, c]]) + center
            return np.c_[p, x[:, 2:]]
        return _grid([t, s] + zs, etype, m, [(None, "outer")] + names[1:])

    core_ = _grid([a * s, a * s] + zs, etype,
                  lambda x: np.c_[x[:, :2] + center, x[:, 2:]], names)
    return join(core_, *[block(k) for k in range(4)])


def _grid(axes, etype, map, names):
    """
    Grid mesh (see 'grid'); names[k] = (low, high) names of the sides of
    axis k (None: no group).
    """
    axes = [np.asarray(a, dtype=float) for a in axes]
    if not axes:
        raise ValueError("give grid lines x, (x, y) or (x, y, z)")
    for a in axes:
        if a.ndim != 1 or a.size < 2 or np.any(np.diff(a) <= 0):
            raise ValueError("grid lines must be increasing 1D arrays "
                             "of at least 2 coordinates")
    dim = len(axes)
    if etype is None:
        etype = ("line2", "quad4", "hexa8")[dim - 1]
    if isinstance(etype, str):
        etype = element(etype)
    if not isinstance(etype, Element):
        raise TypeError("etype must be an element name or an Element")
    if etype.ndime != dim:
        raise ValueError(f"{etype.name} elements on a {dim}D grid")

    # element nodes as integer offsets on a lattice p times finer than
    # the grid, relative to the lowest corner of a cell: (nsub, nnode, dim)
    local, p = _local(etype)
    ncell = [a.size - 1 for a in axes]
    shape = [n * p + 1 for n in ncell]
    cells = np.stack(np.meshgrid(*[np.arange(n) for n in ncell],
                                 indexing="ij"), -1).reshape(-1, 1, 1, dim)
    lattice = (cells * p + local).reshape(-1, etype.nnode, dim)
    conec = np.ravel_multi_index(tuple(np.moveaxis(lattice, -1, 0)), shape)

    # keep the nodes used by the elements (not e.g. centres for quad8)
    used, conec = np.unique(conec, return_inverse=True)
    conec = conec.reshape(-1, etype.nnode)
    index = np.unravel_index(used, shape)  # lattice index of the nodes
    coors = np.stack([_fine(a, p)[i] for a, i in zip(axes, index)], -1)
    if map is not None:
        coors = np.asarray(map(coors), dtype=float)
        if coors.ndim != 2 or coors.shape[0] != used.size:
            raise ValueError("map must return coordinates (N, ndime)")

    ngroups, fgroups = {}, {}
    faces = etype.faces
    for k, (i, last) in enumerate(zip(index, shape)):
        for name, at in zip(names[k], (0, last - 1)):
            if name is None:
                continue
            on = i == at
            ngroups[name] = np.flatnonzero(on)
            if faces is not None:
                rows = conec[:, faces]  # (nelem, nfaces, nbnode)
                fgroups[name] = rows[on[rows].all(-1)]
    return Domain(coors, conec, etype, ngroups=ngroups, fgroups=fgroups)


def _axis(x0, length, n):
    if int(n) != n or n < 1:
        raise ValueError("numbers of cells must be positive integers")
    return x0 + length * np.linspace(0.0, 1.0, int(n) + 1)


def _fine(a, p):
    """Grid lines a refined p times (straight between the lines)."""
    t = np.arange(p) / p
    return np.r_[(a[:-1, None] + np.diff(a)[:, None] * t).ravel(), a[-1]]


def _local(etype):
    """
    Element nodes as lattice offsets in a cell, (nsub, nnode, dim), and
    the lattice refinement p (nsub = 1 for cubes, dim! for simplices).
    """
    c = np.asarray(etype.ncoors, dtype=float)
    dim = c.shape[1]
    cube = c.min() < 0
    if cube:
        ref = (c[None] + 1) / 2
    else:
        # simplices with vertices on the cell corners 0, .., (1, .., 1):
        # each axis order gives one, oriented by its determinant
        ref = []
        for order in permutations(range(dim)):
            v = np.zeros((dim + 1, dim))
            for i, ax in enumerate(order):
                v[i + 1:, ax] = 1
            if np.linalg.det(v[1:] - v[0]) < 0:
                v[[1, 2]] = v[[2, 1]]
            ref.append(v[0] + c @ (v[1:] - v[0]))
        ref = np.stack(ref)
    for p in range(1, 7):
        lat = ref * p
        if np.allclose(lat, np.round(lat)):
            return np.round(lat).astype(int), p
    raise ValueError(f"cannot place {etype.name} nodes on a lattice")
