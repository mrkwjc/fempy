"""
Domains: meshes of finite elements, their parts and their geometry.

A :class:`Domain` is a mesh of elements of one type. It holds the
coordinates of the nodes, the connectivity of the elements, and named
groups of nodes, elements and faces. Fields, models and analyses are
built on it. Meshes are created in the following ways:

- Meshes of simple shapes are made by :mod:`fempy.shapes`.
- Meshes of gmsh and of other programs are read by
  :func:`fempy.io.read`.
- Any other mesh is given by its arrays, ``Domain(coors, conec,
  "tria3")``.

The parts of a domain are domains as well:

- ``d["steel"]``: the elements of a group (:meth:`Domain.subdomain`).
- :attr:`Domain.boundary`: the outer faces, whose elements have one
  dimension less, such as the segments around a plane mesh. A side of
  it is ``d.boundary["left"]``.
- :attr:`Domain.faces`: the faces of all the elements, including the
  interior ones.
- :meth:`Domain.linear`: the linear elements on the corner nodes of a
  quadratic mesh.

All the parts share the nodes of the domain that they come from, the
root. A node has the same number in each of them. A field on the nodes
is sized by the nodes of the root. Therefore, the displacement of a body
is also that of its boundary, without any transfer.

The geometry is computed when it is asked for, and most of it is given
as fields. It includes:

- the coordinates of the nodes, of the Gauss points and of the elements
  (:attr:`Domain.x`, :attr:`Domain.xg`, :attr:`Domain.xe`);
- the weights of the integration (:attr:`Domain.dv`);
- the volumes (:attr:`Domain.evol`, :attr:`Domain.vol`);
- the normals (:attr:`Domain.normal`).

A domain has a measure, which says how much of the body a point of the
mesh stands for. It is the thickness of a plate, the cross-section of a
bar, or the circle ``2 pi r`` of an axisymmetric body
(:meth:`Domain.with_measure`). All the parts of the domain have it, and
every integral over them includes it.

Domains are not changed in place. Instead, the methods return new ones,
such as :meth:`Domain.with_groups` and :meth:`Domain.move`. The call
``d.replace(coors=...)`` gives the same mesh with other coordinates.
Domains are pytrees (:class:`~fempy.pytree.Pytree`). The coordinates and
the values of the measure are traced by the transformations of JAX, so
that the solutions can be differentiated with respect to the shape. The
connectivity and the groups are static NumPy data.
"""

import functools
from types import MappingProxyType

import jax
import jax.numpy as jnp
import numpy as np

from fempy._jax import jindex
from fempy.elements import Element, element
from fempy.pytree import Pytree


# Geometry over all elements as one compiled program each (per element
# type, method and shapes): evaluated op by op, every operation compiles
# on its own for each new shape (~15 ms each: the first step of a model of
# several groups and boundaries spent seconds in them). The indices go
# behind an optimization barrier inside (jindex: not analysed as
# constants when called from an outer jit).
@jax.jit
def _gathered(x, ids):
    """x[ids] (the element nodes' coordinates)."""
    return x[jindex(ids)]


@functools.partial(jax.jit, static_argnums=0)
def _mapped(method, etype, coors, conec, *args):
    """etype.method over all elements (jax.vmap) at their nodes'
    coordinates coors[conec]."""
    return jax.vmap(getattr(etype, method))(coors[jindex(conec)], *args)


def _index(a):
    a = np.array(a, dtype=np.intp)
    a.setflags(write=False)
    return a


def _ids(n, value, what):
    """Sorted unique ids < n from a boolean mask, integer ids or a slice."""
    if isinstance(value, slice):
        return _index(np.arange(n)[value])
    value = np.asarray(value)
    if value.dtype == bool:
        if value.shape != (n,):
            raise IndexError(f"boolean {what} index must have shape ({n},)")
        return _index(np.flatnonzero(value))
    if value.size and not np.issubdtype(value.dtype, np.integer):
        raise IndexError(f"{what} index must be boolean or integer")
    value = np.unique(value.astype(np.intp).ravel())
    if value.size and (value[0] < 0 or value[-1] >= n):
        raise IndexError(f"{what} index out of range [0, {n})")
    return _index(value)


def _row_ids(rows):
    """Ids of rows as unordered node sets: equal sets get equal ids."""
    rows = np.sort(rows, axis=1)
    _, inverse, counts = np.unique(rows, axis=0, return_inverse=True,
                                   return_counts=True)
    return inverse.ravel(), counts


def _rows(n, value, what):
    """Rows of node ids < n (read-only), (m, width); 1D input is one row."""
    value = np.asarray(value)
    if value.size and not np.issubdtype(value.dtype, np.integer):
        raise IndexError(f"{what} rows must be integer node ids")
    value = value.astype(np.intp)
    value = value.reshape(1, -1) if value.ndim == 1 else value
    if value.ndim != 2:
        raise IndexError(f"{what} rows must have shape (m, width)")
    if value.size and (value.min() < 0 or value.max() >= n):
        raise IndexError(f"{what} rows refer to nodes out of range [0, {n})")
    return _index(value)


def _in_rows(conec, rows):
    """Mask of the rows of 'conec' whose node sets are rows of 'rows'."""
    if len(conec) == 0 or len(rows) == 0 or conec.shape[1] != rows.shape[1]:
        return np.zeros(len(conec), dtype=bool)
    ids, _ = _row_ids(np.concatenate([conec, rows]))
    return np.isin(ids[:len(conec)], ids[len(conec):])


def _axes(sort, ndime):
    """Axis numbers of 'sort': a string of x, y, z, an axis number or a
    sequence of them; different ones, of a space of ndime dimensions."""
    if isinstance(sort, str):
        axes = ["xyz".find(c) for c in sort]
    else:
        axes = np.asarray(sort)
        if axes.ndim > 1 or not np.issubdtype(axes.dtype, np.integer):
            axes = []
        axes = np.atleast_1d(axes).tolist()
    if not axes or len(set(axes)) < len(axes) or \
            not all(0 <= i < ndime for i in axes):
        raise ValueError(f"ngroup: sort={sort!r}: different axes of "
                         f"{'xyz'[:ndime]!r}, e.g. 'x', or their numbers")
    return axes


def _levels(x, tol):
    """Numbers of the distinct values of x in increasing order, values
    next to each other closer than tol being the same."""
    order = np.argsort(x)
    levels = np.zeros(len(x), dtype=np.intp)
    levels[order[1:]] = np.cumsum(np.diff(x[order]) > tol)
    return levels


_LINEAR = {"line3": "line2", "tria6": "tria3", "quad8": "quad4",
           "quad9": "quad4", "tetr10": "tetr4", "hexa20": "hexa8",
           "hexa27": "hexa8"}


class _Topology:
    """
    Integer data of a domain (NumPy, read-only); hashed by identity so it
    can be static pytree data. Faces and boundary are built lazily.

        nnode   - number of nodes of the root (rows of 'coors')
        conec   - connectivity, (nelem, nenod)
        ngroups - node groups: name -> node ids (shared by related domains)
        egroups - element groups: name -> element ids of this domain
        fgroups - face groups: name -> node rows, (m, width), whose node
                  sets define faces (shared by related domains); faces()
                  turns them into element groups of the faces
        pelem   - for faces: parent element of each face, else None
        pconec  - for faces: connectivity of the parent elements
        pface   - for faces: local face number in the parent element
    """

    def __init__(self, nnode, conec, ngroups, egroups, fgroups,
                 pelem=None, pconec=None, pface=None):
        self.nnode = nnode
        self.conec = conec
        self.ngroups = MappingProxyType(ngroups)
        self.egroups = MappingProxyType(egroups)
        self.fgroups = MappingProxyType(fgroups)
        self.pelem = pelem
        self.pconec = pconec
        self.pface = pface
        self._faces = self._boundary = None
        self._pattern = None  # sparsity pattern (fempy.assembly)

    def subset(self, ids):
        """Topology of the elements 'ids' (sorted unique); cached: the same
        object for the same ids (static pytree data compared by identity:
        a model built again on the same domain, e.g. with element groups,
        keeps its structure and its compiled functions)."""
        ids = np.asarray(ids)
        key = (ids.dtype.str, ids.tobytes())
        cache = self.__dict__.setdefault("_subsets", {})
        hit = cache.get(key)
        if hit is None:
            hit = cache[key] = self._subset(ids)
        return hit

    def _subset(self, ids):
        egroups = {}
        pos = np.full(len(self.conec), -1, dtype=np.intp)
        pos[ids] = np.arange(len(ids))
        for k, v in self.egroups.items():
            p = pos[v]
            egroups[k] = _index(p[p >= 0])
        parent = ()
        if self.pelem is not None:
            parent = (_index(self.pelem[ids]), _index(self.pconec[ids]),
                      _index(self.pface[ids]))
        return _Topology(self.nnode, _index(self.conec[ids]), self.ngroups,
                         egroups, self.fgroups, *parent)

    def with_groups(self, ngroups, egroups, fgroups):
        ng = dict(self.ngroups)
        ng.update({k: _ids(self.nnode, v, "node")
                   for k, v in ngroups.items()})
        eg = dict(self.egroups)
        eg.update({k: _ids(len(self.conec), v, "element")
                   for k, v in egroups.items()})
        fg = dict(self.fgroups)
        fg.update({k: _rows(self.nnode, v, "face")
                   for k, v in fgroups.items()})
        return _Topology(self.nnode, self.conec, ng, eg, fg,
                         self.pelem, self.pconec, self.pface)

    def faces(self, etype):
        """Topology of all element faces: nfaces faces per element (cached)."""
        if self._faces is None:
            conec, nf = self.conec, etype.nfaces
            nelem = len(conec)
            pelem = np.repeat(np.arange(nelem), nf)
            pface = np.tile(np.arange(nf), nelem)
            faces = np.asarray(etype.faces)
            fconec = conec[:, faces].reshape(nelem * nf, faces.shape[1])
            # faces inherit element groups: faces of the group's elements
            egroups = {k: _index(np.flatnonzero(np.isin(pelem, v)))
                       for k, v in self.egroups.items()}
            # face groups of this face width: faces with the same node sets
            # (both copies of an interior face); they take precedence
            egroups.update({k: _index(np.flatnonzero(_in_rows(fconec, v)))
                            for k, v in self.fgroups.items()
                            if v.shape[1] == fconec.shape[1]})
            self._faces = _Topology(self.nnode, _index(fconec), self.ngroups,
                                    egroups, self.fgroups, _index(pelem),
                                    _index(conec[pelem]), _index(pface))
        return self._faces

    def boundary(self, etype):
        """Topology of the faces of one element only (cached)."""
        if self._boundary is None:
            faces = self.faces(etype)
            ids, counts = _row_ids(faces.conec)
            self._boundary = faces.subset(np.flatnonzero(counts[ids] == 1))
        return self._boundary


class Domain(Pytree):
    """
    Mesh of elements of one type.

    Parameters
    ----------
    coors : array_like
        Coordinates of the nodes, ``(nnode, ndime)``, in one, two or three
        dimensions. There may be nodes that no element uses.
    conec : array_like of int
        Connectivity, ``(nelem, nenod)``. These are the numbers of the nodes
        of each element, from 0, in the order of gmsh.
    etype : str or Element
        Type of the elements. It is given by its name, such as "tria3",
        "quad8", "hexa8" or "quad4r" (with reduced integration). Otherwise,
        it is an element of :func:`fempy.elements.element`, such as one with
        another quadrature.
    ngroups : dict, optional
        Groups of nodes, by name. Each group is given by the numbers of the
        nodes, or by a boolean mask over all of them.
    egroups : dict, optional
        Groups of elements, by name. Each group is given by the numbers of
        the elements, or by a boolean mask.
    fgroups : dict, optional
        Groups of faces, by name. Each group is given by the nodes of each
        face, ``(m, width)``, in any order, such as the segments of a side in
        a mesh file. They are the element groups of :attr:`boundary` and of
        :attr:`faces`, where the number of the nodes of a face is ``width``.
    thickness, area, axisymmetric : optional
        Measure of the body (see :meth:`with_measure`).

    Attributes
    ----------
    coors : array
        Coordinates of the nodes, ``(nnode, ndime)``.
    etype : Element
        Type of the elements.
    petype : Element or None
        Type of the elements that the faces belong to, for faces and
        boundaries.

    Raises
    ------
    ValueError
        If the shapes of the arrays do not fit the type of the elements, if
        the connectivity refers to nodes that do not exist, or if the
        determinant of the Jacobian of an element is not positive. In the
        last case, its nodes are in the opposite order, or it is distorted
        too much.
    TypeError
        If ``etype`` is neither a name nor an Element.
    IndexError
        If a group refers to nodes or elements that do not exist.

    See Also
    --------
    fempy.shapes : Meshes of simple shapes.
    fempy.io.read : Meshes from files.

    Notes
    -----
    The elements may have fewer dimensions than the space. They may be
    curves in two and three dimensions, surfaces in three, and points. The
    sign of the Jacobian is then not checked, and the determinants and the
    inverses are the generalized ones.

    The coordinates are checked when a domain is made, also under
    :func:`jax.grad`. They are not checked under :func:`jax.jit`, where
    their values are not known.

    A domain that is made anew is another mesh for the compiled functions
    that take it, so they are compiled again. Therefore, a mesh of which
    only the coordinates change, such as in the optimization of a shape, is
    rather given the new coordinates. This is done by ``d.replace(coors=...)``
    or by :meth:`move`, which do not check them.

    Examples
    --------
    A rectangle of two triangles is created with a group of nodes and a group
    of elements:

    >>> from fempy import Domain
    >>> coors = [[0, 0], [2, 0], [2, 1], [0, 1]]
    >>> d = Domain(coors, [[0, 1, 2], [0, 2, 3]], "tria3",
    ...            ngroups={"left": [0, 3]}, egroups={"lower": [0]})
    >>> d
    Domain(tria3, nelem=2, ndime=2)
    >>> float(d.vol), float(d["lower"].vol), float(d.boundary["left"].vol)
    (2.0, 1.0, 1.0)

    The derivative of the area with respect to a stretch along x is:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> def area(a):
    ...     return d.replace(coors=d.coors * jnp.array([a, 1.0])).vol
    >>> float(jax.grad(area)(1.0))
    2.0
    """

    _static = ("_topo", "_mkind", "_mform")
    _measure = None             # (class defaults: domains made without)
    _mkind = None
    _mform = None               # "element": one value per element

    def __init__(self, coors, conec, etype, ngroups=None, egroups=None,
                 fgroups=None, thickness=None, area=None,
                 axisymmetric=False):
        if isinstance(etype, str):
            etype = element(etype)
        if not isinstance(etype, Element):
            raise TypeError("etype must be an element name or an Element")
        coors = jnp.asarray(coors, dtype=float)
        if coors.ndim != 2 or not 1 <= coors.shape[1] <= 3:
            raise ValueError("coors must have shape (nnode, ndime), "
                             "ndime = 1, 2 or 3")
        conec = np.asarray(conec)
        if conec.size and not np.issubdtype(conec.dtype, np.integer):
            raise ValueError("conec must be an integer array")
        conec = _index(conec.reshape(-1, etype.nnode) if conec.size == 0
                       else conec)
        if conec.ndim != 2 or conec.shape[1] != etype.nnode:
            raise ValueError(f"conec must have shape (nelem, {etype.nnode}) "
                             f"for {etype.name}")
        nnode = coors.shape[0]
        if conec.size and (conec.min() < 0 or conec.max() >= nnode):
            raise ValueError("conec refers to nodes not in coors")
        if etype.ndime > coors.shape[1]:
            raise ValueError(f"{etype.ndime}D elements in {coors.shape[1]}D")
        self.coors = coors
        self.etype = etype
        self.petype = None
        self._topo = _Topology(nnode, conec, {}, {}, {}).with_groups(
            ngroups or {}, egroups or {}, fgroups or {})
        self._measure, self._mkind, self._mform = self._measure_of(
            thickness, area, axisymmetric)
        if self.nedim == self.ndime and conec.size:
            # (under jax.grad the values; under jax.jit not known)
            det = _mapped("det", etype, jax.lax.stop_gradient(coors), conec)
            if not isinstance(det, jax.core.Tracer) and \
                    not np.all(np.asarray(det) > 0):
                raise ValueError("determinant of Jacobian <= 0")

    @classmethod
    def _make(cls, coors, etype, petype, topo, measure=None, mkind=None,
              mform=None):
        d = object.__new__(cls)
        d.coors, d.etype, d.petype, d._topo = coors, etype, petype, topo
        d._measure, d._mkind, d._mform = measure, mkind, mform
        return d

    def _derived(self, etype, petype, topo, ids=None):
        """A domain on this one's nodes with its measure (subdomains,
        faces, boundary, linear); 'ids': the elements of this domain its
        elements are (or lie on: faces), for values per element (None:
        the same elements)."""
        m = self._measure
        if self._mform == "element" and ids is not None:
            m = m[jindex(ids)]
        return Domain._make(self.coors, etype, petype, topo, m,
                            self._mkind, self._mform)

    def __repr__(self):
        m = "" if self._mkind is None else f", {self._mkind}"
        m += " per element" if self._mform == "element" else ""
        return (f"Domain({self.etype._label}, nelem={self.nelem}, "
                f"ndime={self.ndime}{m})")

    # ### The measure
    def with_measure(self, thickness=None, area=None, axisymmetric=False):
        r"""
        Return the domain with another measure.

        The measure :math:`\chi` relates the volume of the body to the mesh,
        :math:`dV = \chi \, d\Omega`, where :math:`d\Omega` is the element of
        the mesh. At most one of the arguments is given, and it replaces the
        measure that the domain has. Without any, :math:`\chi = 1`, and the
        integrals are per unit of thickness, or of area.

        Parameters
        ----------
        thickness : float, array_like, nField, eField or dict, optional
            Thickness of a plane body or of a surface in three dimensions. It
            is one of:

            - A number.
            - Values at the nodes, ``(nnode,)`` or an nField, interpolated in
              the elements, such as for a tapered plate.
            - Values per element, for parts of different thickness. They are
              an eField, or a dict from the groups of elements to numbers,
              where each element is in one of the groups.
        area : float, array_like, nField, eField or dict, optional
            Cross-section of bars, that is, of one-dimensional elements, in the
            same forms.
        axisymmetric : bool, default False
            Whether the body is axisymmetric. The coordinates are ``(r, z)``,
            with ``r = x >= 0`` and the axis at ``x = 0``. The measure is then
            :math:`\chi = 2 \pi r`, the full circle.

        Returns
        -------
        Domain
            Domain with the given measure.

        Raises
        ------
        ValueError
            If more than one measure is given, if it does not fit the
            dimensions of the elements, if a value is not positive, if the
            groups of a dict overlap or leave out an element, or if an element
            of an axisymmetric body has a node at ``r < 0``.
        TypeError
            If a field is neither an nField nor an eField.

        Notes
        -----
        The subdomains, the faces and the boundary of the domain have its
        measure. For values per element, they take those of their elements,
        and a face takes that of its element. Every integral over them includes
        the measure. This holds for the volumes, :meth:`Field.integrate`, the
        energies, the weak forms and the loads. Thus, a traction on the edge of
        a plate is per unit of area, and a load on a domain of points is per
        unit of thickness. Both are multiplied by the thickness.

        The values are traced by JAX, for derivatives with respect to a
        thickness. The kind of the measure, and whether it is given per
        element, are static.

        Examples
        --------
        The volume of a web with a flange is:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=5)
        >>> d = d.with_groups(egroups={"web": range(5),
        ...                            "flange": range(5, 10)})
        >>> plate = d.with_measure(thickness={"web": 0.01, "flange": 0.03})
        >>> plate
        Domain(quad4, nelem=10, ndime=2, thickness per element)
        >>> round(float(plate.vol), 6)
        0.02

        The volume of a solid cylinder with the radius 1 and the height 2, and
        the area of its side, are:

        >>> import numpy as np
        >>> d = shapes.rectangle(1.0, 2.0).with_measure(axisymmetric=True)
        >>> bool(np.isclose(d.vol, 2 * np.pi))
        True
        >>> bool(np.isclose(d.boundary["right"].vol, 4 * np.pi))
        True
        """
        d = self.replace()
        d._measure, d._mkind, d._mform = self._measure_of(
            thickness, area, axisymmetric)
        return d

    def _measure_of(self, thickness, area, axisymmetric):
        """(values, kind, form) of with_measure's arguments, checked."""
        given = [(k, v) for k, v in (("thickness", thickness),
                                     ("area", area)) if v is not None]
        if axisymmetric:
            if given:
                raise ValueError(f"Domain: axisymmetric or {given[0][0]}, "
                                 "not both (the measure is 2 pi r)")
            if self.ndime != 2:
                raise ValueError("Domain: axisymmetric needs a 2D domain "
                                 "(r, z)")
            self._check_radii()
            return None, "axisymmetric", None
        if not given:
            return None, None, None
        if len(given) > 1:
            raise ValueError("Domain: thickness or area, not both")
        kind, v = given[0]
        if kind == "thickness" and not (self.ndime == 2 or self.nedim == 2):
            raise ValueError(f"Domain: a thickness is of plane bodies (2D) "
                             f"and surfaces in 3D, not of {self.nedim}D "
                             f"elements in {self.ndime}D")
        if kind == "area" and self.nedim > 1:
            raise ValueError(f"Domain: an area is of bars (1D elements), "
                             f"not of {self.nedim}D ones")
        from fempy.fields import Field, eField, nField
        form = None
        if isinstance(v, dict):
            v, form = self._per_group(kind, v), "element"
        elif isinstance(v, Field):
            if not isinstance(v, (nField, eField)):
                raise TypeError(f"Domain: {kind}: a number, node values "
                                f"(nField) or values per element "
                                f"(eField), got {type(v).__name__}")
            if v.vshape:
                raise ValueError(f"Domain: {kind}: a scalar field, got "
                                 f"values of shape {v.vshape}")
            if isinstance(v, eField):
                if v.domain.nelem != self.nelem:
                    raise ValueError(f"Domain: {kind}: an eField of "
                                     f"{v.domain.nelem} elements on a "
                                     f"domain of {self.nelem}")
                form = "element"
            v = v.data
        v = jnp.asarray(v, dtype=float)
        if form is None and v.shape not in ((), (self.nnode,)):
            raise ValueError(f"Domain: {kind} of shape {v.shape}: a number, "
                             f"node values ({self.nnode},) or values per "
                             f"element (an eField or a dict element group "
                             f"-> number)")
        if not isinstance(v, jax.core.Tracer):
            a = np.asarray(v)
            if a.ndim and form is None:
                a = a[self.nodes]
            if not np.all(a > 0):
                raise ValueError(f"Domain: {kind} must be > 0")
        return v, kind, form

    def _check_radii(self):
        """An error for nodes of the elements at r < 0, up to round-off
        (as for the axis of a Model); under jax.grad of the values of
        the coordinates, under jax.jit not checked (not known)."""
        x = jax.lax.stop_gradient(self.coors)
        if isinstance(x, jax.core.Tracer) or not self.nelem:
            return
        x = np.asarray(x)[self.nodes]
        i = np.argmin(x[:, 0])
        if x[i, 0] < -1e-12 * np.abs(x).max():
            raise ValueError(f"Domain: axisymmetric: the axis is x = 0 and "
                             f"r = x >= 0; node {self.nodes[i]} has x = "
                             f"{x[i, 0]:g}")

    def _per_group(self, kind, values):
        """Values per element of a dict element group -> number (each
        element in exactly one group)."""
        if not values:
            raise ValueError(f"Domain: {kind}: an empty dict")
        owner = np.full(self.nelem, -1, dtype=np.intp)
        for i, key in enumerate(values):
            ids = self.egroup(key)
            if np.any(owner[ids] >= 0):
                j = owner[ids][owner[ids] >= 0][0]
                raise ValueError(f"Domain: {kind}: element groups "
                                 f"{list(values)[j]!r} and {key!r} overlap")
            owner[ids] = i
        if np.any(owner < 0):
            raise ValueError(f"Domain: {kind}: {np.sum(owner < 0)} elements "
                             f"in none of the groups {list(values)}, e.g. "
                             f"element {np.flatnonzero(owner < 0)[0]}")
        vals = []
        for key, x in values.items():
            x = jnp.asarray(x, dtype=float)
            if x.shape != ():
                raise ValueError(f"Domain: {kind} of group {key!r}: a "
                                 f"number, got shape {x.shape}")
            vals.append(x)
        return jnp.stack(vals)[jindex(owner)]

    def _with_measure_of(self, other):
        """This domain with the measure of 'other' (a domain on the same
        nodes: the body it is a part of). Values per element: those of
        the elements of 'other' this domain's elements are (subdomains)
        or lie on (faces: their parent elements; else the elements
        holding all their nodes, which must agree: a point at a step of
        the thickness is an error)."""
        if self._mkind == other._mkind and self._mform == other._mform \
                and self._measure is other._measure:
            return self
        m = other._measure
        if m is not None and m.ndim and other.nnode != self.nnode:
            raise ValueError("Domain: node values of the measure of a "
                             "domain on other nodes")
        if other._mform == "element":
            ids, ptr, cand = self._elements_in(other)
            if ids is not None:
                if ptr is not None and not isinstance(m, jax.core.Tracer):
                    a = np.asarray(m)
                    first = np.repeat(a[ids], np.diff(ptr))
                    bad = np.flatnonzero(a[cand] != first)
                    if bad.size:
                        e = np.searchsorted(ptr, bad[0], side="right") - 1
                        raise ValueError(
                            f"Domain: element {e} lies on elements of "
                            f"different {other._mkind} ({first[bad[0]]:g}, "
                            f"{a[cand[bad[0]]]:g}): its {other._mkind} is "
                            f"ambiguous (a point or an interior face at a "
                            f"step; loads on faces: on the boundary)")
                m = m[jindex(ids)]
        return self.replace(_measure=m, _mkind=other._mkind,
                            _mform=other._mform)

    def _elements_in(self, other):
        """(ids, ptr, cand): the elements of 'other' this domain's
        elements are or lie on, one each (None: the same elements); with
        several (ptr, cand: CSR of all of them per element, else None).
        Cached on the topology."""
        if self._topo is other._topo:
            return None, None, None
        cache = self._topo.__dict__.setdefault("_elements_in", {})
        hit = cache.get(id(other._topo))
        if hit is not None and hit[0] is other._topo:
            return hit[1]
        topo, oc = self._topo, np.asarray(other.conec)
        if topo.pelem is not None and len(topo.pelem) and \
                topo.pelem.max() < len(oc) and \
                np.array_equal(topo.pconec, oc[topo.pelem]):
            res = np.asarray(topo.pelem), None, None    # faces: the parent
        else:
            res = self._containing(oc)
        cache[id(other._topo)] = (other._topo, res)
        return res

    def _containing(self, oc):
        """_elements_in by the nodes: the elements of the connectivity
        'oc' holding all nodes of each of this domain's elements."""
        import scipy.sparse as sp
        c = np.asarray(self.conec)
        n = self.nnode

        def incidence(conec):
            rows = np.repeat(np.arange(len(conec)), conec.shape[1])
            a = sp.csr_matrix((np.ones(conec.size), (rows, conec.ravel())),
                              shape=(len(conec), n))
            a.sum_duplicates()
            a.data[:] = 1.0
            return a
        a, b = incidence(c), incidence(oc)
        hits = (a @ b.T).tocsr()
        need = np.asarray(a.sum(1)).ravel()
        hits.data = (hits.data == np.repeat(need, np.diff(hits.indptr)))
        hits.eliminate_zeros()
        hits.sort_indices()
        count = np.diff(hits.indptr)
        if np.any(count == 0):
            e = np.flatnonzero(count == 0)[0]
            raise ValueError(f"Domain: element {e} lies on no element of the "
                             f"body: its measure per element is unknown")
        ids = hits.indices[hits.indptr[:-1]]
        if np.all(count == 1):
            return ids, None, None
        return ids, hits.indptr, hits.indices

    def _same_measure(self, other):
        """The same measure as 'other': the same kind and values (traced
        values: the same shapes, not checked further)."""
        if self._mkind != other._mkind or self._mform != other._mform:
            return False
        a, b = self._measure, other._measure
        if a is b:
            return True
        if a is None or b is None or a.shape != b.shape:
            return False
        if isinstance(a, jax.core.Tracer) or isinstance(b, jax.core.Tracer):
            return True
        return bool(np.all(np.asarray(a) == np.asarray(b)))

    @property
    def axisymmetric(self):
        """Whether the body is axisymmetric, with the measure ``2 pi r``."""
        return self._mkind == "axisymmetric"

    @property
    def thickness(self):
        """Thickness of a plane body or of a surface.

        It is an array of one number, of the values at the nodes, or of the
        values per element (see :meth:`with_measure`). None if it is not given.
        """
        return self._measure if self._mkind == "thickness" else None

    @property
    def area(self):
        """Cross-section of bars, in the forms of :attr:`thickness`, None if
        it is not given."""
        return self._measure if self._mkind == "area" else None

    @property
    def _gmeasure(self):
        """The measure at the Gauss points, (nelem, ngauss); None: 1."""
        if self._mkind == "axisymmetric":
            return (2 * jnp.pi) * self._gcoors[..., 0]
        m = self._measure
        if m is None:
            return None
        if m.ndim == 0:
            return jnp.broadcast_to(m, (self.nelem, self.ngauss))
        if self._mform == "element":
            return jnp.broadcast_to(m[:, None], (self.nelem, self.ngauss))
        return _mapped("interp", self.etype, m[:, None],
                       self._topo.conec)[..., 0]

    @property
    def measure(self):
        """Measure at the Gauss points, as a gField.

        It is the thickness, the area or ``2 pi r``, and 1 if none is given.
        The weights :attr:`dv` include it. It is meant for kernels of elements
        that integrate by themselves.
        """
        from fempy.fields import gField
        m = self._gmeasure
        if m is None:
            m = jnp.ones((self.nelem, self.ngauss))
        return gField._make(self, m)

    # ### Topology
    @property
    def conec(self):
        """Connectivity, ``(nelem, nenod)``, with the node numbers of the root.

        It is a read-only NumPy array, with its values at hand also inside of
        compiled functions. There, the arrays of JAX are indexed with
        :attr:`jconec`.
        """
        return self._topo.conec

    @property
    def jconec(self):
        """Connectivity for indexing arrays of JAX, such as
        ``u.data[d.jconec]``.

        Inside of compiled functions, it is hidden from the compiler. The
        compiler would otherwise analyse :attr:`conec` as a constant, in a
        time that grows with the size of the mesh.
        """
        return jindex(self._topo.conec)

    @property
    def ngroups(self):
        """Groups of nodes, a read-only mapping of the names to the node
        numbers.

        The parts of a domain have the groups of the root, including the nodes
        that they do not use.
        """
        return self._topo.ngroups

    @property
    def egroups(self):
        """Groups of elements, a read-only mapping of the names to the element
        numbers.

        In a subdomain, they are those of its elements, with its own numbers.
        The faces and the boundary have, under the name of a group of
        elements, the faces of these elements. They also have the groups of
        faces (:attr:`fgroups`), which come first if a name is in both.
        """
        return self._topo.egroups

    @property
    def fgroups(self):
        """Groups of faces, a read-only mapping of the names to the nodes of
        each face, ``(m, width)``."""
        return self._topo.fgroups

    @property
    def pelem(self):
        """Number of the element that each face belongs to, for faces and
        boundaries. None for other domains."""
        return self._topo.pelem

    @property
    def pface(self):
        """Number of each face in its element, for faces and boundaries. None
        for other domains."""
        return self._topo.pface

    @property
    def nodes(self):
        """Numbers of the nodes that the elements use, in increasing order.

        In a part of a domain, they are fewer than the nodes of the root,
        :attr:`nnode`.
        """
        topo = self._topo       # (kept there)
        hit = topo.__dict__.get("_nodes")
        if hit is None:
            hit = topo._nodes = _index(np.unique(self.conec))
        return hit

    @property
    def nnode(self):
        """Number of the nodes of the root, that is, the rows of ``coors``."""
        return self._topo.nnode

    @property
    def ndime(self):
        """Number of the dimensions of the space."""
        return self.coors.shape[1]

    @property
    def nedim(self):
        """Number of the dimensions of the elements, such as 1 for the boundary
        of a plane mesh."""
        return self.etype.ndime

    @property
    def nelem(self):
        """Number of the elements."""
        return self.conec.shape[0]

    @property
    def nenod(self):
        """Number of the nodes of an element."""
        return self.etype.nnode

    @property
    def ngauss(self):
        """Number of the Gauss points of an element."""
        return self.etype.ngauss

    def with_groups(self, ngroups=None, egroups=None, fgroups=None):
        """
        Return the domain with more groups.

        Parameters
        ----------
        ngroups, egroups, fgroups : dict, optional
            Groups to add, in the forms of :class:`Domain`. A group with a name
            that the domain has is replaced.

        Returns
        -------
        Domain
            Domain with the groups added.

        Raises
        ------
        IndexError
            If a group refers to nodes or elements that do not exist.

        Examples
        --------
        The nodes on a line and the elements on one side of it are grouped by
        masks:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(4.0, 1.0, nx=4, ny=1)
        >>> d = d.with_groups(ngroups={"middle": d.x[:, 0] == 2.0},
        ...                   egroups={"right half": d.xe[:, 0] > 2.0})
        >>> d.ngroup("middle")
        array([4, 5])
        >>> d["right half"]
        Domain(quad4, nelem=2, ndime=2)
        """
        topo = self._topo.with_groups(ngroups or {}, egroups or {},
                                      fgroups or {})
        return self.replace(_topo=topo)

    def egroup(self, key):
        """
        Return the numbers of selected elements.

        Parameters
        ----------
        key : str, array_like, slice or None
            Selected elements. They are given as one of:

            - The name of a group of elements.
            - The name of a group of nodes, for the elements with all their
              nodes in it.
            - Element numbers.
            - A boolean mask.
            - A slice.
            - None (or ``...``) for all the elements.

        Returns
        -------
        ndarray of int
            Numbers in increasing order, each once. The array is read-only.

        Raises
        ------
        KeyError
            If there is no group of this name.
        IndexError
            If a number is out of range, including negative ones, or if a mask
            does not have the length :attr:`nelem`.

        See Also
        --------
        subdomain : The domain of the elements.

        Notes
        -----
        A group of nodes on a line selects no elements of a plane mesh, as none
        has all its nodes there. However, it selects the segments of its
        boundary.

        Examples
        --------
        The elements are selected by a group of nodes and by a mask:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(3.0, 1.0, nx=3, ny=1)
        >>> d = d.with_groups(ngroups={"half": d.x[:, 0] < 2.5})
        >>> d.egroup("half")
        array([0, 1])
        >>> d.egroup(d.xe[:, 0] > 1.0)
        array([1, 2])
        """
        if key is None or key is Ellipsis:
            return _index(np.arange(self.nelem))
        if isinstance(key, str):
            if key in self.egroups:
                return self.egroups[key]
            if key in self.ngroups:
                mask = np.zeros(self.nnode, dtype=bool)
                mask[self.ngroups[key]] = True
                return _index(np.flatnonzero(mask[self.conec].all(1)))
            raise KeyError(key)
        return _ids(self.nelem, key, "element")

    def ngroup(self, key, sort=None):
        """
        Return the numbers of selected nodes.

        Parameters
        ----------
        key : str, array_like, slice or None
            Selected nodes. They are given as one of:

            - The name of a group of nodes.
            - The name of a group of elements, for the nodes of these elements.
            - Node numbers.
            - A boolean mask over all the nodes.
            - A slice.
            - None (or ``...``) for the nodes that the elements use.
        sort : str, int or sequence of int, optional
            Axes by which the nodes are ordered. They are given as "x", "y",
            "z" or several of them, or as their numbers, from 0. For example,
            "xy" orders by x, and by y where x is the same. By default, the
            nodes are in the order of their numbers.

        Returns
        -------
        ndarray of int
            Numbers, each once. The array is read-only.

        Raises
        ------
        KeyError
            If there is no group of this name.
        IndexError
            If a number is out of range, including negative ones, or if a mask
            does not have the length :attr:`nnode`.
        ValueError
            If ``sort`` is not made of different axes of the space, or if the
            coordinates are traced by :func:`jax.jit`, so that their order is
            not known.

        Notes
        -----
        The name of a group of nodes gives all its nodes also in a part of the
        domain, including those that the part does not use.

        On all the axes of ``sort`` but the last, coordinates that differ by
        less than 1e-8 of the size of the domain are the same, as in
        :func:`shapes.join <fempy.shapes.join>`. The columns of nodes of a mesh
        generator are straight only up to the round-off. Without this
        tolerance, the round-off would decide the order in them. Nodes with the
        same coordinates are in the order of their numbers.

        The order is by the coordinates, not along a curve. Thus, the nodes of
        an arc or of a line with steps may be in another order than along it.

        Examples
        --------
        The nodes along the top of a plate are ordered from the left to the
        right, whatever their numbers, such as to plot the values there:

        >>> from fempy import Domain
        >>> d = Domain([[0, 0], [2, 0], [0, 1], [2, 1], [1, 0], [1, 1]],
        ...            [[0, 4, 5, 2], [4, 1, 3, 5]], "quad4",
        ...            ngroups={"top": [2, 3, 5]})
        >>> d.ngroup("top")
        array([2, 3, 5])
        >>> top = d.ngroup("top", sort="x")
        >>> top
        array([2, 5, 3])
        >>> print(d.x[top, 0])
        [0. 1. 2.]

        The nodes of a structured mesh are arranged as a table, with a row for
        each x, such as for a plot of contours:

        >>> d.ngroup(None, sort="xy").reshape(3, 2)
        array([[0, 2],
               [4, 5],
               [1, 3]])
        """
        if key is None or key is Ellipsis:
            ids = self.nodes
        elif isinstance(key, str):
            if key in self.ngroups:
                ids = self.ngroups[key]
            elif key in self.egroups:
                ids = _index(np.unique(self.conec[self.egroups[key]]))
            else:
                raise KeyError(key)
        else:
            ids = _ids(self.nnode, key, "node")
        return ids if sort is None else self._sorted(ids, sort)

    def _sorted(self, ids, sort):
        """Node ids ordered by the coordinates along the axes 'sort', the
        first one first. Along all but the last, coordinates closer than
        1e-8 of the size of the domain (as in shapes.join) are equal: a
        column of nodes of a mesh generator is straight up to round-off
        only, which would decide the order in it."""
        axes = _axes(sort, self.ndime)
        # (the order is piecewise constant: under jax.grad the values)
        x = jax.lax.stop_gradient(self.coors)
        if isinstance(x, jax.core.Tracer):
            raise ValueError("ngroup: sort needs the values of the node "
                             "coordinates, which are traced here (by "
                             "jax.jit or jax.vmap): order the nodes "
                             "outside")
        x = np.asarray(x)
        used = x[self.nodes]
        size = np.linalg.norm(np.ptp(used, axis=0)) if len(used) else 0.0
        x = x[ids]
        keys = [_levels(x[:, i], 1e-8 * size) for i in axes[:-1]]
        keys.append(x[:, axes[-1]])
        return _index(ids[np.lexsort(keys[::-1])])

    def find(self, rows):
        """
        Return the numbers of the elements of given nodes.

        It serves to find the elements of a boundary that are listed in a mesh
        file by their nodes.

        Parameters
        ----------
        rows : array_like of int
            Nodes of each element, ``(m, nenod)``, in any order.

        Returns
        -------
        ndarray of int
            Number of the element of each row, ``(m,)``, in the order of the
            rows. For an interior face, which :attr:`faces` has twice, it is
            the first one.

        Raises
        ------
        KeyError
            If there is no element of these nodes.
        ValueError
            If the rows do not have ``nenod`` nodes.
        IndexError
            If a node does not exist.

        See Also
        --------
        Domain.with_groups : Groups of faces by their nodes.

        Examples
        --------
        Two segments of the boundary of a rectangle are found by their nodes:

        >>> from fempy import shapes
        >>> b = shapes.rectangle(2.0, 1.0, nx=2, ny=1).boundary
        >>> b.find([[5, 4], [0, 1]])
        array([4, 2])
        """
        rows = _rows(self.nnode, rows, "element")
        if rows.shape[1] != self.nenod:
            if rows.size:
                raise ValueError(f"find: rows of {rows.shape[1]} nodes, "
                                 f"{self.etype.name} elements have "
                                 f"{self.nenod}")
            rows = rows.reshape(0, self.nenod)
        ids, _ = _row_ids(np.concatenate([self.conec, rows]))
        mine, theirs = ids[:self.nelem], ids[self.nelem:]
        lookup = np.full(ids.max(initial=-1) + 1, -1, dtype=np.intp)
        lookup[mine[::-1]] = np.arange(self.nelem)[::-1]  # first match
        found = lookup[theirs]
        if np.any(found < 0):
            raise KeyError("some rows are not elements of the domain")
        return _index(found)

    def subdomain(self, key):
        """
        Return the domain of selected elements, also written ``d[key]``.

        Parameters
        ----------
        key : str, array_like, slice or None
            Selected elements, as in :meth:`egroup`.

        Returns
        -------
        Domain
            Domain on the same nodes, with the same measure.

        Raises
        ------
        KeyError
            If there is no group of this name.
        IndexError
            If a number or a mask is out of range.

        Notes
        -----
        The boundary of a subdomain, ``d["a"].boundary``, includes the faces
        where it meets the rest of the domain. The part of the boundary of the
        whole domain that belongs to the group is ``d.boundary["a"]``.

        Examples
        --------
        The boundary of a subdomain differs from the part of the boundary of
        the whole domain:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> d = d.with_groups(egroups={"a": [0]})
        >>> d["a"]
        Domain(quad4, nelem=1, ndime=2)
        >>> float(d["a"].boundary.vol), float(d.boundary["a"].vol)
        (4.0, 3.0)
        """
        ids = self.egroup(key)
        topo = self._topo.subset(ids)
        return self._derived(self.etype, self.petype, topo, ids)

    __getitem__ = subdomain

    @property
    def faces(self):
        """Faces of all the elements, as a domain.

        The faces are in the order of the elements. An interior face is there
        twice, once for each of its elements, with opposite normals
        (:attr:`pelem` has the elements). None for points.

        Examples
        --------
        The face between two elements is selected by a group of faces:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> d = d.with_groups(fgroups={"interface": [[2, 3]]})
        >>> f = d.faces["interface"]
        >>> f.pelem
        array([0, 1])
        >>> print(f.normal[:, 0])
        [[ 1.  0.]
         [-1.  0.]]
        """
        if self.etype.btype is None:
            return None
        topo = self._topo.faces(self.etype)
        return self._derived(self.etype.btype, self.etype, topo, topo.pelem)

    @property
    def boundary(self):
        """Boundary, as a domain of the faces that belong to one element only.

        Its sides are the groups of faces, such as ``d.boundary["left"]`` of a
        mesh of :mod:`fempy.shapes`. They are also the groups of nodes, for
        the faces with all their nodes in the group. The :attr:`normal` points
        outwards. None for points.

        Examples
        --------
        The force of a pressure of 3 on the right side of a plate is the
        integral of the normal times the pressure:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
        >>> right = d.boundary["right"]
        >>> right
        Domain(line2, nelem=2, ndime=2)
        >>> print((-3.0 * right.normal).integrate())
        [-3.  0.]
        """
        if self.etype.btype is None:
            return None
        topo = self._topo.boundary(self.etype)
        return self._derived(self.etype.btype, self.etype, topo, topo.pelem)

    # ### A lower order on the same nodes (Taylor-Hood fields)
    def linear(self):
        """
        Return the linear elements on the corner nodes of a quadratic mesh.

        It serves for a second field of a lower order, such as the pressure of
        the Taylor-Hood elements, with the displacement on the quadratic mesh.

        Returns
        -------
        Domain
            Domain of the linear elements: line2 of line3, tria3 of tria6,
            quad4 of quad8 and quad9, tetr4 of tetr10, and hexa8 of hexa20 and
            hexa27. It has the nodes, the groups and the measure of the
            quadratic domain, and the same Gauss points. Therefore, the fields
            of both domains are combined in one integral. Further calls return
            the same object.

        Raises
        ------
        ValueError
            If the elements are not quadratic, or if the domain consists of
            faces.

        See Also
        --------
        complete : The values at the nodes that are not used.

        Examples
        --------
        The linear domain of a quadratic mesh uses fewer nodes of the same
        root:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(1.0, 1.0, nx=2, etype="quad8")
        >>> p = d.linear()
        >>> p
        Domain(quad4 degree 5 bdegree 3, nelem=4, ndime=2)
        >>> len(d.nodes), len(p.nodes), p.nnode
        (21, 9, 21)
        """
        topo = self._topo
        hit = topo.__dict__.get("_linear")
        if hit is not None and hit[0] is self.coors and \
                hit[1] is self._measure and hit[2] == self._mkind:
            return hit[3]
        name = self.etype.name
        if name not in _LINEAR or self.pelem is not None:
            raise ValueError(f"linear(): a quadratic domain of "
                             f"{', '.join(sorted(_LINEAR))}, got {name}")
        et = element(_LINEAR[name], self.etype.degree, self.etype.bdegree)
        lt = topo.__dict__.get("_lower")    # one mesh for all coordinates
        if lt is None:
            nc = et.nnode
            bq = self.etype.btype.nnode if self.etype.btype else None
            bl = et.btype.nnode if et.btype else None
            fg = {k: (_index(v[:, :bl]) if v.shape[1] == bq else v)
                  for k, v in topo.fgroups.items()}
            lt = _Topology(topo.nnode, _index(topo.conec[:, :nc]),
                           {}, {}, {})
            lt = lt.with_groups(dict(topo.ngroups), dict(topo.egroups), fg)
            lt.higher = (topo, self.etype)  # (complete(): the midsides)
            topo._lower = lt
        d = self._derived(et, None, lt)
        if not any(isinstance(x, jax.core.Tracer)
                   for x in (self.coors, self._measure)):   # (else dead
            topo._linear = (self.coors, self._measure,      # after jit)
                            self._mkind, d)
        return d

    def with_quadrature(self, degree=None, bdegree=None):
        """
        Return the same mesh with another quadrature.

        The new domain has the nodes, the elements, the groups and the measure
        of this one. Its elements are of the same type with other degrees of
        the quadrature (see :func:`fempy.elements.element`), that is, the same
        shape functions at other Gauss points. For a domain of faces, such as a
        boundary, the degree is that of the faces. Their Gauss points and
        normals come from the elements that they belong to.

        Parameters
        ----------
        degree : int, optional
            Degree of the quadrature of the elements. Default is the present
            one.
        bdegree : int, optional
            Degree of the quadrature of their faces. Default is the present
            one. It is not given for a domain of faces.

        Returns
        -------
        Domain
            Domain with the quadrature, or this one if the degrees are its own.

        Raises
        ------
        ValueError
            If a degree is not a non-negative integer, or if ``bdegree`` is
            given for a domain of faces.

        Notes
        -----
        A model integrates its terms without derivatives, such as the mass, on
        such a domain. Its degree is :math:`2 p` for the elements of the order
        :math:`p` (see :mod:`fempy.elements`). The fields at the Gauss points
        of one domain are not those of the other.

        Examples
        --------
        Linear triangles get the rule of the degree 2, with three points:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(1.0, 1.0, nx=2, etype="tria3")
        >>> d2 = d.with_quadrature(2)
        >>> d2
        Domain(tria3 degree 2, nelem=8, ndime=2)
        >>> d.ngauss, d2.ngauss
        (1, 3)

        The integral of :math:`x^2` over the square, 1/3, is exact on the rule
        of the degree 2:

        >>> from fempy import gField
        >>> def x2(d):
        ...     x = d.xg[..., 0]
        ...     return round(float(gField(d, x ** 2).integrate()), 6)
        >>> x2(d), x2(d2)
        (0.319444, 0.333333)

        A side of the square gets faces with three points each:

        >>> top = d.boundary["top"].with_quadrature(4)
        >>> top, top.ngauss
        (Domain(line2 degree 4, nelem=2, ndime=2), 3)
        """
        e = self.etype
        if self.petype is None:
            et = element(e.name, e.degree if degree is None else degree,
                         e.bdegree if bdegree is None else bdegree)
            return self if et is e else self._derived(et, None, self._topo)
        if bdegree is not None:
            raise ValueError("with_quadrature: a domain of faces has one "
                             "degree, that of the faces (not bdegree)")
        pe = self.petype
        pe = element(pe.name, pe.degree, e.degree if degree is None
                     else degree)
        if pe.btype is e:
            return self
        return self._derived(pe.btype, pe, self._topo)

    def complete(self, u):
        """
        Complete a field of linear elements at the midside nodes.

        A solution on ``d.linear()`` has no values at the nodes that the linear
        elements do not use, where the field is zero. Here, they are
        interpolated from the corners, for results and files on the quadratic
        mesh.

        Parameters
        ----------
        u : nField
            Field on this domain.

        Returns
        -------
        nField
            Field with the values at all the nodes of the quadratic elements.
            On a domain that does not come from :meth:`linear`, it is ``u``
            itself.

        Examples
        --------
        A field of the x coordinate on the corner nodes is completed:

        >>> from fempy import nField, shapes
        >>> d = shapes.rectangle(1.0, 1.0, nx=1, etype="quad8")
        >>> low = d.linear()
        >>> p = nField(low, 0.0).at[low.nodes].set(low.x[low.nodes, 0])
        >>> print(p[:])
        [0. 0. 0. 0. 0. 1. 0. 1.]
        >>> print(low.complete(p)[:])
        [0.  0.  0.  0.5 0.5 1.  1.  1. ]
        """
        higher = getattr(self._topo, "higher", None)
        if higher is None:
            return u
        topo, et = higher
        nc = self.etype.nnode
        W = topo.__dict__.get("_complete")  # (nq, nc), kept: an eager
        if W is None:                       # vmap costs ms a call
            W = topo._complete = np.asarray(
                jax.vmap(self.etype)(jnp.asarray(et.ncoors)))
        a = np.asarray(u.data)
        corner = a[self.conec]                              # (e, nc, ...)
        full = np.einsum("qc,ec...->eq...", W, corner)
        out = a.copy()
        out[topo.conec[:, nc:]] = full[:, nc:]
        return u._new(jnp.asarray(out))

    def compatible(self, other):
        """
        Check whether the fields of two domains can be coupled.

        Parameters
        ----------
        other : Domain
            Other domain.

        Returns
        -------
        bool
            True if both are the same mesh, also with other coordinates or
            another measure, or if one is the :meth:`linear` of the other.
            Their Gauss points are then the same. A subdomain, and a mesh
            that is built again or given other groups, is a different mesh.

        Examples
        --------
        A quadratic mesh is compatible with its linear domain, and not with a
        mesh built again:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(etype="quad8")
        >>> d.compatible(d.linear()), d.compatible(shapes.rectangle())
        (True, False)
        """
        a, b = self._topo, other._topo
        return a is b or getattr(a, "higher", (None,))[0] is b or \
            getattr(b, "higher", (None,))[0] is a

    # ### Geometry
    # Raw arrays (private, used by fields and assembly) and their public
    # forms as fields (no copies; fields are imported in the methods,
    # since fempy.fields builds on Domain)
    @property
    def _ecoors(self):
        """Coordinates of element nodes, (nelem, nenod, ndime)."""
        return _gathered(self.coors, self._topo.conec)

    @property
    def x(self):
        """Coordinates of the nodes, an nField of vectors."""
        from fempy.fields import nField
        return nField._make(self, self.coors)

    @property
    def xg(self):
        """Coordinates of the Gauss points, a gField of vectors."""
        from fempy.fields import gField
        return gField._make(self, self._gcoors)

    @property
    def xe(self):
        """Centroids of the elements, an eField of vectors.

        They are weighted by the volume, with the measure. Therefore, in an
        axisymmetric body they lie farther from the axis than the centres of
        the elements of the mesh.
        """
        return self.xg.onelems

    @property
    def centroid(self):
        """Centroid of the mesh, ``(ndime,)``.

        It is the centroid of the area of a plane section, or of the length of
        a curve, without the measure.
        """
        w = self._gvol0
        return jnp.einsum("eg,egi->i", w, self._gcoors) / w.sum()

    def preview(self, fields=None, times=None):
        """
        Show the domain and fields in the window of gmsh.

        It needs gmsh with its graphical interface.

        Parameters
        ----------
        fields : dict, optional
            Fields to show, by name. Each is a field, or a list of fields for a
            series of steps.
        times : dict, optional
            Times of the steps, by the name of the field. Default is 0, 1, ...

        See Also
        --------
        fempy.io.write : The domain and fields in a file.
        """
        from fempy.mesh import preview
        preview(self, fields, times)

    def move(self, u):
        """
        Return the domain with its nodes moved, such as the deformed body.

        Parameters
        ----------
        u : nField or array_like
            Displacements of the nodes, ``(nnode, ndime)``.

        Returns
        -------
        Domain
            Domain with the coordinates ``coors + u``, and with the same
            elements, groups and measure.

        Raises
        ------
        ValueError
            If the displacements do not have the shape of ``coors``.
        TypeError
            If ``u`` is a field, but not an nField.

        Notes
        -----
        The moved elements are not checked. If one is turned inside out, its
        volume is negative.

        Examples
        --------
        A rectangle is stretched by 10% in both directions:

        >>> from fempy import nField, shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> stretched = d.move(nField(d, 0.1 * d.x[:]))
        >>> round(float(stretched.vol), 6), float(d.vol)
        (2.42, 2.0)
        """
        from fempy.fields import Field, nField
        if isinstance(u, Field) and not isinstance(u, nField):
            raise TypeError(f"move needs an nField, got {type(u).__name__}")
        u = jnp.asarray(u.data if isinstance(u, Field) else u)
        if u.shape != self.coors.shape:
            raise ValueError(f"displacement of shape {u.shape}, "
                             f"coors have {self.coors.shape}")
        return self.replace(coors=self.coors + u)

    def _map(self, method, *args):
        """Element method applied to all elements (jax.vmap)."""
        return _mapped(method, self.etype, self.coors, self._topo.conec,
                       *args)

    @property
    def _gcoors(self):
        """Coordinates of Gauss points, (nelem, ngauss, ndime)."""
        return self._map("interp")

    @property
    def _gjac(self):
        """Jacobians dx/dxi at Gauss points, (nelem, ngauss, ndime, nedim)."""
        return self._map("jac")

    @property
    def _gdet(self):
        """
        Jacobian determinants at Gauss points, (nelem, ngauss);
        sqrt(det(J^T J)) if nedim < ndime.
        """
        return self._map("det")

    @property
    def _gijac(self):
        """
        Inverse Jacobians dxi/dx at Gauss points, (nelem, ngauss, nedim,
        ndime); the pseudo-inverse (J^T J)^-1 J^T if nedim < ndime.
        """
        return self._map("ijac")

    @property
    def _gvol0(self):
        """Geometric integration weights (length, area, volume of the
        mesh) of the Gauss points, (nelem, ngauss): without the measure."""
        return self._map("gvol")

    @property
    def _gvol(self):
        """Integration weights (volume) of Gauss points, (nelem, ngauss):
        the geometric ones times the measure."""
        m = self._gmeasure
        return self._gvol0 if m is None else self._gvol0 * m

    @property
    def dv(self):
        """Weights of the integration at the Gauss points, a gField.

        They are the volumes that the points stand for, with the measure. The
        integral of a field, :meth:`Field.integrate`, is the sum of its values
        times these weights.
        """
        from fempy.fields import gField
        return gField._make(self, self._gvol)

    @property
    def evol(self):
        """Volumes of the elements, with the measure, an eField."""
        from fempy.fields import eField
        return eField._make(self, self._gvol.sum(1))

    @property
    def vol(self):
        """Volume of the body, with the measure.

        For example, it is the area of a plate times its thickness. Without a
        measure, it is the volume of the mesh itself, such as the area of a
        plane mesh or the length of a boundary.
        """
        return self._gvol.sum()

    @property
    def normal(self):
        """Unit normals at the Gauss points, a gField of vectors.

        The normals of faces and boundaries point out of the elements that the
        faces belong to. For the boundary of a curve, or of a surface in three
        dimensions, they are tangent to it.

        Other domains have normals if their elements have one dimension less
        than the space. These follow from the order of their nodes. In two
        dimensions, the normal is the tangent of a curve turned clockwise. In
        three, it is the cross product of the tangents of a surface. All the
        other domains raise a ValueError.
        """
        from fempy.fields import gField
        return gField._make(self, self._normal)

    @property
    def _normal(self):
        """Unit normals at Gauss points, (nelem, ngauss, ndime)."""
        if self.petype is not None:
            return _mapped("bnormal", self.petype, self.coors,
                           self._topo.pconec, jnp.asarray(self.pface))
        if self.nedim != self.ndime - 1:
            raise ValueError(f"normal undefined for {self.nedim}D elements "
                             f"in {self.ndime}D without a parent")
        return self._map("normal")


def _exact_rule(w):
    """w on the rule exact for its terms without derivatives (the mass,
    the capacity, the values of loads, dashpots, springs, convection,
    radiation, the springs of generalized conditions): products of the
    shape functions, the degree 2p of its elements of the order p, one
    more for the radius of an axisymmetric body and p more for a measure
    given at the nodes; w itself if its own rule is not lower (exact for
    coefficients constant in an element and straight elements)."""
    e = w.etype
    if e.order is None:
        return w
    q = 2 * e.order
    if w._mkind == "axisymmetric":
        q += 1
    elif w._measure is not None and jnp.ndim(w._measure) and \
            w._mform != "element":
        q += e.order
    return w if e.degree >= q else w.with_quadrature(q)


__all__ = ["Domain"]
