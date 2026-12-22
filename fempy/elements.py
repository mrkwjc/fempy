r"""
Finite elements: the reference elements, their shape functions and quadrature.

The type of the elements of a domain is given by its name, such as
``Domain(coors, conec, "tria6")`` or ``shapes.rectangle(etype="quad8")``.
:func:`element` gives the element itself, also with another quadrature. The
types are:

======  =====  ======================  ==========  =======  ======
name    nodes  shape functions         quadrature  reduced  faces
======  =====  ======================  ==========  =======  ======
point   1      one, of a point         --          --       --
line2   2      linear                  1 (1)       --       point
line3   3      quadratic               3 (2)       --       point
line4   4      cubic                   5 (3)       --       point
tria3   3      linear                  1 (1)       --       line2
tria6   6      quadratic               2 (3)       --       line3
tria10  10     cubic                   4 (7)       --       line4
quad4   4      bilinear                3 (4)       1 (1)    line2
quad8   8      quadratic, serendipity  5 (9)       3 (4)    line3
quad9   9      biquadratic             5 (9)       3 (4)    line3
tetr4   4      linear                  1 (1)       --       tria3
tetr10  10     quadratic               2 (4)       --       tria6
tetr20  20     cubic                   4 (14)      --       tria10
hexa8   8      trilinear               3 (8)       1 (1)    quad4
hexa20  20     quadratic, serendipity  5 (27)      3 (8)    quad8
hexa27  27     triquadratic            5 (27)      3 (8)    quad9
======  =====  ======================  ==========  =======  ======

The quadrature is given by its degree, with the number of the points in
brackets. The column "reduced" gives the same for the version of reduced
integration, named with an "r", such as "quad8r". The faces are the elements of
the boundary, such as those of :attr:`Domain.boundary
<fempy.domain.Domain.boundary>`. Points are the faces of lines, and the
elements of domains of points.

The lines, the quadrilaterals and the hexahedra are defined on :math:`[-1,
1]^{d_e}`, where :math:`d_e` is the dimension of the element. The triangles and
the tetrahedra are defined on the simplex of the corners 0 and the unit
vectors. The nodes are in the order of gmsh: the corners first, then the nodes
on the edges, on the faces and inside. Their local coordinates are ``ncoors``
of :class:`Element`.

The degree of a quadrature is that of the polynomials it integrates exactly:

- On lines, quadrilaterals and hexahedra, the degree in each coordinate. It is
  given by :math:`n` Gauss points in each direction, of the degree :math:`2n -
  1`.
- On triangles and tetrahedra, the degree of the whole polynomial. It is given
  by symmetric rules up to the degree 5 and by collapsed Gauss rules above it.

The defaults integrate the stiffness of straight elements exactly, that is, the
products of the gradients :math:`\nabla N_a \cdot \nabla N_b`. The reduced
versions use fewer points. They are cheaper and reduce the locking of nearly
incompressible materials and of bending. Their modes of zero energy differ:

- A single element of quad8r or hexa20r has modes of zero energy, but a mesh of
  them has none. For hexa20r, the mesh must have at least two elements in two
  directions: a single row keeps some.
- The elements quad4r and hexa8r, of one point, and quad9r and hexa27r have
  such modes (hourglass modes) in a mesh too.

Lines, triangles and tetrahedra have no reduced versions. With straight sides,
their stiffness is a polynomial, which the default rules integrate exactly. A
lower rule leaves modes of zero energy, such as one point in tria6 or tetr10.

The terms without derivatives, such as the mass :math:`\int \rho N_a N_b \,
dV`, need the degree :math:`2p` for the elements of the order :math:`p`
(``order`` of :class:`Element`). This is two more than the stiffness needs. The
default rules give it in quadrilaterals and hexahedra. They do not give it in
lines, triangles and tetrahedra, nor on the faces of quad4 and of quad8 and
quad9. A model therefore integrates these terms on a rule of their own, of the
degree :math:`2p`, one more for an axisymmetric body and :math:`p` more for a
measure given at the nodes (see :meth:`Domain.with_quadrature
<fempy.domain.Domain.with_quadrature>`). These terms are the mass and the body
forces of the density, the capacity, the values of the loads, dashpots,
springs, convection, reactions and radiation. The stiffness, the materials and
their state stay at the Gauss points of the elements.

An element is a function of the local coordinates. Called at a point, it gives
the values of its shape functions there. :meth:`Element.d` and
:meth:`Element.d2` give their derivatives, by automatic differentiation. The
element holds their tables at the nodes, at the Gauss points and at the Gauss
points of its faces. It computes the geometry of an element of given
coordinates of the nodes, such as :meth:`Element.gvol` and
:meth:`Element.grad`, which a domain does for all its elements. Elements are
pytrees (:class:`~fempy.pytree.Pytree`): the tables are JAX arrays, and the
degrees are static.

The elements of :func:`element` are cached, so that one type and its degrees
are one object, by which domains and compiled functions know it. They are also
attributes of this module, as in ``from fempy.elements import tria6, quad8r``.
A new type of element is a subclass of :class:`Element`, registered by its
name.
"""

import operator
from functools import cache

import jax
import jax.numpy as jnp
import numpy as np

from fempy import _linalg, quadrature
from fempy._jax import einsum
from fempy.pytree import Pytree

# the classes are importable, not on the page: elements are made by name
__all__ = ["element", "Element"]


def _const(a, dtype=float):
    a = np.array(a, dtype=dtype)
    a.setflags(write=False)
    return a


class Element(Pytree):
    """
    Reference finite element.

    Called at a point ``x`` of the local coordinates, ``(ndime,)``, an element
    returns the values of its shape functions there, ``(nnode,)``. Elements are
    made by :func:`element`, by name, rather than by their classes, whose
    instances are not cached.

    A subclass that defines ``name`` is a new type of element, registered by
    that name. It defines the class attributes ``name``, ``order``, ``ncoors``,
    ``faces``, ``facetype``, ``rule``, ``degree`` and ``reduced``. It also
    defines the shape functions, ``__call__(x)``. The derivatives follow by
    automatic differentiation.

    Parameters
    ----------
    degree : int, optional
        Degree of the quadrature of the element. By default, that of its type.
    bdegree : int, optional
        Degree of the quadrature of its faces. By default, that of the face
        element.
    reduced : bool, default False
        Whether the quadrature is reduced. The element then uses the degree
        ``reduced`` of the type. Its faces use the reduced version of the face
        element, if it has one. The degrees given override it.

    Attributes
    ----------
    name : str
        Name of the type, such as "quad8", also of its reduced version.
    order : int
        Order :math:`p` of the shape functions, that is, their degree. On
        quadrilaterals and hexahedra, it is the degree in each coordinate (2 of
        quad8 and quad9). It is 0 of a point. A product of two shape functions,
        such as in a mass, is of the degree :math:`2 p`.
    ncoors : numpy.ndarray
        Local coordinates of the nodes, ``(nnode, ndime)``.
    faces : numpy.ndarray or None
        Local numbers of the nodes of each face, ``(nfaces, nbnode)``, in the
        order of the nodes of the face element.
    facetype : str or None
        Name of the face element.
    rule : callable
        Quadrature, as a function of the degree that returns a rule of
        :mod:`fempy.quadrature`.
    reduced : int or None
        Degree of the reduced quadrature of the type, None if it has no reduced
        version. Unlike the parameter, it is a class attribute.
    degree : int
        Degree of the quadrature of the element.
    bdegree : int or None
        Degree of the quadrature of its faces, None for points.
    btype : Element or None
        Face element.
    gcoors : jax.Array
        Gauss points, ``(ngauss, ndime)``.
    gweights : jax.Array
        Weights of the Gauss points, ``(ngauss,)``.
    nshp : jax.Array
        Shape functions at the nodes, ``(nnode, nnode)``.
    nshpd : jax.Array
        Derivatives of the shape functions at the nodes, ``(nnode, nnode,
        ndime)``.
    gshp : jax.Array
        Shape functions at the Gauss points, ``(ngauss, nnode)``.
    gshpd : jax.Array
        Derivatives of the shape functions at the Gauss points, ``(ngauss,
        nnode, ndime)``.
    gshpd2 : jax.Array
        Second derivatives of the shape functions at the Gauss points,
        ``(ngauss, nnode, ndime, ndime)``.
    bncoors : jax.Array or None
        Local coordinates of the nodes of the faces, ``(nfaces, nbnode,
        ndime)``.
    bgcoors : jax.Array or None
        Gauss points of the faces, in the local coordinates of the element,
        ``(nfaces, nbgauss, ndime)``.
    bgshp : jax.Array or None
        Shape functions of the element at the Gauss points of the faces,
        ``(nfaces, nbgauss, nnode)``.
    bgshpd : jax.Array or None
        Derivatives of the shape functions at the Gauss points of the faces,
        ``(nfaces, nbgauss, nnode, ndime)``.
    bgshpd2 : jax.Array or None
        Second derivatives of the shape functions at the Gauss points of the
        faces, ``(nfaces, nbgauss, nnode, ndime, ndime)``.

    Raises
    ------
    ValueError
        If ``reduced`` is given and the type has no reduced version, or if a
        degree is not a non-negative integer.

    Notes
    -----
    The methods of the geometry take the coordinates of the nodes of one
    element, ``xe``, ``(nnode, ndim)``. They apply to many elements by
    :func:`jax.vmap`.

    The dimension of the space ``ndim`` may exceed that of the element, as for
    a curve in the plane. The determinants and the inverses of the Jacobians
    are then the generalized ones, and the gradients are tangential.

    Examples
    --------
    An element of the type quad8 is made, and its sizes and face element are
    shown:

    >>> import numpy as np
    >>> from fempy import element
    >>> e = element("quad8")
    >>> e
    Quad8(degree=5)
    >>> e.nnode, e.ndime, e.ngauss, e.nfaces, e.btype
    (8, 2, 9, 4, Line3(degree=3))

    The shape functions of quad4 are evaluated at its centre. The area of a
    rectangle 2 x 1 is then found from the Gauss points of one element:

    >>> q = element("quad4")
    >>> print(np.asarray(q(np.zeros(2))))
    [0.25 0.25 0.25 0.25]
    >>> xe = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
    >>> float(q.gvol(xe).sum())
    2.0
    """

    name = None
    order = None
    ncoors = None
    faces = None
    facetype = None
    rule = None
    degree = 1
    reduced = None

    _static = ("degree", "bdegree")

    def __init__(self, degree=None, bdegree=None, reduced=False):
        cls = type(self)
        self.degree, bdegree = cls._degrees(degree, bdegree, reduced)
        rule = cls.rule(self.degree)
        self.gcoors = jnp.asarray(rule.points)
        self.gweights = jnp.asarray(rule.weights)
        if cls.facetype is None:
            self.btype = self.bdegree = None
            bgshp = None
        else:
            self.btype = element(cls.facetype, bdegree)
            self.bdegree = self.btype.degree
            bgshp = self.btype.gshp
        # all tables in one compiled call (op-by-op evaluation is slow)
        self.__dict__.update(self._tables(self.gcoors, bgshp))

    @jax.jit
    def _tables(self, gc, bgshp):
        v, d, d2 = self, self.d, self.d2
        nc = jnp.asarray(self.ncoors)
        t = dict(nshp=jax.vmap(v)(nc), nshpd=jax.vmap(d)(nc),
                 gshp=jax.vmap(v)(gc), gshpd=jax.vmap(d)(gc),
                 gshpd2=jax.vmap(d2)(gc))
        if bgshp is None:
            t.update(bncoors=None, bgcoors=None,
                     bgshp=None, bgshpd=None, bgshpd2=None)
            return t
        bnc = nc[np.asarray(self.faces)]
        bgc = jnp.einsum("fni,gn->fgi", bnc, bgshp)

        def faces(f):
            return jax.vmap(jax.vmap(f))(bgc)

        t.update(bncoors=bnc, bgcoors=bgc, bgshp=faces(v),
                 bgshpd=faces(d), bgshpd2=faces(d2))
        return t

    @classmethod
    def _degrees(cls, degree, bdegree, reduced):
        """Actual quadrature degrees of the element and of its faces."""
        face = _ELEMENTS[cls.facetype] if cls.facetype else None
        if reduced:
            if cls.reduced is None:
                raise ValueError(f"{cls.name} has no reduced version")
            if degree is None:
                degree = cls.reduced
            if bdegree is None and face is not None:
                bdegree = face.reduced  # None - face default
        if degree is None:
            degree = cls.degree
        degree = _degree(degree, "degree")
        if face is None:
            return degree, None
        if bdegree is None:
            bdegree = face.degree
        return degree, _degree(bdegree, "bdegree")

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        if "name" in cls.__dict__:
            _ELEMENTS[cls.name] = cls

    def __call__(self, x):
        """The shape functions at a point ``x``, ``(ndime,)``: an array
        ``(nnode,)``."""
        raise NotImplementedError

    def d(self, x):
        """
        Return the first derivatives of the shape functions at a point.

        Parameters
        ----------
        x : array_like
            Local coordinates, ``(ndime,)``.

        Returns
        -------
        jax.Array
            Derivatives, ``(nnode, ndime)``, found by automatic
            differentiation.
        """
        return jax.jacfwd(self)(x)

    def d2(self, x):
        """
        Return the second derivatives of the shape functions at a point.

        Parameters
        ----------
        x : array_like
            Local coordinates, ``(ndime,)``.

        Returns
        -------
        jax.Array
            Second derivatives, ``(nnode, ndime, ndime)``, found by automatic
            differentiation.
        """
        return jax.hessian(self)(x)

    @property
    def nnode(self):
        """Number of the nodes."""
        return self.ncoors.shape[0]

    @property
    def ndime(self):
        """Dimension of the element, that is, of its local coordinates."""
        return self.ncoors.shape[1]

    @property
    def ngauss(self):
        """Number of the Gauss points."""
        return self.gweights.shape[0]

    @property
    def nfaces(self):
        """Number of the faces, None for points."""
        return None if self.faces is None else self.faces.shape[0]

    @property
    def bnormals(self):
        """Outward unit normals of the faces of the reference element.

        The normals form an array ``(nfaces, ndime)``, in the local
        coordinates. They are None for points.
        """
        return _bnormals(type(self))

    # ### Geometry of one element with node coordinates 'xe' (nnode, ndim);
    # ndim (space dimension) may exceed ndime (curves, surfaces, points).
    # Apply to many elements with jax.vmap.
    def interp(self, ue):
        """
        Interpolate values at the nodes to the Gauss points.

        Parameters
        ----------
        ue : array_like
            Values at the nodes, ``(nnode, ...)``.

        Returns
        -------
        jax.Array
            Values at the Gauss points, ``(ngauss, ...)``. Interpolated from
            the coordinates of the nodes, they are the coordinates of the Gauss
            points.
        """
        return jnp.tensordot(self.gshp, ue, axes=1)

    def jac(self, xe):
        r"""
        Return the Jacobians at the Gauss points.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.

        Returns
        -------
        jax.Array
            Jacobians :math:`\partial x / \partial \xi`, ``(ngauss, ndim,
            ndime)``.
        """
        return jnp.einsum("ni,gnj->gij", xe, self.gshpd)

    def det(self, xe):
        r"""
        Return the determinants of the Jacobians at the Gauss points.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.

        Returns
        -------
        jax.Array
            Determinants, ``(ngauss,)``. For an element of fewer dimensions
            than the space, they are :math:`\sqrt{\det(J^T J)}`. For a point,
            they are 1.
        """
        J = self.jac(xe)
        if self.ndime == xe.shape[1]:
            return _linalg.det(J)
        if self.ndime == 0:
            return jnp.ones(J.shape[0])
        return jnp.sqrt(_linalg.det(_mT(J) @ J))  # J^T J: 1x1 or 2x2

    def ijac(self, xe):
        r"""
        Return the inverses of the Jacobians at the Gauss points.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.

        Returns
        -------
        jax.Array
            Inverses :math:`\partial \xi / \partial x`, ``(ngauss, ndime,
            ndim)``. For an element of fewer dimensions than the space, they
            are the pseudo-inverses :math:`(J^T J)^{-1} J^T`.
        """
        return _pinv(self.jac(xe))

    def gvol(self, xe):
        """
        Return the weights of the integration at the Gauss points.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.

        Returns
        -------
        jax.Array
            Weights, ``(ngauss,)``, the determinants times the weights of the
            rule. Their sum is the volume of the element, that is, its area or
            length.
        """
        return self.det(xe) * self.gweights

    def gnk(self, xe):
        """
        Return the gradients of the shape functions at the Gauss points.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.

        Returns
        -------
        jax.Array
            Gradients, ``(ngauss, nnode, ndim)``. For an element of fewer
            dimensions than the space, they are tangential.
        """
        return einsum("gki,gnk->gni", self.ijac(xe), self.gshpd)

    def grad(self, xe, ue):
        """
        Return the gradient of values at the nodes, at the Gauss points.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.
        ue : array_like
            Values at the nodes, ``(nnode, ...)``.

        Returns
        -------
        jax.Array
            Gradient, ``(ngauss, ..., ndim)``, with the axis of the gradient
            last. For an element of fewer dimensions than the space, it is
            tangential.
        """
        return jnp.moveaxis(jnp.tensordot(self.gnk(xe), ue,
                                          axes=((1,), (0,))), 1, -1)

    def normal(self, xe):
        """
        Return the unit normals at the Gauss points of an element of one
        dimension less than the space.

        The normal follows the orientation of the element. In two dimensions,
        it is the tangent turned clockwise. In three, it is the cross product
        of the tangents.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.

        Returns
        -------
        jax.Array
            Normals, ``(ngauss, ndim)``.

        Raises
        ------
        ValueError
            If the element is not of one dimension less than the space.
        """
        J = self.jac(xe)
        if self.ndime == xe.shape[1] - 1 == 1:
            n = jnp.stack([J[:, 1, 0], -J[:, 0, 0]], axis=-1)
        elif self.ndime == xe.shape[1] - 1 == 2:
            n = jnp.cross(J[..., 0], J[..., 1])
        else:
            raise ValueError(f"normal undefined for {self.ndime}D element "
                             f"in {xe.shape[1]}D")
        return n / jnp.linalg.norm(n, axis=-1, keepdims=True)

    def bnormal(self, xe, face):
        """
        Return the outward unit normals at the Gauss points of a face.

        Parameters
        ----------
        xe : array_like
            Coordinates of the nodes of the element, ``(nnode, ndim)``.
        face : int
            Number of the face.

        Returns
        -------
        jax.Array
            Normals, ``(nbgauss, ndim)``. For an element of fewer dimensions
            than the space, they lie in its tangent space.
        """
        J = jnp.einsum("ni,gnj->gij", xe, self.bgshpd[face])
        nref = jnp.asarray(self.bnormals)[face]
        n = jnp.einsum("gki,k->gi", _pinv(J), nref)  # (J^+)^T nref
        return n / jnp.linalg.norm(n, axis=-1, keepdims=True)

    def __repr__(self):
        return f"{type(self).__name__}(degree={self.degree})"

    @property
    def _label(self):
        """The name, with an "r" for the reduced quadrature and the
        degrees that differ from the defaults (e.g. "tria3 degree 2")."""
        cls = type(self)
        degrees = (self.degree, self.bdegree)
        if degrees == cls._degrees(None, None, False):
            return self.name
        if cls.reduced is not None and \
                degrees == cls._degrees(None, None, True):
            return self.name + "r"
        d, b = cls._degrees(None, None, False)
        out = self.name
        if self.degree != d:
            out += f" degree {self.degree}"
        if self.bdegree != b:
            out += f" bdegree {self.bdegree}"
        return out


def _mT(a):
    return jnp.swapaxes(a, -1, -2)


def _pinv(J):
    """
    Inverse of square J, else the pseudo-inverse (J^T J)^-1 J^T; closed
    form (fempy._linalg), batched over leading axes.
    """
    if J.shape[-1] == J.shape[-2]:
        return _linalg.inv(J)
    if J.shape[-1] == 0:
        return jnp.zeros(J.shape[:-2] + (0, J.shape[-2]))
    return _linalg.inv(_mT(J) @ J) @ _mT(J)  # J^T J: 1x1 or 2x2


@cache
def _bnormals(cls):
    """
    Outward unit normals of the faces of a reference element, in its local
    coordinates, (nfaces, ndime). The faces of reference elements are flat.
    """
    if cls.faces is None:
        return None
    nc = np.asarray(cls.ncoors)
    centre = nc.mean(0)
    normals = []
    for f in np.asarray(cls.faces):
        fc = nc[f]
        t = (fc[1:] - fc[0]).T  # spans the face, (ndime, nbnode - 1)
        u = np.linalg.svd(t)[0] if t.size else np.eye(nc.shape[1])
        n = u[:, -1]
        if n @ (fc.mean(0) - centre) < 0:
            n = -n
        normals.append(n)
    return _const(normals)


def _degree(d, what):
    """A quadrature degree: a non-negative integer (not a float, which
    int() would truncate)."""
    try:
        i = operator.index(d)
    except TypeError:
        i = None
    if i is None or isinstance(d, bool) or i < 0:
        raise ValueError(f"{what} must be a non-negative integer, "
                         f"not {d!r}")
    return i


_ELEMENTS = {}

def _lookup(name, reduced=False):
    """Element class by name; a name + 'r' means its reduced version."""
    cls = _ELEMENTS.get(name)
    if cls is None and name.endswith("r"):
        base = _ELEMENTS.get(name[:-1])
        if base is not None:
            if base.reduced is None:
                raise ValueError(f"{base.name} has no reduced version")
            return base, True
    if cls is None:
        known = sorted(_ELEMENTS, key=lambda n: (
            _ELEMENTS[n].ncoors.shape[1], n[:4], _ELEMENTS[n].ncoors.shape[0]))
        raise ValueError(f"unknown element type: {name!r}; the types are "
                         f"{', '.join(known)}")
    return cls, reduced


def element(name, degree=None, bdegree=None, reduced=False):
    """
    Return an element by its name.

    Parameters
    ----------
    name : str
        Name of the type (see the module), with an "r" for its reduced version,
        such as "quad8r".
    degree : int, optional
        Degree of the quadrature. By default, that of the type.
    bdegree : int, optional
        Degree of the quadrature of the faces. By default, that of the face
        element.
    reduced : bool, default False
        Whether the quadrature is reduced, as by the name with an "r" (see
        :class:`Element`).

    Returns
    -------
    Element
        Cached element. One type and its degrees give one object, so that
        ``element("hexa8r") is element("hexa8", reduced=True)``.

    Raises
    ------
    ValueError
        If the type is unknown or has no reduced version, or if a degree is not
        a non-negative integer.

    Examples
    --------
    The reduced version is one object, however it is named, and it has fewer
    Gauss points:

    >>> from fempy import element
    >>> element("quad8r") is element("quad8", reduced=True)
    True
    >>> element("quad8").ngauss, element("quad8r").ngauss
    (9, 4)

    The mass of the reference triangle of tria3, the integrals of :math:`N_a
    N_b` (times 24), is exact at the degree 2, and not at the default 1:

    >>> import numpy as np
    >>> def mass(e):
    ...     return 24 * np.einsum("g,gi,gj->ij", e.gweights, e.gshp, e.gshp)
    >>> print(np.round(mass(element("tria3", degree=2)), 6))
    [[2. 1. 1.]
     [1. 2. 1.]
     [1. 1. 2.]]
    >>> print(np.round(mass(element("tria3")), 3))
    [[1.333 1.333 1.333]
     [1.333 1.333 1.333]
     [1.333 1.333 1.333]]
    """
    cls, reduced = _lookup(name, reduced)
    return _element(cls, *cls._degrees(degree, bdegree, reduced))


@cache
def _element(cls, degree, bdegree):
    # first made inside jax.jit, its tables, kept here, would be tracers,
    # dead after it: evaluated at once (op by op, several times slower
    # than compiled: there only)
    if isinstance(jnp.zeros(()), jax.core.Tracer):
        with jax.ensure_compile_time_eval():
            return cls(degree, bdegree)
    return cls(degree, bdegree)


def __getattr__(name):
    # lazy module-level elements: from fempy.elements import tria3, quad4r
    try:
        return element(name)
    except ValueError:
        raise AttributeError(
            f"module {__name__!r} has no attribute {name!r}") from None


class Point1(Element):
    """1-node dummy point element."""
    name = "point"
    order = 0
    ncoors = _const(np.zeros((1, 0)))
    rule = staticmethod(quadrature.point)

    def __call__(self, x):
        return jnp.ones(1) + 0*jnp.sum(x)


class Line2(Element):
    """2-node line."""
    name = "line2"
    order = 1
    ncoors = _const([[-1.], [1.]])
    faces = _const([[0], [1]], int)
    facetype = "point"
    segments = _const([[0, 1]], int)
    rule = staticmethod(quadrature.line)
    degree = 1

    def __call__(self, x):
        xi, = x
        return jnp.stack([0.5*(1 - xi), 0.5*(1 + xi)])


class Line3(Element):
    """3-node line."""
    name = "line3"
    order = 2
    ncoors = _const([[-1.], [1.], [0.]])
    faces = _const([[0], [1]], int)
    facetype = "point"
    segments = _const([[0, 2], [2, 1]], int)
    rule = staticmethod(quadrature.line)
    degree = 3

    def __call__(self, x):
        xi, = x
        return jnp.stack([0.5*xi*(xi - 1), 0.5*xi*(xi + 1), 1 - xi*xi])


class Tria3(Element):
    """3-node triangle."""
    name = "tria3"
    order = 1
    ncoors = _const([[0., 0.], [1., 0.], [0., 1.]])
    faces = _const([[0, 1], [1, 2], [2, 0]], int)
    facetype = "line2"
    rule = staticmethod(quadrature.tria)
    degree = 1

    def __call__(self, x):
        xi, et = x
        return jnp.stack([1 - xi - et, xi, et])


class Tria6(Element):
    """6-node triangle."""
    name = "tria6"
    order = 2
    ncoors = _const([[0., 0.], [1., 0.], [0., 1.],
                     [.5, 0.], [.5, .5], [0., .5]])
    faces = _const([[0, 1, 3], [1, 2, 4], [2, 0, 5]], int)
    facetype = "line3"
    rule = staticmethod(quadrature.tria)
    degree = 2

    def __call__(self, x):
        xi, et = x
        a = 1 - xi - et
        return jnp.stack([a*(2*a - 1), xi*(2*xi - 1), et*(2*et - 1),
                          4*xi*a, 4*xi*et, 4*et*a])


class Quad4(Element):
    """4-node quadrangle."""
    name = "quad4"
    order = 1
    ncoors = _const([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.]])
    faces = _const([[0, 1], [1, 2], [2, 3], [3, 0]], int)
    facetype = "line2"
    rule = staticmethod(quadrature.quad)
    degree = 3
    reduced = 1

    def __call__(self, x):
        xi, et = x
        return jnp.stack([(1 - xi)*(1 - et), (1 + xi)*(1 - et),
                          (1 + xi)*(1 + et), (1 - xi)*(1 + et)])/4


class Quad8(Element):
    """8-node (serendipity) quadrangle."""
    name = "quad8"
    order = 2
    ncoors = _const([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.],
                     [0., -1.], [1., 0.], [0., 1.], [-1., 0.]])
    faces = _const([[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]], int)
    facetype = "line3"
    rule = staticmethod(quadrature.quad)
    degree = 5
    reduced = 3

    def __call__(self, x):
        xi, et = x
        return jnp.stack([-(1 - xi)*(1 - et)*(1 + xi + et)/4,
                          -(1 + xi)*(1 - et)*(1 - xi + et)/4,
                          -(1 + xi)*(1 + et)*(1 - xi - et)/4,
                          -(1 - xi)*(1 + et)*(1 + xi - et)/4,
                          (1 - xi**2)*(1 - et)/2,
                          (1 + xi)*(1 - et**2)/2,
                          (1 - xi**2)*(1 + et)/2,
                          (1 - xi)*(1 - et**2)/2])


class Quad9(Element):
    """9-node (Lagrange) quadrangle."""
    name = "quad9"
    order = 2
    ncoors = _const([[-1., -1.], [1., -1.], [1., 1.], [-1., 1.],
                     [0., -1.], [1., 0.], [0., 1.], [-1., 0.], [0., 0.]])
    faces = _const([[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]], int)
    facetype = "line3"
    rule = staticmethod(quadrature.quad)
    degree = 5
    reduced = 3

    def __call__(self, x):
        return _lagrange2(x, self.ncoors)


def _lagrange2(x, c):
    """
    Tensor product quadratic Lagrange shape functions with nodes at -1, 0,
    1: for each node (row of the local coordinates 'c') the product over
    directions of x(x+c)/2 (c = -1, 1) or 1 - x^2 (c = 0).
    """
    c2 = c*c
    return jnp.prod(c2*x*(x + c)/2 + (1 - c2)*(1 - x*x), axis=1)


def _simplex_lagrange(lam, idx, p):
    """
    Lagrange shape functions of degree 'p' with nodes on the equispaced
    lattice of a simplex. 'lam' are the barycentric coordinates of the
    point, 'idx' (nnode, len(lam)) the integer lattice coordinates of the
    nodes (p times their barycentric coordinates). For each node the
    product over m of prod_{s < idx_m} (p*lam_m - s)/(s + 1).
    """
    cols = [jnp.ones_like(lam)]
    for s in range(p):
        cols.append(cols[-1]*(p*lam - s)/(s + 1))
    table = jnp.stack(cols, axis=1)  # (len(lam), p + 1)
    return jnp.prod(table[np.arange(idx.shape[1]), idx], axis=1)


def _lattice(bary, p):
    """Integer lattice coordinates of nodes from their barycentric ones."""
    return _const(np.rint(p*np.asarray(bary)), int)


class Line4(Element):
    """4-node (cubic) line, gmsh node order."""
    name = "line4"
    order = 3
    ncoors = _const([[-1.], [1.], [-1/3], [1/3]])
    faces = _const([[0], [1]], int)
    facetype = "point"
    segments = _const([[0, 2], [2, 3], [3, 1]], int)
    rule = staticmethod(quadrature.line)
    degree = 5

    def __call__(self, x):
        xi, = x
        lam = jnp.stack([(1 - xi)/2, (1 + xi)/2])
        return _simplex_lagrange(lam, self._idx, 3)


class Tria10(Element):
    """10-node (cubic) triangle, gmsh node order."""
    name = "tria10"
    order = 3
    ncoors = _const([[0., 0.], [1., 0.], [0., 1.],
                     [1/3, 0.], [2/3, 0.], [2/3, 1/3], [1/3, 2/3],
                     [0., 2/3], [0., 1/3], [1/3, 1/3]])
    faces = _const([[0, 1, 3, 4], [1, 2, 5, 6], [2, 0, 7, 8]], int)
    facetype = "line4"
    rule = staticmethod(quadrature.tria)
    degree = 4

    def __call__(self, x):
        lam = jnp.concatenate([1 - jnp.sum(x, keepdims=True), x])
        return _simplex_lagrange(lam, self._idx, 3)


class Tetr4(Element):
    """4-node tetrahedron."""
    name = "tetr4"
    order = 1
    ncoors = _const([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    faces = _const([[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 1]], int)
    facetype = "tria3"
    rule = staticmethod(quadrature.tetr)
    degree = 1

    def __call__(self, x):
        xi, et, ze = x
        return jnp.stack([1 - xi - et - ze, xi, et, ze])


class Tetr10(Element):
    """10-node tetrahedron."""
    name = "tetr10"
    order = 2
    ncoors = _const([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                     [.5, 0., 0.], [.5, .5, 0.], [0., .5, 0.],
                     [0., 0., .5], [0., .5, .5], [.5, 0., .5]])
    faces = _const([[0, 1, 3, 4, 9, 7], [1, 2, 3, 5, 8, 9],
                    [2, 0, 3, 6, 7, 8], [0, 2, 1, 6, 5, 4]], int)
    facetype = "tria6"
    rule = staticmethod(quadrature.tetr)
    degree = 2

    def __call__(self, x):
        xi, et, ze = x
        a = 1 - xi - et - ze
        return jnp.stack([a*(2*a - 1), xi*(2*xi - 1), et*(2*et - 1),
                          ze*(2*ze - 1), 4*xi*a, 4*xi*et, 4*et*a,
                          4*ze*a, 4*et*ze, 4*xi*ze])


_HEXA27 = [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1],
           [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1],
           [0, -1, -1], [-1, 0, -1], [-1, -1, 0], [1, 0, -1],
           [1, -1, 0], [0, 1, -1], [1, 1, 0], [-1, 1, 0],
           [0, -1, 1], [-1, 0, 1], [1, 0, 1], [0, 1, 1],
           [0, 0, -1], [0, -1, 0], [-1, 0, 0], [1, 0, 0],
           [0, 1, 0], [0, 0, 1], [0, 0, 0]]

_HEXA_FACES = [[0, 4, 7, 3, 10, 17, 15, 9, 22],
               [1, 2, 6, 5, 11, 14, 18, 12, 23],
               [1, 5, 4, 0, 12, 16, 10, 8, 21],
               [2, 3, 7, 6, 13, 15, 19, 14, 24],
               [0, 3, 2, 1, 9, 13, 11, 8, 20],
               [4, 5, 6, 7, 16, 18, 19, 17, 25]]


class Hexa8(Element):
    """8-node hexahedron."""
    name = "hexa8"
    order = 1
    ncoors = _const(_HEXA27[:8])
    faces = _const([f[:4] for f in _HEXA_FACES], int)
    facetype = "quad4"
    rule = staticmethod(quadrature.hexa)
    degree = 3
    reduced = 1

    def __call__(self, x):
        return jnp.prod(1 + x*self.ncoors, axis=1)/8


class Hexa20(Element):
    """20-node (serendipity) hexahedron."""
    name = "hexa20"
    order = 2
    ncoors = _const(_HEXA27[:20])
    faces = _const([f[:8] for f in _HEXA_FACES], int)
    facetype = "quad8"
    rule = staticmethod(quadrature.hexa)
    degree = 5
    reduced = 3

    def __call__(self, x):
        c = self.ncoors
        mid = c == 0  # the zero coordinate of mid-edge nodes
        p = jnp.prod(jnp.where(mid, 1 - x*x, 1 + x*c), axis=1)
        corner = ~mid.any(axis=1)
        return jnp.where(corner, p*(jnp.sum(x*c, axis=1) - 2)/8, p/4)


class Hexa27(Element):
    """27-node (Lagrange) hexahedron."""
    name = "hexa27"
    order = 2
    ncoors = _const(_HEXA27)
    faces = _const(_HEXA_FACES, int)
    facetype = "quad9"
    rule = staticmethod(quadrature.hexa)
    degree = 5
    reduced = 3

    def __call__(self, x):
        return _lagrange2(x, self.ncoors)


class Tetr20(Element):
    """20-node (cubic) tetrahedron, gmsh node order."""
    name = "tetr20"
    order = 3
    ncoors = _const([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                     [1/3, 0., 0.], [2/3, 0., 0.],
                     [2/3, 1/3, 0.], [1/3, 2/3, 0.],
                     [0., 2/3, 0.], [0., 1/3, 0.],
                     [0., 0., 2/3], [0., 0., 1/3],
                     [0., 1/3, 2/3], [0., 2/3, 1/3],
                     [1/3, 0., 2/3], [2/3, 0., 1/3],
                     [1/3, 1/3, 0.], [1/3, 0., 1/3], [0., 1/3, 1/3],
                     [1/3, 1/3, 1/3]])
    faces = _const([[0, 1, 3, 4, 5, 15, 14, 10, 11, 17],
                    [1, 2, 3, 6, 7, 13, 12, 14, 15, 19],
                    [2, 0, 3, 8, 9, 11, 10, 12, 13, 18],
                    [0, 2, 1, 9, 8, 7, 6, 5, 4, 16]], int)
    facetype = "tria10"
    rule = staticmethod(quadrature.tetr)
    degree = 4

    def __call__(self, x):
        lam = jnp.concatenate([1 - jnp.sum(x, keepdims=True), x])
        return _simplex_lagrange(lam, self._idx, 3)


# lattice coordinates of the nodes of cubic elements
Line4._idx = _lattice(np.concatenate([(1 - Line4.ncoors)/2,
                                      (1 + Line4.ncoors)/2], axis=1), 3)


def _simplex_bary(c):
    return np.concatenate([1 - c.sum(axis=1, keepdims=True), c], axis=1)


Tria10._idx = _lattice(_simplex_bary(Tria10.ncoors), 3)
Tetr20._idx = _lattice(_simplex_bary(Tetr20.ncoors), 3)
