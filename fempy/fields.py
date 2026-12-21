"""
Fields: values at the nodes, in the elements or at the Gauss points.

A field holds the values of a quantity on a
:class:`~fempy.domain.Domain`, such as a temperature, a displacement or a
stress. There are three kinds of fields, by the points that hold the
values:

- :class:`nField`: values at the nodes, ``(nnode, *vshape)``. They are
  interpolated in the elements by the shape functions.
- :class:`eField`: values in the elements, ``(nelem, *vshape)``, constant
  in each element.
- :class:`gField`: values at the Gauss points, ``(nelem, ngauss,
  *vshape)``.

Here ``vshape`` is the shape of the value at one point: ``()`` for a
scalar, ``(2,)`` for a vector in the plane and ``(3, 3)`` for a tensor.
The solutions of the models are nFields. Their gradients, the strains and
the stresses are gFields.

The values are stored in the array ``data``. A field is indexed as this
array, or by the name of a group. For example, ``u["left"]`` are the
values at the nodes of the side, and ``u[:, 0]`` are the first
components. Fields are not changed in place. Instead,
``u.at["left"].set(0.0)`` is a copy with other values
(:attr:`Field.at`).

Calculations with fields use the following tools:

- The operators ``+ - * / **``, ``@`` and the comparisons act at each
  point. Thus, a scalar field scales the vectors or the tensors of
  another field.
- :meth:`Field.map` applies a function written for one point to all the
  points. The functions of :mod:`fempy.tensor` take fields as they take
  the values of one point.
- :func:`grad` and :func:`div` are the derivatives of an nField.
- :meth:`Field.min`, :meth:`Field.max`, :meth:`Field.sum` and
  :meth:`Field.mean` reduce the values to one point.
  :meth:`Field.integrate` and :attr:`Field.average` take the volumes
  into account.

In a calculation with fields of different kinds, nFields and eFields are
brought to the Gauss points, which is exact. The transfers in the other
direction lose a part of the information, so they are written out. These
are ``onelems``, the means over the elements, and ``onnodes``, a
projection to the nodes, such as that of a stress for a plot.
:attr:`Field.onboundary` and :attr:`Field.onfaces` are the fields on the
boundary and on the faces. The transfers are also functions of the same
names, such as ``onnodes(f)``.

Fields are pytrees (:class:`~fempy.pytree.Pytree`) of the values and of
the domain. Therefore, they are passed to the functions transformed by
JAX, which trace the coordinates of the nodes as well.
"""

import operator

import jax
import jax.numpy as jnp
import numpy as np

from fempy._jax import jindex
from fempy.pytree import Pytree


def _align(a, b):
    """Append unit axes to the array of lower rank (leading alignment)."""
    if a.ndim < b.ndim:
        a = a.reshape(a.shape + (1,) * (b.ndim - a.ndim))
    elif b.ndim < a.ndim:
        b = b.reshape(b.shape + (1,) * (a.ndim - b.ndim))
    return a, b


def _promote(fields):
    """
    Fields of mixed kinds converted to gFields by exact transfers: node
    fields interpolated (on the domain of the gField, or of the eField if
    there is none: node fields share the root numbering, so this works for
    subdomains, faces and boundaries, too), element fields broadcast. Lossy
    transfers (from gFields, between node and element fields) stay
    explicit.
    """
    if len({type(f) for f in fields}) == 1:
        return list(fields)
    ref = next((f for f in fields if isinstance(f, gField)), None)
    if ref is None:
        ref = next(f for f in fields if isinstance(f, eField))
    d = ref.domain
    out = []
    for f in fields:
        if isinstance(f, nField):
            if f.pshape != (d.nnode,):
                raise ValueError("node field of another mesh")
            f = nField._make(d, f.data).ongauss
        elif isinstance(f, eField):
            if f.domain._topo is not d._topo:
                raise ValueError("element field on another domain; "
                                 "transfer it explicitly")
            f = f.ongauss
        out.append(f)
    return out


class Field(Pytree):
    """
    Base class of :class:`nField`, :class:`eField` and :class:`gField`.

    The base class holds what the fields share: the shapes, the indexing, the
    operators, the reductions and the integrals.

    Parameters
    ----------
    domain : Domain
        Domain of the field.
    value : array_like, default 0.0
        Values at all the points, ``(*pshape, *vshape)``, or the value of one
        point, ``(*vshape)``, for all of them.
    dtype : optional
        Type of the values. Default is the type of ``value``.

    Attributes
    ----------
    data : array
        Values, ``(*pshape, *vshape)``.
    domain : Domain
        Domain of the field.

    Raises
    ------
    TypeError
        If the value is a field.

    Notes
    -----
    The type of the values is kept. Thus, a field of the integer 0 takes
    integers only. A field to be filled with numbers later starts with 0.0.

    The operators act at each point. The fields on both sides have the same
    points, or they are brought to the Gauss points (see
    :mod:`fempy.fields`). Their values are aligned from the first axis, so
    that a scalar field times a field of vectors is a field of vectors.
    Numbers and arrays follow the rules of NumPy for ``data``, aligned from
    the last axis. Thus, an array with the shape of the value at one point is
    the same for all the points. A scalar field times a constant vector is
    written with :meth:`map`. The operator ``@`` is the product of matrices
    at each point.

    The functions of NumPy and of :mod:`jax.numpy` take the array of a
    field, ``f[:]``, not the field itself.

    The comparisons, ``==`` included, give fields of truth values. Such a
    field is not a condition for an ``if``, where it raises a ValueError.
    The condition is written as ``(f == g)[:].all()``.

    Fields of the same kind are combined if they have the same number of
    points. Fields of related domains are not told apart. This is right for
    the values at the nodes of a body and of its boundary, which belong
    together. It is wrong for the values in the elements of two groups of
    the same size, which do not.

    Examples
    --------
    A scalar field times a field of vectors, and a comparison, are computed
    as follows:

    >>> from fempy import nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
    >>> T = nField(d, 20.0 + d.x[:, 0])
    >>> u = nField(d, [0.0, 0.5])
    >>> u
    nField(vshape=(2,), Domain(quad4, nelem=2, ndime=2))
    >>> print((T * u)["right"])
    [[ 0. 11.]
     [ 0. 11.]]
    >>> int((T > 20.5).sum())
    4
    """

    _nprefix = None  # number of leading (point) axes
    # NumPy operands (np.float64 * field, array + field) defer to the
    # field's operators instead of converting it to a plain array
    __array_ufunc__ = None

    def __init__(self, domain, value=0.0, dtype=None):
        if isinstance(value, Field):
            raise TypeError("use transfers (onnodes, onelems, ongauss) to "
                            "convert fields")
        pshape = self._pshape(domain)
        data = jnp.asarray(value, dtype=dtype)
        # a Python number gives a weakly typed array: its dtype made
        # strong, or a compiled program taking the field compiles again
        # once a computed (strong) field replaces it
        if getattr(data, "weak_type", False):
            data = jax.lax.convert_element_type(data, data.dtype)
        if data.shape[:len(pshape)] != pshape:
            data = jnp.broadcast_to(data, pshape + data.shape)
        self.data = data
        self.domain = domain

    @staticmethod
    def _pshape(domain):
        raise NotImplementedError

    @classmethod
    def _make(cls, domain, data):
        f = object.__new__(cls)
        f.data, f.domain = data, domain
        return f

    def _new(self, data):
        return self.replace(data=data)

    def __repr__(self):
        return (f"{type(self).__name__}(vshape={self.vshape}, "
                f"{self.domain!r})")

    def __array__(self, dtype=None, copy=None):
        return np.asarray(self.data, dtype=dtype)

    # ### Shapes
    @property
    def shape(self):
        """Shape of ``data``, ``(*pshape, *vshape)``."""
        return self.data.shape

    @property
    def pshape(self):
        """Shape of the points, such as ``(nelem, ngauss)``, the first axes of
        ``data``."""
        return self.data.shape[:self._nprefix]

    @property
    def vshape(self):
        """Shape of the value at one point, the last axes of ``data``."""
        return self.data.shape[self._nprefix:]

    @property
    def rank(self):
        """Order of the value as a tensor: 0 for a scalar, 1 for a vector and 2
        for a stress."""
        return len(self.vshape)

    @property
    def dim(self):
        """Size of the last axis of the value, None for a scalar."""
        return self.vshape[-1] if self.vshape else None

    @property
    def ndim(self):
        """Number of the axes of ``data``."""
        return self.data.ndim

    @property
    def dtype(self):
        """Type of the values."""
        return self.data.dtype

    # ### Indexing
    def _ids(self, name):
        return self.domain.egroup(name)

    def _key(self, key):
        if isinstance(key, str):
            return self._ids(key)
        if isinstance(key, tuple) and key and isinstance(key[0], str):
            return (self._ids(key[0]),) + key[1:]
        return key

    def __getitem__(self, key):
        """
        Selected values, an array of JAX.

        The key is one of ``data``, or starts with the name of a group: of
        nodes (or of elements, for their nodes) for an nField, of elements
        (or of nodes, for the elements with all their nodes in it) for an
        eField and a gField.
        """
        return self.data[self._key(key)]

    def __iter__(self):
        # (by __getitem__ it would not end: JAX takes indices past the
        # end as the last one)
        return iter(self.data)

    def __bool__(self):
        # (f == g is a field: an `if` of it would always be true)
        raise ValueError("the truth value of a field is ambiguous: reduce "
                         "it, e.g. (f == g)[:].all()")

    @property
    def at(self):
        """Copies of the field with other values at some points.

        As with the arrays of JAX, ``f.at[key].set(value)`` is a copy of the
        field with the values set. The key is as in the indexing of the field,
        including the names of groups. The other methods are:

        - ``add``, ``multiply``, ``divide``, ``power``, ``min`` and ``max``,
          which combine the present values with the given one;
        - ``get``, which returns the values.

        Examples
        --------
        The second component is set on the right side, and then 1 is added to
        both components there:

        >>> from fempy import nField, shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> u = nField(d, [0.0, 0.0]).at["right", 1].set(0.1)
        >>> print(u.at["right"].add(1.0)["right"])
        [[1.  1.1]
         [1.  1.1]]
        """
        return _At(self)

    def subfield(self, key):
        """
        Return the field on a part of the domain.

        Parameters
        ----------
        key : str, array_like, slice or None
            Elements of the part, as in :meth:`Domain.egroup
            <fempy.domain.Domain.egroup>`.

        Returns
        -------
        Field
            Field of the same kind on ``domain[key]``.

        Notes
        -----
        An nField keeps the values at all the nodes of the root. However, its
        reductions and integrals are those of the part.

        Examples
        --------
        The largest temperature on the whole domain and on its left half is:

        >>> from fempy import nField, shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> d = d.with_groups(egroups={"left half": [0]})
        >>> T = nField(d, d.x[:, 0])
        >>> float(T.max()), float(T.subfield("left half").max())
        (2.0, 1.0)
        """
        ids = self.domain.egroup(key)
        return self._make(self.domain.subdomain(ids), self.data[ids])

    # ### Arithmetic
    def _binary(self, other, op, reverse=False):
        base = self
        if isinstance(other, Field):
            base, other = _promote([self, other])
            if other.pshape != base.pshape:
                raise ValueError(f"fields of different point shapes: "
                                 f"{base.pshape}, {other.pshape}")
            a, b = _align(base.data, other.data)
        else:
            a, b = self.data, jnp.asarray(other)
        return base._new(op(b, a) if reverse else op(a, b))

    def __add__(self, other):
        return self._binary(other, operator.add)

    def __radd__(self, other):
        return self._binary(other, operator.add, True)

    def __sub__(self, other):
        return self._binary(other, operator.sub)

    def __rsub__(self, other):
        return self._binary(other, operator.sub, True)

    def __mul__(self, other):
        return self._binary(other, operator.mul)

    def __rmul__(self, other):
        return self._binary(other, operator.mul, True)

    def __truediv__(self, other):
        return self._binary(other, operator.truediv)

    def __rtruediv__(self, other):
        return self._binary(other, operator.truediv, True)

    def __pow__(self, other):
        return self._binary(other, operator.pow)

    def __rpow__(self, other):
        return self._binary(other, operator.pow, True)

    def __lt__(self, other):
        return self._binary(other, operator.lt)

    def __le__(self, other):
        return self._binary(other, operator.le)

    def __gt__(self, other):
        return self._binary(other, operator.gt)

    def __ge__(self, other):
        return self._binary(other, operator.ge)

    def __eq__(self, other):
        return self._binary(other, operator.eq)

    def __ne__(self, other):
        return self._binary(other, operator.ne)

    __hash__ = None

    def __matmul__(self, other):
        """Pointwise matrix product (other: field or constant)."""
        return self.map(jnp.matmul, other)

    def __rmatmul__(self, other):
        return self.map(lambda a, b: jnp.matmul(b, a), other)

    def __neg__(self):
        return self._new(-self.data)

    def __pos__(self):
        return self

    def __abs__(self):
        return self._new(jnp.abs(self.data))

    # ### Pointwise functions
    def map(self, fn, *args, **kwargs):
        """
        Apply a function of one point to all the points.

        Parameters
        ----------
        fn : callable
            Function ``fn(value, *args, **kwargs)`` of the value at one point,
            ``(*vshape)``. It is vectorized by :func:`jax.vmap`, so it is
            written with :mod:`jax.numpy`. It returns an array, or a tuple or
            another pytree of arrays.
        *args, **kwargs
            Additional arguments. For a field, the function gets its value at
            the point. Anything else is passed as it is.

        Returns
        -------
        Field
            Field of the results, or a pytree of fields if the function returns
            one. It is of the kind of this field, or a gField if fields of
            different kinds are given.

        Raises
        ------
        ValueError
            If the fields have different points.

        Examples
        --------
        The vectors ``0.1 k n`` are computed from a field ``k`` and a constant
        vector ``n``, followed by their lengths:

        >>> import jax.numpy as jnp
        >>> from fempy import eField, nField, shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> k = eField(d, [10.0, 20.0])
        >>> s = k.map(lambda k, n: k * 0.1 * n, jnp.array([1.0, 0.0]))
        >>> print(s[:])
        [[1. 0.]
         [2. 0.]]
        >>> print(s.map(jnp.linalg.norm)[:])
        [1. 2.]
        """
        given = {**dict(enumerate(args)), **kwargs}
        names = [k for k, a in given.items() if isinstance(a, Field)]
        fields = _promote([self] + [given[k] for k in names])
        self = fields[0]
        if any(f.pshape != self.pshape for f in fields):
            raise ValueError("map over fields of different point shapes")

        def point(value, *values):
            full = {**given, **dict(zip(names, values))}
            return fn(value, *(full[i] for i in range(len(args))),
                      **{k: full[k] for k in kwargs})

        flat = [f.data.reshape((-1,) + f.vshape) for f in fields]
        out = jax.vmap(point)(*flat)
        pshape = self.pshape
        return jax.tree.map(
            lambda o: self._new(o.reshape(pshape + o.shape[1:])), out)

    # ### Transfers
    @property
    def onconec(self):
        """Values at the nodes of each element, an array ``(nelem, nenod,
        *vshape)``.

        The values of a field that is not an nField are first projected to the
        nodes.
        """
        return self.onnodes.data[self.domain.jconec]

    @property
    def onfaces(self):
        """Field on the faces of all the elements.

        It is as :attr:`onboundary`, but on ``domain.faces``. Thus, the values
        on both sides of an interior face are known, such as for the jump of an
        eField between two elements.
        """
        return self._onfaces(self.domain.faces)

    @property
    def onboundary(self):
        """Field on the boundary of the domain.

        An nField has the same values there, as the boundary has the same
        nodes. The values of an eField are those of the element of each face.
        A gField is averaged over the elements first. Its values on the
        boundary are thus the means of the elements there, not extrapolated
        values.

        Examples
        --------
        The mean temperature of the right side of a plate, and the integral
        over the whole boundary, are:

        >>> from fempy import nField, shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> T = nField(d, d.x[:, 0]).onboundary
        >>> float(T.subfield("right").average), float(T.integrate())
        (2.0, 6.0)
        """
        return self._onfaces(self.domain.boundary)

    def _onfaces(self, faces):
        if faces is None:
            raise ValueError("domain of point elements has no faces")
        return self.onelems._onfaces(faces).ongauss

    # ### Reductions over the points
    # (the methods of NumPy without its arguments: np.min(f) and others
    # are errors, f.min() is per component)
    def _points(self):
        """The values at the points of the field's own domain."""
        return self.data

    def _reduced(self, op):
        return op(self._points(), axis=tuple(range(self._nprefix)))

    def min(self):
        """
        Return the smallest value over the points.

        Returns
        -------
        array
            Value ``(*vshape)``. For a scalar field it is a number, and for
            others it holds one value for each component.

        Notes
        -----
        The points of an nField are the nodes that its domain uses. This
        matters for a part of a domain, such as its boundary, whose nFields
        have values at all the nodes of the root in ``data``. The same holds
        for :meth:`max`, :meth:`sum` and :meth:`mean`.

        Examples
        --------
        The smallest and the largest coordinates of the nodes of a rectangle,
        and the smallest ones on its right side, are:

        >>> from fempy import nField, shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> u = nField(d, d.x[:])
        >>> print(u.min(), u.max())
        [0. 0.] [2. 1.]
        >>> print(nField(d.boundary["right"], u[:]).min())
        [2. 0.]
        """
        return self._reduced(jnp.min)

    def max(self):
        """
        Return the largest value over the points.

        Returns
        -------
        array
            Value ``(*vshape)``, one for each component (see :meth:`min`).
        """
        return self._reduced(jnp.max)

    def sum(self):
        """
        Return the sum of the values at the points.

        It is the total of values that belong to the points, such as forces at
        the nodes. The total of a density, such as a body force, is its
        integral, :meth:`integrate`.

        Returns
        -------
        array
            Sum ``(*vshape)``, one for each component (see :meth:`min`).

        Examples
        --------
        A traction of 3 acts on the right side of a plate with the height 2.
        The total of its forces at the nodes is:

        >>> from fempy import Load, shapes
        >>> d = shapes.rectangle(1.0, 2.0, nx=2, ny=4)
        >>> print(Load("right", [3.0, 0.0]).vector(d, 0.0).sum())
        [6. 0.]
        """
        return self._reduced(jnp.sum)

    def mean(self):
        """
        Return the mean of the values at the points.

        Each point counts the same. On a mesh of elements of different sizes,
        the mean over the volume, :attr:`average`, differs from it.

        Returns
        -------
        array
            Mean ``(*vshape)``, one for each component (see :meth:`min`).

        Examples
        --------
        On two elements with the lengths 1 and 3, the two means differ:

        >>> from fempy import eField, shapes
        >>> d = shapes.grid([0.0, 1.0, 4.0], [0.0, 1.0])
        >>> e = eField(d, [0.0, 1.0])
        >>> float(e.mean()), float(e.average)
        (0.5, 0.75)
        """
        return self._reduced(jnp.mean)

    # ### Integrals
    def integrate(self):
        """
        Return the integral over the domain.

        Returns
        -------
        array
            Integral by the quadrature of the elements, ``(*vshape)``. It
            includes the measure of the domain, such as the thickness of a
            plate (:meth:`Domain.with_measure
            <fempy.domain.Domain.with_measure>`).

        Examples
        --------
        The integral of ``x y`` over a rectangle is:

        >>> from fempy import shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> xy = d.xg.map(lambda x: x[0] * x[1])
        >>> round(float(xy.integrate()), 12)
        1.0
        """
        g = self.ongauss.data
        w, g = _align(self.domain._gvol, g)
        return (w * g).sum((0, 1))

    @property
    def average(self):
        """Mean over the volume, ``(*vshape)``.

        It is the integral divided by the volume, both with the measure of the
        domain.
        """
        return self.integrate() / self.domain.vol

    def preview(self, name=None):
        """
        Show the field in the window of gmsh.

        It needs gmsh with its graphical interface. A gField is shown by its
        means over the elements.

        Parameters
        ----------
        name : str, optional
            Name of the field in the window. Default is the name of its class.

        See Also
        --------
        fempy.io.write : Fields in a file.
        """
        from fempy.mesh import preview
        preview(self.domain, {name or type(self).__name__: self})


class nField(Field):
    """
    Field of values at the nodes.

    In the elements, the field is interpolated by their shape functions. The
    solutions of the models are nFields.

    Parameters
    ----------
    domain : Domain
        Domain of the field.
    value : array_like, default 0.0
        Values at the nodes, ``(nnode, *vshape)``, or the value of one node,
        ``(*vshape)``, for all of them.
    dtype : optional
        Type of the values. Default is the type of ``value``.

    See Also
    --------
    Field : The indexing, the operators, the reductions and the integrals.

    Notes
    -----
    The nodes are those of the root of the domain, also if the domain is a
    part of it, such as its boundary. Thus, an nField of a body is also an
    nField of its parts, with the same values.

    Examples
    --------
    A displacement and a temperature on a rectangle are created as follows:

    >>> from fempy import nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
    >>> u = nField(d, [0.0, 0.0])
    >>> u.shape, u.vshape
    ((6, 2), (2,))
    >>> T = nField(d, 20.0 + d.x[:, 0])
    >>> print(T["right"])
    [22. 22.]
    """

    _nprefix = 1

    @staticmethod
    def _pshape(domain):
        return (domain.nnode,)

    def _ids(self, name):
        return self.domain.ngroup(name)

    def _points(self):
        # the nodes of the elements: the data have those of the root
        nodes = self.domain.nodes
        if len(nodes) == self.domain.nnode:
            return self.data
        return self.data[jindex(nodes)]

    def subfield(self, key):
        # (the values are shared: the numbers of the nodes are the root's)
        return self._make(self.domain.subdomain(key), self.data)

    @property
    def onnodes(self):
        """Field itself."""
        return self

    @property
    def ongauss(self):
        """Values at the Gauss points, interpolated by the shape functions."""
        d = self.domain
        return gField._make(d, jax.vmap(d.etype.interp)(self.onconec))

    @property
    def onelems(self):
        """Means over the elements of the values at the Gauss points, as in
        :attr:`gField.onelems`."""
        return self.ongauss.onelems

    def _onfaces(self, faces):
        if faces is None:
            raise ValueError("domain of point elements has no faces")
        return self._make(faces, self.data)


class eField(Field):
    """
    Field of one value in each element.

    Parameters
    ----------
    domain : Domain
        Domain of the field.
    value : array_like, default 0.0
        Values in the elements, ``(nelem, *vshape)``, or the value of one
        element, ``(*vshape)``, for all of them.
    dtype : optional
        Type of the values. Default is the type of ``value``.

    See Also
    --------
    Field : The indexing, the operators, the reductions and the integrals.

    Examples
    --------
    A modulus takes another value in a group of elements:

    >>> from fempy import eField, shapes
    >>> d = shapes.rectangle(3.0, 1.0, nx=3, ny=1)
    >>> d = d.with_groups(egroups={"stiff": [1]})
    >>> E = eField(d, 10.0).at["stiff"].set(200.0)
    >>> print(E[:])
    [ 10. 200.  10.]
    """

    _nprefix = 1

    @staticmethod
    def _pshape(domain):
        return (domain.nelem,)

    @property
    def onelems(self):
        """Field itself."""
        return self

    @property
    def ongauss(self):
        """Values at the Gauss points, the same in each element."""
        d = self.domain
        data = jnp.broadcast_to(self.data[:, None],
                                (d.nelem, d.ngauss) + self.vshape)
        return gField._make(d, data)

    @property
    def onnodes(self):
        """Values projected to the nodes, as by :attr:`gField.onnodes`: the
        means over the elements at each node."""
        return self.ongauss.onnodes

    def _onfaces(self, faces):
        if faces is None:
            raise ValueError("domain of point elements has no faces")
        return self._make(faces, self.data[jindex(faces.pelem)])


class gField(Field):
    """
    Field of values at the Gauss points.

    The gradients of nFields, the strains and the stresses are gFields.

    Parameters
    ----------
    domain : Domain
        Domain of the field.
    value : array_like, default 0.0
        Values at the Gauss points, ``(nelem, ngauss, *vshape)``, or the
        value of one point, ``(*vshape)``, for all of them. An array
        ``(nelem,)`` of one value per element would be taken as a vector at
        each point. Such values are given as ``eField(domain,
        value).ongauss``.
    dtype : optional
        Type of the values. Default is the type of ``value``.

    See Also
    --------
    Field : The indexing, the operators, the reductions and the integrals.

    Examples
    --------
    The gradient of an nField is a gField:

    >>> from fempy import grad, nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
    >>> g = grad(nField(d, 3.0 * d.x[:, 0]))
    >>> g
    gField(vshape=(2,), Domain(quad4, nelem=2, ndime=2))
    >>> g.shape
    (2, 4, 2)
    """

    _nprefix = 2

    @staticmethod
    def _pshape(domain):
        return (domain.nelem, domain.ngauss)

    @property
    def ongauss(self):
        """Field itself."""
        return self

    @property
    def onelems(self):
        """Means over the elements, weighted by the volume with the measure of
        the domain."""
        w, g = _align(self.domain._gvol, self.data)
        return eField._make(self.domain, (w * g).sum(1) / w.sum(1))

    @property
    def onnodes(self):
        r"""Values projected to the nodes, such as those of a stress for a
        plot.

        The value at the node :math:`i` is a weighted mean of the values at the
        Gauss points :math:`g` of its elements,

        .. math::

            f_i = \frac{\sum_g |N_i(\mathbf{x}_g)|\, w_g\, f_g}
                       {\sum_g |N_i(\mathbf{x}_g)|\, w_g},

        with the shape functions :math:`N_i` and the volumes :math:`w_g` of the
        points in the mesh. For linear elements, this is the lumped projection
        in :math:`L_2`. The mean has positive weights for all the elements, so
        that the values stay between those at the Gauss points. The values are
        smoothed, so a linear field is not reproduced at the boundary.

        The nodes that the domain does not use are 0. At the interface of two
        materials, the values of both are mixed. They are kept apart by a
        projection for each material, such as ``f.subfield("steel").onnodes``.

        Examples
        --------
        A field that is 1 and 3 in two elements is projected to the nodes, on
        the whole domain and on the first element only:

        >>> from fempy import eField, shapes
        >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
        >>> d = d.with_groups(egroups={"a": [0], "b": [1]})
        >>> f = eField(d, [1.0, 3.0]).ongauss
        >>> print(f.onnodes[:])
        [1. 1. 2. 2. 3. 3.]
        >>> print(f.subfield("a").onnodes[:])
        [1. 1. 1. 1. 0. 0.]
        """
        d = self.domain
        w = jnp.abs(d.etype.gshp)[None] * d._gvol0[..., None]  # (e, g, n)
        en =jnp.einsum("egn,eg...->en...", w, self.data)
        num = jnp.zeros((d.nnode,) + self.vshape, self.data.dtype)
        c = d.jconec
        num = num.at[c].add(en)
        den = jnp.zeros(d.nnode, w.dtype).at[c].add(w.sum(1))
        den, num = _align(den, num)
        safe = jnp.where(den > 0, den, 1.0)
        return nField._make(d, jnp.where(den > 0, num / safe, 0.0))


class _At:
    def __init__(self, field):
        self.field = field

    def __getitem__(self, key):
        return _AtRef(self.field, self.field._key(key))


class _AtRef:
    def __init__(self, field, key):
        self.field, self.key = field, key

    def _apply(self, method, value, **kwargs):
        ref = self.field.data.at[self.key]
        return self.field._new(getattr(ref, method)(value, **kwargs))

    def get(self, **kwargs):
        return self.field.data.at[self.key].get(**kwargs)

    def set(self, value, **kwargs):
        return self._apply("set", value, **kwargs)

    def add(self, value, **kwargs):
        return self._apply("add", value, **kwargs)

    def multiply(self, value, **kwargs):
        return self._apply("multiply", value, **kwargs)

    def divide(self, value, **kwargs):
        return self._apply("divide", value, **kwargs)

    def power(self, value, **kwargs):
        return self._apply("power", value, **kwargs)

    def min(self, value, **kwargs):
        return self._apply("min", value, **kwargs)

    def max(self, value, **kwargs):
        return self._apply("max", value, **kwargs)


# ### Functions
def onnodes(f):
    """Project a field to the nodes, as ``f.onnodes``."""
    return f.onnodes


def onelems(f):
    """Return the means of a field over the elements, as ``f.onelems``."""
    return f.onelems


def ongauss(f):
    """Return the values of a field at the Gauss points, as ``f.ongauss``."""
    return f.ongauss


def onconec(f):
    """Return the values of a field at the nodes of each element, as
    ``f.onconec``."""
    return f.onconec


def onfaces(f):
    """Return a field on the faces of all the elements, as ``f.onfaces``."""
    return f.onfaces


def onboundary(f):
    """Return a field on the boundary of its domain, as ``f.onboundary``."""
    return f.onboundary


def integrate(f):
    """Integrate a field over its domain, as ``f.integrate()``."""
    return f.integrate()


def grad(f):
    r"""
    Compute the gradient of an nField.

    Parameters
    ----------
    f : nField
        Field, with values of any shape.

    Returns
    -------
    gField
        Derivatives at the Gauss points, with the axis of the coordinates
        last, ``(nelem, ngauss, *vshape, ndime)``. For a vector, they are
        :math:`\partial u_i / \partial x_j`. On elements of fewer dimensions
        than the space, such as on a boundary, the gradient is its part
        tangent to the elements.

    Raises
    ------
    TypeError
        If the field is not an nField.

    Examples
    --------
    The displacement of a simple shear is ``u = (0.1 y, 0)``. Its gradient
    at the first Gauss point is:

    >>> import numpy as np
    >>> from fempy import grad, nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
    >>> u = nField(d, d.x[:] @ np.array([[0.0, 0.0], [0.1, 0.0]]))
    >>> print(grad(u)[0, 0].round(12))
    [[0.  0.1]
     [0.  0. ]]
    """
    if not isinstance(f, nField):
        raise TypeError("grad needs an nField (use onnodes first)")
    d = f.domain

    return gField._make(d, jax.vmap(d.etype.grad)(d._ecoors, f.onconec))


def div(f):
    r"""
    Compute the divergence of an nField.

    Parameters
    ----------
    f : nField
        Field of vectors or of tensors, with the size ``ndime`` of the last
        axis.

    Returns
    -------
    gField
        Divergence at the Gauss points. It is :math:`\partial u_i /
        \partial x_i` for a vector, and :math:`\partial \sigma_{ij} /
        \partial x_j` for a tensor.

    Raises
    ------
    ValueError
        If the last axis of the values does not have the size ``ndime``.
    TypeError
        If the field is not an nField.

    Examples
    --------
    The divergence of the position vector in the plane is 2:

    >>> from fempy import div, nField, shapes
    >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
    >>> print(div(nField(d, d.x[:])).average.round(12))
    2.0
    """
    if not f.vshape or f.vshape[-1] != f.domain.ndime:
        raise ValueError("div needs the last value axis of size ndime")
    g = grad(f)
    return g._new(jnp.trace(g.data, axis1=-2, axis2=-1))


__all__ = ["Field", "nField", "eField", "gField", "grad", "div",
           "integrate", "onnodes", "onelems", "ongauss", "onconec",
           "onfaces", "onboundary"]
