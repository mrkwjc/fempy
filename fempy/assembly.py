r"""
Assembly of vectors and sparse matrices from kernels.

The vectors and the matrices of the finite element method are assembled here
from a *kernel*, the contribution of one element. The module offers the
following functions:

- :func:`residual` assembles the vector ``r(u)`` of a kernel for an unknown
  field ``u``.
- :func:`tangent` assembles its tangent ``dr/du``, a sparse :class:`Matrix`.
- :func:`load` assembles the loads, which do not depend on the unknown.
- :func:`functional` assembles the integral of a function of the unknown.

The models of :mod:`fempy.model` assemble their systems in this way. The
functions here are for problems written directly as integrands.

A kernel is usually built from an integrand at one Gauss point:

- :func:`energy` builds it from an energy density ``psi(u, gu, x, *params)``,
  whose residual is the derivative of the energy.
- :func:`weak` builds it from a weak form ``f(v, gv, u, gu, x, *params)``,
  linear in the test function.

Here ``u`` and ``gu`` are the value and the gradient of the unknown at the
point, with the derivatives along the last axis. ``v`` and ``gv`` are those of
the test function, and ``x`` are the coordinates of the point. The parameters
``*params`` of the assembly are passed on to the integrand as follows:

- An :class:`~fempy.fields.nField` is interpolated at the point.
- An :class:`~fempy.fields.eField` is passed as its value at the element.
- A :class:`~fempy.fields.gField` is passed as its value at the point.
- Anything else, such as a number, is passed as it is.

The integrals take the measure :math:`\chi` of the domain, :math:`dV = \chi \,
d\Omega`, where :math:`d\Omega` is the element of the mesh. The measure is a
thickness, ``2 pi r`` of an axisymmetric domain or the area of the
cross-section of a bar (see :meth:`Domain.with_measure
<fempy.domain.Domain.with_measure>`). The integrands are thus written per unit
volume.

A kernel may also be any function of one element, ``kernel(etype, xe, ue,
*pe)``. It returns the residual of the element ``(nenod, *vshape)`` from the
element type, the coordinates of its nodes ``xe`` ``(nenod, ndime)`` and the
values of the unknown at them ``ue`` ``(nenod, *vshape)``. Its parameters are
passed per element:

- An nField is passed as its values at the element's nodes.
- An eField is passed as its value at the element.
- A gField is passed as its values at the Gauss points.

Such a kernel integrates itself, and the measure of the domain is given to it
as a parameter, ``d.measure``. Its tangent is the derivative of the whole
element by forward-mode differentiation.

The unknown is an nField of any value shape, with ``k`` values per node. The
degrees of freedom are numbered node by node, ``a * k + i`` for the node ``a``,
over the nodes of the root domain. Assembling on a subdomain, on faces or on
the boundary thus gives vectors and matrices in the same numbering, which add
to those of the domain. Examples are the terms of convection or of springs on a
boundary. The residual is that of the kernel alone, for an energy the internal
forces. The loads are assembled by :func:`load` and subtracted.

The tangent of an integrand is computed at the Gauss points. The derivatives of
the integrand with respect to the value and the gradient of the unknown are
taken by forward-mode differentiation. They are then contracted with the shape
functions and their gradients. This is about twice as fast as the
differentiation of the whole element, at the cost of larger temporaries.
:func:`set_method` chooses between the two.

The elements of a large mesh are assembled in chunks (by :func:`jax.lax.scan`),
so that the temporaries of only one chunk exist at a time. Their size is set by
:func:`set_chunk_memory`, or for a call by ``batch_size``. The kernels are
evaluated again in a reverse pass of differentiation, rather than keeping their
temporaries (:func:`jax.checkpoint`). The assembly is differentiable with
respect to the unknown, the parameters and the coordinates of the nodes, and
runs inside :func:`jax.jit`.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from fempy._jax import einsum, jindex
from fempy.fields import Field, eField, nField
from fempy.pytree import Pytree

__all__ = ["energy", "weak", "residual", "tangent", "load", "functional",
           "average_stress", "set_method", "set_chunk_memory", "Matrix"]


# ### Integrands
#
# Two ways to differentiate an integrand (same results):
#
#   'element' - the element residual is computed by AD of the element
#               energy / weak form; the tangent by jacfwd of the element
#               residual (nenod*k directions through the whole element)
#   'point'   - derivatives of the integrand at each Gauss point with
#               respect to Z = [u, grad u] (k, 1 + ndim), contracted with
#               the basis Phi = [N, grad N] (nenod, 1 + ndim):
#                   r_ni   = sum_g dv Phi_np S_ip
#                   K_nimj = sum_g dv Phi_np H_ipjq Phi_mq
#               (S = d f / d Z, H = d S / d Z); much less work for the
#               tangent (~2x faster on GPUs and CPUs, jax 0.11; see
#               benchmarks/assembly_methods*), but larger temporaries
#               (cap them with batch_size). The default, see set_method.

_METHOD = "point"
_METHODS = ("element", "point")


def set_method(method):
    """
    Set the default way of differentiating integrands.

    The kernels of :func:`energy` and :func:`weak` differentiate their
    integrands in one of two ways, with the same results:

    - "point": at the Gauss points. The derivatives of the integrand with
      respect to the value and the gradient of the unknown are taken at each
      point and contracted with the shape functions. This is the default, and
      it is about twice as fast.
    - "element": as whole elements. The residual of the element is
      differentiated, which takes less memory.

    Parameters
    ----------
    method : {"point", "element"}
        New default.

    Returns
    -------
    str
        Previous default.

    Raises
    ------
    ValueError
        If the method is not known.

    Notes
    -----
    Kernels made with their own ``method`` keep it. This includes the kernels
    of a :class:`~fempy.model.Model`, i.e. of its materials, loads, boundary
    terms and masses, which always use "point". The default takes effect
    when a function is traced next. Functions already compiled by
    :func:`jax.jit` keep theirs.

    Examples
    --------
    The default is changed to "element" and then restored:

    >>> from fempy.assembly import set_method
    >>> old = set_method("element")
    >>> old
    'point'
    >>> set_method(old)
    'element'
    """
    global _METHOD
    if method not in _METHODS:
        raise ValueError(f"method must be one of {_METHODS}, got {method!r}")
    old, _METHOD = _METHOD, method
    return old


# ### Chunks of elements
#
# The element kernels of a large mesh are evaluated in chunks (lax.scan in
# _scatter), so that the temporaries of one chunk only exist at a time: the
# basis Phi at the Gauss points and the element matrices of the "point"
# method take several kB per element (6 kB for a hexahedron of heat), a
# hundred times the solution. The size of a chunk follows from the
# intermediates of the kernel of one element (their sum in its jaxpr, an
# upper bound: XLA fuses most of them, ~15x less for HEX8) within
# _CHUNK_MEMORY. Measured (heat, 1M nodes, GPU): chunks of 16k-65k elements
# cut the peak memory of the system 3x at the same time; the remat of the
# kernel (jax.checkpoint in _scatter) that of a reverse pass, which kept
# Phi for the transposition.

_CHUNK_MEMORY = 2 * 2 ** 30     # bytes of a chunk's estimated intermediates
_CHUNK_MIN = 1024               # elements: never fewer per chunk


def set_chunk_memory(nbytes):
    """
    Set the memory of the chunks in which large meshes are assembled.

    The element kernels of a mesh are evaluated in chunks of elements, so
    that the temporaries of one chunk only exist at a time. Its size is set
    by the intermediates of the kernel of one element, estimated from its
    computation, within the memory given here. The default is 2 GiB of this
    estimate, which is an upper bound. The temporaries actually allocated
    are about an order of magnitude smaller. The chunks have at least 1024
    elements, and smaller meshes are assembled at once.

    Parameters
    ----------
    nbytes : int or None
        Memory of the estimated intermediates of one chunk. None assembles
        every mesh at once, which is somewhat faster for small meshes but
        takes more memory for large ones.

    Returns
    -------
    int or None
        Previous value.

    Raises
    ------
    ValueError
        If ``nbytes`` is not positive.

    Notes
    -----
    The ``batch_size`` of :func:`residual`, :func:`tangent` and :func:`load`
    sets the number of elements per chunk for a call. The value takes effect
    when a function is traced next. Functions already compiled by
    :func:`jax.jit` keep theirs.

    Examples
    --------
    The chunks are turned off and then restored:

    >>> from fempy.assembly import set_chunk_memory
    >>> old = set_chunk_memory(None)
    >>> old == 2 * 2**30
    True
    >>> set_chunk_memory(old) is None
    True
    """
    global _CHUNK_MEMORY
    if nbytes is not None:
        nbytes = int(nbytes)
        if nbytes <= 0:
            raise ValueError(f"chunk memory must be positive, got {nbytes}")
    old, _CHUNK_MEMORY = _CHUNK_MEMORY, nbytes
    return old


def _intermediates(jaxpr):
    """Bytes of all the values computed in a jaxpr, its inner jaxprs
    included once (an upper bound of its temporaries)."""
    total = 0
    for e in jaxpr.eqns:
        for v in e.outvars:
            a = v.aval
            if hasattr(a, "shape") and hasattr(a, "dtype"):
                total += int(np.prod(a.shape)) * np.dtype(a.dtype).itemsize
        for p in e.params.values():
            for sub in p if isinstance(p, (list, tuple)) else (p,):
                sub = getattr(sub, "jaxpr", sub)
                if hasattr(sub, "eqns"):
                    total += _intermediates(sub)
    return total


def _chunk_size(fn, args, nelem):
    """Elements per chunk of fn over 'args' (pytrees, e.g. a PointInput's
    (Z, x), whose leaves have a leading axis of nelem elements) within
    _CHUNK_MEMORY, or None: all at once."""
    if _CHUNK_MEMORY is None or nelem <= _CHUNK_MIN:
        return None
    one = jax.tree.map(lambda a: jax.ShapeDtypeStruct(
        jnp.shape(a)[1:], jnp.result_type(a)), args)
    per = _intermediates(jax.make_jaxpr(fn)(*one).jaxpr)
    size = max(_CHUNK_MIN, _CHUNK_MEMORY // max(per, 1))
    return None if size >= nelem else size


def _merge(u, gu):
    """Z = [u, grad u], (k, 1 + ndim), from u (*v) and gu (*v, ndim)."""
    k = u.size
    return jnp.concatenate([u.reshape(k, 1), gu.reshape(k, -1)], axis=1)


def _split(Z, vshape):
    """Inverse of _merge."""
    return Z[:, 0].reshape(vshape), Z[:, 1:].reshape(vshape + (-1,))


def _dv(etype, xe, m=None):
    """The integration weights of an element's Gauss points: the
    geometric ones times the domain's measure m at them (None: 1)."""
    dv = etype.gvol(xe)
    return dv if m is None else dv * m


class _Integrand:
    """Element kernel built from an integrand of one Gauss point."""

    gauss = True  # assembly passes field parameters at the Gauss points

    def __init__(self, fn, method=None):
        if method is not None and method not in _METHODS:
            raise ValueError(f"method must be one of {_METHODS}, "
                             f"got {method!r}")
        self.fn = fn
        self._method = method

    @property
    def method(self):
        """Differentiation method: own, else the default (set_method)."""
        return self._method or _METHOD

    @staticmethod
    def _points(etype, xe, ue, m=None):
        """Values, gradients, coordinates and weights at Gauss points
        (m: the domain's measure at them, None: 1)."""
        return (etype.interp(ue), etype.grad(xe, ue), etype.interp(xe),
                _dv(etype, xe, m))

    @staticmethod
    def _sum(values, dv):
        """Integral of the point values: they must be scalars."""
        if values.ndim != 1:
            raise ValueError("the integrand must return a scalar, got shape "
                             f"{values.shape[1:]}")
        return jnp.dot(values, dv)

    # point method
    def _point_S(self, Z, x, vals, rebuild, vshape):
        """d f / d Z at one point, (k, P)."""
        raise NotImplementedError

    @staticmethod
    def _basis(etype, xe, m=None):
        """Phi = [N, grad N] weighted by dv, and Phi: (g, n, P) each."""
        N = etype.gshp
        Phi = jnp.concatenate([N[:, :, None], etype.gnk(xe)], axis=2)
        return Phi * _dv(etype, xe, m)[:, None, None], Phi

    def _point_Z(self, etype, xe, ue):
        ug, gu = etype.interp(ue), etype.grad(xe, ue)
        return jax.vmap(_merge)(ug, gu), etype.interp(xe)

    def _point_residual(self, etype, xe, ue, vals, rebuild,
                        magnitude=False, m=None):
        vshape = ue.shape[1:]
        W, _ = self._basis(etype, xe, m)
        Z, xg = self._point_Z(etype, xe, ue)
        S = jax.vmap(lambda Z, x, *v: self._point_S(Z, x, v, rebuild,
                                                    vshape))(Z, xg, *vals)
        g, n, P = W.shape
        # r[n, i] = sum_{g, p} W[g, n, p] S[g, i, p]
        Wm = W.transpose(1, 0, 2).reshape(n, g * P)
        Sm = S.transpose(0, 2, 1).reshape(g * P, -1)
        r = (Wm @ Sm).reshape(ue.shape)
        if not magnitude:
            return r
        return r, (jnp.abs(Wm) @ jnp.abs(Sm)).reshape(ue.shape)

    def magnitude(self, etype, xe, ue, vals=(), rebuild=tuple, m=None):
        """(element residual, its force scale): the sums of the absolute
        terms at the Gauss points (point method; the element method: of
        the element's residual), the scale of its round-off (terms that
        cancel within an element: a stress without strain, e.g. an
        initial stress)."""
        if self.method == "point":
            return self._point_residual(etype, xe, ue, vals, rebuild, True,
                                        m)
        r = self(etype, xe, ue, vals, rebuild, m)
        return r, jnp.abs(r)

    def tangent(self, etype, xe, ue, vals=(), rebuild=tuple, m=None):
        """Element tangent blocks (nenod*nenod, k, k), point method."""
        vshape = ue.shape[1:]
        W, Phi = self._basis(etype, xe, m)
        Z, xg = self._point_Z(etype, xe, ue)

        def H(Z, x, *v):
            return jax.jacfwd(lambda Z: self._point_S(Z, x, v, rebuild,
                                                      vshape))(Z)

        Hg = jax.vmap(H)(Z, xg, *vals)                  # (g, i, p, j, q)
        g, n, P = W.shape
        k = Hg.shape[1]
        BW = einsum("gnp,gipjq->gqnij", W, Hg)
        # K[m, (n, i, j)] = sum_{g, q} Phi[g, m, q] BW[g, q, n, (i, j)]
        K = Phi.transpose(1, 0, 2).reshape(n, g * P) @ \
            BW.reshape(g * P, n * k * k)
        return K.reshape(n, n, k, k).transpose(1, 0, 2, 3).reshape(
            n * n, k, k)

    def __call__(self, etype, xe, ue, vals=(), rebuild=tuple, m=None):
        """Element residual (nenod, *v); m: the domain's measure at the
        Gauss points (None: 1)."""
        if self.method == "point":
            return self._point_residual(etype, xe, ue, vals, rebuild, m=m)
        return self._element_residual(etype, xe, ue, vals, rebuild, m)


class _Energy(_Integrand):
    def total(self, etype, xe, ue, vals=(), rebuild=tuple, m=None):
        """Energy of the element."""
        ug, gu, xg, dv = self._points(etype, xe, ue, m)

        def point(u, gu, x, *vals):
            return self.fn(u, gu, x, *rebuild(vals))

        return self._sum(jax.vmap(point)(ug, gu, xg, *vals), dv)

    def _element_residual(self, etype, xe, ue, vals, rebuild, m=None):
        return jax.grad(self.total, argnums=2)(etype, xe, ue, vals, rebuild,
                                               m)

    def _point_S(self, Z, x, vals, rebuild, vshape):
        def psi(Z):
            out = self.fn(*_split(Z, vshape), x, *rebuild(vals))
            if jnp.ndim(out) != 0:
                raise ValueError("the integrand must return a scalar, got "
                                 f"shape {jnp.shape(out)}")
            return out
        return jax.grad(psi)(Z)


class _Weak(_Integrand):
    def _element_residual(self, etype, xe, ue, vals, rebuild, m=None):
        ug, gu, xg, dv = self._points(etype, xe, ue, m)

        def form(ve):  # linear in ve: the gradient is the residual
            vg, gv = etype.interp(ve), etype.grad(xe, ve)

            def point(v, gv, u, gu, x, *vals):
                return self.fn(v, gv, u, gu, x, *rebuild(vals))

            return self._sum(jax.vmap(point)(vg, gv, ug, gu, xg, *vals),
                             dv)

        return jax.grad(form)(jnp.zeros_like(ue))

    def _point_S(self, Z, x, vals, rebuild, vshape):
        u, gu = _split(Z, vshape)

        def f(Y):  # linear in the test function Y = [v, grad v]
            out = self.fn(*_split(Y, vshape), u, gu, x, *rebuild(vals))
            if jnp.ndim(out) != 0:
                raise ValueError("the integrand must return a scalar, got "
                                 f"shape {jnp.shape(out)}")
            return out
        return jax.grad(f)(jnp.zeros_like(Z))


def energy(psi, method=None):
    """
    Return a kernel of an energy density.

    The residual of the kernel is the derivative of the energy ``int psi dV``
    with respect to the values of the unknown at the nodes, such as the
    internal forces of an elastic body. Its tangent is the second derivative,
    which is symmetric.

    Parameters
    ----------
    psi : callable
        Energy density at a Gauss point, ``psi(u, gu, x, *params)``, a scalar.
        ``u`` and ``gu`` are the value and the gradient of the unknown, ``x``
        the coordinates of the point and ``params`` the parameters of the
        assembly (see :mod:`fempy.assembly`).
    method : {"point", "element"}, optional
        Way of differentiating the density (see :func:`set_method`). By
        default, the default of set_method at the time of the assembly.

    Returns
    -------
    callable
        Kernel, for :func:`residual` and :func:`tangent`.

    Raises
    ------
    ValueError
        If the method is not known. The assembly raises it if the density is
        not a scalar.

    See Also
    --------
    weak : Return a kernel of a weak form.

    Examples
    --------
    Linear elasticity in two dimensions is taken, with the Lamé constants as
    parameters. Under a uniform strain ``eps``, the internal forces of a square
    give its stress, ``lam tr(eps) I + 2 mu eps`` (see :func:`average_stress`):

    >>> import jax.numpy as jnp
    >>> import numpy as np
    >>> from fempy import nField, shapes, tensor as T
    >>> from fempy.assembly import average_stress, energy, residual
    >>> def psi(u, gu, x, lam, mu):
    ...     eps = T.sym(gu)
    ...     return 0.5 * lam * T.tr(eps) ** 2 + mu * T.ddot(eps, eps)
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> eps = jnp.array([[1e-3, 0.0], [0.0, 0.0]])
    >>> u = nField(d, d.coors @ eps.T)
    >>> r = residual(d, energy(psi), u, 2.0, 1.0)
    >>> print(np.round(average_stress(r), 12))
    [[0.004 0.   ]
     [0.    0.002]]
    """
    return _Energy(psi, method)


def weak(f, method=None):
    """
    Return a kernel of a weak form.

    The residual of the kernel is the integral of the weak form with each shape
    function ``N_a`` as the test function, ``r_a = int f(N_a, grad N_a, u, gu,
    x) dV``. Its tangent is the derivative of the residual with respect to the
    values of the unknown at the nodes.

    Parameters
    ----------
    f : callable
        Weak form at a Gauss point, ``f(v, gv, u, gu, x, *params)``, a scalar
        linear in the test function. ``v`` and ``gv`` are the value and the
        gradient of the test function, and ``u`` and ``gu`` those of the
        unknown. ``x`` are the coordinates of the point and ``params`` the
        parameters of the assembly (see :mod:`fempy.assembly`).
    method : {"point", "element"}, optional
        Way of differentiating the form (see :func:`set_method`). By default,
        the default of set_method at the time of the assembly.

    Returns
    -------
    callable
        Kernel, for :func:`residual` and :func:`tangent`.

    Raises
    ------
    ValueError
        If the method is not known. The assembly raises it if the form is not a
        scalar.

    See Also
    --------
    energy : Return a kernel of an energy density.

    Notes
    -----
    A weak form need not derive from an energy, as that of advection. Its
    tangent need not then be symmetric.

    Examples
    --------
    Steady heat conduction in a bar, ``-k T'' = s``, with the ends at ``T =
    0``, is solved by one linear solve. The temperature is ``T = s x (1 - x) /
    (2 k)``:

    >>> import numpy as np
    >>> from fempy import nField, shapes
    >>> from fempy.assembly import residual, tangent, weak
    >>> from fempy.solvers import dofs, solve
    >>> def heat(v, gv, u, gu, x, k, s):
    ...     return k * gu @ gv - s * v
    >>> d = shapes.line(1.0, nx=4, etype="line3")
    >>> T = nField(d, 0.0)
    >>> r = residual(d, weak(heat), T, 2.0, 8.0)
    >>> K = tangent(d, weak(heat), T, 2.0, 8.0)
    >>> dT = solve(K, r, np.r_[dofs(T, "left"), dofs(T, "right")])
    >>> print(np.round(dT[:], 12))
    [0.      0.21875 0.375   0.46875 0.5     0.46875 0.375   0.21875 0.     ]
    """
    return _Weak(f, method)


class PointInput(Pytree):
    """
    A parameter of an integrand computed at each Gauss point from an
    nField 'field': at(w, gw, x), w and gw the field's value and gradient
    (axis last; None without 'grad') at the point, x its coordinates.
    The assembly passes Z = [w, grad w] and x to the integrand, which
    calls at(): so cross_tangent differentiates through it (the
    coupling fields of fempy.materials.Input).
    """

    grad = True             # (class attribute: also the gradient)

    def __init__(self, field):
        self.field = field

    def at(self, w, gw, x):
        return w

    def _point(self, Z, x):
        vshape = self.field.vshape
        if not self.grad:
            return self.at(Z[:, 0].reshape(vshape), None, x)
        return self.at(*_split(Z, vshape), x)


def _source(d, p):
    """The domain a PointInput's field is interpolated on: its own (d's
    elements and Gauss points: d itself, its linear() or the quadratic
    one; Taylor-Hood fields)."""
    f = p.field
    if not isinstance(f, nField):
        raise ValueError("a PointInput needs a node field")
    s = f.domain
    if s is d:
        return d
    if f.pshape != (d.nnode,) or s.nelem != d.nelem or \
            s.ngauss != d.ngauss:
        raise ValueError("a PointInput's field must be on the domain or "
                         "on one of the same elements and Gauss points "
                         "(Domain.linear)")
    return s


def _point_inputs(d, p):
    """(Z (nelem, ngauss, k, 1 + ndim or 1), x (nelem, ngauss, ndim)) of
    a PointInput on d (interpolated on its field's own domain)."""
    f = p.field
    d = _source(d, p)
    et = d.etype
    a = f.data[d.jconec]
    xe = d._ecoors
    if p.grad:
        Z = jax.vmap(lambda xe, ae: jax.vmap(_merge)(
            et.interp(ae), et.grad(xe, ae)))(xe, a)
    else:
        def values(ae):
            v = et.interp(ae)
            return v.reshape(v.shape[0], -1, 1)
        Z = jax.vmap(values)(a)
    return Z, jax.vmap(et.interp)(xe)


# ### Per-element arguments
def _check_u(d, u):
    if not isinstance(u, nField):
        raise TypeError(f"the unknown must be an nField, got {type(u)}")
    if u.pshape != (d.nnode,):
        raise ValueError("the unknown is not a node field of this domain")


def _element_args(d, kernel, u, params):
    """
    Element residual fn(xe, ue, *vals), element tangent kfn (same
    arguments; None: by jacfwd of fn) and their per-element arguments.
    Fields among 'params' become per-element arrays 'vals' (leading axis
    nelem); the other parameters are closed over.
    """
    gauss = getattr(kernel, "gauss", False)
    pos, arrays = [], []
    for i, p in enumerate(params):
        if isinstance(p, PointInput):
            if not gauss:
                raise TypeError(f"parameter {i}: a PointInput needs a "
                                "kernel of a point integrand (energy, weak)")
            pos.append(i)
            arrays.append(_point_inputs(d, p))
            continue
        if not isinstance(p, Field):
            continue
        if isinstance(p, nField):
            if p.pshape != (d.nnode,):
                raise ValueError(f"parameter {i}: not a node field of this "
                                 "domain")
            a = p.data[d.jconec]
            if gauss:
                a = jax.vmap(d.etype.interp)(a)
        else:
            if p.pshape != p._pshape(d):
                raise ValueError(f"parameter {i}: {type(p).__name__} of point "
                                 f"shape {p.pshape}, domain needs "
                                 f"{p._pshape(d)}")
            a = p.data
            if gauss and isinstance(p, eField):
                a = jnp.broadcast_to(a[:, None],
                                     (d.nelem, d.ngauss) + p.vshape)
        pos.append(i)
        arrays.append(a)

    def rebuild(vals):
        full = list(params)
        for i, v in zip(pos, vals):
            p = params[i]
            full[i] = p._point(*v) if isinstance(p, PointInput) else v
        return tuple(full)

    # the domain's measure at the Gauss points (thickness, 2 pi r, ...):
    # the last per-element argument of an integrand's kernel (element
    # kernels integrate themselves: given d.measure as a parameter)
    gm = d._gmeasure if gauss else None
    measured = gm is not None

    def cut(vals):
        return (vals[:-1], vals[-1]) if measured else (vals, None)

    etype = d.etype
    if gauss:
        def fn(xe, ue, *vals):
            vals, m = cut(vals)
            return kernel(etype, xe, ue, vals, rebuild, m)
    else:
        def fn(xe, ue, *vals):
            return kernel(etype, xe, ue, *rebuild(vals))

    if gauss and kernel.method == "point":
        def kfn(xe, ue, *vals):
            vals, m = cut(vals)
            return kernel.tangent(etype, xe, ue, vals, rebuild, m)
    else:
        kfn = None
    if gauss and hasattr(kernel, "magnitude"):
        def mfn(xe, ue, *vals):
            vals, m = cut(vals)
            return kernel.magnitude(etype, xe, ue, vals, rebuild, m)
        fn.magnitude = mfn

    fn.rebuild, fn.pos, fn.cut = rebuild, pos, cut
    return fn, kfn, [d._ecoors, u.data[d.jconec]] + arrays + \
        ([gm] if measured else [])


def _scatter(fn, args, idx, size, batch_size, magnitude=False):
    """
    out[idx[e]] += fn(*args[e]) over all elements e; fn returns an array
    of shape (idx.shape[1], *t), out has shape (size, *t). The elements
    are processed in chunks by lax.scan, of equal sizes up to batch_size
    (None: _chunk_size, by the intermediates of fn; the padding fewer
    elements than chunks: the padded copies cost their evaluation, and
    their scatter to one slot serializes the atomic adds). fn is
    rematerialized (jax.checkpoint): a reverse pass evaluates it again
    rather than keeping its intermediates, e.g. the basis at the Gauss
    points, per element.
    magnitude: also the sum of the absolute element values (fn's own
    'magnitude' where it has one: (value, its scale)), (out, mag).
    """
    nelem = idx.shape[0]
    if magnitude:
        both = getattr(fn, "magnitude", None)

        def fn2(*a):
            if both is not None:        # (the kernel's own: per point)
                return jnp.stack(both(*a))
            v = fn(*a)
            return jnp.stack([v, jnp.abs(v)])
        both = _scatter(lambda *a: jnp.moveaxis(fn2(*a), 0, 1), args, idx,
                        size, batch_size)
        return both[:, 0], both[:, 1]
    if batch_size is None:
        batch_size = _chunk_size(fn, args, nelem)
    kernel = jax.checkpoint(fn)
    if batch_size is None or batch_size >= nelem:
        out = jax.eval_shape(jax.vmap(fn), *args)
        if nelem == 0:
            return jnp.zeros((size,) + out.shape[2:], out.dtype)
        vals = jax.vmap(kernel)(*args)
        return jnp.zeros((size,) + vals.shape[2:], vals.dtype).at[
            jindex(idx)].add(vals)
    nchunk = -(-nelem // batch_size)
    batch_size = -(-nelem // nchunk)
    pad = nchunk * batch_size - nelem
    # padding: copies of element 0, scattered to an extra discarded slot
    # (in idx's own dtype: an int64 padding doubles the pattern's int32
    # slots, a constant of the program, on the host and on the device)
    idx = np.concatenate([idx, np.full((pad, idx.shape[1]), size,
                                       idx.dtype)])
    idx = idx.reshape(nchunk, batch_size, -1)

    def chunks(a):                      # (a leaf of the per-element args)
        a = jnp.concatenate([a, jnp.repeat(a[:1], pad, axis=0)])
        return a.reshape((nchunk, batch_size) + a.shape[1:])
    args = jax.tree.map(chunks, args)
    out = jax.eval_shape(jax.vmap(fn), *jax.tree.map(lambda a: a[0], args))

    def step(acc, chunk):
        i, a = chunk
        return acc.at[i].add(jax.vmap(kernel)(*a)), None

    acc = jnp.zeros((size + 1,) + out.shape[2:], out.dtype)
    acc, _ = jax.lax.scan(step, acc, (jindex(idx), args))
    return acc[:size]


# ### Vectors
def residual(d, kernel, u, *params, batch_size=None, magnitude=False):
    """
    Assemble the residual of a kernel.

    Parameters
    ----------
    d : Domain
        Domain of the assembly: the whole one, a subdomain, faces or a
        boundary.
    kernel : callable
        Kernel, made by :func:`energy` or :func:`weak`, or a function of one
        element (see :mod:`fempy.assembly`).
    u : nField
        Unknown, at the nodes of the root domain.
    *params
        Parameters of the kernel: fields of ``d`` and anything else (see
        :mod:`fempy.assembly`).
    batch_size : int, optional
        Number of the elements assembled at a time. By default, the elements
        of a large mesh are assembled in chunks (see :func:`set_chunk_memory`),
        and those of a small one at once.
    magnitude : bool, default False
        Whether the force scale is returned too. At each degree of freedom, the
        scale is the sum of the absolute values of the contributions. These are
        the contributions of the integrand at the Gauss points, or else of the
        elements. The scale is that of the round-off of the residual, which
        :func:`~fempy.solvers.newton` tests against.

    Returns
    -------
    nField or tuple
        Residual, a field like ``u``. With ``magnitude``, ``(r, scale)``, with
        the scale an array of the shape of ``u``.

    Raises
    ------
    TypeError
        If the unknown is not an nField.
    ValueError
        If the unknown or a field parameter is not a field of the domain, or if
        an integrand is not a scalar.

    See Also
    --------
    tangent : Assemble the derivative of the residual.
    load : Assemble the loads, which the residual does not include.

    Examples
    --------
    The internal forces of the square of :func:`energy` under the stress ``s_xx
    = 0.004`` balance at its ends:

    >>> import jax.numpy as jnp
    >>> from fempy import nField, shapes, tensor as T
    >>> from fempy.assembly import energy, residual
    >>> def psi(u, gu, x, lam, mu):
    ...     eps = T.sym(gu)
    ...     return 0.5 * lam * T.tr(eps) ** 2 + mu * T.ddot(eps, eps)
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> u = nField(d, d.coors @ jnp.array([[1e-3, 0.0], [0.0, 0.0]]))
    >>> r = residual(d, energy(psi), u, 2.0, 1.0)
    >>> print(round(float(r["right"][:, 0].sum()), 12),
    ...       round(float(r["left"][:, 0].sum()), 12))
    0.004 -0.004
    """
    _check_u(d, u)
    fn, _, args = _element_args(d, kernel, u, params)
    out = _scatter(fn, args, np.asarray(d.conec), d.nnode, batch_size,
                   magnitude)
    return (u._new(out[0]), out[1]) if magnitude else u._new(out)


class _Functional:
    """Element kernel: the element integral of a point function."""

    gauss = True
    method = "element"

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, etype, xe, ue, vals=(), rebuild=tuple, m=None):
        ug, gu, xg, dv = _Integrand._points(etype, xe, ue, m)

        def point(u, gu, x, *vals):
            return jnp.asarray(self.fn(u, gu, x, *rebuild(vals)))

        return jnp.tensordot(dv, jax.vmap(point)(ug, gu, xg, *vals), 1)


def functional(d, phi, u, *params):
    """
    Integrate a function of the unknown.

    Parameters
    ----------
    d : Domain
        Domain of the integral: the whole one, a subdomain, faces or a
        boundary.
    phi : callable
        Function at a Gauss point, ``phi(u, gu, x, *params)``, of any value
        shape. ``u`` and ``gu`` are the value and the gradient of the unknown,
        ``x`` the coordinates of the point and ``params`` the parameters (see
        :mod:`fempy.assembly`).
    u : nField
        Unknown, at the nodes of the root domain.
    *params
        Parameters of ``phi``: fields of ``d``, at the Gauss points, and
        anything else.

    Returns
    -------
    array
        Integral ``int phi dV``, of the value shape of ``phi``.

    Raises
    ------
    TypeError
        If the unknown is not an nField.
    ValueError
        If the unknown or a field parameter is not a field of the domain.

    Notes
    -----
    The integral is differentiable with respect to the unknown and the
    parameters. It may thus be, for example, an objective of a design or the
    constraint of a :class:`~fempy.constraints.Lagrange` multiplier.

    Examples
    --------
    The area and the first moments of a rectangle are integrated first:

    >>> import jax
    >>> from fempy import nField, shapes
    >>> from fempy.assembly import functional
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> u = nField(d, 3.0)
    >>> print(functional(d, lambda u, gu, x: 1.0, u),
    ...       functional(d, lambda u, gu, x: x, u))
    2.0 [2. 1.]

    The energy of the constant field ``u = 3``, ``int u^2 / 2 dV``, follows
    with its derivative, whose sum is ``int u dV``:

    >>> def energy(a):
    ...     return functional(d, lambda u, gu, x: 0.5 * u ** 2, u._new(a))
    >>> print(energy(u[:]), jax.grad(energy)(u[:]).sum())
    9.0 6.0
    """
    _check_u(d, u)
    fn, _, args = _element_args(d, _Functional(phi), u, params)
    return jax.vmap(fn)(*args).sum(0)


def average_stress(r, volume=None):
    """
    Return the average of the flux of an energy from its internal forces.

    Let the energy density ``psi`` depend on the unknown only through its
    gradient. The internal forces ``r = residual(d, energy(psi), u)``, without
    loads, then give exactly the integral of the flux conjugate to the
    gradient:

    ``sum_a r_a x_a = int dpsi/d(grad u) dV``

    This holds for any ``u``, since ``r_a = int dpsi/d(grad u) grad N_a dV``
    and ``sum_a N_a x_a = x``. Divided by the volume, the integral is the
    average stress of an elastic body (the first Piola-Kirchhoff stress with
    reference coordinates). For heat conduction, it is minus the average flux.

    Parameters
    ----------
    r : nField
        Internal forces at the nodes ``x_n`` of its domain.
    volume : float, optional
        Volume. By default, that of the domain of ``r``.

    Returns
    -------
    array
        Average, of the shape ``(*vshape, ndime)``.

    Notes
    -----
    In equilibrium, the internal forces are those of the boundary: the
    reactions of supports, ties and multipliers. The average is thus the
    macroscopic stress of a cell under any boundary conditions, such as those
    of :mod:`fempy.homogenization`.

    Examples
    --------
    The stress of an elastic square is given in the example of :func:`energy`.
    Here, heat conduction, ``psi = k |grad T|^2 / 2``, is taken under the
    uniform gradient ``g = (1, 0.5)``. The average is ``k g``, minus the flux:

    >>> import numpy as np
    >>> from fempy import nField, shapes
    >>> from fempy.assembly import average_stress, energy, residual
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2, etype="quad8")
    >>> T = nField(d, d.coors @ np.array([1.0, 0.5]))
    >>> r = residual(d, energy(lambda u, gu, x: gu @ gu), T)
    >>> print(np.round(average_stress(r), 12))
    [2. 1.]
    """
    d = r.domain
    s = jnp.einsum("n...,nj->...j", r.data, d.coors)
    if volume is None:
        volume = eField(d, 1.0).ongauss.integrate()
    return s / volume


# ### Matrices
class Pattern:
    """
    Static node-level sparsity pattern (block CSR) of matrices assembled on
    a domain, the same for any number k of dofs per node: block (i, j)
    couples nodes i and j. 'slots' maps the node pairs of the elements,
    (nelem, nenod*nenod), to block positions. Hashed by identity (static
    pytree data).
    """

    def __init__(self, d):
        c = np.asarray(d.conec)
        nelem, n = c.shape
        self.nnode = d.nnode
        rows = np.repeat(c, n, axis=1)
        cols = np.tile(c, (1, n))
        keys = rows.astype(np.int64) * self.nnode + cols
        uniq, inv = np.unique(keys.ravel(), return_inverse=True)
        r = uniq // self.nnode
        self.indices = (uniq % self.nnode).astype(np.int32)
        self.indptr = np.searchsorted(r, np.arange(self.nnode + 1)).astype(
            np.int32)
        self.rows = r.astype(np.int32)  # row of each block (matvec)
        self.slots = inv.reshape(nelem, n * n).astype(np.int32)
        self.nnzb = len(uniq)
        self._ell = self._transpose = self._diag = None

    @classmethod
    def _from_keys(cls, nnode, keys):
        """Pattern of the sorted unique block keys row * nnode + col."""
        p = object.__new__(cls)
        p.nnode = nnode
        r = keys // nnode
        p.indices = (keys % nnode).astype(np.int32)
        p.indptr = np.searchsorted(r, np.arange(nnode + 1)).astype(np.int32)
        p.rows = r.astype(np.int32)
        p.slots = None
        p.nnzb = len(keys)
        p._ell = p._transpose = p._diag = None
        return p

    def union(self, other):
        """
        (pattern, positions of self's blocks, of other's) of the union,
        cached on self.
        """
        cache = self.__dict__.setdefault("_unions", {})
        hit = cache.get(id(other))
        if hit is None or hit[0] is not other:
            n = self.nnode
            ka = self.rows.astype(np.int64) * n + self.indices
            kb = other.rows.astype(np.int64) * n + other.indices
            keys = np.union1d(ka, kb)
            hit = (other, Pattern._from_keys(n, keys),
                   np.searchsorted(keys, ka).astype(np.int32),
                   np.searchsorted(keys, kb).astype(np.int32))
            cache[id(other)] = hit
        return hit[1:]

    def lookup(self, rows, cols):
        """The block positions of the node pairs (rows[e, a], cols[e, b])
        of each element, (nelem, na * nb); an error if a pair is not in
        the pattern."""
        n = self.nnode
        keys = self.rows.astype(np.int64) * n + self.indices
        q = (rows[:, :, None].astype(np.int64) * n
             + cols[:, None, :]).reshape(len(rows), -1)
        pos = np.searchsorted(keys, q)
        pos = np.minimum(pos, max(keys.size - 1, 0))
        if keys.size == 0 or not np.array_equal(keys[pos], q):
            raise ValueError("Pattern.lookup: node pairs outside the "
                             "pattern")
        return pos.astype(np.int32)

    @staticmethod
    def of(d):
        """Pattern of domain 'd' (cached on its topology)."""
        topo = d._topo
        if topo._pattern is None:
            topo._pattern = Pattern(d)
        return topo._pattern

    @property
    def active(self):
        """Nodes with blocks (used by the domain), bool (nnode,)."""
        return np.diff(self.indptr) > 0

    @property
    def ell(self):
        """
        Rows padded to the same number of blocks w (ELLPACK), (nnode, w)
        arrays: block positions 'slot', their columns 'col' and 'mask'
        (False: padding). The product as gather + dense sum, without the
        scatter of block CSR (~5x faster on GPU). The padding of a row
        points to its own first block and its own node, masked: in the
        transposed product (the reverse mode) its zero updates are
        scattered, and those of all the rows into one block or one node
        serialize the atomic adds (~3x slower with JAX 0.12).
        """
        if self._ell is None:
            cnt = np.diff(self.indptr)
            w = max(int(cnt.max()), 1) if self.nnode else 1
            pos = np.arange(self.nnzb) - self.indptr[self.rows]
            first = np.minimum(self.indptr[:-1], max(self.nnzb - 1, 0))
            slot = np.repeat(first.astype(np.int32)[:, None], w, axis=1)
            slot[self.rows, pos] = np.arange(self.nnzb)
            col = np.repeat(np.arange(self.nnode, dtype=np.int32)[:, None],
                            w, axis=1)
            col[self.rows, pos] = self.indices
            mask = np.zeros((self.nnode, w), bool)
            mask[self.rows, pos] = True
            self._ell = slot, col, mask
        return self._ell

    @property
    def ell_slots(self):
        """The arrays of :attr:`ell` slot-major, (w, nnode) each and
        contiguous: the blocks of one slot of all the rows lie together
        (Matrix._slots)."""
        if getattr(self, "_ell_slots", None) is None:
            self._ell_slots = tuple(np.ascontiguousarray(a.T)
                                    for a in self.ell)
        return self._ell_slots

    @property
    def transpose(self):
        """Position of block (j, i) for each block (i, j), (nnzb,)."""
        if self._transpose is None:
            key = self.rows.astype(np.int64) * self.nnode + self.indices
            tkey = self.indices.astype(np.int64) * self.nnode + self.rows
            self._transpose = np.searchsorted(key, tkey).astype(np.int32)
        return self._transpose

    def reduced(self, k, free):
        """
        The scalar CSR structure of a matrix on this pattern (k dofs per
        node) restricted to the dofs 'free' (bool, nnode * k), numbered
        in order: (indptr, indices, sel), the values data.reshape(-1)[sel]
        of the block data (nnzb, k, k); sorted indices. Cached (the last
        few k, free): read-only arrays.
        """
        cache = self.__dict__.setdefault("_reduced", {})
        key = (k, np.packbits(free).tobytes())
        hit = cache.pop(key, None)
        if hit is None:
            a = np.arange(k)
            R = (self.rows[:, None, None].astype(np.int64) * k
                 + a[None, :, None])
            C = (self.indices[:, None, None].astype(np.int64) * k
                 + a[None, None, :])
            R, C = np.broadcast_arrays(R, C)
            R, C = R.reshape(-1), C.reshape(-1)
            keep = np.flatnonzero(free[R] & free[C])
            new = np.cumsum(free) - 1
            rr, cc = new[R[keep]], new[C[keep]]
            order = np.lexsort((cc, rr))
            nfree = int(free.sum())
            hit = (np.searchsorted(rr[order], np.arange(nfree + 1)).astype(
                       np.int32), cc[order].astype(np.int32), keep[order])
            for x in hit:       # (shared: the solvers compare them by
                x.flags.writeable = False       # identity, see _kept)
        cache[key] = hit                # the last used at the end
        while len(cache) > 4:
            cache.pop(next(iter(cache)))
        return hit

    @property
    def diag(self):
        """Position of block (i, i) for each node (nnzb: none), (nnode,)."""
        if self._diag is None:
            d = np.full(self.nnode, self.nnzb, np.int32)
            on = self.rows == self.indices
            d[self.rows[on]] = np.flatnonzero(on)
            self._diag = d
        return self._diag

    def __repr__(self):
        return f"Pattern(nnode={self.nnode}, nnzb={self.nnzb})"


@jax.jit
@jax.checkpoint
def _ell_product(data, slot, col, mask, X):
    """The product of ELL block rows (data at slot, zero where not mask)
    with X at the columns col: compiled (eagerly the gathers and the
    padding copy cost ~5x). Rematerialized: a reverse pass keeps X, not
    the gathered X[col] (row width times more; per step of a run)."""
    blocks = jnp.where(mask[:, :, None, None], data[jindex(slot)], 0.0)
    return einsum("nwij,nwj...->ni...", blocks, X[jindex(col)])


@jax.jit
def _slot_blocks(data, slot, mask):
    """The blocks of the ELL rows slot-major (Pattern.ell_slots), (w,
    nnode, ki, kj), zero in the padding."""
    return jnp.where(mask[:, :, None, None], data[jindex(slot)], 0.0)


def _slot_product(B, C, x):
    """
    The product of slot-major blocks B (w, nnode, ki, kj) at the columns C
    (w, nnode) (Matrix._slots) with x (nnode kj,) or (nnode kj, m),
    summed slot by slot in one fused pass. Each slot's blocks are read
    contiguously; for repeated products, as in a Krylov solver, ~2.7x
    faster on a GPU than K @ x, whose blocks of one slot lie a row apart.
    On a GPU, a single column is multiplied as a vector (as a column
    ~2.5x slower at 2M dofs), by broadcast products: also batched, e.g.
    by jax.vmap over the directions of the forward mode, they stay one
    fused pass (as a matrix-vector product ~6x slower). On the CPU, the
    matrix-vector products are faster (broadcast ~3x slower).
    """
    gpu = jax.default_backend() != "cpu"
    if gpu and x.ndim == 2 and x.shape[1] == 1:
        return _slot_product(B, C, x[:, 0])[:, None]
    X = x.reshape((-1, B.shape[-1]) + x.shape[1:])
    y = None
    for s in range(B.shape[0]):
        if gpu and x.ndim == 1:
            t = jnp.sum(B[s] * X[C[s]][:, None, :], axis=-1)
        else:
            t = einsum("nij,nj...->ni...", B[s], X[C[s]])
        y = t if y is None else y + t
    return y.reshape((-1,) + x.shape[1:])


@functools.partial(jax.jit, static_argnums=4)
def _union_sum(a, b, ia, ib, nnzb):
    """The blocks a and b scattered to ia, ib of nnzb blocks and summed (a
    sum of matrices of different patterns: one compiled program, not one
    per operation, see fempy.domain._mapped)."""
    data = jnp.zeros((nnzb,) + a.shape[1:], a.dtype)
    return data.at[jindex(ia)].add(a).at[jindex(ib)].add(b)


class Matrix(Pytree):
    """
    Sparse matrix of blocks, as assembled by :func:`tangent`.

    The matrix couples the nodes of a domain in blocks of ``k x k``, one for
    each pair of nodes of an element. The degrees of freedom are numbered node
    by node. The values of the matrix are a JAX array. The matrix is a pytree
    with a static sparsity pattern, so that it is differentiable and passes
    through :func:`jax.jit`.

    Parameters
    ----------
    data : array_like
        Blocks, ``(nnzb, k, k)``.
    pattern : object
        Sparsity pattern of the blocks on the domain, such as the ``pattern``
        of another matrix assembled on it.

    Attributes
    ----------
    data : jax.Array
        Blocks.
    pattern : object
        Sparsity pattern.

    Notes
    -----
    The matrix supports the following operations:

    - ``K @ x``: the product with a flat array ``(ndof,)``, with columns
      ``(ndof, m)`` or with an nField, which gives an nField.
    - ``K + K2`` and ``K - K2``: the sum and the difference of matrices of the
      same size and block size. If the patterns of the matrices differ, the
      result is on their union, as for a matrix of a boundary term added to
      that of the domain.
    - ``a * K``, ``K * a``, ``K / a`` and ``-K``: scalings.

    A matrix of rectangular blocks ``(nnzb, ki, kj)`` couples two fields on one
    mesh, ``d r_i / d u_j``. It supports the products, :meth:`todense` and
    :meth:`to_scipy` only.

    Examples
    --------
    The matrix of the Laplacian on a square of four elements is assembled by
    :func:`tangent`. Its diagonal and its sparse form in SciPy follow:

    >>> from fempy import nField, shapes
    >>> from fempy.assembly import energy, tangent
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> K = tangent(d, energy(lambda u, gu, x: 0.5 * gu @ gu),
    ...             nField(d, 0.0))
    >>> K.shape, K.k
    ((9, 9), 1)
    >>> print(3 * K.diagonal()[:, 0, 0])
    [2. 4. 2. 4. 8. 4. 2. 4. 2.]
    >>> K.to_scipy().nnz
    49
    >>> bool(abs((2 * K - K / 0.5).data).max() == 0)
    True
    """

    _static = ("pattern",)

    def __init__(self, data, pattern):
        self.data = jnp.asarray(data)
        self.pattern = pattern

    @property
    def k(self):
        """Number of the values per node, the size of the blocks."""
        return self.data.shape[-1]

    @property
    def shape(self):
        """Shape, ``(nnode k, nnode k)``."""
        n = self.pattern.nnode
        return (n * self.data.shape[-2], n * self.data.shape[-1])

    @property
    def dtype(self):
        """Type of the values."""
        return self.data.dtype

    @property
    def active(self):
        """Mask of the degrees of freedom with entries, ``(ndof,)``.

        These are the degrees of freedom of the nodes that the domain uses.
        """
        return np.repeat(self.pattern.active, self.k)

    def __repr__(self):
        return (f"Matrix(shape={self.shape}, k={self.k}, "
                f"nnzb={self.pattern.nnzb})")

    def __matmul__(self, x):
        p = self.pattern
        square = self.data.shape[-2] == self.data.shape[-1]
        if isinstance(x, nField):
            y = self @ x.data.reshape(-1)
            return x._new(y.reshape(x.shape)) if square else y
        slot, col, mask = p.ell
        x = jnp.asarray(x)
        if x.ndim == 2 and x.shape[1] == 1:
            return (self @ x[:, 0])[:, None]
        X = x.reshape((p.nnode, self.k) + x.shape[1:])
        return _ell_product(self.data, slot, col, mask, X).reshape(
            (-1,) + x.shape[1:])

    def _slots(self):
        """(B, C): the blocks slot-major and their columns, for repeated
        products _slot_product(B, C, x) = self @ x. One more copy of the
        blocks, padded to the row width."""
        slot, col, mask = self.pattern.ell_slots
        return _slot_blocks(self.data, slot, mask), jindex(col)

    def _padded(self):
        """data with a zero block appended (position nnzb)."""
        return jnp.concatenate([self.data, jnp.zeros_like(self.data[:1])])

    @property
    def T(self):
        """Transpose, on the same pattern.

        The patterns of finite elements are symmetric.
        """
        return Matrix(jnp.swapaxes(
            self.data[jindex(self.pattern.transpose)], -1, -2), self.pattern)

    def diagonal(self):
        """
        Return the diagonal blocks.

        Returns
        -------
        jax.Array
            Blocks ``(nnode, k, k)``, zero at the nodes that the domain does
            not use.
        """
        return self._padded()[jindex(self.pattern.diag)]

    def is_symmetric(self, rtol=1e-12):
        """
        Return whether the matrix is symmetric.

        The matrix is compared with its transpose after the scaling to a
        unit diagonal, ``S K S`` with ``S_ii = |K_ii|^(-1/2)``, as in the
        direct solvers. A row without a diagonal entry is scaled by its
        largest entry instead. The rows of a coupled system may be of very
        different units. Without the scaling, an unsymmetric coupling in
        the rows of small units would not count.

        Parameters
        ----------
        rtol : float, default 1e-12
            Tolerance, relative to the largest absolute entry of the scaled
            matrix.

        Returns
        -------
        jax.Array
            Boolean scalar, whether ``|S K S - S K.T S| <= rtol max|S K S|``.
        """
        p = self.pattern
        rows, cols = jindex(p.rows), jindex(p.indices)
        d = jnp.abs(jnp.diagonal(self.diagonal(), axis1=-2, axis2=-1))
        big = jax.ops.segment_max(jnp.max(jnp.abs(self.data), axis=-1), rows,
                                  num_segments=p.nnode)
        d = jnp.where(d > 0, d, big)    # (no diagonal: the row's largest)
        s = 1.0 / jnp.sqrt(jnp.where(d > 0, d, 1.0))
        sc = s[rows][:, :, None] * s[cols][:, None, :]
        A, At = sc * self.data, sc * self.T.data
        return jnp.max(jnp.abs(A - At), initial=0.0) <= \
            rtol * jnp.max(jnp.abs(A), initial=0.0)

    def _same(self, other):
        if other.k != self.k or other.pattern.nnode != self.pattern.nnode:
            raise ValueError("matrices of different sizes or block sizes")

    def __add__(self, other):
        """Sum; for different patterns on the union of the two."""
        if not isinstance(other, Matrix):
            return NotImplemented
        self._same(other)
        if other.pattern is self.pattern:
            return Matrix(self.data + other.data, self.pattern)
        p, ia, ib = self.pattern.union(other.pattern)
        return Matrix(_union_sum(self.data, other.data, ia, ib, p.nnzb), p)

    def __sub__(self, other):
        if not isinstance(other, Matrix):
            return NotImplemented
        return self + (-other)

    def __mul__(self, a):
        return Matrix(self.data * a, self.pattern)

    __rmul__ = __mul__

    def __truediv__(self, a):
        return Matrix(self.data / a, self.pattern)

    def __neg__(self):
        return Matrix(-self.data, self.pattern)

    def todense(self):
        """
        Return the dense matrix.

        Returns
        -------
        jax.Array
            Matrix, of :attr:`shape`.
        """
        p = self.pattern
        ki, kj = self.data.shape[-2:]
        A = jnp.zeros((p.nnode, ki, p.nnode, kj), self.dtype)
        A = A.at[jindex(p.rows), :, jindex(p.indices), :].set(
            self.data)
        return A.reshape(self.shape)

    def to_scipy(self):
        """
        Return the matrix in SciPy.

        Returns
        -------
        scipy.sparse.csr_array
            Matrix, converted from its blocks.
        """
        import scipy.sparse as sp
        p = self.pattern
        return sp.bsr_array((np.asarray(self.data), p.indices, p.indptr),
                            shape=self.shape).tocsr()


def tangent(d, kernel, u, *params, batch_size=None):
    """
    Assemble the tangent of a kernel.

    The tangent is the derivative of the residual with respect to the values of
    the unknown at the nodes, ``dr/du``. It is a square :class:`Matrix` of
    ``ndof = nnode * k`` rows, with ``k`` the size of the value of ``u``.

    Parameters
    ----------
    d : Domain
        Domain of the assembly: the whole one, a subdomain, faces or a
        boundary.
    kernel : callable
        Kernel, made by :func:`energy` or :func:`weak`, or a function of one
        element (see :mod:`fempy.assembly`).
    u : nField
        Unknown, at the nodes of the root domain.
    *params
        Parameters of the kernel (see :func:`residual`).
    batch_size : int, optional
        Number of the elements assembled at a time. By default, the elements
        of a large mesh are assembled in chunks (see :func:`set_chunk_memory`),
        and those of a small one at once.

    Returns
    -------
    Matrix
        Tangent.

    Raises
    ------
    TypeError
        If the unknown is not an nField.
    ValueError
        If the unknown or a field parameter is not a field of the domain, or if
        an integrand is not a scalar.

    See Also
    --------
    residual : Assemble the residual.
    fempy.solvers.solve : Solve a linear system with the tangent.

    Examples
    --------
    The matrix of the Laplacian on a square of four elements is assembled. It
    is symmetric, and a constant is in its nullspace. The row of the middle
    node couples it with all the others:

    >>> import jax.numpy as jnp
    >>> import numpy as np
    >>> from fempy import nField, shapes
    >>> from fempy.assembly import energy, tangent
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> K = tangent(d, energy(lambda u, gu, x: 0.5 * gu @ gu),
    ...             nField(d, 0.0))
    >>> K
    Matrix(shape=(9, 9), k=1, nnzb=49)
    >>> bool(K.is_symmetric()), bool(abs(K @ jnp.ones(9)).max() < 1e-12)
    (True, True)
    >>> print(np.round(K.todense()[4] * 3, 12))
    [-1. -1. -1. -1.  8. -1. -1. -1. -1.]
    """
    _check_u(d, u)
    k = int(np.prod(u.vshape))
    fn, kfn, args = _element_args(d, kernel, u, params)
    n = d.nenod

    if kfn is None:
        def ke(xe, ue, *vals):  # element blocks, (n*n, k, k)
            J = jax.jacfwd(lambda ue: fn(xe, ue, *vals))(ue)
            return J.reshape(n, k, n, k).transpose(0, 2, 1, 3).reshape(
                n * n, k, k)
    else:
        ke = kfn

    p = Pattern.of(d)
    data = _scatter(ke, args, p.slots, p.nnzb, batch_size)
    return Matrix(data, p)



def cross_tangent(d, kernel, u, *params, wrt, batch_size=None):
    """
    The coupling block d r / d w of 'kernel' (a point integrand: energy,
    weak) on domain 'd' at the unknown 'u', w the node field of the
    PointInput parameters at positions 'wrt' (all of the same field:
    their sum); a Matrix of (k_u x k_w) blocks, shape (nnode k_u, nnode
    k_w), on d's pattern (one mesh: the same connectivity).
    """
    _check_u(d, u)
    if not isinstance(kernel, _Integrand):
        raise TypeError("cross_tangent: a kernel of a point integrand "
                        "(energy, weak)")
    wrt = tuple(wrt)
    if not wrt or not all(isinstance(params[i], PointInput) for i in wrt):
        raise ValueError("cross_tangent: 'wrt' must name PointInput "
                         "parameters")
    fn, _, args = _element_args(d, kernel, u, params)
    rebuild, slots, cut = fn.rebuild, [fn.pos.index(i) for i in wrt], fn.cut
    vshape, etype, n = u.vshape, d.etype, d.nenod
    src = _source(d, params[wrt[0]])    # (the trial functions' domain)
    nw = src.nenod
    args = args + [src._ecoors]

    def ke(xe, ue, *vals):              # (n*nw, k_u, k_w)
        *vals, xs = vals
        vals, m = cut(tuple(vals))
        W, _ = kernel._basis(etype, xe, m)
        _, Phi = kernel._basis(src.etype, xs)
        Z, xg = kernel._point_Z(etype, xe, ue)
        Zw = vals[slots[0]][0]

        def H(Z, x, Zw, *v):
            def S(Zw):
                v2 = list(v)
                for s in slots:
                    v2[s] = (Zw, v[s][1])
                return kernel._point_S(Z, x, tuple(v2), rebuild, vshape)
            return jax.jacfwd(S)(Zw)                # (k, P, kw, Pw)

        Hg = jax.vmap(H)(Z, xg, Zw, *vals)
        g, _, P = W.shape
        k, Pw, kw = Hg.shape[1], Hg.shape[-1], Hg.shape[3]
        BW = einsum("gnp,gipjq->gqnij", W, Hg)      # (g, Pw, n, k, kw)
        Pj = Phi[:, :, :Pw]
        K = Pj.transpose(1, 0, 2).reshape(nw, g * Pw) @ \
            BW.reshape(g * Pw, n * k * kw)
        return K.reshape(nw, n, k, kw).transpose(1, 0, 2, 3).reshape(
            n * nw, k, kw)

    if src is d:
        p, slots_e = Pattern.of(d), Pattern.of(d).slots
    else:       # (the pattern of the domain with more nodes per element)
        p = Pattern.of(d if n >= nw else src)
        slots_e = p.lookup(np.asarray(d.conec), np.asarray(src.conec))
    return Matrix(_scatter(ke, args, slots_e, p.nnzb, batch_size), p)

# ### Loads
def load(d, f=None, F=None, batch_size=None):
    """
    Assemble the vector of a load.

    The load is given in one of two forms, or in both:

    - ``f`` is a value per unit volume, such as a body force or a source, or
      per unit area on a boundary, such as a traction or a flux.
    - ``F``, its counterpart, is multiplied by the gradients of the test
      functions. For example, ``F = -sigma0`` for an initial or residual
      stress ``sigma0``, which adds to the stress of the law.

    The vector is ``int (f N_a + F : grad N_a) dV`` over the domain.

    Parameters
    ----------
    d : Domain
        Domain of the assembly: the whole one, a subdomain, faces or a
        boundary.
    f : field or array_like, optional
        Load, given as a field of ``d`` of any kind, or as a constant (a
        number, a list or an array), of the value shape of the unknown.
    F : field or array_like, optional
        Counterpart of the gradient, a field or a constant of the value shape
        of the unknown with one more axis of ``ndime``.
    batch_size : int, optional
        Number of the elements assembled at a time. By default, all of them, in
        one compiled program per element type and shapes.

    Returns
    -------
    nField
        Load vector, at the nodes of the root domain. Loads on boundaries thus
        add to the vectors of the domain.

    Raises
    ------
    ValueError
        If neither ``f`` nor ``F`` is given, if ``F`` is of the wrong shape, or
        if a field is not a field of the domain.

    See Also
    --------
    residual : Assemble the internal forces, from which the loads are
        subtracted.

    Notes
    -----
    Loads that depend on the unknown, such as convection, springs or follower
    loads, are weak forms. They are assembled by :func:`residual` and
    :func:`tangent` on the boundary.

    Common loads, with ``b = d.boundary["right"]``, are the following:

    - ``load(d, rho * g)``: the weight.
    - ``load(b, [0.0, -1.0])``: a traction.
    - ``load(b, -p * b.normal)``: a normal pressure ``p``.
    - ``load(b, s @ b.normal)``: the traction of a stress tensor ``s``.
    - ``load(d, F=-sigma0)``: an initial stress ``sigma0`` (see also
      :class:`~fempy.coupling.InitialStress`).

    Examples
    --------
    A traction of 3 down the right side of a rectangle, of height 1, is
    assembled first:

    >>> import numpy as np
    >>> from fempy import shapes
    >>> from fempy.assembly import load
    >>> d = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
    >>> f = load(d.boundary["right"], [0.0, -3.0])
    >>> print(f["right"])
    [[ 0.   -0.75]
     [ 0.   -1.5 ]
     [ 0.   -0.75]]

    The weight of the rectangle, of area 2, follows:

    >>> print(load(d, [0.0, -9.81])[:].sum(0))
    [  0.   -19.62]
    """
    if batch_size is None:
        return _load_on(d, f, F)
    f, F, vshape = _load_checked(d, f, F)

    def integrand(v, gv, u, gu, x, f, F):
        r = 0.0
        if f is not None:
            r = r + jnp.sum(f * v)
        if F is not None:
            r = r + jnp.sum(F * gv)
        return r

    u = nField(d, jnp.zeros(vshape))
    return residual(d, weak(integrand), u, f, F,
                           batch_size=batch_size)


def _load_checked(d, f, F):
    """(f, F, vshape) of load: fields as they are, constants as arrays,
    F of value shape vshape + (ndime,)."""
    if f is None and F is None:
        raise ValueError("load needs f or F")
    f, F = (a if a is None or isinstance(a, Field) else jnp.asarray(a)
            for a in (f, F))
    if f is not None:
        vshape = f.vshape if isinstance(f, Field) else f.shape
    else:
        vshape = (F.vshape if isinstance(F, Field) else F.shape)[:-1]
    if F is not None:
        Fshape = F.vshape if isinstance(F, Field) else F.shape
        if Fshape != tuple(vshape) + (d.ndime,):
            raise ValueError(f"F of value shape {Fshape}, expected "
                             f"{tuple(vshape) + (d.ndime,)}")
    return f, F, vshape


def _load_on(d, f, F):
    """load(d, f, F) as one compiled program of the arrays (_load_arrays:
    cached by the element type and shapes, not by the domain); dV with
    the domain's measure."""
    f, F, _ = _load_checked(d, f, F)

    def part(a):
        if a is None:
            return None, None
        if isinstance(a, Field):
            if a.pshape != a._pshape(d):
                raise ValueError(f"load: {type(a).__name__} of point shape "
                                 f"{a.pshape}, domain needs {a._pshape(d)}")
            return type(a).__name__[0], a.data
        return "c", jnp.asarray(a)
    (kf, f), (kF, F) = part(f), part(F)
    data = _load_arrays(d.etype, d.coors, d._topo.conec, f, F, kf, kF,
                        d.nnode, d._gmeasure)
    return nField(d, data)


@functools.partial(jax.jit, static_argnums=(5, 6, 7))
def _load_arrays(etype, coors, conec, f, F, kf, kF, nnode, m):
    """
    The load vector int (f N + F : grad N) dV (m: the measure at the
    Gauss points, (nelem, ngauss), None: 1) of
    the elements conec of etype at the nodes' coordinates coors, (nnode,
    *vshape): one program per element type and shapes (op by op, each
    operation compiles on its own for every new shape; a jit of the
    domain would compile per domain object). f, F of the kind kf, kF:
    'n' node values (nnode, ...), 'e' per element, 'g' per Gauss point,
    'c' a constant, None none.
    """
    ids = jindex(conec)

    def at_points(a, kind, ue_ids):
        if kind == "n":
            return jax.vmap(etype.interp)(a[ue_ids])
        if kind == "e":
            return jnp.broadcast_to(a[:, None], (a.shape[0], etype.ngauss)
                                    + a.shape[1:])
        return a

    def element(xe, f, F, m):
        dv = _dv(etype, xe, m)
        out = 0.0
        if f is not None:
            out = out + jnp.einsum("g,gn,g...->n...", dv, etype.gshp, f)
        if F is not None:
            out = out + jnp.einsum("g,gnk,g...k->n...", dv, etype.gnk(xe), F)
        return out

    xe = coors[ids]
    nel = conec.shape[0]
    fs = []
    for a, kind in ((f, kf), (F, kF)):
        if a is None:
            fs.append(None)
        elif kind == "c":
            fs.append(jnp.broadcast_to(a, (nel, etype.ngauss) + a.shape))
        else:
            fs.append(at_points(a, kind, ids))
    fe = jax.vmap(element)(xe, *fs, m)
    return jnp.zeros((nnode,) + fe.shape[2:], fe.dtype).at[ids].add(fe)
