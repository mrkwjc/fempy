"""
Vector and tensor algebra of one point, in any dimension.

The functions are written for the values of one point in :mod:`jax.numpy`. They
are thus used directly in integrands and material laws, such as ``T.dev(A)`` of
a tensor ``A`` of the shape ``(d, d)``.

They take fields too. They are then applied at all the points of the field (see
:func:`pointwise`). The other field arguments are taken at the same points, and
the remaining ones as constants. For example, ``T.mises(sigma)`` of a gField of
stresses is a gField of numbers. ``T.ddot(C, eps)`` of a constant ``C`` and a
gField ``eps`` is a gField of tensors.

Fields hold full tensors:

- A vector is of the shape ``(d,)``.
- A second-order tensor is of the shape ``(d, d)``.
- A fourth-order tensor is of the shape ``(d, d, d, d)``.

The dimension ``d`` is read from the shapes, so that the functions work in 1D,
2D and 3D alike. They do not know about plane strain or plane stress. For
example, the deviator of a 2 x 2 stress is taken in two dimensions. Its von
Mises equivalent is thus not that of the 3D stress with ``s_zz = 0``. Such a
tensor is embedded in 3D with :func:`to3d`, which supplies its ``zz``
component. It is computed with there, and projected back with :func:`to2d` when
needed.

Examples
--------
The von Mises equivalent of a plane stress is computed in 3D:

>>> import jax.numpy as jnp
>>> from fempy import tensor as T
>>> s = jnp.array([[100.0, 30.0], [30.0, 0.0]])
>>> round(float(T.mises(T.to3d(s))), 6)       # sqrt(s^2 + 3 t^2)
112.694277
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from fempy import _linalg
from fempy.fields import Field

__all__ = [
    "pointwise",
    "dot", "outer", "cross", "norm",
    "transpose", "sym", "skw", "tr", "dev", "vol", "det", "inv", "ddot",
    "invariants", "J2", "mises", "eigh", "sym_function", "positive_part",
    "eye", "I4", "I4sym", "P_vol", "P_dev", "isotropic", "acoustic",
    "to3d", "to2d",
]


def pointwise(fn):
    """
    Make a function of one point accept fields.

    The function is written for the values of one point. The wrapped function
    applies it to all the points of a field (by :meth:`Field.map
    <fempy.fields.Field.map>`) when one of its arguments is a field. The other
    fields are then mapped together, and the other arguments are taken as
    constants. Without fields, the wrapped function calls the function as it
    is. All the functions of :mod:`fempy.tensor` are wrapped in this way.

    Parameters
    ----------
    fn : callable
        Function of one point.

    Returns
    -------
    callable
        Function of points and of fields.

    Examples
    --------
    A function of the pressure is applied to a gField of stresses:

    >>> import jax.numpy as jnp
    >>> from fempy import gField, shapes, tensor as T
    >>> @T.pointwise
    ... def pressure(s):
    ...     return -jnp.trace(s) / 3
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> p = pressure(gField(d, -2.0 * jnp.eye(3)))
    >>> p
    gField(vshape=(), Domain(quad4, nelem=4, ndime=2))
    >>> float(p[:].max())
    2.0
    """
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        for i, a in enumerate(args):
            if isinstance(a, Field):
                return a.map(lambda value, *other, **kw: fn(
                    *other[:i], value, *other[i:], **kw),
                    *args[:i], *args[i + 1:], **kwargs)
        for k, a in kwargs.items():
            if isinstance(a, Field):
                return a.map(lambda value, *other, **kw: fn(
                    *other, **{k: value}, **kw),
                    *args, **{n: v for n, v in kwargs.items() if n != k})
        return fn(*args, **kwargs)

    return wrapper


def _vector(a, name):
    if a.ndim != 1:
        raise ValueError(f"{name}: expected a vector, got shape {a.shape}")


def _square(A, name):
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"{name}: expected a square second-order tensor, "
                         f"got shape {A.shape}")


# ### Vectors and general products
@pointwise
def dot(a, b):
    """
    Return the single contraction of two tensors.

    The last axis of ``a`` is contracted with the first axis of ``b``, ``a .
    b``. The result is one of the following:

    - The scalar product of vectors.
    - A tensor applied to a vector.
    - The product of second-order tensors.

    Parameters
    ----------
    a, b : array_like or Field
        Factors.

    Returns
    -------
    array or Field
        Contraction.

    Examples
    --------
    A tensor is applied to a vector:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> A = jnp.array([[2.0, 1.0], [1.0, 3.0]])
    >>> print(T.dot(A, jnp.array([1.0, 1.0])))
    [3. 4.]
    """
    a, b = jnp.asarray(a), jnp.asarray(b)
    return jnp.tensordot(a, b, axes=1)


@pointwise
def ddot(A, B):
    """
    Return the double contraction ``A : B``.

    The last two axes of ``A`` are contracted with the first two of ``B``. The
    result is the scalar product of second-order tensors, or a fourth-order
    tensor applied to a second-order one, such as ``C : eps``.

    Parameters
    ----------
    A, B : array_like or Field
        Factors.

    Returns
    -------
    array or Field
        Contraction.

    Examples
    --------
    The scalar product of the identity and a diagonal tensor is the trace of
    the latter:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> float(T.ddot(jnp.eye(3), jnp.diag(jnp.array([1.0, 2.0, 3.0]))))
    6.0
    """
    A, B = jnp.asarray(A), jnp.asarray(B)
    return jnp.tensordot(A, B, axes=2)


@pointwise
def outer(a, b):
    """
    Return the tensor product ``a x b``.

    Parameters
    ----------
    a, b : array_like or Field
        Factors, of any orders.

    Returns
    -------
    array or Field
        Product, of the order of ``a`` and ``b`` together.

    Examples
    --------
    The product of two vectors is a second-order tensor:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.outer(jnp.array([1.0, 2.0]), jnp.array([3.0, 4.0])))
    [[3. 4.]
     [6. 8.]]
    """
    a, b = jnp.asarray(a), jnp.asarray(b)
    return jnp.multiply.outer(a, b)


@pointwise
def cross(a, b):
    """
    Return the cross product of two vectors.

    Parameters
    ----------
    a, b : array_like or Field
        Vectors, both of 2 or both of 3 components.

    Returns
    -------
    array or Field
        Vector ``a x b`` in 3D. In 2D, the scalar ``a_x b_y - a_y b_x``, its
        out-of-plane component.

    Raises
    ------
    ValueError
        If the arguments are not vectors of 2 or 3 components of the same
        length.

    Examples
    --------
    The product of the first two base vectors is computed in 3D and in 2D:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.cross(jnp.array([1.0, 0.0, 0.0]), jnp.array([0.0, 1.0, 0.0])))
    [0. 0. 1.]
    >>> float(T.cross(jnp.array([1.0, 0.0]), jnp.array([0.0, 1.0])))
    1.0
    """
    a, b = jnp.asarray(a), jnp.asarray(b)
    _vector(a, "cross")
    _vector(b, "cross")
    if a.shape != b.shape or a.shape[0] not in (2, 3):
        raise ValueError(f"cross: shapes {a.shape} and {b.shape}")
    if a.shape[0] == 2:
        return a[0] * b[1] - a[1] * b[0]
    return jnp.cross(a, b)


@pointwise
def norm(a):
    """
    Return the Euclidean norm of a vector or the Frobenius norm of a tensor.

    Parameters
    ----------
    a : array_like or Field
        Vector or tensor.

    Returns
    -------
    array or Field
        Norm, ``sqrt(sum a^2)`` over all the components.

    Examples
    --------
    The norm of a vector is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> float(T.norm(jnp.array([3.0, 4.0])))
    5.0
    """
    a = jnp.asarray(a)
    return jnp.sqrt(jnp.sum(a * a))


# ### Second order tensors
@pointwise
def transpose(A):
    """
    Return the transpose of a second-order tensor.

    Parameters
    ----------
    A : array_like or Field
        Tensor, ``(d, d)``.

    Returns
    -------
    array or Field
        Transpose ``A^T``.

    Raises
    ------
    ValueError
        If ``A`` is not of the second order.
    """
    A = jnp.asarray(A)
    if A.ndim != 2:
        raise ValueError(f"transpose: expected a second-order tensor, "
                         f"got shape {A.shape}")
    return A.T


@pointwise
def sym(A):
    """
    Return the symmetric part of a tensor, ``(A + A^T) / 2``.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``.

    Returns
    -------
    array or Field
        Symmetric part, such as the small strain of a displacement gradient.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The symmetric part of a displacement gradient is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.sym(jnp.array([[1.0, 2.0], [0.0, 1.0]])))
    [[1. 1.]
     [1. 1.]]
    """
    A = jnp.asarray(A)
    _square(A, "sym")
    return 0.5 * (A + A.T)


@pointwise
def skw(A):
    """
    Return the skew part of a tensor, ``(A - A^T) / 2``.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``.

    Returns
    -------
    array or Field
        Skew part, such as the small rotation of a displacement gradient.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The skew part of a displacement gradient is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.skw(jnp.array([[1.0, 2.0], [0.0, 1.0]])))
    [[ 0.  1.]
     [-1.  0.]]
    """
    A = jnp.asarray(A)
    _square(A, "skw")
    return 0.5 * (A - A.T)


@pointwise
def tr(A):
    """
    Return the trace of a tensor.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``.

    Returns
    -------
    array or Field
        Trace, a scalar.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The trace of a diagonal tensor is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> float(T.tr(jnp.diag(jnp.array([1.0, 2.0, 3.0]))))
    6.0
    """
    A = jnp.asarray(A)
    _square(A, "tr")
    return jnp.trace(A)


@pointwise
def vol(A):
    """
    Return the volumetric part of a tensor, ``tr(A) / d I``.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``.

    Returns
    -------
    array or Field
        Volumetric part, with the dimension ``d`` of ``A``.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The volumetric part of a diagonal tensor is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.vol(jnp.diag(jnp.array([1.0, 2.0, 3.0]))))
    [[2. 0. 0.]
     [0. 2. 0.]
     [0. 0. 2.]]
    """
    A = jnp.asarray(A)
    _square(A, "vol")
    d = A.shape[0]
    return jnp.trace(A) / d * jnp.eye(d, dtype=A.dtype)


@pointwise
def dev(A):
    """
    Return the deviatoric part of a tensor, ``A - tr(A) / d I``.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``.

    Returns
    -------
    array or Field
        Deviator, with the dimension ``d`` of ``A``. That of a 2 x 2 tensor is
        not the in-plane part of the 3D deviator (see :mod:`fempy.tensor`).

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The deviator of a uniaxial stress is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.dev(jnp.diag(jnp.array([3.0, 0.0, 0.0]))))
    [[ 2.  0.  0.]
     [ 0. -1.  0.]
     [ 0.  0. -1.]]
    """
    return A - vol(A)


@pointwise
def det(A):
    """
    Return the determinant of a tensor.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``.

    Returns
    -------
    array or Field
        Determinant. It is computed in closed form up to ``d = 3`` and by JAX's
        LU factorization above.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The determinant of a 2 x 2 tensor is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> float(T.det(jnp.array([[2.0, 1.0], [1.0, 3.0]])))
    5.0
    """
    A = jnp.asarray(A)
    _square(A, "det")
    return _linalg.det(A)


@pointwise
def inv(A):
    """
    Return the inverse of a tensor.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square and regular, ``(d, d)``.

    Returns
    -------
    array or Field
        Inverse. It is computed in closed form (the adjugate over the
        determinant) up to ``d = 3`` and by JAX's LU factorization above.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The inverse of a 2 x 2 tensor is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.inv(jnp.array([[2.0, 1.0], [1.0, 1.0]])))
    [[ 1. -1.]
     [-1.  2.]]
    """
    A = jnp.asarray(A)
    _square(A, "inv")
    return _linalg.inv(A)


@pointwise
def invariants(A):
    """
    Return the principal invariants of a tensor.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``, usually 3 x 3.

    Returns
    -------
    tuple
        ``(I1, I2, I3)``, that is, the trace, ``(I1^2 - tr(A A)) / 2`` and the
        determinant. For a 2 x 2 tensor, ``I2`` and ``I3`` are both its
        determinant.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Examples
    --------
    The invariants of a diagonal tensor are computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> [float(I) for I in T.invariants(jnp.diag(jnp.array([2.0, 3.0, 4.0])))]
    [9.0, 26.0, 24.0]
    """
    A = jnp.asarray(A)
    _square(A, "invariants")
    I1 = jnp.trace(A)
    I2 = 0.5 * (I1 * I1 - jnp.trace(A @ A))
    return I1, I2, det(A)


@pointwise
def J2(A):
    """
    Return the second invariant of the deviator, ``s : s / 2``.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``, usually a 3 x 3 stress.

    Returns
    -------
    array or Field
        ``J2``, with the deviator ``s`` of the dimension of ``A`` (see
        :func:`dev`).

    Examples
    --------
    ``J2`` of a uniaxial stress is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> float(T.J2(jnp.diag(jnp.array([3.0, 0.0, 0.0]))))
    3.0
    """
    s = dev(A)
    return 0.5 * jnp.sum(s * s)


@pointwise
def mises(A):
    """
    Return the von Mises equivalent of a tensor, ``sqrt(3 J2)``.

    Parameters
    ----------
    A : array_like or Field
        Tensor, square, ``(d, d)``, usually a 3 x 3 stress.

    Returns
    -------
    array or Field
        Equivalent, such as ``|s|`` of a uniaxial stress ``s`` in 3D. A 2 x 2
        stress gives the value of its 2D deviator, not of the 3D stress with
        ``s_zz = 0``. To get the latter, the stress is first embedded by to3d.

    Examples
    --------
    The equivalent of a uniaxial stress is computed in 3D and in 2D:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> s = jnp.diag(jnp.array([100.0, 0.0]))
    >>> round(float(T.mises(T.to3d(s))), 6), round(float(T.mises(s)), 6)
    (100.0, 86.60254)
    """
    return jnp.sqrt(3.0 * J2(A))


@pointwise
def eigh(A):
    """
    Return the eigenvalues and the eigenvectors of a symmetric tensor.

    Parameters
    ----------
    A : array_like or Field
        Tensor, symmetric, ``(d, d)``.

    Returns
    -------
    tuple
        ``(lam, Q)``, that is, the eigenvalues in ascending order and the
        eigenvectors as the columns of ``Q``, as of
        :func:`jax.numpy.linalg.eigh`.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    See Also
    --------
    sym_function : Functions of the eigenvalues, with finite derivatives at
        equal eigenvalues.

    Examples
    --------
    The eigenvalues of a 2 x 2 tensor are computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> lam, Q = T.eigh(jnp.array([[2.0, 1.0], [1.0, 2.0]]))
    >>> print(lam)
    [1. 3.]
    """
    A = jnp.asarray(A)
    _square(A, "eigh")
    return jnp.linalg.eigh(A)


def _eigh_descending(A):
    """Eigenvalues lam_1 >= lam_2 >= ... and eigenvectors (columns) of a
    symmetric tensor."""
    lam, Q = jnp.linalg.eigh(A)
    return lam[::-1], Q[:, ::-1]


@pointwise
def sym_function(A, f, *params, has_aux=False):
    """
    Return an isotropic function of a symmetric tensor.

    With ``A = Q diag(lam) Q^T``, the result is ``Q diag(f(lam)) Q^T``. The
    function thus maps the eigenvalues to new principal values on the same
    eigenvectors. Examples are the logarithm of a stretch and a return mapping
    in the principal stresses.

    Parameters
    ----------
    A : array_like or Field
        Tensor, symmetric, ``(d, d)``. Its symmetric part is used.
    f : callable
        Function ``f(lam, *params)``, which gives the new principal values from
        the eigenvalues in descending order, ``lam_1 >= lam_2 >= ...``. It is
        of one of the following kinds:

        - Elementwise, such as :func:`jax.numpy.exp`.
        - Coupling the eigenvalues, each value a function of all of them. Such
          a function must commute with their permutations, as the principal
          values of an isotropic function do.
    *params : array_like
        Further arguments of ``f``, with respect to which the result is
        differentiable too. Values traced by JAX are passed here, not closed
        over in ``f``. The derivative rule may run in another trace, such as
        that of a function jitted and differentiated later.
    has_aux : bool, default False
        Whether ``f`` returns ``(values, aux)``, with ``aux`` a function of the
        eigenvalues, such as an invariant or a plastic multiplier.

    Returns
    -------
    array or Field or tuple
        Tensor ``Q diag(f(lam)) Q^T``. With ``has_aux``, ``(tensor, aux)``.

    Raises
    ------
    ValueError
        If ``A`` is not a square second-order tensor.

    Notes
    -----
    The derivative follows its own rule (Daleckii-Krein). Let ``dA' = Q^T dA
    Q``. The change of the result is then as follows:

    - Its diagonal is the Jacobian of ``f`` applied to the diagonal of ``dA'``,
      with the tangents of the parameters.
    - Its off-diagonal entries are the divided differences ``(f_i - f_j) /
      (lam_i - lam_j)`` times ``dA'_ij``. At equal eigenvalues, these are
      replaced by their limit ``J_ii - J_ij``, the mean over ``i`` and ``j``.

    The first derivative is thus finite and right at equal eigenvalues, where
    the derivative of the eigenvectors is not (differentiating eigh gives NaN).
    Second derivatives at equal eigenvalues are not, since the rule's own
    derivative goes through eigh.

    Examples
    --------
    The exponential of a tensor is computed, and its derivative at the
    identity, where the eigenvalues are equal. The derivative is ``e`` on the
    diagonal and ``e / 2`` for the symmetric shear:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> def expm(A):
    ...     return T.sym_function(A, jnp.exp)
    >>> print(expm(jnp.diag(jnp.array([0.0, 1.0]))))
    [[1.         0.        ]
     [0.         2.71828183]]
    >>> dA = jnp.array([[0.0, 1.0], [1.0, 0.0]])
    >>> print(jax.jvp(expm, (jnp.eye(2),), (dA,))[1])
    [[0.         2.71828183]
     [2.71828183 0.        ]]
    """
    A = jnp.asarray(A)
    _square(A, "sym_function")

    def g(lam, *p):
        out = f(lam, *p)
        return out if has_aux else (out, None)

    @jax.custom_jvp
    def F(A, *p):
        lam, Q = _eigh_descending(A)
        v, aux = g(lam, *p)
        return (Q * v) @ Q.T, aux

    @F.defjvp
    def F_jvp(primals, tangents):
        (A, *p), (dA, *dp) = primals, tangents
        lam, Q = _eigh_descending(A)
        Ad = Q.T @ dA @ Q
        (v, aux), (dv, daux) = jax.jvp(g, (lam, *p),
                                       (jnp.diagonal(Ad), *dp))
        J = jax.jacfwd(lambda x: g(x, *p)[0])(lam)
        lim = jnp.diagonal(J)[:, None] - J
        diff = lam[:, None] - lam[None, :]
        tol = 1e-10 * (1.0 + jnp.max(jnp.abs(lam)))
        same = jnp.abs(diff) <= tol
        G = jnp.where(same, 0.5 * (lim + lim.T),
                      (v[:, None] - v[None, :]) / jnp.where(same, 1.0, diff))
        G = G * (1.0 - jnp.eye(len(lam), dtype=G.dtype))
        dB = Q @ (G * Ad + jnp.diag(dv)) @ Q.T
        return ((Q * v) @ Q.T, aux), (dB, daux)
    B, aux = F(0.5 * (A + A.T), *(jnp.asarray(p) for p in params))
    return (B, aux) if has_aux else B


@pointwise
def positive_part(A):
    """
    Return the tensile part of a symmetric tensor.

    The part is ``sum <lam_i> n_i n_i``, of the positive eigenvalues ``lam_i``
    and their eigenvectors ``n_i``. An example is the part of a strain that
    opens cracks in damage.

    Parameters
    ----------
    A : array_like or Field
        Tensor, symmetric, ``(d, d)``.

    Returns
    -------
    array or Field
        Tensile part (see :func:`sym_function`).

    Examples
    --------
    The tensile part of a diagonal tensor is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.positive_part(jnp.diag(jnp.array([1.0, -2.0]))))
    [[1. 0.]
     [0. 0.]]
    """
    return sym_function(A, lambda lam: jnp.maximum(lam, 0.0))


# ### Constant tensors (of shape (d, d) and (d, d, d, d))
def eye(d, dtype=float):
    """
    Return the second-order identity.

    Parameters
    ----------
    d : int
        Dimension.
    dtype : dtype, default float
        Type of the values.

    Returns
    -------
    jax.Array
        Identity, ``(d, d)``.
    """
    return jnp.eye(d, dtype=dtype)


def I4(d, dtype=float):
    """
    Return the fourth-order identity, ``I4 : A = A``.

    Parameters
    ----------
    d : int
        Dimension.
    dtype : dtype, default float
        Type of the values.

    Returns
    -------
    jax.Array
        Identity, ``(d, d, d, d)``.
    """
    i = jnp.eye(d, dtype=dtype)
    return jnp.einsum("ik,jl->ijkl", i, i)


def I4sym(d, dtype=float):
    """
    Return the symmetric fourth-order identity, ``I4sym : A = sym(A)``.

    Parameters
    ----------
    d : int
        Dimension.
    dtype : dtype, default float
        Type of the values.

    Returns
    -------
    jax.Array
        Identity on symmetric tensors, ``(d, d, d, d)``.

    Examples
    --------
    The identity applied to a tensor gives its symmetric part:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.ddot(T.I4sym(2), jnp.array([[1.0, 2.0], [0.0, 1.0]])))
    [[1. 1.]
     [1. 1.]]
    """
    i = jnp.eye(d, dtype=dtype)
    return 0.5 * (jnp.einsum("ik,jl->ijkl", i, i)
                  + jnp.einsum("il,jk->ijkl", i, i))


def P_vol(d, dtype=float):
    """
    Return the volumetric projector, ``P_vol : A = vol(A)``.

    Parameters
    ----------
    d : int
        Dimension.
    dtype : dtype, default float
        Type of the values.

    Returns
    -------
    jax.Array
        Projector ``I x I / d``, ``(d, d, d, d)``.
    """
    i = jnp.eye(d, dtype=dtype)
    return jnp.multiply.outer(i, i) / d


def P_dev(d, dtype=float):
    """
    Return the deviatoric projector on symmetric tensors.

    The projector gives ``P_dev : A = dev(sym(A))``, that is, ``P_dev = I4sym -
    P_vol``.

    Parameters
    ----------
    d : int
        Dimension.
    dtype : dtype, default float
        Type of the values.

    Returns
    -------
    jax.Array
        Projector, ``(d, d, d, d)``.
    """
    return I4sym(d, dtype) - P_vol(d, dtype)


@functools.lru_cache(maxsize=None)
def _isotropic_basis(d):
    """(I x I, I4sym) of dimension d, read-only NumPy constants."""
    i = np.eye(d)
    ii = np.multiply.outer(i, i)
    i4 = 0.5 * (np.einsum("ik,jl->ijkl", i, i)
                + np.einsum("il,jk->ijkl", i, i))
    for a in (ii, i4):
        a.setflags(write=False)
    return ii, i4


@pointwise
def isotropic(lam, mu, d):
    """
    Return the isotropic elasticity tensor, ``lam I x I + 2 mu I4sym``.

    Parameters
    ----------
    lam, mu : float or Field
        Lamé constants, numbers or fields.
    d : int
        Dimension.

    Returns
    -------
    array or Field
        Tensor, ``(d, d, d, d)``. It is a field if ``lam`` or ``mu`` is one.

    Examples
    --------
    The stress of a uniaxial strain, ``lam tr(eps) I + 2 mu eps``, is computed:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> C = T.isotropic(2.0, 1.0, 2)
    >>> print(T.ddot(C, jnp.array([[1e-3, 0.0], [0.0, 0.0]])))
    [[0.004 0.   ]
     [0.    0.002]]
    """
    ii, i4 = _isotropic_basis(d)
    if all(isinstance(x, (int, float, np.number, np.ndarray))
           for x in (lam, mu)):         # (on the host: no eager jax ops)
        return jnp.asarray(lam * ii + 2.0 * mu * i4)
    return lam * jnp.asarray(ii) + 2.0 * mu * jnp.asarray(i4)


@pointwise
def acoustic(C, n):
    """
    Return the acoustic tensor of a stiffness for a direction.

    The tensor is the stiffness against a field that varies along the direction
    ``n``. It depends on the order of the stiffness ``C`` as follows:

    - For a fourth-order ``C``, it is the tensor ``Q_ik = C_ijkl n_j n_l``.
    - For a second-order ``C``, such as a conductivity, it is the number ``n .
      C . n``.
    - For a number, it is the number as it is.

    It gives, for example, the springs of generalized boundary conditions
    (:class:`~fempy.constraints.Generalized`) and the localization condition
    ``det Q = 0`` of a softening law.

    Parameters
    ----------
    C : array_like or Field
        Stiffness, of the fourth, the second or the zeroth order.
    n : array_like or Field
        Direction, a unit vector ``(d,)``.

    Returns
    -------
    array or Field
        ``Q``, ``(d, d)`` for a fourth-order ``C``, a number otherwise.

    Raises
    ------
    ValueError
        If ``C`` is of another order.

    Examples
    --------
    For isotropic elasticity, the tensor is ``lam + 2 mu`` along ``n`` and
    ``mu`` across it:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.acoustic(T.isotropic(2.0, 1.0, 2), jnp.array([1.0, 0.0])))
    [[4. 0.]
     [0. 1.]]
    """
    C, n = jnp.asarray(C), jnp.asarray(n)
    if C.ndim == 4:
        return jnp.einsum("ijkl,j,l->ik", C, n, n)
    if C.ndim == 2:
        return n @ C @ n
    if C.ndim == 0:
        return C
    raise ValueError(f"acoustic: C of order 4, 2 or 0, got shape {C.shape}")


# ### 2D <-> 3D
@pointwise
def to3d(a, zz=0.0):
    """
    Embed a 2D vector or tensor in 3D.

    Parameters
    ----------
    a : array_like or Field
        Vector ``(2,)`` or tensor ``(2, 2)``.
    zz : float or array_like or Field, default 0.0
        Third component of a vector, or the ``[2, 2]`` entry of a tensor, such
        as the out-of-plane stress or strain.

    Returns
    -------
    array or Field
        Vector ``(3,)`` or tensor ``(3, 3)``.

    Raises
    ------
    ValueError
        If ``a`` is not of the shape ``(2,)`` or ``(2, 2)``.

    Examples
    --------
    A 2 x 2 tensor is embedded with a given ``zz`` entry:

    >>> import jax.numpy as jnp
    >>> from fempy import tensor as T
    >>> print(T.to3d(jnp.array([[1.0, 2.0], [2.0, 1.0]]), zz=5.0))
    [[1. 2. 0.]
     [2. 1. 0.]
     [0. 0. 5.]]
    """
    a = jnp.asarray(a)
    if a.shape == (2,):
        return jnp.concatenate([a, jnp.reshape(zz, (1,)).astype(a.dtype)])
    if a.shape == (2, 2):
        out = jnp.zeros((3, 3), dtype=a.dtype).at[:2, :2].set(a)
        return out.at[2, 2].set(zz)
    raise ValueError(f"to3d: expected shape (2,) or (2, 2), got {a.shape}")


@pointwise
def to2d(a):
    """
    Return the in-plane part of a 3D vector or tensor.

    Parameters
    ----------
    a : array_like or Field
        Vector ``(3,)`` or tensor ``(3, 3)``.

    Returns
    -------
    array or Field
        Vector ``(2,)`` or tensor ``(2, 2)``.

    Raises
    ------
    ValueError
        If ``a`` is not of the shape ``(3,)`` or ``(3, 3)``.
    """
    a = jnp.asarray(a)
    if a.shape == (3,):
        return a[:2]
    if a.shape == (3, 3):
        return a[:2, :2]
    raise ValueError(f"to2d: expected shape (3,) or (3, 3), got {a.shape}")
