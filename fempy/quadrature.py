"""
Quadrature rules on reference elements.

A rule is a :class:`Rule`: the points and the weights of a reference element,
together with the polynomial degree that it integrates exactly. The functions
give the rule of a degree on the reference point, line, square, cube, triangle
and tetrahedron.

The elements (:mod:`fempy.elements`) take their rules from here. In practice, a
rule is chosen by the degree of an element or of a domain (see
:meth:`Domain.with_quadrature <fempy.domain.Domain.with_quadrature>`), and the
functions here give the tables themselves. The rules are constant NumPy arrays,
computed once and read-only.

The degree of a rule is understood as follows:

- On the line, the square and the cube, it is the degree in each coordinate.
  ``n`` Gauss points in each direction integrate the degree ``2n - 1`` exactly.
- On the triangle and the tetrahedron, it is the degree of the whole
  polynomial. The rules are symmetric up to the degree 5 and collapsed Gauss
  rules above it.

Examples
--------
The three-point Gauss rule integrates ``x^4`` over ``[-1, 1]`` exactly. The
integral is ``2 / 5``:

>>> from fempy import quadrature
>>> r = quadrature.line(5)
>>> len(r.weights), r.degree
(3, 5)
>>> round(float((r.weights * r.points[:, 0] ** 4).sum()), 12)
0.4
"""

from itertools import product
from typing import NamedTuple

import numpy as np

__all__ = ["Rule", "point", "line", "quad", "hexa", "tria", "tetr",
           "gauss_tensor", "collapsed"]


class Rule(NamedTuple):
    """
    Quadrature rule on a reference element.

    The integral of a function over the reference element is ``sum_i weights[i]
    f(points[i])``. It is exact for the polynomials up to the degree. The
    arrays are read-only.
    """

    points: np.ndarray   # (npoint, ndime) local coordinates
    weights: np.ndarray  # (npoint,)
    degree: int          # polynomials up to this degree are exact


Rule.points.__doc__ = "The points, ``(npoint, ndime)``, in local coordinates."
Rule.weights.__doc__ = "The weights, ``(npoint,)``."
Rule.degree.__doc__ = "The polynomial degree integrated exactly."


def _rule(points, weights, degree):
    points = np.array(points, dtype=float)
    weights = np.array(weights, dtype=float)
    points.setflags(write=False)
    weights.setflags(write=False)
    return Rule(points, weights, degree)


# Sign patterns of the nodes of Lagrange elements. Tensor Gauss rules with
# 1, 2 or 3 points per direction are ordered like these nodes, so Gauss
# point i lies next to node i (the convention of the original fempy).
_ORDER = {
    (1, 2): [(-1,), (1,)],                                  # line2
    (1, 3): [(-1,), (1,), (0,)],                            # line3
    (2, 2): [(-1, -1), (1, -1), (1, 1), (-1, 1)],           # quad4
    (2, 3): [(-1, -1), (1, -1), (1, 1), (-1, 1),            # quad9
             (0, -1), (1, 0), (0, 1), (-1, 0), (0, 0)],
    (3, 2): [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),  # hexa8
             (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)],
    (3, 3): [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),  # hexa27
             (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1),
             (0, -1, -1), (-1, 0, -1), (-1, -1, 0), (1, 0, -1),
             (1, -1, 0), (0, 1, -1), (1, 1, 0), (-1, 1, 0),
             (0, -1, 1), (-1, 0, 1), (1, 0, 1), (0, 1, 1),
             (0, 0, -1), (0, -1, 0), (-1, 0, 0), (1, 0, 0),
             (0, 1, 0), (0, 0, 1), (0, 0, 0)],
}


def gauss_tensor(n, dim):
    """
    Return the tensor-product Gauss-Legendre rule on ``[-1, 1]^dim``.

    Parameters
    ----------
    n : int
        Number of the points in each direction.
    dim : int
        Dimension.

    Returns
    -------
    Rule
        Rule of ``n^dim`` points, exact up to the degree ``2n - 1`` in each
        coordinate.

    Notes
    -----
    With 1, 2 or 3 points in each direction of a line, a square or a cube, the
    points are ordered as the nodes of the Lagrange element of the same number
    of nodes. The point ``i`` thus lies next to the node ``i``. Otherwise, the
    first coordinate runs fastest.

    Examples
    --------
    The rule of two points in each direction of the square is returned:

    >>> from fempy.quadrature import gauss_tensor
    >>> r = gauss_tensor(2, 2)
    >>> print(r.points.round(6), r.weights, r.degree)
    [[-0.57735 -0.57735]
     [ 0.57735 -0.57735]
     [ 0.57735  0.57735]
     [-0.57735  0.57735]] [1. 1. 1. 1.] 3
    """
    x, w = np.polynomial.legendre.leggauss(n)
    idx = [t[::-1] for t in product(range(n), repeat=dim)]
    points = np.array([[x[i] for i in t] for t in idx]).reshape(-1, dim)
    weights = np.array([np.prod([w[i] for i in t]) for t in idx])
    order = _ORDER.get((dim, n))
    if order is not None:
        signs = np.where(np.abs(points) < 1e-12, 0, np.sign(points))
        where = {tuple(int(s) for s in si): k for k, si in enumerate(signs)}
        perm = [where[p] for p in order]
        points, weights = points[perm], weights[perm]
    return _rule(points, weights, 2*n - 1)


def _npoints(degree):
    return max(1, degree//2 + 1)


def point(degree=1):
    """
    Return the rule of the reference point, the element of dimension zero.

    Parameters
    ----------
    degree : int, default 1
        Degree reported by the rule.

    Returns
    -------
    Rule
        One point, of no coordinates, with the weight 1.
    """
    return _rule(np.zeros((1, 0)), [1.], degree)


def line(degree):
    """
    Return the Gauss rule on the reference line ``[-1, 1]``.

    Parameters
    ----------
    degree : int
        Polynomial degree to integrate exactly.

    Returns
    -------
    Rule
        Rule of this degree or higher.

    Examples
    --------
    The degree 3 is integrated exactly by two points:

    >>> from fempy.quadrature import line
    >>> r = line(3)
    >>> print(r.points.ravel().round(6), r.weights, r.degree)
    [-0.57735  0.57735] [1. 1.] 3
    """
    return gauss_tensor(_npoints(degree), 1)


def quad(degree):
    """
    Return the Gauss rule on the reference square ``[-1, 1]^2``.

    Parameters
    ----------
    degree : int
        Polynomial degree to integrate exactly.

    Returns
    -------
    Rule
        Rule of this degree or higher.

    Examples
    --------
    The degree 5 is integrated exactly by nine points, whose weights sum up to
    the area of the square:

    >>> from fempy.quadrature import quad
    >>> r = quad(5)
    >>> len(r.weights), r.degree, round(float(r.weights.sum()), 12)
    (9, 5, 4.0)
    """
    return gauss_tensor(_npoints(degree), 2)


def hexa(degree):
    """
    Return the Gauss rule on the reference cube ``[-1, 1]^3``.

    Parameters
    ----------
    degree : int
        Polynomial degree to integrate exactly.

    Returns
    -------
    Rule
        Rule of this degree or higher.

    Examples
    --------
    The degree 3 is integrated exactly by eight points, whose weights sum up to
    the volume of the cube:

    >>> from fempy.quadrature import hexa
    >>> r = hexa(3)
    >>> len(r.weights), r.degree, round(float(r.weights.sum()), 12)
    (8, 3, 8.0)
    """
    return gauss_tensor(_npoints(degree), 3)


def collapsed(dim, degree):
    """
    Return a rule on the reference simplex of any degree.

    The rule is the Gauss rule on the cube collapsed onto the triangle or the
    tetrahedron (the Duffy transform). It is of any degree, but it has more
    points than the symmetric rules of :func:`tria` and :func:`tetr`. These
    functions use it above the degree 5.

    Parameters
    ----------
    dim : int
        Dimension, 2 for the triangle and 3 for the tetrahedron.
    degree : int
        Polynomial degree to integrate exactly.

    Returns
    -------
    Rule
        Rule of this degree or higher.

    Raises
    ------
    ValueError
        If ``dim`` is not 2 or 3.

    Examples
    --------
    The degree 6 on the triangle is integrated exactly by sixteen points, whose
    weights sum up to the area of the triangle:

    >>> from fempy.quadrature import collapsed
    >>> r = collapsed(2, 6)
    >>> len(r.weights), r.degree, round(float(r.weights.sum()), 12)
    (16, 6, 0.5)
    """
    # the collapse adds dim - 1 to the polynomial degree in the first
    # direction; n Gauss points integrate degree 2n - 1 exactly
    n = (degree + dim + 1)//2
    x, w = np.polynomial.legendre.leggauss(n)
    x, w = (x + 1)/2, w/2  # on [0, 1]
    if dim == 2:
        u, v = (a.ravel() for a in np.meshgrid(x, x, indexing="ij"))
        wu, wv = (a.ravel() for a in np.meshgrid(w, w, indexing="ij"))
        points = np.stack([u, v*(1 - u)], axis=1)
        weights = wu*wv*(1 - u)
        return _rule(points, weights, 2*n - 2)
    if dim == 3:
        u, v, t = (a.ravel() for a in np.meshgrid(x, x, x, indexing="ij"))
        wu, wv, wt = (a.ravel() for a in np.meshgrid(w, w, w, indexing="ij"))
        points = np.stack([u, v*(1 - u), t*(1 - u)*(1 - v)], axis=1)
        weights = wu*wv*wt*(1 - u)**2*(1 - v)
        return _rule(points, weights, 2*n - 3)
    raise ValueError(f"no collapsed rule for dim={dim}")


def tria(degree):
    """
    Return a rule on the reference triangle ``(0, 0), (1, 0), (0, 1)``.

    The rules are symmetric up to the degree 5:

    - One point, of the degree 1.
    - Three points, of the degree 2.
    - Seven points, of the degree 5 (Radon's).

    Above the degree 5, they are collapsed Gauss rules (see :func:`collapsed`).

    Parameters
    ----------
    degree : int
        Polynomial degree to integrate exactly.

    Returns
    -------
    Rule
        Rule of this degree or higher.

    Examples
    --------
    The integral of ``x^2 y`` over the triangle, ``1 / 60``, is computed
    exactly:

    >>> from fempy.quadrature import tria
    >>> r = tria(3)
    >>> len(r.weights), r.degree
    (7, 5)
    >>> x, y = r.points.T
    >>> round(float((r.weights * x ** 2 * y).sum() * 60), 12)
    1.0
    """
    if degree <= 1:
        return _rule([[1/3, 1/3]], [1/2], 1)
    if degree == 2:
        a, b = 1/6, 2/3
        return _rule([[a, a], [b, a], [a, b]], [1/6, 1/6, 1/6], 2)
    if degree <= 5:
        # 7-point rule of degree 5 (Radon), closed form
        r = np.sqrt(15)
        a1, a2 = (6 - r)/21, (6 + r)/21
        w1, w2 = (155 - r)/2400, (155 + r)/2400
        points = [[1/3, 1/3],
                  [a1, a1], [1 - 2*a1, a1], [a1, 1 - 2*a1],
                  [a2, a2], [1 - 2*a2, a2], [a2, 1 - 2*a2]]
        return _rule(points, [9/80] + [w1]*3 + [w2]*3, 5)
    return collapsed(2, degree)


def tetr(degree):
    """
    Return a rule on the reference tetrahedron ``(0, 0, 0), (1, 0, 0), (0, 1,
    0), (0, 0, 1)``.

    The rules are symmetric up to the degree 5:

    - One point, of the degree 1.
    - Four points, of the degree 2.
    - Fourteen points, of the degree 5 (Walkington's).

    Above the degree 5, they are collapsed Gauss rules (see :func:`collapsed`).

    Parameters
    ----------
    degree : int
        Polynomial degree to integrate exactly.

    Returns
    -------
    Rule
        Rule of this degree or higher.

    Examples
    --------
    The degree 2 is integrated exactly by four points, whose weights sum up to
    the volume of the tetrahedron:

    >>> from fempy.quadrature import tetr
    >>> r = tetr(2)
    >>> len(r.weights), r.degree, round(float(r.weights.sum() * 6), 12)
    (4, 2, 1.0)
    """
    if degree <= 1:
        return _rule([[1/4, 1/4, 1/4]], [1/6], 1)
    if degree == 2:
        a, b = (5 - np.sqrt(5))/20, (5 + 3*np.sqrt(5))/20
        points = [[a, a, a], [b, a, a], [a, b, a], [a, a, b]]
        return _rule(points, [1/24]*4, 2)
    if degree <= 5:
        # symmetric 14-point rule of degree 5 (Walkington), parameters
        # solved from the moment equations
        a1, w1 = 0.09273525031089191, 0.01224884051939387
        a2, w2 = 0.31088591926330106, 0.018781320953003236
        b, w3 = 0.04550370412564589, 0.00709100346284637
        points = _orbit4(a1) + _orbit4(a2) + _orbit6(b)
        return _rule(points, [w1]*4 + [w2]*4 + [w3]*6, 5)
    return collapsed(3, degree)


def _orbit4(a):
    # points of the tetrahedron with barycentric coordinates (a, a, a, 1-3a)
    c = 1 - 3*a
    return [[a, a, a], [c, a, a], [a, c, a], [a, a, c]]


def _orbit6(b):
    # points with barycentric coordinates (b, b, 1/2-b, 1/2-b)
    c = 0.5 - b
    return [[b, b, c], [b, c, b], [c, b, b], [b, c, c], [c, b, c], [c, c, b]]
