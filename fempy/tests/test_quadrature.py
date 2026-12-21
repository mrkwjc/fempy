import numpy as np
import pytest

from fempy import quadrature as q


def _monomials(dim, degree):
    from itertools import product
    return [e for e in product(range(degree + 1), repeat=dim)
            if sum(e) <= degree]


def _exact_cube(e):
    # integral of prod x_i^e_i over [-1, 1]^dim
    return np.prod([0. if k % 2 else 2./(k + 1) for k in e])


def _exact_simplex(e):
    # integral of prod x_i^e_i over the unit simplex:
    # prod(e_i!) / (sum(e_i) + dim)!
    from math import factorial, prod
    return prod(factorial(k) for k in e)/factorial(sum(e) + len(e))


def _check(r, dim, degree, exact):
    assert r.points.shape == (len(r.weights), dim)
    for e in _monomials(dim, degree):
        val = np.sum(r.weights*np.prod(r.points**np.array(e), axis=1))
        assert np.isclose(val, exact(e), rtol=1e-13, atol=1e-15), e


@pytest.mark.parametrize("rule,dim", [(q.line, 1), (q.quad, 2),
                                      (q.hexa, 3)])
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 7, 9])
def test_cube_rules_exact(rule, dim, degree):
    r = rule(degree)
    assert r.degree >= degree
    _check(r, dim, r.degree, _exact_cube)


@pytest.mark.parametrize("rule,dim", [(q.tria, 2), (q.tetr, 3)])
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6, 7, 8])
def test_simplex_rules_exact(rule, dim, degree):
    r = rule(degree)
    assert r.degree >= degree
    assert np.all(r.points >= 0) and np.all(r.points.sum(1) <= 1)
    _check(r, dim, r.degree, _exact_simplex)


@pytest.mark.parametrize("dim", [2, 3])
@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5, 6])
def test_collapsed_exact(dim, degree):
    r = q.collapsed(dim, degree)
    assert r.degree >= degree
    _check(r, dim, r.degree, _exact_simplex)


def test_gauss_ordered_like_nodes():
    g = 1/np.sqrt(3)
    assert np.allclose(q.quad(3).points,
                       [[-g, -g], [g, -g], [g, g], [-g, g]])
    g = np.sqrt(0.6)
    p = q.quad(5).points
    assert np.allclose(p[4], [0, -g]) and np.allclose(p[8], [0, 0])
    p = q.hexa(5).points
    assert np.allclose(p[8], [0, -g, -g]) and np.allclose(p[26], [0, 0, 0])


def test_rules_are_readonly():
    r = q.quad(3)
    with pytest.raises(ValueError):
        r.points[0, 0] = 1.
