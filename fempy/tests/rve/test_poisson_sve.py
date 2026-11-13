# -*- coding: utf-8 -*-
"""
Regression and consistency tests for Poisson SVE (fempy.rve.poisson).

Regenerate the reference with:

    python -c "from fempy.tests.rve import test_poisson_sve as t; t.regenerate()"
"""
import numpy
import pytest
from fempy.tests.rve import assert_reference

METHODS = ['solve_kinematic', 'solve_static', 'solve_generalized',
           'solve_self_consistent', 'solve_periodic']
PJ = [1., 0.]


def poisson_sve():
    from fempy.geometry.shapes import Rectangle, Circle
    from fempy.rve.poisson.poisson import PoissonSVE
    a = 1.
    matrix = Rectangle(a=a, b=a, elsize=0.1*a, group='D0')
    inclusion = Circle(r=a*0.2821, center=[0.1, 0.1], elsize=0.1*a,
                       group='D1')
    matrix.add_hole(inclusion)
    d = (matrix + inclusion).gmsh.domain(order=2)
    m = PoissonSVE(d)
    m.aij[:, ..., 0, 0] = 1.
    m.aij[:, ..., 1, 1] = 1.
    m.aij['D1', ..., 0, 0] = 0.001
    m.aij['D1', ..., 1, 1] = 0.001
    return m


def results(m):
    res = {'AIJav': numpy.asarray(m.AIJav, dtype=float)}
    for method in METHODS:
        AIJ, p = getattr(m, method)(PJ)
        res[method] = numpy.asarray(AIJ, dtype=float)
        res[method + '_pnorm'] = numpy.linalg.norm(numpy.asarray(p))
    return res


@pytest.fixture(scope='module')
def res():
    return results(poisson_sve())


def test_reference(res):
    assert_reference('poisson_sve.npz', res, rtol=1e-6)


def test_bounds(res):
    """average >= kinematic >= periodic >= static (in the energy sense)."""
    def d(a, b):  # a - b is positive semi-definite
        return numpy.linalg.eigvalsh(res[a] - res[b]).min() > -1e-10
    assert d('AIJav', 'solve_kinematic')
    assert d('solve_kinematic', 'solve_periodic')
    assert d('solve_periodic', 'solve_static')
    for method in ['solve_generalized', 'solve_self_consistent']:
        assert d('solve_kinematic', method)
        assert d(method, 'solve_static')


def test_effective_tensors_symmetric(res):
    for method in METHODS:
        A = res[method]
        numpy.testing.assert_allclose(A, A.T, atol=1e-8*abs(A).max())


def regenerate():
    assert_reference('poisson_sve.npz', results(poisson_sve()),
                     regenerate=True)
