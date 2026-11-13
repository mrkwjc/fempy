# -*- coding: utf-8 -*-
"""
Regression and consistency tests for elastic SVE (fempy.rve.elastic).

Reference values are homogenized quantities (tensors, energies), which do
not depend on mesher node numbering. Regenerate them with:

    python -c "from fempy.tests.rve import test_elastic_sve as t; t.regenerate()"
"""
import numpy
import pytest
from fempy.tests import common
from fempy.tests.rve import assert_reference

RTOL = 1e-6

PLANE_STRAIN = ['SIGMA', 'EPS1', 'EPS2', 'EPS3', 'ROT', 'ENERGY', 'energy',
                'hill', 'hill2', 'CIJKL_A', 'CIJKL', 'CIJKL_T', 'LAME',
                'YOUNG_POISSON']
ELASTIC_3D = ['SIGMA', 'EPS1', 'energy', 'hill', 'CIJKL_A', 'CIJKL',
              'CIJKL_T']


def plane_strain_sve():
    from fempy.geometry.shapes import Circles
    from fempy.rve.elastic.rve import PlaneStrainSVE
    d = Circles(r=[1000., 500.], elsize=250., hole=False).gmsh.domain(order=1)
    m = PlaneStrainSVE(d)
    m.ev(20000, 0.3, 'D0')
    m.ev(2, 0.3, 'D1')
    m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
    m.solve()
    return m


def box_with_ball_sve():
    from fempy.rve.elastic.rve import LinearElastic3DSVE
    d = common.BoxWithBall(elsize=0.25)
    m = LinearElastic3DSVE(d, ellsize=0.01)
    m.ev(20000, 0.3, 'box')
    m.ev(200, 0.3, 'ball')
    m.EPS = numpy.array([[1e-4, 1e-4, -1e-4],
                         [1e-4, -1e-4, 1e-4],
                         [-1e-4, 1e-4, 1e-4]])
    m.solve()
    return m


def homogeneous_box_sve():
    from fempy.geometry.shapes import Box
    from fempy.rve.elastic.rve import LinearElastic3DSVE
    g = Box()
    g.options.Mesh.CharacteristicLengthFactor = 1.
    g.options.Mesh.Algorithm3D = 4
    m = LinearElastic3DSVE(g.domain(1), ellsize=0.01)
    m.ev(20000, 0.3)
    m.EPS = numpy.array([[1e-4, 1e-4, -1e-4],
                         [1e-4, -1e-4, 1e-4],
                         [-1e-4, 1e-4, 1e-4]])
    m.solve()
    return m


def values(m, names):
    return {n: numpy.asarray(getattr(m, n), dtype=float) for n in names}


def isotropic_cijkl(E, v, nd=3):
    lam = E*v/((1+v)*(1-2*v))
    mu = E/(2*(1+v))
    I = numpy.eye(nd)
    return (lam*numpy.einsum('ij,kl->ijkl', I, I) +
            mu*(numpy.einsum('ik,jl->ijkl', I, I) +
                numpy.einsum('il,jk->ijkl', I, I)))


@pytest.fixture(scope='module')
def ps():
    return plane_strain_sve()


@pytest.fixture(scope='module')
def bb():
    return box_with_ball_sve()


class TestPlaneStrainSVE:
    def test_reference(self, ps):
        assert_reference('elastic_sve_2D.npz', values(ps, PLANE_STRAIN),
                         rtol=RTOL)

    def test_average_strain_equals_prescribed(self, ps):
        for name in ['EPS1', 'EPS2', 'EPS3']:
            numpy.testing.assert_allclose(getattr(ps, name), ps.EPS,
                                          rtol=1e-8, atol=1e-14)

    def test_hill_estimates_agree(self, ps):
        numpy.testing.assert_allclose(ps.hill, ps.hill2, rtol=1e-8)

    def test_tangent_matches_exact_cijkl(self, ps):
        C = ps.CIJKL
        numpy.testing.assert_allclose(ps.CIJKL_T, C,
                                      atol=1e-6*numpy.abs(C).max())

    def test_cijkl_symmetries(self, ps):
        C = ps.CIJKL
        atol = 1e-6*numpy.abs(C).max()
        numpy.testing.assert_allclose(C, C.transpose(1, 0, 2, 3), atol=atol)
        numpy.testing.assert_allclose(C, C.transpose(0, 1, 3, 2), atol=atol)
        numpy.testing.assert_allclose(C, C.transpose(2, 3, 0, 1), atol=atol)


class TestElastic3DSVE:
    def test_reference(self, bb):
        assert_reference('elastic_sve_3D.npz', values(bb, ELASTIC_3D),
                         rtol=RTOL)

    def test_tangent_matches_exact_cijkl(self, bb):
        C = bb.CIJKL
        numpy.testing.assert_allclose(bb.CIJKL_T, C,
                                      atol=1e-6*numpy.abs(C).max())

    def test_soft_inclusion_lowers_stiffness(self, bb):
        C = bb.CIJKL
        C0 = isotropic_cijkl(20000, 0.3)
        assert (numpy.linalg.eigvalsh(C0.reshape(9, 9) - C.reshape(9, 9))
                > -1e-6*numpy.abs(C0).max()).all()

    def test_homogeneous_box_gives_material_stiffness(self):
        m = homogeneous_box_sve()
        C0 = isotropic_cijkl(20000, 0.3)
        atol = 1e-8*numpy.abs(C0).max()
        numpy.testing.assert_allclose(m.CIJKL, C0, atol=atol)
        numpy.testing.assert_allclose(m.CIJKL_T, C0, atol=atol)
        numpy.testing.assert_allclose(m.SIGMA,
                                      numpy.tensordot(C0, m.EPS), rtol=1e-8)
        assert abs(m.hill) < 1e-12


def regenerate():
    assert_reference('elastic_sve_2D.npz',
                     values(plane_strain_sve(), PLANE_STRAIN),
                     regenerate=True)
    assert_reference('elastic_sve_3D.npz',
                     values(box_with_ball_sve(), ELASTIC_3D),
                     regenerate=True)
