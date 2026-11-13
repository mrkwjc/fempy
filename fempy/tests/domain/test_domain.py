# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 22:47:46 2014

@author: mwojc
"""

from fempy.backends import np
from fempy.domain.domain import Domain
from fempy.domain.domain import (Volume, Surface, Curve, Curve2D,
                                 Surface3D, Curve3D)
from fempy.tests import testdata, common
import pytest


class TestDomain(object):
    def call_attributes(self, d):
        d.faces
        d.boundary
        d.ndime
        d.nnode
        d.nedim
        d.nelem
        d.nenod
        d.ndeg
        d.coors
        d.conec
        d.ecoors
        d.gcoors
        d.gjac
        d.gdet
        d.gvol
        d.evol
        d.vol
        d.gijac
        d.egn
        d.egnk
        d.xyz
        d.xi
        d.x
        d.y
        d.z
        d.XC
        d.xic
        d.bbox

    def get_built_in_ngroups(self, d):
        d.ngroups['__inner__']
        d.ngroups['__outer__']
        d.ngroups['__INNER__']
        d.ngroups['__OUTER__']
        d.boundary.ngroups['__inner__']
        d.boundary.ngroups['__outer__']
        d.boundary.ngroups['__INNER__']
        d.boundary.ngroups['__OUTER__']

        d.egroups['__inner__']
        d.egroups['__outer__']
        d.egroups['__INNER__']
        d.egroups['__OUTER__']
        d.boundary.egroups['__inner__']
        d.boundary.egroups['__outer__']
        d.boundary.egroups['__INNER__']
        d.boundary.egroups['__OUTER__']

        d.ngroups['__left__']
        d.ngroups['__right__']
        d.ngroups['__LEFT__']
        d.ngroups['__RIGHT__']
        d.boundary.ngroups['__left__']
        d.boundary.ngroups['__right__']
        d.boundary.ngroups['__LEFT__']
        d.boundary.ngroups['__RIGHT__']

        d.boundary.egroups['__left__']
        d.boundary.egroups['__right__']
        d.boundary.egroups['__LEFT__']
        d.boundary.egroups['__RIGHT__']

        d.ngroups['__fix0__']
        d.ngroups['__FIX0__']
        d.boundary.ngroups['__fix0__']
        d.boundary.ngroups['__FIX0__']


class TestVolume(TestDomain):
    def test_tetr4(self):
        coors = np.loadtxt(testdata + 'cylinder4n.coors')
        conec = np.loadtxt(testdata + 'cylinder4n.conec', dtype=int)
        c = Volume(coors, conec)  # , 'tetr4')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Volume)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_tetr4_outer_inner(self):
        # test outer and inner
        d = common.BoxWithBall(hole=True, order=1)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_tetr10(self):
        coors = np.loadtxt(testdata + 'cylinder10n.coors')
        conec = np.loadtxt(testdata + 'cylinder10n.conec', dtype=int)
        c = Volume(coors, conec, 'tetr10')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Volume)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_tetr10_outer_inner(self):
        # test outer and inner
        d = common.BoxWithBall(hole=True, order=2)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_hexa8_outer_inner(self):
        # test outer and inner
        d = common.Box(7, order=1, hexa=True)
        assert d.etype.name == 'hexa8'
        self.call_attributes(d)
        self.get_built_in_ngroups(d)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) == 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.exterior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_hexa20_outer_inner(self):
        # test outer and inner
        d = common.Box(7, order=1.5, hexa=True)
        assert d.etype.name == 'hexa20'
        self.call_attributes(d)
        self.get_built_in_ngroups(d)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) == 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.exterior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_hexa27_outer_inner(self):
        # test outer and inner
        d = common.Box(7, order=2, hexa=True)
        assert d.etype.name == 'hexa27'
        self.call_attributes(d)
        self.get_built_in_ngroups(d)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) == 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.exterior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_bbox_Volume3D(self):
        d = common.BoxWithBall(hole=True, order=2)
        aaae = np.testing.assert_array_almost_equal
        assert d['__left__'].nelem == 0
        assert d.boundary['__left__'].nelem > 0
        aaae(d.boundary['__left__'].coors[:, 0], d.boundary.bbox[0, 0])
        aaae(d.boundary['__right__'].coors[:, 0], d.boundary.bbox[1, 0])
        aaae(d.boundary['__bottom__'].coors[:, 1], d.boundary.bbox[0, 1])
        aaae(d.boundary['__top__'].coors[:, 1], d.boundary.bbox[1, 1])
        aaae(d.boundary['__back__'].coors[:, 2], d.boundary.bbox[0, 2])
        aaae(d.boundary['__front__'].coors[:, 2], d.boundary.bbox[1, 2])
        idx1 = d.boundary.egroups['__left__']
        idx2 = d.boundary.egroups['__outer__^(__right__+__bottom__+__top__+'
                                  '__front__+__back__)']
        aaae(idx1, idx2)
        #
        assert d['x>0'].boundary['__LEFT__'].nelem == 0
        assert d['y>0'].boundary['__BOTTOM__'].nelem == 0
        assert d['z>0'].boundary['__BACK__'].nelem == 0


class TestSurface(TestDomain):
    def test_tria3(self):
        coors = np.loadtxt(testdata + 'circle3n.coors')
        conec = np.loadtxt(testdata + 'circle3n.conec', dtype=int)
        c = Surface(coors, conec, 'tria3')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Surface)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_tria3_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=1)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_tria6(self):
        coors = np.loadtxt(testdata + 'circle6n.coors')
        conec = np.loadtxt(testdata + 'circle6n.conec', dtype=int)
        c = Surface(coors, conec, 'tria6')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Surface)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_tria6_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=2)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_quad4_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=1, quads=True)
        assert d.etype.name == 'quad4'
        self.call_attributes(d)
        self.get_built_in_ngroups(d)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_quad8_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=1.5, quads=True)
        assert d.etype.name == 'quad8'
        self.call_attributes(d)
        self.get_built_in_ngroups(d)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_quad9_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=2, quads=True)
        assert d.etype.name == 'quad9'
        self.call_attributes(d)
        self.get_built_in_ngroups(d)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_bbox_Surface2D(self):
        d = common.SquareWithCircle(hole=True, order=2)
        aaae = np.testing.assert_array_almost_equal
        assert d['__left__'].nelem == 0
        assert d.boundary['__left__'].nelem > 0
        aaae(d.boundary['__left__'].coors[:, 0], d.boundary.bbox[0, 0])
        aaae(d.boundary['__right__'].coors[:, 0], d.boundary.bbox[1, 0])
        aaae(d.boundary['__bottom__'].coors[:, 1], d.boundary.bbox[0, 1])
        aaae(d.boundary['__top__'].coors[:, 1], d.boundary.bbox[1, 1])
        with pytest.raises(KeyError):
            d['__front__']
        with pytest.raises(KeyError):
            d['__back__']
        idx1 = d.boundary.egroups['__left__']
        idx2 = d.boundary.egroups['__outer__^(__right__+__bottom__+__top__)']
        aaae(idx1, idx2)
        #
        assert d['x>0'].boundary['__LEFT__'].nelem == 0
        assert d['y>0'].boundary['__BOTTOM__'].nelem == 0


class TestCurve(TestDomain):
    def test_line2(self):
        coors = np.loadtxt(testdata + 'line2n.coors')
        coors = coors[:, None]
        conec = np.loadtxt(testdata + 'line2n.conec', dtype=int)
        c = Curve(coors, conec, 'line2')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Curve)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_line2_outer_inner(self):
        # test outer and inner
        coors = np.loadtxt(testdata + 'line2n.coors')
        coors = coors[:, None]
        conec = np.loadtxt(testdata + 'line2n.conec', dtype=int)
        d = Curve(coors, conec)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        # print(b.nnode, b.nelem, d.interior.nelem, d.interior.nnode)
        assert len(b.egroups['__outer__']) == 2

    def test_line3(self):
        coors = np.loadtxt(testdata + 'line3n.coors')
        coors = coors[:, None]
        conec = np.loadtxt(testdata + 'line3n.conec', dtype=int)
        c = Curve(coors, conec, 'line3')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Curve)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_line3_outer_inner(self):
        # test outer and inner
        coors = np.loadtxt(testdata + 'line3n.coors')
        coors = coors[:, None]
        conec = np.loadtxt(testdata + 'line3n.conec', dtype=int)
        d = Curve(coors, conec)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2

    def test_bbox_Curve1D(self):
        coors = np.loadtxt(testdata + 'line3n.coors')
        coors = coors[:, None]
        conec = np.loadtxt(testdata + 'line3n.conec', dtype=int)
        d = Curve(coors, conec)
        aaae = np.testing.assert_array_almost_equal
        assert d['__left__'].nelem == 0
        assert d.boundary['__left__'].nelem > 0
        aaae(d.boundary['__left__'].coors[:, 0], d.boundary.bbox[0, 0])
        aaae(d.boundary['__right__'].coors[:, 0], d.boundary.bbox[1, 0])
        with pytest.raises(KeyError):
            d['__top__']
        with pytest.raises(KeyError):
            d['__bottom__']
        with pytest.raises(KeyError):
            d['__front__']
        with pytest.raises(KeyError):
            d['__back__']
        idx1 = d.boundary.egroups['__left__']
        idx2 = d.boundary.egroups['__outer__^__right__']
        aaae(idx1, idx2)
        #
        assert d['x>0.5'].boundary['__LEFT__'].nelem == 0


class TestCurve2D(TestDomain):
    def test_line2(self):
        coors = np.loadtxt(testdata + 'circum2n.coors')
        conec = np.loadtxt(testdata + 'circum2n.conec', dtype=int)
        c = Curve2D(coors, conec, 'line2')
        self.call_attributes(c)
        # More attributes
        c.tangent
        c.normal
        c.gjac
        d = Domain(coors, conec)
        assert isinstance(d, Curve2D)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_line2_outer_inner(self):
        # Closed curve - no boundary!
        coors = np.loadtxt(testdata + 'circum2n.coors')
        conec = np.loadtxt(testdata + 'circum2n.conec', dtype=int)
        d = Curve2D(coors, conec)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        assert len(b.egroups['__outer__']) == 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d['x>0'].boundary  # This should be non empty
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2

    def test_line3(self):
        coors = np.loadtxt(testdata + 'circum3n.coors')
        conec = np.loadtxt(testdata + 'circum3n.conec', dtype=int)
        c = Curve2D(coors, conec, 'line3')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac
        d = Domain(coors, conec)
        assert isinstance(d, Curve2D)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_line3_outer_inner(self):
        # Closed curve - no boundary!
        coors = np.loadtxt(testdata + 'circum3n.coors')
        conec = np.loadtxt(testdata + 'circum3n.conec', dtype=int)
        d = Curve2D(coors, conec)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        assert len(b.egroups['__outer__']) == 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d['x>0'].boundary  # This should be non empty
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2

    def test_bbox_Curve2D(self):
        coors = np.loadtxt(testdata + 'circum3n.coors')
        conec = np.loadtxt(testdata + 'circum3n.conec', dtype=int)
        d = Curve2D(coors, conec)
        aaae = np.testing.assert_array_almost_equal
        assert d['__left__'].nelem == 0
        assert d.faces['__left__'].nelem == 2
        assert d.faces['__right__'].nelem == 2
        assert d.boundary.bbox is None  # empty boundary for circle
        aaae(d.faces['__left__'].coors[:, 0], d.faces.bbox[0, 0])
        aaae(d.faces['__right__'].coors[:, 0], d.faces.bbox[1, 0])
        aaae(d.faces['__bottom__'].coors[:, 1], d.faces.bbox[0, 1])
        aaae(d.faces['__top__'].coors[:, 1], d.faces.bbox[1, 1])
        with pytest.raises(KeyError):
            d['__front__']
        with pytest.raises(KeyError):
            d['__back__']
        #
        assert d['x>0'].boundary['__LEFT__'].nelem == 0
        assert d['y>0'].boundary['__BOTTOM__'].nelem == 0


class TestSurface3D(TestDomain):
    def test_tria3(self):
        coors = np.loadtxt(testdata + 'paraboloid3n.coors')
        conec = np.loadtxt(testdata + 'paraboloid3n.conec', dtype=int)
        c = Surface3D(coors, conec, 'tria3')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac
        d = Domain(coors, conec)
        assert isinstance(d, Surface3D)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_tria3_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=1, rotate=True)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_tria6(self):
        coors = np.loadtxt(testdata + 'paraboloid6n.coors')
        conec = np.loadtxt(testdata + 'paraboloid6n.conec', dtype=int)
        c = Surface3D(coors, conec, 'tria6')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac
        d = Domain(coors, conec)
        assert isinstance(d, Surface3D)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_tria6_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=2, rotate=True)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_quad4(self):
        from fempy.geometry import Gmsh
        c = Gmsh(testdata + 'gmsh/paraboloid4n.geo').domain(order=1)
        assert c.etype.name == 'quad4'
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac
        assert isinstance(c, Surface3D)
        self.get_built_in_ngroups(c)

    def test_quad4_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=1, rotate=True,
                                    quads=True)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_quad8(self):
        from fempy.geometry import Gmsh
        c = Gmsh(testdata + 'gmsh/paraboloid8n.geo').domain(order=1.5)
        assert c.etype.name == 'quad8'
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac
        assert isinstance(c, Surface3D)
        self.get_built_in_ngroups(c)

    def test_quad8_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=1.5, rotate=True,
                                    quads=True)
        assert d.etype.name == 'quad8'
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_quad9(self):
        from fempy.geometry import Gmsh
        c = Gmsh(testdata + 'gmsh/paraboloid9n.geo').domain(order=2)
        assert c.etype.name == 'quad9'
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac
        assert isinstance(c, Surface3D)
        self.get_built_in_ngroups(c)

    def test_quad9_outer_inner(self):
        # test outer and inner
        d = common.SquareWithCircle(hole=True, order=2, rotate=True,
                                    quads=True)
        assert d.etype.name == 'quad9'
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__inner__'], b.egroups['boundary^__outer__'])
        assert len(b.egroups['__inner__']) > 0

    def test_bbox_Surface3D(self):
        d = common.SquareWithCircle(hole=True, order=2, rotate=True)
        aaae = np.testing.assert_array_almost_equal
        assert d['__left__'].nelem == 0
        assert len(d.ngroups['__left__']) == 1
        aaae(d.coors['__left__', 0], d.bbox[0, 0])
        aaae(d.coors['__right__', 0], d.bbox[1, 0])
        aaae(d.coors['__bottom__', 1], d.bbox[0, 1])
        aaae(d.coors['__top__', 1], d.bbox[1, 1])
        aaae(d.coors['__back__', 2], d.bbox[0, 2])
        aaae(d.coors['__front__', 2], d.bbox[1, 2])
        #
        assert d['x>0'].boundary['__LEFT__'].nelem == 0
        assert d['y>0'].boundary['__BOTTOM__'].nelem == 0
        assert d['z>0'].boundary['__BACK__'].nelem == 0


class TestCurve3D(TestDomain):
    def test_line2(self):
        coors = np.loadtxt(testdata + 'spiral2n.coors')
        conec = np.loadtxt(testdata + 'spiral2n.conec', dtype=int)
        c = Curve3D(coors, conec, 'line2')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.orient
        c.gjac
        d = Domain(coors, conec)
        assert isinstance(d, Curve3D)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_line2_outer_inner(self):
        # test outer and inner
        coors = np.loadtxt(testdata + 'spiral2n.coors')
        conec = np.loadtxt(testdata + 'spiral2n.conec', dtype=int)
        d = Curve3D(coors, conec)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2

    def test_line3(self):
        coors = np.loadtxt(testdata + 'spiral3n.coors')
        conec = np.loadtxt(testdata + 'spiral3n.conec', dtype=int)
        c = Curve3D(coors, conec, 'line3')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.orient
        c.gjac
        d = Domain(coors, conec)
        assert isinstance(d, Curve3D)
        self.call_attributes(d)
        self.get_built_in_ngroups(d)

    def test_line3_outer_inner(self):
        # test outer and inner
        coors = np.loadtxt(testdata + 'spiral3n.coors')
        conec = np.loadtxt(testdata + 'spiral3n.conec', dtype=int)
        d = Curve3D(coors, conec)
        b = d.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2
        aaae(d.coors['__OUTER__'], b.coors['__OUTER__'])
        # test outer and inner - SUBDOMAIN
        b = d.interior.boundary
        aaae = np.testing.assert_array_almost_equal
        aaae(b.egroups['__outer__'], b.egroups['boundary'])
        assert len(b.egroups['__inner__']) == 0
        assert len(b.egroups['__outer__']) == 2

    def test_bbox_Curve3D(self):
        coors = np.loadtxt(testdata + 'spiral3n.coors')
        conec = np.loadtxt(testdata + 'spiral3n.conec', dtype=int)
        d = Curve3D(coors, conec)
        aaae = np.testing.assert_array_almost_equal
        assert d['__left__'].nelem == 0
        assert len(d.ngroups['__left__']) == 1
        aaae(d.coors['__left__', 0], d.bbox[0, 0])
        aaae(d.coors['__right__', 0], d.bbox[1, 0])
        aaae(d.coors['__bottom__', 1], d.bbox[0, 1])
        aaae(d.coors['__top__', 1], d.bbox[1, 1])
        aaae(d.coors['__back__', 2], d.bbox[0, 2])
        aaae(d.coors['__front__', 2], d.bbox[1, 2])


class TestSimpleDomain2D(common.Simple2D):
    def test_boundary(self):
        c1 = self.conec1D[:-1]  # without last element
        c2 = self.domain2D.boundary.index.conec_g
        b1 = np.lexsort(c1.T)
        b2 = np.lexsort(c2.T)
        assert np.allclose(c1[b1], c2[b2])

    def test_indexing(self):
        allc = np.allclose
        nnz = np.nonzero
        nnz2 = lambda x: x  # np.nonzero
        d = self.domain2D
        # b = self.boundary
        assert allc(nnz2(d.egroups['q2']), [2, 3])
        assert allc(nnz2(d.ngroups['q2']), [1, 2, 4, 5])
        assert allc(d['q2'].index.lst, [2, 3])
        assert allc(d['q2'].index.nidx.lst, [1, 2, 4, 5])
        assert d.index.nidx.root is d['q2'].index.nidx.root
        assert d.index.root is d['q2'].index.root

    def test_subdomain(self):
        allc = np.allclose
        nnz = np.nonzero
        nnz2 = lambda x: x  # np.nonzero
        d = self.domain2D
        d.faces.egroups['left'] = [1, 3, 4]
        q4 = d['q4']
        assert d.faces.index.root is q4.faces.index.root
        assert allc(nnz(q4.index.msk)[0], [6, 7])
        assert allc(nnz(q4.index.nidx.msk)[0], [4, 5, 7, 8])
        assert allc(len(q4.index.lst[q4.egroups['boundary']]), 0)
        assert allc(len(q4.index.lst[q4.egroups['BOUNDARY']]), 0)
        assert allc(len(q4.index.lst[q4.egroups['CUT']]), 0)
#         assert allc(q4.eidx.lst[q4.egroups['boundary']], [6, 7])
#         assert allc(q4.eidx.lst[q4.egroups['BOUNDARY']], [7])
#         assert allc(q4.eidx.lst[q4.egroups['CUT']], [6])
        assert allc(q4.faces.coors['left'], d.coors['left*q4'])
        assert allc(q4.boundary.coors['left'], d.coors['left*q4'])
        assert allc(d.coors['q2*q4'], q4.coors['q2'])
        assert allc(q4.boundary.vol, 4.)
        assert allc(q4.vol, 1.)
        assert allc(q4.boundary['q2*q4'].conec.shape[0], 1)
        assert allc(q4.faces['q2*q4'].conec.shape[0], 1)

    def test_ngroups_numbers(self):
        from fempy.fields.nfields import nScalar
        d = self.domain2D
        u = nScalar(d, np.arange(d.nnode))
        assert len(u) == 9

        b = d.boundary
        bu = nScalar(b, np.arange(b.nnode))
        assert len(bu) == 8

        bu[:] = 1
        uu = u + bu
        assert len(uu) == 9
        assert uu[0] == 1
        assert uu[4] == 4
        assert uu[5] == 6

        u[:] = 3
        buu = bu + u
        assert len(buu) == 8
        assert np.allclose(buu, 4)

        u += bu
        assert len(u) == 9
        assert u[0] == 4
        assert u[4] == 3
        assert u[5] == 4

        bu += u
        assert len(bu) == 8
        assert np.allclose(bu, 5)

    def test_ngroups_sorted_indices(self):
        allc = np.allclose
        d = self.domain2D
        ngroup = d.ngroups.ngroup
        assert allc(ngroup('l'), [0, 3, 6])
        assert allc(ngroup('l', reverse=True), [6, 3, 0])
        assert allc(ngroup('l', 'y', reverse=False), [0, 3, 6])
        assert allc(ngroup('cross'), [2, 4, 6])
        assert allc(ngroup('cross', 'x'), [6, 4, 2])
        assert allc(ngroup('cross', 'y'), [2, 4, 6])
        assert allc(ngroup('cross', 'xy'), [2, 4, 6])
        assert allc(ngroup('cross', 'yx'), [6, 4, 2])

    def test_cached_properties(self):
        d = self.domain2D
        f = d.faces
        b = d.boundary
        d.coors
        d.gvol
        d.boundary.normal
        assert d.coors is d.__dict__['coors']
        assert d.gijac is d.__dict__['gijac']
        assert d.boundary.normal is d.boundary.__dict__['normal']
        d.invalidate_caches()
        with pytest.raises(KeyError):
            d.__dict__['coors']
        with pytest.raises(KeyError):
            d.__dict__['gijac']
        with pytest.raises(KeyError):
            d.boundary.__dict__['normal']
        assert f is d.faces
        assert b is d.boundary

#    def test_inheritance(self):
#        d = self.domain2D
#        f = d.faces
#        # b = d.boundary
#        d.coors
#        d.gvol
#        d.boundary.normal
#        assert np.allclose(d.coors, f.coors)
#        d.coors += np.random.rand(*d.coors.shape)*0.01
#        assert np.allclose(d.coors, f.coors)

    def test_update(self):
        d = self.domain2D
        coors = d.coors
        disp = np.random.rand(*coors.shape)*0.01
        d.update(disp)
        assert np.allclose(d.coors, coors+disp)
        d.update(-disp)  # recover original coors

    def test_axisymmetry(self):
        allc = np.allclose
        nnz = np.nonzero
        nnz2 = lambda x: x  # np.nonzero
        d = self.domain2D
        b = d.boundary

        d.axis = 'auto'
        assert allc(d.axis, 0.)
        assert allc(d.radius, d.gcoors[..., 0])
        assert allc(d.radiusn, d.coors[..., 0])
        assert allc(d.gvol, 2*np.pi*d.radius*(0.5*1*1))
        assert allc(nnz2(d.ngroups['axis']), [0, 3, 6])
        assert allc(b.axis, 0.)
        assert allc(b.radius, b.gcoors[..., 0])
        assert allc(b.radiusn, b.coors[..., 0])
        assert allc(b.gvol, 2*np.pi*b.radius*(1))
        assert allc(nnz(b.index.nidx.root['axis'])[0], [0, 3, 6])

        d.axis = -1.
        assert allc(d.axis, -1.)
        assert allc(d.radius, d.gcoors[..., 0]+1.)
        assert allc(d.radiusn, d.coors[..., 0]+1.)
        assert allc(d.gvol, 2*np.pi*d.radius*(0.5*1*1))
        assert allc(d.ngroups['axis'], False)
        assert allc(b.axis, -1)
        assert allc(b.radius, b.gcoors[..., 0]+1)
        assert allc(b.radiusn, b.coors[..., 0]+1)
        assert allc(b.gvol, 2*np.pi*b.radius*(1))
        assert allc(b.index.nidx.root['axis'], False)

        d.axis = None
        assert d.axis is None
        assert d.radius is None
        assert d.radiusn is None
        assert allc(d.gvol, (0.5*1*1))
        with pytest.raises(KeyError):
            d.ngroups['axis']
        with pytest.raises(AssertionError):
            d.axis = 1.

    def test_thickness(self):
        d = self.domain2D
        gvol = d.gvol
        d.thickness[:] = 0.1
        assert np.allclose(gvol, 10*d.gvol)
        # assert np.allclose(d.boundary.thickness, 0.1)

        d = self.domain1D
        gvol = d.gvol
        d.thickness[:] = 0.1
        assert np.allclose(gvol, 10*d.gvol)
        d.width[:] = 0.1
        assert np.allclose(gvol, 100*d.gvol)
        # assert np.allclose(d.boundary.thickness, 0.1)


class TestSimpleDomain3D(common.Simple3D):
    def test_boundary(self):
        idx = []
        for k in ['left', 'right', 'bottom', 'top', 'front', 'back']:
            idx += self.egroups2D[k]
        c1 = self.conec2D[idx]
        c2 = self.domain3D.boundary.index.conec_g
        c1.sort(1)
        c2.sort(1)
        b1 = np.lexsort(c1.T)
        b2 = np.lexsort(c2.T)
        assert np.allclose(c1[b1], c2[b2])


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
