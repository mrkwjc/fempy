# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 22:47:46 2014

@author: mwojc
"""

import numpy as np
from fempy.domain import Domain
from fempy.domain import Volume, Surface, Curve, Curve2D, Surface3D, Curve3D
from fempy.testing import testdata


class TestElements(object):
    def call_attributes(self, e):
        e.ndime
        e.npoints
        e.nnode
        e.edime
        e.nelem
        e.ngauss
        e.ndeg
        e.nlist
        e.npos
        e.nconec
        e.ncoors
        e.ecoors
        e.gcoors
        e.gjac
        e.gdet
        e.gvol
        e.evol
        e.vol
        e.gijac
        e.egn
        e.egnk


class TestVolume(TestElements):
    def test_tetr4(self):
        coors = np.loadtxt(testdata + 'cylinder4n.coors')
        conec = np.loadtxt(testdata + 'cylinder4n.conec', dtype=int)
        c = Volume(coors, conec, 'tetr4')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Volume)
        self.call_attributes(d)

    def test_tetr10(self):
        coors = np.loadtxt(testdata + 'cylinder10n.coors')
        conec = np.loadtxt(testdata + 'cylinder10n.conec', dtype=int)
        c = Volume(coors, conec, 'tetr10')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Volume)
        self.call_attributes(d)


class TestSurface(TestElements):
    def test_tria3(self):
        coors = np.loadtxt(testdata + 'circle3n.coors')
        conec = np.loadtxt(testdata + 'circle3n.conec', dtype=int)
        c = Surface(coors, conec, 'tria3')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Surface)
        self.call_attributes(d)

    def test_tria6(self):
        coors = np.loadtxt(testdata + 'circle6n.coors')
        conec = np.loadtxt(testdata + 'circle6n.conec', dtype=int)
        c = Surface(coors, conec, 'tria6')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Surface)
        self.call_attributes(d)


class TestCurve(TestElements):
    def test_line2(self):
        coors = np.loadtxt(testdata + 'line2n.coors')
        coors.shape += (1,)
        conec = np.loadtxt(testdata + 'line2n.conec', dtype=int)
        c = Curve(coors, conec, 'line2')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Curve)
        self.call_attributes(d)

    def test_line3(self):
        coors = np.loadtxt(testdata + 'line3n.coors')
        coors.shape += (1,)
        conec = np.loadtxt(testdata + 'line3n.conec', dtype=int)
        c = Curve(coors, conec, 'line3')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Curve)
        self.call_attributes(d)


class TestCurve2D(TestElements):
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


class TestSurface3D(TestElements):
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


class TestCurve3D(TestElements):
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


class SimpleDomain2D(object):
    """
      6 __7__ 8
       |\ |\ |
      3|_\4_\|5
       |\ |\ |
       |_\|_\|
      0   1   2

    """

    coors = np.array([[0, 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2],
                      [1, 2], [2, 2]], dtype=float)
    conec = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4], [3, 4, 6],
                      [4, 7, 6], [4, 5, 7], [5, 8, 7]])
    bconec = np.array([[0, 1], [1, 2], [2, 5], [5, 8], [8, 7], [7, 6], [6, 3],
                       [3, 0]])

    boundary = Curve2D(coors, bconec, 'line2', ngroups={'right': [2, 5, 8]})
    domain = Surface(coors, conec, 'tria3', boundary=boundary)


class TestNumbering(SimpleDomain2D):

    def test_ngroups_numbers(self):
        from fempy.fields.nfields import nScalar
        b = self.boundary
        bu = nScalar(b, np.arange(b.nnode))
        assert len(bu) == 8
        assert np.allclose(bu['right'], bu.groups['right'])

        d = self.domain
        u = nScalar(d, np.arange(d.nnode))
        assert len(u) == 9
        assert np.allclose(u['right'], u.groups['right'])

        bu[:] = u[bu.domain.nlist]
        assert np.allclose(bu['right'], u['right'])

        bu.groups['high'] = np.where(bu > 5)
        assert np.allclose(u['high'], bu['high'])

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


if __name__ == '__main__':
    import pytest
    pytest.main(str(__file__) + ' -v')  # Run tests from current file
