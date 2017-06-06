# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 22:47:46 2014

@author: mwojc
"""

import numpy as np
from fempy.domain import Domain
from fempy.domain import Volume, Surface, Curve, Curve2D, Surface3D, Curve3D
from fempy.testing import testdata
from common import Simple2D


class TestElements(object):
    def call_attributes(self, e):
        e.ndime
        e.nnode
        e.nedim
        e.nelem
        e.nenod
        e.ndeg
        e.coors
        e.conec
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
        c = Volume((coors, conec), 'tetr4')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Volume)
        self.call_attributes(d)

    def test_tetr10(self):
        coors = np.loadtxt(testdata + 'cylinder10n.coors')
        conec = np.loadtxt(testdata + 'cylinder10n.conec', dtype=int)
        c = Volume((coors, conec), 'tetr10')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Volume)
        self.call_attributes(d)


class TestSurface(TestElements):
    def test_tria3(self):
        coors = np.loadtxt(testdata + 'circle3n.coors')
        conec = np.loadtxt(testdata + 'circle3n.conec', dtype=int)
        c = Surface((coors, conec), 'tria3')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Surface)
        self.call_attributes(d)

    def test_tria6(self):
        coors = np.loadtxt(testdata + 'circle6n.coors')
        conec = np.loadtxt(testdata + 'circle6n.conec', dtype=int)
        c = Surface((coors, conec), 'tria6')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Surface)
        self.call_attributes(d)


class TestCurve(TestElements):
    def test_line2(self):
        coors = np.loadtxt(testdata + 'line2n.coors')
        coors.shape += (1,)
        conec = np.loadtxt(testdata + 'line2n.conec', dtype=int)
        c = Curve((coors, conec), 'line2')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Curve)
        self.call_attributes(d)

    def test_line3(self):
        coors = np.loadtxt(testdata + 'line3n.coors')
        coors.shape += (1,)
        conec = np.loadtxt(testdata + 'line3n.conec', dtype=int)
        c = Curve((coors, conec), 'line3')
        self.call_attributes(c)
        d = Domain(coors, conec)
        assert isinstance(d, Curve)
        self.call_attributes(d)


class TestCurve2D(TestElements):
    def test_line2(self):
        coors = np.loadtxt(testdata + 'circum2n.coors')
        conec = np.loadtxt(testdata + 'circum2n.conec', dtype=int)
        c = Curve2D((coors, conec), 'line2')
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
        c = Curve2D((coors, conec), 'line3')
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
        c = Surface3D((coors, conec), 'tria3')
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
        c = Surface3D((coors, conec), 'tria6')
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
        c = Curve3D((coors, conec), 'line2')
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
        c = Curve3D((coors, conec), 'line3')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.orient
        c.gjac
        d = Domain(coors, conec)
        assert isinstance(d, Curve3D)
        self.call_attributes(d)


class TestSimpleDomain2D(Simple2D):
    def test_boundary(self):
        b1 = np.lexsort(self.conec1D[:-1].T)  # without last element
        b2 = np.lexsort(self.domain2D.boundary.conec.T)
        np.allclose(b1, b2)

    def test_indexing(self):
        allc = np.allclose
        nnz = np.nonzero
        d = self.domain2D
        # b = self.boundary
        assert allc(nnz(d.eidx['q2']), [2, 3])
        assert allc(nnz(d.eidx.nidx['q2']), [1, 2, 4, 5])
        assert allc(d['q2'].eidx.lst, [2, 3])
        assert allc(d['q2'].eidx.nidx.lst, [1, 2, 4, 5])
        assert d.eidx.nidx.g is d['q2'].eidx.nidx.g
        assert d.eidx.g is d['q2'].eidx.g
#        assert np.allclose(np.nonzero(d.eidx['bl*bottom']), [0, 1])
#        assert np.allclose(d['bl'].conec, [[0, 1, 3], [1, 4, 3]])
#        assert np.allclose(d['bl*bottom'].conec.shape, (0, 3))
##        assert np.allclose(d.boundary['bl*bottom'].conec, [[0, 1]])
##        assert np.allclose(b['bl*bottom'].conec, [[0, 1]])
#        assert np.allclose(d['x>1'].conec.shape, (0, 3))
#        assert np.allclose(d['x>0.5'].conec, d['br+tr'].conec)
#        assert np.allclose(d.faces['bl*br'].conec, [[1, 4], [4, 1]])
#        assert np.allclose(d['bl'].faces['br'].conec, [[1, 4]])
#        assert np.allclose(d['br'].faces['bl'].conec, [[4, 1]])

#        assert np.allclose(d['bl'].boundary['br'].conec, [[1, 4]])
#        assert np.allclose(d['br'].boundary['bl'].conec, [[4, 1]])
#        assert np.allclose(d.faces['bt_interface'].nlist, [3, 4, 5])
#        assert np.allclose(d.boundary['bt_interface'].nlist.shape, ())
#        assert np.allclose(d.boundary.faces['bt_interface'].nlist, [3, 5])
#        assert np.allclose(d.boundary.faces['top*right'].nlist, [8])

    def test_subdomain(self):
        allc = np.allclose
        nnz = np.nonzero
        d = self.domain2D
        d.faces.egroups['left'] = [1, 3, 4]
        q4 = d['q4']
        assert d.faces.eidx.g is q4.faces.eidx.g
        assert allc(nnz(q4.eidx.msk), [6, 7])
        assert allc(nnz(q4.eidx.nidx.msk), [4, 5, 7, 8])
        assert allc(q4.eidx.lst[q4.egroups['boundary']], [6, 7])
        assert allc(q4.eidx.lst[q4.egroups['BOUNDARY']], [7])
        assert allc(q4.eidx.lst[q4.egroups['CUT']], [6])

#class TestSimpleDomain3D(SimpleDomain3D):
#    def test_boundary(self):
#        b1 = np.lexsort(self.boundary.conec.T)
#        b2 = np.lexsort(self.domain.boundary.conec.T)
#        np.allclose(b1, b2)
#
#    def test_indexing(self):
#        d = self.domain
#        b = self.boundary
#        d.name = 'aaa'
#        assert np.allclose(np.nonzero(d.index['center']),
#                           [8, 9, 10, 11, 12, 13])
#        assert np.allclose(np.nonzero(d.index['center*bottom']), [8])
#        assert np.allclose(d['center'].conec, self.conec[:4])
#        assert np.allclose(d['center*bottom'].conec.shape, (0, 4))
#        assert np.allclose(d.boundary['center*bottom'].conec.shape, (0, 3))
#        assert np.allclose(b['center*bottom'].conec.shape, (0, 3))
#        assert np.allclose(d['x>1'].conec.shape, (0, 4))
#        assert np.allclose(d['x>=0.49'].conec.shape, (10, 4))
#        assert np.allclose(d['(x>=0.49)*(y>=0.49)'].conec.shape, (4, 4))
#        assert np.allclose(d['(x>0.49)*(y>0.49)*(z>0.49)'].conec.shape, (1, 4))
#        assert np.allclose(d.faces['center'].nlist, [8, 9, 10, 11, 12, 13])
#        assert np.allclose(d.boundary.boundary.conec, (0, 2))
#        assert np.allclose(d['~center'].conec.shape, [[1, 4]])

#        assert np.allclose(d['~center'].conec, [[1, 4]])
#        assert np.allclose(d['br'].faces['bl'].conec, [[4, 1]])
#        assert np.allclose(d['bl'].boundary['br'].conec, [[1, 4]])
#        assert np.allclose(d['br'].boundary['bl'].conec, [[4, 1]])
#        assert np.allclose(d.faces['bt_interface'].nlist, [3, 4, 5])
#        assert np.allclose(d.boundary['bt_interface'].nlist.shape, ())
#        assert np.allclose(d.boundary.faces['bt_interface'].nlist, [3, 5])
#        assert np.allclose(d.boundary.faces['top*right'].nlist, [8])


class TestNumbering(Simple2D):

    def test_ngroups_numbers(self):
        from fempy.fields.nfields import nScalar
        d = self.domain2D
        u = nScalar(d, np.arange(d.nnode))
        assert len(u) == 9

        b = d.boundary
        bu = nScalar(b, np.arange(b.nnode))
        assert len(bu) == 8

#        bu[:] = u[bu.domain.nlist]
#        bu['r'] = u['r']
#        assert np.allclose(bu['r'], u['r'])
#        print bu['bt_interface']
#        bu['bt_interface'] = u['bt_interface']
#        assert np.allclose(bu['bt_interface'], u['bt_interface'])

#        bu.groups['high'] = np.where(bu > 4)
#        print bu.groups['high'], bu, u
#        #print a
#        assert np.allclose(u['high'], bu['high'])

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
