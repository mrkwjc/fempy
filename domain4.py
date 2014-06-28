# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 12:35:53 2014

@author: mwojc
"""
import numpy as np
from fempy.elements import shape


def renumber(coors, conec):
    maxn = conec.max()
    if maxn > len(coors) - 1:
        raise ValueError("No such node: %i" % maxn)
    nlist = np.unique(conec)
    if len(nlist) < len(coors):
        cnlist = np.zeros(len(coors), dtype=int) - 1
        cnlist[nlist] = np.arange(len(nlist), dtype=int)
        coors = coors[nlist]
        conec = cnlist[conec]
    return coors, conec, nlist


class Elements(object):
    """
    Elements of the same type.

    Arguments:
    coors   -   node coordinates, indices are node numbers, possibly more
                coordinates then needed (by conec) can be given
    conec   -   connectivity array from which nodes being used are determined
    etype   -   string with element name or element class/module
    egroups -   element groups dictionary
    """
    __etypes__ = []  # allowed etypes

    def __init__(self, coors, conec, etype, egroups={}, ndofs=1):
        coors, conec, nlist = renumber(coors, conec)
        self.coors = coors
        self.conec = conec
        self.nlist = nlist  # for 'global' conec recovery
        self.egroups = egroups
        if etype in self.__etypes__:
            self.etype = shape.etypes[etype]
        else:
            raise TypeError("Wrong element type.")
        assert self.conec.shape[1] == self.etype.nnode
        self.ndofs = ndofs

    #  Shape informations
    @property
    def ndime(self):
        return self.coors.shape[1]

    @property
    def nnode(self):
        return len(self.coors)

    @property
    def nelem(self):
        return len(self.conec)

    @property
    def ngauss(self):
        return self.nelem * self.etype.ngauss

    # Solution informations
    @property
    def ndeg(self):
        ndeg = np.bincount(self.conec.ravel())
        return ndeg

    @property
    def size(self):
        return self.nnode * self.ndofs

    @property
    def esize(self):
        return self.etype.nnode*self.ndofs

    @property
    def ni(self):
        if hasattr(self, 'npos'):   # allows 'global' numbering
            return self.npos[self.nlist]
        nd = self.ndofs
        nn = self.nnode
        ni = np.arange(nn*nd).reshape((nn, nd))
        return ni

    @property
    def eni(self):
        ei = self.ni[self.conec]
        ei = ei.reshape((self.nelem, self.esize))
        return ei

    @property
    def eij(self):
        as_strided = np.lib.stride_tricks.as_strided
        eni = self.eni
        m, n = eni.shape
        sz = eni.itemsize
        ei = as_strided(eni, shape=(m, n, n), strides=(n*sz, sz, 0))
        ej = as_strided(eni, shape=(m, n, n), strides=(n*sz, 0, sz))
        return ei, ej

    # Element informations
    @property
    def ecoors(self):
        ecoors = self.coors[self.conec]
        return ecoors

    @property
    def gcoors(self):
        gcoors = np.einsum('eni, gn -> egi', self.ecoors, self.etype.gshp)
        return gcoors

    @property
    def gjac(self):
        gjac = np.einsum('eni, gnj -> egij', self.ecoors, self.etype.gshpd)
        return gjac

    @property
    def gdet(self):
        detj = np.linalg.det(self.gjac)
        if np.any(detj <= 0.):
            raise ValueError("Determinant of jacobian <= 0")
        return detj

    @property
    def gvol(self):
        gvol = np.einsum('eg, g -> eg', self.gdet, self.etype.gweights)
        return gvol

    @property
    def evol(self):
        evol = self.gvol.sum(1)
        return evol

    @property
    def vol(self):
        return self.gvol.sum()

    @property
    def gijac(self):
        gijac = np.linalg.inv(self.gjac)
        return gijac

    @property
    def gshp(self):
        # TODO: use strides here? or np.tile at least
        e = np.ones(len(self.conec))
        gshp = np.einsum('e, gn -> egn', e, self.etype.gshp)
        return gshp

    @property
    def gshpd(self):
        gijac = self.gijac
        if self.etype.ndime < self.ndime:  # for structural elements
            d = self.etype.ndime
            gijac = gijac[..., :d, :]
        gshpd = np.einsum('egik, gni -> egnk', gijac, self.etype.gshpd)
        return gshpd

    @property
    def phi(self):  # operator
        ij = np.eye(self.ndofs)
        phi = np.einsum('egn, ij -> egnij', self.gshp, ij)
        return phi

    @property
    def phiprim(self):  # operator
        ij = np.eye(self.ndofs)
        phiprim = np.einsum('egnk, ij -> egnijk', self.gshpd, ij)
        return phiprim


class Volume(Elements):
    """
    3D volume
    """
    __etypes__ = ['tetr4', 'tetr10']


class Surface(Elements):
    """
    2D surface
    """
    __etypes__ = ['tria3', 'tria6']


class Curve(Elements):
    """
    1D line
    """
    __etypes__ = ['line2', 'line3']


class Surface3D(Surface):
    """
    3D surface with tangents and normals
    """
    @property
    def tangent(self):
        t = np.einsum('eni, gnj -> egij', self.ecoors, self.etype.gshpd)
        return t

    @property
    def normal(self):
        t = self.tangent
        n = np.cross(t[..., 0], t[..., 1])
        nn = np.linalg.norm(n, axis=2)  # multiplied by gweights gives gvol
        if np.any(nn <= np.spacing(nn).max()):
            raise ValueError("Normal length = 0")
        nn.shape += (1,)
        return n/nn

    @property
    def gjac(self):
        t = self.tangent
        n = self.normal  # WARNING: efficiency, tangent calculated twice!
        gjac = np.zeros((self.nelem, self.etype.ngauss, 3, 3))
        gjac[..., :2] = t
        gjac[..., 2] = n
        return gjac


class Curve2D(Curve):
    """
    2D curve with tangent and normal
    """
    rot90 = np.array([[0., -1.], [1., 0.]])  # counterclockwise (inward normal)

    @property
    def tangent(self):
        t = np.einsum('eni, gnj -> egi', self.ecoors, self.etype.gshpd)
        return t

    @property
    def normal(self):
        t = self.tangent
        n = np.einsum('egi, ki -> egk', t, self.rot90)
        nn = np.linalg.norm(n, axis=2)
        if np.any(nn <= np.spacing(nn).max()):
            raise ValueError("Tangent/Normal length = 0")
        nn.shape += (1,)
        return n/nn

    @property
    def gjac(self):
        t = self.tangent
        n = self.normal  # WARNING: efficiency, tangent calculated twice!
        gjac = np.zeros((self.nelem, self.etype.ngauss, 2, 2))
        gjac[..., 0] = t  # if t will be normalized it will be a rotation m.
        gjac[..., 1] = n
        return gjac


class Curve3D(Curve):
    orientation = np.random.rand(3)  # OK for circular cross sections

    @property
    def tangent(self):
        t = np.einsum('eni, gnj -> egi', self.ecoors, self.etype.gshpd)
        return t

    @property
    def normal(self):
        t = self.tangent
        # Deal with orientation a bit
        o = np.asarray(self.orientation, float)
        if o.shape == (self.nelem, self.etype.ngauss, 3):
            pass
        elif o.shape == (self.etype.ngauss, 3):
            o = np.tile(o, (self.nelem, 1, 1))
        elif o.shape == (3,):
            o = np.tile(o, (self.nelem, self.etype.ngauss, 1))
        else:
            raise ValueError("Wrong 'orientation' shape: %s" % o.shape)
        n = np.cross(t, o)
        nn = np.linalg.norm(n, axis=2)
        if np.any(nn <= np.spacing(nn).max()):
            raise ValueError("Normal length = 0")
        nn.shape += (1,)
        return n/nn

    @property
    def orient(self):
        t = self.tangent
        n = self.normal
        o = np.cross(n, t)
        on = np.linalg.norm(o, axis=2)
        on.shape += (1,)
        return o/on

    @property
    def gjac(self):
        t = self.tangent
        o = self.orient
        n = self.normal  # WARNING: efficiency, tangent and normal calculated
                         #          couple of times
        gjac = np.zeros((self.nelem, self.etype.ngauss, 3, 3))
        gjac[..., 0] = t
        gjac[..., 1] = o
        gjac[..., 2] = n
        return gjac


## Testing
import pytest


class TestElements(object):
    def call_attributes(self, e):
        e.ndime
        e.nnode
        e.nelem
        e.ngauss
        e.ndeg
        e.size
        e.esize
        e.ni
        e.eni
        e.eij
        e.ecoors
        e.gcoors
        e.gjac
        e.gdet
        e.gvol
        e.evol
        e.vol
        e.gijac
        e.gshp
        e.gshpd
        e.phi
        e.phiprim


class TestVolume(TestElements):
    def test_tetr4(self):
        coors = np.loadtxt('data/tests/cylinder4n.coors')
        conec = np.loadtxt('data/tests/cylinder4n.conec', dtype=int)
        c = Volume(coors, conec, 'tetr4')
        self.call_attributes(c)

    def test_tetr10(self):
        coors = np.loadtxt('data/tests/cylinder10n.coors')
        conec = np.loadtxt('data/tests/cylinder10n.conec', dtype=int)
        c = Volume(coors, conec, 'tetr10')
        self.call_attributes(c)


class TestSurface(TestElements):
    def test_tria3(self):
        coors = np.loadtxt('data/tests/circle3n.coors')
        conec = np.loadtxt('data/tests/circle3n.conec', dtype=int)
        c = Surface(coors, conec, 'tria3')
        self.call_attributes(c)

    def test_tria6(self):
        coors = np.loadtxt('data/tests/circle6n.coors')
        conec = np.loadtxt('data/tests/circle6n.conec', dtype=int)
        c = Surface(coors, conec, 'tria6')
        self.call_attributes(c)


class TestCurve(TestElements):
    def test_line2(self):
        coors = np.loadtxt('data/tests/line2n.coors')
        coors.shape += (1,)
        conec = np.loadtxt('data/tests/line2n.conec', dtype=int)
        c = Curve(coors, conec, 'line2')
        self.call_attributes(c)

    def test_line3(self):
        coors = np.loadtxt('data/tests/line3n.coors')
        coors.shape += (1,)
        conec = np.loadtxt('data/tests/line3n.conec', dtype=int)
        c = Curve(coors, conec, 'line3')
        self.call_attributes(c)


class TestCurve2D(TestElements):
    def test_line2(self):
        coors = np.loadtxt('data/tests/circum2n.coors')
        conec = np.loadtxt('data/tests/circum2n.conec', dtype=int)
        c = Curve2D(coors, conec, 'line2')
        self.call_attributes(c)
        # More attributes
        c.tangent
        c.normal
        c.gjac

    def test_line3(self):
        coors = np.loadtxt('data/tests/circum3n.coors')
        conec = np.loadtxt('data/tests/circum3n.conec', dtype=int)
        c = Curve2D(coors, conec, 'line3')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac


class TestSurface3D(TestElements):
    def test_tria3(self):
        coors = np.loadtxt('data/tests/paraboloid3n.coors')
        conec = np.loadtxt('data/tests/paraboloid3n.conec', dtype=int)
        c = Surface3D(coors, conec, 'tria3')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac

    def test_tria6(self):
        coors = np.loadtxt('data/tests/paraboloid6n.coors')
        conec = np.loadtxt('data/tests/paraboloid6n.conec', dtype=int)
        c = Surface3D(coors, conec, 'tria6')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.gjac


class TestCurve3D(TestElements):
    def test_line2(self):
        coors = np.loadtxt('data/tests/spiral2n.coors')
        conec = np.loadtxt('data/tests/spiral2n.conec', dtype=int)
        c = Curve3D(coors, conec, 'line2')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.orient
        c.gjac

    def test_line3(self):
        coors = np.loadtxt('data/tests/spiral3n.coors')
        conec = np.loadtxt('data/tests/spiral3n.conec', dtype=int)
        c = Curve3D(coors, conec, 'line3')
        self.call_attributes(c)
        c.tangent
        c.normal
        c.orient
        c.gjac


if __name__ == '__main__':
    pytest.main(str(__file__) + ' -v')  # Run tests from current file
