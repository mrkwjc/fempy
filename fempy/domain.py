# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 12:35:53 2014

@author: mwojc
"""
import numpy as np
from fempy.fields.nfields import nScalar, nVector
from fempy.fields.gfields import gScalar, gVector, gTensor, gMatrix
from fempy.fields.algebra import normalize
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


class Domain(object):
    """
    Elements of the same type.

    Arguments:
    coors   -   node coordinates, indices are node numbers, possibly more
                coordinates then needed (by conec) can be given
    conec   -   connectivity array from which nodes being used are determined
    etype   -   string with element name or element class/module
    egroups -   element groups dictionary
    """

    def __init__(self, coors, conec, etype, egroups=None, ngroups=None,
                 boundary=None, superdomain=None, geometry=None):
        self.coors = coors  # nVector(self, coors)
        self.conec = conec
        if isinstance(etype, str):
            etype = shape.etypes[etype]  # TODO move this dictionary here
        self.etype = etype
        self.etest()  # tests element and domain dimensions
        if egroups is None:
            egroups = {}
        if ngroups is None:
            ngroups = {}
        self.egroups = egroups
        self.ngroups = ngroups
        self.eg2ng()  # create node groups from element groups
        self.boundary = boundary
        if superdomain is None:
            superdomain = self
        self.superdomain = superdomain
        if self.boundary:  # TODO boundary should never be None (can be empty)
            self.ngroups.update(self.boundary.ngroups)
        self.geometry = geometry

    def __setattr__(self, name, value):
        if name == 'superdomain':
            if self.boundary is not None:
                self.boundary.superdomain = value  # make some checks?
        object.__setattr__(self, name, value)

    def __getitem__(self, name):
        groups = name.split('+')
        groups = [self.egroups[g.strip()] for g in groups]
        group = sum(groups, [])
        group = np.unique(group)
        subdomain = self.__class__(self.coors, self.conec[group],
                                   self.etype, superdomain=self.superdomain)
                                   # TODO: boundary?, groups?
        return subdomain

    def etest(self):
        assert self.conec.shape[1] == self.etype.nnode, \
            "Conec requires %s-node element but %s is defined on %s nodes." % (
                self.conec.shape[1], self.etype.__name__, self.etype.nnode)
        self.dimtest()

    def dimtest(self):
        assert self.ndime == self.edime, \
            "Space and element dimensions are not the same (%s, %s)" % (
                self.ndime, self.edime)

    def eg2ng(self):
        for egroup, enums in self.egroups.iteritems():
            nnums = np.unique(self.conec[enums])
            self.ngroups[egroup] = nnums.tolist()

    @property
    def ndime(self):
        return self.coors.shape[1]

    @property
    def npoints(self):
        return self.coors.shape[0]

    @property
    def nnode(self):
        return len(self.nlist)

    @property
    def npos(self):
        npos = np.zeros(self.npoints, dtype=int) - 1
        npos[self.nlist] = np.arange(self.nnode)
        return npos

    @property
    def edime(self):
        return self.etype.ndime

    @property
    def nelem(self):
        return len(self.conec)

    @property
    def ngauss(self):
        return self.nelem * self.etype.ngauss

    @property
    def ndeg(self):
        # ndeg = np.bincount(self.conec.ravel())
        # return nScalar(self, ndeg[self.nlist])
        ndeg = np.bincount(self.nconec.ravel())
        return nScalar(self, ndeg)

    @property
    def nlist(self):
        return np.unique(self.conec)

    @property
    def ncoors(self):
        return nVector(self, self.coors[self.nlist])

    @property
    def nconec(self):
        return self.npos[self.conec]

    @property
    def superconec(self):
        return self.superdomain.npos[self.conec]

    @property
    def ecoors(self):
        ecoors = self.coors[self.conec]
        return ecoors

    @property
    def gcoors(self):
        gcoors = np.einsum('eni, gn -> egi', self.ecoors, self.etype.gshp)
        return gVector(self, gcoors)

    @property
    def gjac(self):
        gjac = np.einsum('eni, gnj -> egij', self.ecoors, self.etype.gshpd)
        return gTensor(self, gjac)

    @property
    def uvw(self):
        return normalize(self.gjac, axis=-2)

    @property
    def gdet(self):
        detj = np.linalg.det(self.gjac)
        if np.any(detj <= 0.):
            raise ValueError("Determinant of jacobian <= 0")
        return gScalar(self, detj)

    def _gvol(self):
        gvol = np.einsum('eg, g -> eg', self.gdet, self.etype.gweights)
        return gScalar(self, gvol)

    @property
    def gvol(self):
        return self._gvol()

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
        return gTensor(self, gijac)

    @property
    def egn(self):
        # TODO: use strides here
        e = np.ones(len(self.conec))
        gshp = np.einsum('e, gn -> egn', e, self.etype.gshp)
        return gshp

    @property
    def egnk(self):
        gijac = self.gijac
        if self.etype.ndime < self.ndime:  # for structural elements
            d = self.etype.ndime
            gijac = gijac[..., :d, :]
        gshpd = np.einsum('egik, gni -> egnk', gijac, self.etype.gshpd)
        return gshpd

#    def __setattr__(self, name, value):
#        if name == 'etype':
#            etype = None
#            if hasattr(self, 'etype'):
#                etype = self.etype
#            object.__setattr__(self, name, value)
#            try:
#                self._etest()
#            except Exception as e:
#                object.__setattr__(self, name, etype)
#                raise e
#            return
#        if name == 'coors':
#            if hasattr(self, 'coors'):
#                raise ValueError("Sorry you cannot replace coors. Create new "
#                "domain instead.")
#        if name == 'conec':
#            if hasattr(self, 'conec'):
#                raise ValueError("Sorry you cannot replace conec. Create new "
#                "domain instead.")


class Volume(Domain):
    """
    3D volume
    """
    def dimtest(self):
        assert self.ndime == 3
        assert self.edime == 3


class Surface(Domain):
    """
    2D surface
    """
    def __init__(self, coors, conec, etype, egroups=None, ngroups=None,
                 boundary=None, superdomain=None, geometry=None,
                 thickness=1.0):
        Domain.__init__(self, coors, conec, etype,
                        egroups=egroups, ngroups=ngroups,
                        boundary=boundary, superdomain=superdomain,
                        geometry=geometry)
        self.thickness = gScalar(self, thickness)

    @property
    def area(self):
        return self._gvol()

    @property
    def gvol(self):
        return self.area * self.thickness

    def dimtest(self):
        assert self.ndime == 2
        assert self.edime == 2


class Curve(Domain):
    """
    1D line
    """
    def __init__(self, coors, conec, etype, egroups=None, ngroups=None,
                 boundary=None, superdomain=None, geometry=None,
                 cross=1.0):
        Domain.__init__(self, coors, conec, etype,
                        egroups=egroups, ngroups=ngroups,
                        boundary=boundary, superdomain=superdomain,
                        geometry=geometry)
        self.cross = gScalar(self, cross)

    @property
    def length(self):
        return self._gvol()

    @property
    def gvol(self):
        return self.length * self.cross

    def dimtest(self):
        assert self.ndime == 1
        assert self.edime == 1


class Points(Domain):
    """
    0D points (dummy elements)
    """
    def dimtest(self):
        pass


class Surface3D(Surface):
    """
    3D surface with tangents and normals
    """
    def dimtest(self):
        assert self.ndime == 3
        assert self.edime == 2

    @property
    def gjac(self):
        t = np.einsum('eni, gnj -> egij', self.ecoors, self.etype.gshpd)
        n = normalize(np.cross(t[..., 0], t[..., 1]))
        gjac = gTensor(self)
        gjac[..., :2] = t
        gjac[..., 2] = n
        return gjac

    @property
    def ttn(self):
        uvw = self.uvw
        t1 = gVector(self, uvw[..., 0])
        t2 = gVector(self, uvw[..., 1])
        n = gVector(self, uvw[..., 2])
        return t1, t2, n

    @property
    def tn(self):
        uvw = self.uvw
        t = gMatrix(self, uvw[..., 0:2])
        n = gVector(self, uvw[..., 2])
        return t, n

    @property
    def tangent(self):
        return gMatrix(self, self.uvw[..., 0:2])

    @property
    def tangent1(self):
        return gVector(self, self.uvw[..., 0])

    @property
    def tangent2(self):
        return gVector(self, self.uvw[..., 1])

    @property
    def normal(self):
        return gVector(self, self.uvw[..., 2])


class Curve2D(Curve):
    """
    2D curve with tangent and normal
    """
    rot90 = np.array([[0., -1.], [1., 0.]])  # counterclockwise (inward normal)

    def dimtest(self):
        assert self.ndime == 2
        assert self.edime == 1

    @property
    def gjac(self):
        t = np.einsum('eni, gnj -> egi', self.ecoors, self.etype.gshpd)
        n = normalize(np.einsum('egi, ki -> egk', t, self.rot90))
        gjac = gTensor(self)
        gjac[..., 0] = t  # if t will be normalized it will be a rotation m.
        gjac[..., 1] = n
        return gjac

    @property
    def tn(self):
        uvw = self.uvw
        t = gVector(self, uvw[..., 0])
        n = gVector(self, uvw[..., 1])
        return t, n

    @property
    def tangent(self):
        return gVector(self, self.uvw[..., 0])

    @property
    def normal(self):
        return gVector(self, self.uvw[..., 1])


class Curve3D(Curve):
    """
    3D curve with orientation tangent and normal
    """
    orientation = np.random.rand(3)  # OK for circular cross sections

    def dimtest(self):
        assert self.ndime == 3
        assert self.edime == 1

    @property
    def gjac(self):
        t = np.einsum('eni, gnj -> egi', self.ecoors, self.etype.gshpd)
        # Deal with orientation a bit
        o = np.asarray(self.orientation, float)
        o = normalize(o)
        if o.shape == (self.nelem, self.etype.ngauss, 3):
            pass
        elif o.shape == (self.etype.ngauss, 3):
            o = np.tile(o, (self.nelem, 1, 1))
        elif o.shape == (3,):
            o = np.tile(o, (self.nelem, self.etype.ngauss, 1))
        else:
            raise ValueError("Wrong 'orientation' shape: %s" % o.shape)
        n = normalize(np.cross(t, o))
        gjac = gTensor(self)
        gjac[..., 0] = t
        gjac[..., 1] = o
        gjac[..., 2] = n
        return gjac

    @property
    def ton(self):
        uvw = self.uvw
        t = gVector(self, uvw[..., 0])
        o = gVector(self, uvw[..., 1])
        n = gVector(self, uvw[..., 2])
        return t, o, n

    @property
    def tangent(self):
        return gVector(self, self.uvw[..., 0])

    @property
    def orient(self):
        return gVector(self, self.uvw[..., 1])

    @property
    def normal(self):
        return gVector(self, self.uvw[..., 2])


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
