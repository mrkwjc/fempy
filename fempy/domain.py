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
    __etypes__ = []  # allowed etypes

    def __init__(self, coors, conec, etype, egroups=None, ngroups=None,
                 boundary=None):
        # coors, conec, nlist = renumber(coors, conec)
        self.coors = coors
        self.conec = conec
        self.nlist = np.unique(conec)  # for 'global' conec recovery
        if egroups is None:
            egroups = {}
        if ngroups is None:
            ngroups = {}
        self.egroups = egroups
        self.ngroups = ngroups
        self.eg2ng()  # get node groups from elems groups
        self.estring = etype
        if etype in self.__etypes__:
            self.etype = shape.etypes[etype]
        else:
            raise TypeError("Wrong element type.")
        assert self.conec.shape[1] == self.etype.nnode
        self.boundary = boundary
        # self.ndofs = ndofs
        self.superdomain = self
        if self.boundary:
            self.boundary.superdomain = self
            self.ngroups.update(self.boundary.ngroups)

#    def update(self):
        

#    def __setattr__(self, name, value):
#        if name == 'ndofs':
#            object.__setattr__(self, name, value)
#            if self.boundary is not None:
#                self.boundary.ndofs = value
##        elif name == 'superdomain':
##            object.__setattr__(self, name, value)
##            npos = self.npos
##            for key in self.ngroups.keys():
##                ngroup = self.ngroups[key]
##                self.ngroups[key] = npos[ngroup]
#        else:
#            object.__setattr__(self, name, value)

    def __getitem__(self, name):
        groups = name.split('+')
        groups = [self.egroups[g.strip()] for g in groups]
        group = sum(groups, [])
        subdomain = self.__class__(self.coors, self.conec[group],
                                   self.estring)
        subdomain.superdomain = self.superdomain
        return subdomain

    def eg2ng(self):
        for egroup, enums in self.egroups.iteritems():
            nnums = np.unique(self.conec[enums])
            self.ngroups[egroup] = nnums.tolist()

    #  Shape informations
    @property
    def ndime(self):
        return self.coors.shape[1]

    @property
    def ncoors(self):
        return len(self.coors)

    @property
    def nnode(self):
        return len(self.nlist)

    @property
    def nelem(self):
        return len(self.conec)

    @property
    def ngauss(self):
        return self.nelem * self.etype.ngauss

    # Solution informations
    @property
    def ndeg(self):
        ndeg = np.bincount(self.lconec.ravel())
        return ndeg

    def size(self, sshape=()):
        ndofs = self.ndofs(sshape)
        return self.nnode * ndofs

    def esize(self, sshape=()):
        ndofs = self.ndofs(sshape)
        return self.etype.nnode * ndofs

    def ndofs(self, sshape=()):
        return np.prod(sshape, dtype=int)

    @property
    def lnpos(self):
        nc = self.ncoors
        nn = self.nnode
        lpos = np.zeros(nc, dtype=int) - 1
        lpos[self.nlist] = np.arange(nn)
        return lpos

    def lnipos(self, sshape=()):
        nd = self.ndofs(sshape)
        nc = self.ncoors
        nn = self.nnode
        lnipos = np.zeros((nc,)+sshape, dtype=int) - 1
        lnipos[self.nlist] = np.arange(nn*nd).reshape((nn,)+sshape)
        return lnipos

    @property
    def lconec(self):
        return self.lnpos[self.conec]

    @property
    def npos(self):
        return self.superdomain.lnpos

    def nipos(self, sshape=()):
        return self.superdomain.lnipos(sshape)

    @property
    def n(self):
        return self.npos[self.nlist]

    @property
    def en(self):
        return self.npos[self.conec]

    def ni(self, sshape=()):
        return self.nipos(sshape)[self.nlist]

    def eni(self, sshape=()):
        ei = self.nipos(sshape)[self.conec]  # not renumbered conec
        ei = ei.reshape((self.nelem, self.esize(sshape)))
        return ei

    def eij(self, sshape=()):
        as_strided = np.lib.stride_tricks.as_strided
        eni = self.eni(sshape)
#        eni = self.eni.reshape((self.nelem, self.esize))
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
    def egn(self):
        # TODO: use strides here? or np.tile at least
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

    @property
    def egnij(self):
        ij = np.eye(self.ndime)
        phi = np.einsum('egn, ij -> egnij', self.egn, ij)
        return phi

    @property
    def egnijk(self):
        ij = np.eye(self.ndime)
        phiprim = np.einsum('egnk, ij -> egnijk', self.egnk, ij)
        return phiprim

    @property
    def egnikj(self):
        return self.egnijk.transpose(0, 1, 2, 3, 5, 4)  # TODO: remove?

    @property
    def egnijpq(self):
        nd = self.ndime
        ijpq = np.eye(nd**2).reshape((nd,)*4)
        return np.einsum('egn, ijpq -> egnijpq', self.egn, ijpq)

    @property
    def egnijpqk(self):
        nd = self.ndime
        ijpq = np.eye(nd**2).reshape((nd,)*4)
        return np.einsum('egnk, ijpq -> egnijpqk', self.egnk, ijpq)


class Volume(Domain):
    """
    3D volume
    """
    __etypes__ = ['tetr4', 'tetr10']


class Surface(Domain):
    """
    2D surface
    """
    __etypes__ = ['tria3', 'tria6']


class Curve(Domain):
    """
    1D line
    """
    __etypes__ = ['line2', 'line3']


class Points(Domain):
    """
    0D points (dummy elements)
    """
    __etypes__ = ['point']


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
        #                #          couple of times
        gjac = np.zeros((self.nelem, self.etype.ngauss, 3, 3))
        gjac[..., 0] = t
        gjac[..., 1] = o
        gjac[..., 2] = n
        return gjac


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')

#    from fempy.geometry import *
#    r = Rectangle()
#    d = r.gmsh.domain()
