# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 12:35:53 2014

@author: mwojc
"""
import numpy as np
from fempy.elements import shape


class GArray(np.ndarray):
    def __new__(cls, arr, groups={}):
        obj = np.asarray(arr).view(cls)
        obj.groups = groups
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.groups = getattr(obj, 'groups', {})

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self.groups.keys():
                key = self.groups[key]
            else:
                raise ValueError("No such group: %s" % key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)


def renumber(coors, conec, ngroups):
        maxn = conec.max()
        if maxn > len(coors) - 1:
            raise ValueError("No such node in coors: %i" % maxn)
        nlist = np.unique(conec)
        if len(nlist) < len(coors):
            clist = np.zeros(len(coors), dtype=int)
            clist[nlist] = np.arange(len(nlist), dtype=int)
            coors = coors[nlist]
            conec = clist[conec]
            for key, value in ngroups.items():
                ngroups[key] = clist[value].tolist()
        return nlist, coors, conec, ngroups


class Domain(object):
    """
    Domain with elements of the same type
    """
    default_elems = {'point': shape.Point10,
                     'line2': shape.Line21, 'line3': shape.Line32,
                     'tria3': shape.Tria31, 'tria6': shape.Tria63,
                     'tetr4': shape.Tetr41, 'tetr10': shape.Tetr104}

    def __init__(self, coors, conec, elem=None, ngroups={}, egroups={},
                 ndofs=1, **kwargs):
        nlist_, coors, conec, ngroups = renumber(coors, conec, ngroups)
        self.coors = GArray(coors, ngroups)
        self.conec = GArray(conec, egroups)
        self.nlist = GArray(np.arange(self.nnode), ngroups)
        self.nlist_ = GArray(nlist_, ngroups)  # for original numbers recovery
        self.conec_ = GArray(nlist_[conec], egroups)  # original conec numbers
        self.egroups = egroups
        self.ngroups = ngroups
        self.ndeg = np.bincount(conec.ravel())
        if isinstance(elem, str):
            self.elem = self.default_elems[elem]
        else:
            self.elem = elem  # Fempy element class is assumed
        assert self.conec.shape[1] == self.elem.nnode
        # assert self.coors.shape[1] == self.elem.ndime
        self.ndofs = ndofs
        for name, value in kwargs.iteritems():
            setattr(self, name, value)

#    def __getitem__(self, )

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
        return self.nelem * self.elem.ngauss

    # Solution informations
    @property
    def size(self):
        return self.nnode * self.ndofs

    @property
    def esize(self):
        return self.elem.nnode*self.ndofs

    @property
    def ni(self):
        ndofs = self.ndofs
        nnode = self.nnode
        ni = np.arange(nnode*ndofs).reshape((nnode, ndofs))
        return self.ngaview(ni)

    @property
    def eni(self):
        ei = self.ni[self.conec]
        ei = ei.reshape((self.nelem, self.esize))
        return self.egaview(ei)

#    @property
#    def eij(self):
#        ei = np.zeros((self.nelem, self.esize, self.esize), dtype=int)
#        ej = np.zeros((self.nelem, self.esize, self.esize), dtype=int)
#        for i, ep in enumerate(self.epos):
#            ei[i], ej[i] = np.meshgrid(ep, ep, indexing='ij')
#        return ei, ej

    @property
    def eij(self):
        as_strided = np.lib.stride_tricks.as_strided
        eni = self.eni
        m, n = eni.shape
        sz = eni.itemsize
        ei = as_strided(eni, shape=(m, n, n), strides=(n*sz, sz, 0))
        ej = as_strided(eni, shape=(m, n, n), strides=(n*sz, 0, sz))
        return self.egaview(ei), self.egaview(ej)

    # Element informations
    @property
    def ecoors(self):
        ecoors = self.coors[self.conec]
        return self.egaview(ecoors)

    @property
    def gcoors(self):
        gcoors = np.einsum('eni, gn -> egi', self.ecoors, self.elem.gshp)
        return self.egaview(gcoors)

    @property
    def gjac(self):
        gjac = np.einsum('eni, gnj -> egij', self.ecoors, self.elem.gshpd)
        return self.egaview(gjac)

    @property
    def gdet(self):
        detj = np.linalg.det(self.gjac)
        if np.any(detj <= 0.):
            raise ValueError("Determinant of jacobian <= 0")
        return self.egaview(detj)

    @property
    def gvol(self):
        gvol = np.einsum('eg, g -> eg', self.gdet, self.elem.gweights)
        return self.egaview(gvol)

    @property
    def evol(self):
        evol = self.gvol.sum(1)
        return self.egaview(evol)

    @property
    def vol(self):
        return self.gvol.sum()

    @property
    def gijac(self):
        gijac = np.linalg.inv(self.gjac)
        return self.egaview(gijac)

    @property
    def gshp(self):
        # TODO: use strides here? or np.tile at least
        e = np.ones(len(self.conec))
        gshp = np.einsum('e, gn -> egn', e, self.elem.gshp)
        return self.egaview(gshp)

#    @property
#    def igshp(self):
#        igshp = np.einsum('egn, g -> en', self.gshp, self.gvol)
#        return self.egaview(igshp)

    @property
    def gshpd(self):
        gijac = self.gijac
        if self.elem.ndime < self.ndime:  # For structural elements
            d = self.elem.ndime
            gijac = gijac[..., :d, :]
        gshpd = np.einsum('egik, gni -> egnk', gijac, self.elem.gshpd)
        return self.egaview(gshpd)

#    @property
#    def igshpd(self):
#        igshpd = np.einsum('egnj, g -> enj', self.gshpd, self.gvol)
#        return self.egaview(igshpd)

    def phi(self, diff=0, ndofs=None):  # operator
        if ndofs is None:
            ndofs = self.ndime
        ij = np.eye(ndofs)
        if diff == 0:
            phi = np.einsum('egn, ij -> egnij', self.gshp, ij)
        elif diff == 1:
            phi = np.einsum('egnk, ij -> egnijk', self.gshpd, ij)
        else:
            raise NotImplemented
        return phi

    def ngaview(self, arr):
        arr = arr.view(GArray)
        if len(arr) == self.nnode:
            arr.groups.update(self.coors.groups)
        return arr

    def egaview(self, arr):
        arr = arr.view(GArray)
        if len(arr) == self.nelem:
            arr.groups.update(self.conec.groups)
        return arr
#
#    def gfield(self, ftype='scalar'):
#        if ftype == 'scalar':
#            field = np.zeros(self.nelem, self.elem.ngauss)
#        elif ftype == 'vector
#
#    @property
#    def nshape(self):
#        return (self.nnode,)


class Surface3D(Domain):
    """
    3D surface domain with tangents and normal
    """
    default_elems = {'tria3': shape.Tria31, 'tria6': shape.Tria63}

    @property
    def tangent(self):
        t = np.einsum('eni, gnj -> egij', self.ecoors, self.elem.gshpd)
        return self.egaview(t)

    @property
    def normal(self):
        t = self.tangent
        n = np.cross(t[..., 0], t[..., 1])
        nn = np.linalg.norm(n, axis=2)  # multiplied by gweights gives gvol
        if np.any(nn <= np.spacing(nn).max()):
            raise ValueError("Normal length = 0")
        nn.shape += (1,)
        return self.egaview(n/nn)

    @property
    def gjac(self):
        t = self.tangent
        n = self.normal  # WARNING: efficiency, tangent calcukated twice!
        gjac = np.zeros((self.nelem, self.elem.ngauss, 3, 3))
        gjac[..., :2] = t
        gjac[..., 2] = n
        return self.egaview(gjac)


class Curve2D(Domain):
    """
    2D curve domain with tangent and normal
    """
    default_elems = {'line2': shape.Line21, 'line3': shape.Line32}
    rot90 = np.array([[0., -1.], [1., 0.]])  # counterclockwise (inward normal)

    @property
    def tangent(self):
        t = np.einsum('eni, gnj -> egi', self.ecoors, self.elem.gshpd)
        return self.egaview(t)

    @property
    def normal(self):
        t = self.tangent
        n = np.einsum('egi, ki -> egk', t, self.rot90)
        nn = np.linalg.norm(n, axis=2)
        if np.any(nn <= np.spacing(nn).max()):
            raise ValueError("Tangent/Normal length = 0")
        nn.shape += (1,)
        return self.egaview(n/nn)

    @property
    def gjac(self):
        t = self.tangent
        n = self.normal  # WARNING: efficiency, tangent calcukated twice!
        gjac = np.zeros((self.nelem, self.elem.ngauss, 2, 2))
        gjac[..., 0] = t  # if t will be normalized it will be a rotation m.
        gjac[..., 1] = n
        return self.egaview(gjac)


class Curve3D(Domain):
    default_elems = {'line2': shape.Line21, 'line3': shape.Line32}
    orientation = [0,0,1] #np.random.rand(3)  # OK for circular cross sections

    @property
    def tangent(self):
        t = np.einsum('eni, gnj -> egi', self.ecoors, self.elem.gshpd)
        return self.egaview(t)

    @property
    def normal(self):
        t = self.tangent
        o = np.asarray(self.orientation, float)
        if o.shape == (self.nelem, self.elem.ngauss, 3):
            pass
        elif o.shape == (self.elem.ngauss, 3):
            o = np.tile(o, (self.nelem, 1, 1))
        elif o.shape == (3,):
            o = np.tile(o, (self.nelem, self.elem.ngauss, 1))
        else:
            raise ValueError("Wrong 'orientation' shape: %s" % o.shape)
        n = np.cross(t, o)
        nn = np.linalg.norm(n, axis=2)
        if np.any(nn <= np.spacing(nn).max()):
            raise ValueError("Normal length = 0")
        nn.shape += (1,)
        return self.egaview(n/nn)

    @property
    def orient(self):
        t = self.tangent
        n = self.normal
        o = np.cross(n, t)
        on = np.linalg.norm(o, axis=2)
        on.shape += (1,)
        return self.egaview(o/on)

    @property
    def gjac(self):
        t = self.tangent
        o = self.orient
        n = self.normal  # WARNING: efficiency, tangent and normal calculated
                         #          couple of times
        gjac = np.zeros((self.nelem, self.elem.ngauss, 3, 3))
        gjac[..., 0] = t
        gjac[..., 1] = o
        gjac[..., 2] = n
        return self.egaview(gjac)


## Testing
import pytest

# ... in another file

if __name__ == '__main__':
    pytest.main(str(__file__) + ' -v')  # Run tests from current file
