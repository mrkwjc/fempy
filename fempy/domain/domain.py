# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 12:35:53 2014

@author: mwojc
"""
import numpy as np
from fempy.fields.nfields import nScalar, nVector
from fempy.fields.gfields import gScalar, gVector, gTensor, gMatrix
from fempy.fields.algebra import normalize
from elems import guess_etype
from index import EIndex, EGroups, NGroups
import tools

# We will use cached property throughout domains
property = tools.cached_property


def Domain(coors, conec, etype=None, egroups=None, ngroups=None):
    if not isinstance(conec, EIndex):
        # conec can be np.array or GlobalEIndex
        # coors can be np.array, GlobalNIndex or NIndex
        eidx = EIndex(conec, nidx=coors)
    else:
        # coors are ignored because they are in eidx.nidx.g
        eidx = conec
    # Update groups
    eidx.g.update(egroups)
    eidx.nidx.g.update(ngroups)
    etype = guess_etype(eidx.nidx.g.coors, eidx.g.conec, etype)
    dtype = guess_dtype(eidx.nidx.g.coors.shape[1], etype.ndime)
    # assure proper conec orientation
    # eidx.g.conec = reorient_conec(eidx.g.conec, coors, etype)
    # Create and return domain
    return dtype(eidx, etype)


class BaseDomain(object):
    """
    Elements of the same type.

    Arguments:
    coors   -   node coordinates, indices are node numbers, possibly more
                coordinates then needed (by conec) can be given
    conec   -   connectivity array from which nodes being used are determined
    etype   -   string with element name or element class/module
    egroups -   element groups dictionary
    """
    def __init__(self, eidx, etype=None):
        if not isinstance(eidx, EIndex):  # assume eidx is coors and conec
            eidx = EIndex(eidx[1], nidx=eidx[0])
        self.eidx = eidx
        self.etype = guess_etype(eidx.nidx.g.coors, eidx.g.conec, etype)
        self.egroups = EGroups(self)
        self.ngroups = NGroups(self)
        self._faces = None
        self._boundary = None
        self.geometry = None

    @property
    def faces(self):
        if self._faces is None:
            self._faces = tools.create_faces(self)
        return self._faces

    @property
    def boundary(self):
        if self._boundary is None:
            f = self.faces
            if f is not None:
                self._boundary = f['boundary']
        return self._boundary

    @property
    def segments(self):
        if self.ndime == 0:
            return None
        elif self.ndime == 1:
            edges = self
        elif self.ndime == 2:
            edges = self.faces
        else:
            edges = self.faces.faces
        return edges.conec[:, edges.etype.segments].reshape(-1, 2)

#    def __getitem__(self, key):
#        self.faces  # creates boundary if possible and necessary
#        subeidx = self.eidx.subindex(key)
#        subdomain = self.__class__(subeidx, self.etype)
##        # Handle faces
##        if self.etype.btype is not None:
##            fbool = self.faces.eidx.msk.reshape(self.eidx.g.n, -1)
##            print 'fbool0', fbool.shape, fbool.sum(), subdomain.eidx.msk.shape
##            fbool[~subdomain.eidx.msk] = False
##            fbool = fbool.ravel()
###            fconec = subdomain.eidx.conec_g[:, self.etype.faces]
###            fconec = fconec.reshape(-1, fconec.shape[-1])
###            print 'subdomain fconec', fconec.shape
###            print 'domain fconec', self.faces.eidx.conec_g.shape
###            from tools import find_faces
###            fbool = find_faces(self.faces.eidx.conec_g, fconec)  # , sort=True)
##            print 'fbool', fbool.shape, fbool.sum()
##            subfidx = self.faces.eidx.subindex(fbool)
##            bbool = unique_rows(subfidx.conec, sort=True)
##            # local boundary masks
##            subfidx.set_local_mask('boundary', bbool)
##            subfidx.set_local_mask('CUT', subfidx['boundary-BOUNDARY'])
##            subeidx.nidx.set_local_mask('boundary', subfidx.conec[bbool])
##            subeidx.nidx.set_local_mask('CUT', subfidx.conec[subfidx['CUT']])
##            subfaces = self.btype(subfidx, self.etype.btype)
##            subdomain._faces = subfaces
#        return subdomain  # self.__class__(subeidx, self.etype)

#    def __getitem__(self, key):
#        self.faces  # creates boundary if possible and necessary
#        subeidx = self.eidx.subindex(key)
#        subdomain = self.__class__(subeidx, self.etype)
#        # Handle faces
#        if self.etype.btype is not None:
#            fconec = subdomain.eidx.conec_g[:, self.etype.faces]
#            fconec = fconec.reshape(-1, fconec.shape[-1])
#            print 'subdomain fconec', fconec.shape
#            print 'domain fconec', self.faces.eidx.conec_g.shape
#            from tools import find_faces
#            fbool = find_faces(self.faces.eidx.conec_g, fconec)  # , sort=True)
#            print 'fbool', fbool.shape, fbool.sum()
#            subfidx = self.faces.eidx.subindex(fbool)
#            bbool = unique_rows(subfidx.conec, sort=True)
#            # local boundary masks
#            subfidx.set_local_mask('boundary', bbool)
#            subfidx.set_local_mask('CUT', subfidx['boundary-BOUNDARY'])
#            subeidx.nidx.set_local_mask('boundary', subfidx.conec[bbool])
#            subeidx.nidx.set_local_mask('CUT', subfidx.conec[subfidx['CUT']])
#            subfaces = self.btype(subfidx, self.etype.btype)
#            subdomain._faces = subfaces
#        return subdomain  # self.__class__(subeidx, self.etype)

    def __getitem__(self, key):
        self.faces  # creates boundary if possible and necessary
        subeidx = self.eidx.subindex(key)
        subdomain = self.__class__(subeidx, self.etype)
        # Handle faces
        if self.etype.btype is not None:
            # global conec for domain faces
            fconec0 = self.faces.eidx.conec_g
            # global conec for subdomain faces
            fconec1 = subdomain.eidx.conec_g[:, self.etype.faces]
            fconec1 = fconec1.reshape(-1, fconec1.shape[-1])
            # find which subdomain faces are in domain faces
            mask = tools.in2d(fconec0, fconec1, sort=True)
            subfidx = self.faces.eidx.subindex(mask)
#            print 'subdomain fconec', fconec.shape
#            print 'domain fconec', self.faces.eidx.conec_g.shape
#            from tools import find_faces
#            fbool = find_faces(self.faces.eidx.conec_g, fconec)  # , sort=True)
#            print 'fbool', fbool.shape, fbool.sum()
#            subfidx = self.faces.eidx.subindex(fbool)
            #bbool = tools.unique_rows(subfidx.conec, sort=True)
            bbool = tools.unique_rows(fconec1, sort=True)
            bconec_g = fconec1[bbool]
            bbool = tools.in2d(subfidx.conec_g, bconec_g)  # no sort
            # local boundary masks
            subfidx.set_local_mask('boundary', bbool)
            subfidx.set_local_mask('CUT', subfidx['boundary-BOUNDARY'])
            subeidx.nidx.set_local_mask('boundary', subfidx.conec[bbool])
            subeidx.nidx.set_local_mask('CUT', subfidx.conec[subfidx['CUT']])
#             subfaces = self.btype(subfidx, self.etype.btype)
            subfaces = self.faces.__class__(subfidx, self.faces.etype)
            subdomain._faces = subfaces
        return subdomain  # self.__class__(subeidx, self.etype)

    @property
    def nlist(self):
        return self.eidx.nidx.g.pos[self.eidx.nidx.lst]

    @property
    def ndime(self):
        return self.eidx.nidx.g.coors.shape[1]

    @property
    def nnode(self):
        return self.eidx.nidx.n

    @property
    def nedim(self):
        return self.etype.ndime

    @property
    def nenod(self):
        return self.etype.nnode

    @property
    def nelem(self):
        return self.eidx.n

    @property
    def ngauss(self):
        return self.etype.ngauss

    @property
    def coors(self):
        coors = self.eidx.nidx.g.coors
        idx = self.eidx.nidx.msk
        return nVector(self, coors[idx])

    @property
    def conec(self):
        return self.eidx.nidx.pos[self.eidx.conec_g]

    @property
    def ndeg(self):
        ndeg = np.bincount(self.conec.ravel())
        return nScalar(self, ndeg)

    @property
    def ecoors(self):
        coors = self.eidx.nidx.g.coors
        conec = self.eidx.conec_g
        return coors[conec]

    @property
    def ecoors_mean(self):
        ecoors = self.ecoors
        return np.mean(ecoors, axis=1)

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

    @property
    def gvol(self):
        gvol = np.einsum('eg, g -> eg', self.gdet, self.etype.gweights)
        return gScalar(self, gvol)

    @property
    def evol(self):
        evol = self.gvol.sum(1)
        return evol

    @property
    def vol(self):
        return self.gvol.sum()

#    @property
#    def nvol(self):
#        from fempy.fields.operators import lform
#        nvol = nScalar(self)
#        nvol[:] = lform(gScalar(self, 1.))  # lform currently returns array
#        return nvol
#
#    @property
#    def nvol2(self):
#        nvol = np.zeros((self.nelem, self.etype.nnode))
#        nvol[:] = self.evol[:, None]/self.etype.nnode
#        F = nScalar(self)
#        np.add.at(F, self.eidx.conec_a, nvol)
#        return F
#
#    @property
#    def bvol(self):
#        from fempy.fields.operators import onboundary
#        return onboundary(self.nvol)
#
#    @property
#    def bgvol(self):
#        from fempy.fields.operators import ongauss
#        return ongauss(self.bvol)

    @property
    def gijac(self):
        gijac = np.linalg.inv(self.gjac)
        return gTensor(self, gijac)

    @property
    def egn(self):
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

    def invalidate_caches(self):
        tools.invalidate_caches(self)
        # invalidate reccurently at boundary...
        if self.faces is not None:
            self.faces.invalidate_caches()
        if self.boundary is not None:
            self.boundary.invalidate_caches()

    def update(self, disp=None):
        if disp is not None:
            self.eidx.nidx.g.coors[self.eidx.nidx.lst] += disp
        self.invalidate_caches()


class Volume(BaseDomain):
    """
    3D volume
    """


class Surface(BaseDomain):
    """
    2D surface
    """
    def __getitem__(self, key):
        subdomain = BaseDomain.__getitem__(self, key)
        subdomain.thickness[:] = self.thickness[key]
        # TODO: make a special function to get data only # .getdata(key)
        return subdomain

    @property
    def thickness(self):
        if not hasattr(self, '_thickness'):
            self._thickness = gScalar(self, 1.)
        return self._thickness

    @property
    def gvol(self):
        return super(Surface, self).gvol * self.thickness


class Curve(BaseDomain):
    """
    1D line
    """
    def __getitem__(self, key):
        subdomain = BaseDomain.__getitem__(self, key)
        subdomain.cross[:] = self.cross[key]
        # TODO: make a special function to get data only # .getdata(key)
        return subdomain

    @property
    def cross(self):
        if not hasattr(self, '_cross'):
            self._cross = gScalar(self, 1.)
        return self._cross

    @property
    def gvol(self):
        return super(Curve, self).gvol * self.cross


class Points(BaseDomain):
    """
    0D points (dummy elements)
    """
    def __getitem__(self, key):
        subdomain = BaseDomain.__getitem__(self, key)
        subdomain.gvol[:] = self.gvol[key]
        # TODO: make a special function to get data only # .getdata(key)
        return subdomain

    @property
    def gvol(self):
        if not hasattr(self, '_gvol'):
            self._gvol = gScalar(self, 1.)
        return self._gvol


class Surface3D(Surface):
    """
    3D surface with tangents and normals
    """
    @property
    def faces(self):
        faces = super(Surface3D, self).faces
        if faces is not None:
            t = np.einsum('eni, bgnj -> ebgij',
                          self.ecoors, self.etype.bgshpd)
            n = normalize(np.cross(t[..., 0], t[..., 1]))
            faces.orientation[:] = n.reshape(faces.orientation.shape)
        return faces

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
    # rot90 = np.array([[0., 1.], [-1., 0.]])  # clockwise (outward normal)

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
        return t, -n  # "-" for outward normal

    @property
    def tangent(self):
        return gVector(self, self.uvw[..., 0])

    @property
    def normal(self):
        return -gVector(self, self.uvw[..., 1])  # "-" for outward normal


class Curve3D(Curve):
    """
    3D curve with orientation tangent and normal
    """
    def __getitem__(self, key):
        subdomain = Curve.__getitem__(self, key)
        subdomain.orientation[:] = self.orientation[key]
        # TODO: make a special function to get data only # .getdata(key)
        return subdomain

    @property
    def orientation(self):
        if not hasattr(self, '_orientation'):
            self._orientation = gVector(self, np.random.rand(3))
        return self._orientation
    # orientation = np.random.rand(3)  # OK for circular cross sections

    @property
    def gjac(self):
        t = np.einsum('eni, gnj -> egi', self.ecoors, self.etype.gshpd)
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
        n = normalize(np.cross(t, o))
        o = normalize(np.cross(t, -n))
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


# Set faces types
Volume.btype = Surface3D
Surface3D.btype = Curve3D
Curve3D.btype = Points
Surface.btype = Curve2D
Curve2D.btype = Points
Curve.btype = Points
Points.btype = None


# Domain type guessing
def guess_dtype(ndime, edime):
    # Choose proper domain class and class for boundary
    if ndime == 3:
        if edime == 3:
            cls = Volume
        elif edime == 2:
            cls = Surface3D
        elif edime == 1:
            cls = Curve3D
        elif edime == 0:
            cls = Points
        else:
            raise ValueError("Cannot create %iD domain with %iD elements"
                             % (ndime, edime))
    elif ndime == 2:
        if edime == 2:
            cls = Surface
        elif edime == 1:
            cls = Curve2D
        elif edime == 0:
            cls = Points
        else:
            raise ValueError("Cannot create %iD domain with %iD elements"
                             % (ndime, edime))
    elif ndime == 1:
        if edime == 1:
            cls = Curve
        elif edime == 0:
            cls = Points
        else:
            raise ValueError("Cannot create %iD domain with %iD elements"
                             % (ndime, edime))
    else:
        raise ValueError("Sorry, %iD domains are not supported" % ndime)
    return cls


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
