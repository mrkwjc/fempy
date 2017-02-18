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


def bfaces(conec, etype):
    """
    Find conec for boundary faces

    faces - all faces for all elements in domain conec
    """
    faces = conec[:, etype.faces]
    faces = faces.reshape(-1, faces.shape[-1])  # reshape to 2D
    sfaces = np.sort(faces)  # sort node numbers in faces
    idx = np.lexsort(sfaces.T)  # find indices which sort along last axis
    ssfaces = sfaces[idx]  # get sorted version of sfaces
    # mask is False if previous entry in ssfaces is the same
    mask = np.append([True, ], np.any(np.diff(ssfaces, axis=0), axis=1))
    # if mask is False make also previous entry False
    mask[np.nonzero(~mask)[0] - 1] = False
    # only faces which appear once are now marked True in mask
    unique = idx[mask]
    return faces[unique]


def guess_etype(coors, conec, etype=None):
    enode = conec.shape[1]
    if isinstance(etype, shape.Shape):
        assert enode == etype.nnode, \
            "Conec requires %s-node element but %s is defined on %s" \
            "nodes." % (enode, etype.__name__, etype.nnode)
        return etype
    try:
        if issubclass(etype, shape.Shape):
            assert enode == etype.nnode, \
                "Conec requires %s-node element but %s is defined on %s" \
                "nodes." % (enode, etype.__name__, etype.nnode)
            return etype
    except TypeError:
        pass
    if isinstance(etype, str) and etype in shape.etypes:
        return shape.etypes[etype]
    if isinstance(etype, int):  # etype is treated as edime
        try:
            return shape.edims[(etype, enode)]
        except KeyError:
            raise ValueError("%iD element with %i nodes not found!"
                             % (etype, enode))
    if etype is None:
        if enode == 1:  # point
            etype = shape.Point10
        elif enode == 2:  # line2
            etype = shape.Line21
        elif enode == 3:
            if len(np.intersect1d(conec[:, :2], conec[:, 2])) == 0:  # line3
                etype = shape.Line32
            else:
                etype = shape.Tria31
        elif enode == 4:
            etype = shape.Tetr41  # tetr4
        elif enode == 6:  # tria6
            etype = shape.Tria63
        elif enode == 10:  # tetr10
            etype = shape.Tetr104
        else:
            raise ValueError("Element type is not recognized!")
        return etype
    raise ValueError("Unknown element type: %s" % etype)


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


def guess_btype(ndime, edime):
    if edime == 0:
        return None


def Domain(coors, conec, etype=None, egroups=None, ngroups=None,
           boundary=None, superdomain=None, geometry=None):
    """
    Factory function creating domains of the discovered type
    """
    ndime = coors.shape[1]
    etype = guess_etype(coors, conec, etype)
    dtype = guess_dtype(ndime, etype.ndime)
    btype = guess_btype(ndime, etype.ndime)
    dtype.btype = btype  # should be in class definition!
    return dtype(coors, conec, etype, egroups, ngroups,
                 boundary, superdomain, geometry)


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
    def __init__(self, coors, conec, etype=None, egroups=None, ngroups=None,
                 boundary=None, superdomain=None, geometry=None):
        self.coors = coors  # nVector(self, coors)
        self.conec = conec
        if isinstance(etype, str):
            etype = shape.etypes[etype]  # TODO move this dictionary here
        self.etype = etype
        if egroups is None:
            egroups = {}
        if ngroups is None:
            ngroups = {}
        self.egroups = egroups
        self.ngroups = ngroups
        self.eg2ng()  # create node groups from element groups
        #if boundary is None:
        #    boundary = Domain(coors)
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
    def faces(self):
        return self.conec[:, self.etype.faces]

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


class Volume(BaseDomain):
    """
    3D volume
    """


class Surface(BaseDomain):
    """
    2D surface
    """
    def __init__(self, coors, conec, etype, egroups=None, ngroups=None,
                 boundary=None, superdomain=None, geometry=None,
                 thickness=1.0):
        BaseDomain.__init__(self, coors, conec, etype,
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


class Curve(BaseDomain):
    """
    1D line
    """
    def __init__(self, coors, conec, etype, egroups=None, ngroups=None,
                 boundary=None, superdomain=None, geometry=None,
                 cross=1.0):
        BaseDomain.__init__(self, coors, conec, etype,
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


class Points(BaseDomain):
    """
    0D points (dummy elements)
    """


class Surface3D(Surface):
    """
    3D surface with tangents and normals
    """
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
