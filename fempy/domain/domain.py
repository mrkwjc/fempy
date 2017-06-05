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
from index import EIndex, EGroups, NGroups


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


def unique_rows(a, sort=False):
    """
    Compute indices of unique rows in 2D integer array
    """
    if len(a) == 0:
        return np.array([], dtype=np.bool)
    if sort:
        a = np.sort(a)      # sort rows
    idx = np.lexsort(a.T)   # find indices which sort along last axis
    sa = a[idx]             # get lexically sorted version of a
    # mask is False if previous entry in sa is the same
    mask = np.append([True, ], np.any(np.diff(sa, axis=0), axis=1))
    # if mask is False make also previous entry False
    mask[np.nonzero(~mask)[0] - 1] = False
    # only elems which appear once are now marked True in mask
    # get and sort indices
    idx = np.sort(idx[mask])
    # create boolean mask for indexing
    umask = np.zeros(len(a), dtype=np.bool)
    umask[idx] = True
    return umask


def dups(a, sort=False):
    if len(a) == 0:
        return np.array([], dtype=np.bool)
    if sort:
        a = np.sort(a)      # sort rows
    idx = np.lexsort(a.T)   # find indices which sort along last axis
    sa = a[idx]             # get lexically sorted version of a
    # mask is False if previous entry in sa is the same
    mask = np.append([True, ], np.any(np.diff(sa, axis=0), axis=1))
    # mark duplicates with subsequent integers
    dups = np.cumsum(mask)
    d = np.zeros_like(dups)
    d[idx] = dups
    return d


def bconec(faces):
    """
    Find indices of boundary faces

    faces - all faces for all elements in domain conec
    """
    # faces = conec[:, etype.faces]
    # faces = faces.reshape(-1, faces.shape[-1])  # reshape to 2D
    if len(faces) == 0:
        return faces
    sfaces = np.sort(faces)  # sort node numbers in faces
    idx = np.lexsort(sfaces.T)  # find indices which sort along last axis
    ssfaces = sfaces[idx]  # get sorted version of sfaces
    # mask is False if previous entry in ssfaces is the same
    mask = np.append([True, ], np.any(np.diff(ssfaces, axis=0), axis=1))
    # if mask is False make also previous entry False
    mask[np.nonzero(~mask)[0] - 1] = False
    # only faces which appear once are now marked True in mask
    unique = idx[mask]
    return unique  # faces[unique]


def guess_etype(coors, conec, etype=None):
    enode = conec.shape[1]
    if isinstance(etype, shape.Shape):
        assert enode == etype.nnode, \
            "Conec requires %s-node element but %s is defined on %s" \
            " nodes." % (enode, etype.__name__, etype.nnode)
        return etype
    try:
        if issubclass(etype, shape.Shape):
            assert enode == etype.nnode, \
                "Conec requires %s-node element but %s is defined on %s" \
                " nodes." % (enode, etype.__name__, etype.nnode)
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
                # TODO: doesn't work for single element...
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


def normal_sign(domain):
    """
    +1 out, -1 in
    """
    d = domain
    if d.etype.btype is None or d.etype.ndime < 2:
        return
    fconec = d.eidx.conec_g[:, d.etype.faces[0]]  # global face conec
    fidx = EIndex(fconec, nidx=d.eidx.nidx.g)
    faces = d.btype(fidx, d.etype.btype)
    n = faces.normal[:, 0]           # normal, only first Gauss point
    p = faces.ecoors[:, 0]           # any (first) face point
    v = d.ecoors_mean                # element center point
    s = np.sign(np.einsum('ij,ij->i', n, v-p)).astype(int)  # +1 out, -1 in
    return s


def reorient_conec(conec, coors, etype=None):
    # First create domain from conec and coors
    etype = guess_etype(coors, conec, etype)
    dtype = guess_dtype(coors.shape[1], etype.ndime)
    # Do nothing if there are no boundary elements to be reoriented
    if etype.btype is None or etype.ndime < 2:
        return conec
    # Else create domian, test it and reorient if necessary
    eidx = EIndex(conec, nidx=coors)
    d = dtype(eidx, etype)
    # First create trial faces domain for testing normals direction
    # It is enough to test normals for only one face
    fconec = d.eidx.conec_g[:, d.etype.faces[0]]  # global face conec
    fidx = EIndex(fconec, nidx=d.eidx.nidx)
    faces = d.btype(fidx, d.etype.btype)
    n = faces.normal[:, 0]           # normal, only first Gauss point
    p = faces.ecoors[:, 0]           # any (first) face point
    v = d.ecoors_mean                # element center point
    s = np.sign(np.einsum('ij,ij->i', n, v-p)).astype(int)  # +1 out, -1 in
    # Inverse element conec when 's' if necessary,
    # i.e. make face normals outward or inward
    conec = d.eidx.g.conec   # global conec (original array)
    idx = d.eidx.lst[s < 0]  # indices to be reoriented
    conec[idx] = conec[idx][:, d.etype.iconec]  # inverse and assign on place
    return conec


def create_faces(domain):
    d = domain
    # Do nothing if there are no boundary elements
    if d.etype.btype is None:
        return
    # Create all faces conec
    fconec0 = d.eidx.conec_g[:, d.etype.faces]         # global fconec
    fconec = fconec0.reshape(-1, fconec0.shape[-1])    # reshape to 2D
    # Create faces index
    fidx = EIndex(fconec, nidx=d.eidx.nidx)  # should fconec be unique?
    # Add the groups to the index
    for k, v in d.eidx.iteritems():
        vcon = fconec0[v].reshape(-1, fconec0.shape[-1])  #
        vbool = find_faces(fconec, vcon, sort=True)
        fidx[k] = vbool
        d.eidx[k] = v  # TODO: recovers ngroups overwritten in faces
    # Now handle boundary
    bbool = unique_rows(fconec, sort=True)
    if 'BOUNDARY' not in fidx.g:  # add global boundary...
        fidx['BOUNDARY'] = bbool
    # add locally to faces domain
    fidx.set_local_mask('boundary', bbool)
    # add locally to domain nidx
    d.eidx.nidx.set_local_mask('boundary', fidx.conec[bbool])
    # Create faces
    faces = d.btype(fidx, d.etype.btype)
    return faces


def find_faces(fconec1, fconec2, edges=None, sort=False):
    """
    Finds positions of faces2 in faces1 as boolean array
    If sort is given then orientation is also unified
    """
    n = len(fconec1)
    join = np.concatenate
    if edges is None or sort is True:
        dp = dups(join([fconec1, fconec2]), sort=sort)
        return np.in1d(dp[:n], dp[n:])
    e1 = fconec1[:, edges].reshape(-1, edges.shape[1])
    e2 = fconec2[:, edges].reshape(-1, edges.shape[1])
    dp = dups(join([e1, e2]))
    return np.in1d(dp[:n], dp[n:]).reshape(n, -1).all(1)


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
    def __init__(self, eidx, etype, faces=None):
        if not isinstance(eidx, EIndex):  # assume eidx is coors and conec
            eidx = EIndex(eidx[1], nidx=eidx[0])
        self.eidx = eidx
        self.etype = guess_etype(eidx.nidx.g.coors, eidx.g.conec, etype)
        self.egroups = EGroups(self)
        self.ngroups = NGroups(self)
        self._faces = faces
        self._boundary = None
        self.geometry = None

    @property
    def faces(self):
        if self._faces is None:
            s = normal_sign(self)
            if s is not None:
                np.testing.assert_almost_equal(s, -1.)
            self._faces = create_faces(self)
        return self._faces

    @property
    def boundary(self):
        if self._boundary is None:
            f = self.faces
            if f is not None:
                bidx = f.eidx.subindex(unique_rows(f.conec, sort=True))
                self._boundary = self.btype(bidx, self.etype.btype)
        return self._boundary

    def __getitem__(self, key):
        subeidx = self.eidx.subindex(key)
        faces = self.faces[key] if self.faces is not None else None
        # inherit local groups
#        for k, v in self.eidx._masks.iteritems():
#            v = v[self.eidx.pos[subeidx.msk]]
#            subeidx._masks[k] = v
#        for k, v in self.eidx.nidx._masks.iteritems():
#            v = v[self.eidx.nidx.pos[subeidx.nidx.msk]]
#            subeidx.nidx._masks[k] = v
        return self.__class__(subeidx, self.etype, faces)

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
    def ngaus(self):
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


class Volume(BaseDomain):
    """
    3D volume
    """


class Surface(BaseDomain):
    """
    2D surface
    """
    @property
    def thickness(self):
        if not hasattr(self, '_thickness'):
            self._thickness = gScalar(self, 1.)
        return self._thickness

    @property
    def gvol(self):
        return super(Surface, self).gvol * self.thickness

#    @property
#    def garea(self):
#        return self.gvol

#    @property
#    def area(self):
#        return self.vol


class Curve(BaseDomain):
    """
    1D line
    """
    @property
    def cross(self):
        if not hasattr(self, '_cross'):
            self._cross = gScalar(self, 1.)
        return self._cross

    @property
    def gvol(self):
        return super(Curve, self).gvol * self.cross

#    @property
#    def glength(self):
#        return self.gvol
#
#    @property
#    def length(self):
#        return self.vol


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


# Set faces types
Volume.btype = Surface3D
Surface3D.btype = Curve3D
Curve3D.btype = Points
Surface.btype = Curve2D
Curve2D.btype = Points
Curve.btype = Points
Points.btype = None


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
