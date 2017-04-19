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
from fempy.index import EIndex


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


def rearrange_conec(domain):
    d = domain
    n = d.faces.normal[:, 0]  # normal, only first Gauss point
    p = d.coors[d.faces.conec[:, 0]]   # any point from face definition
    # face opposite point
    v = d.coors[d.conec[:, d.etype.fopp]]
    v = v.reshape(-1, v.shape[-1])
    s = np.sign(np.einsum('ij,ij->i', n, v-p))
    return s


def analyze_conec(coors, conec, etype=None):
    etype = guess_etype(coors, conec[0], etype)
    if etype.btype is None:
        return
    dtype = guess_dtype(coors.shape[1], etype.ndime)
    # We create temporaty domain for testing
    d = dtype(coors, conec[0], etype)
    d.faces


def create_faces(domain):
    d = domain
    if d.etype.btype is None:
        return
    # Create faces domain
    fconec0 = d.eidx.conec_g[:, d.etype.faces]
    fconec = fconec0.reshape(-1, fconec0.shape[-1])  # reshape to 2D
    fidx = EIndex(fconec, nidx=d.eidx.nidx)
    faces = d.btype(fidx, d.etype.btype)
    if d.etype.ndime >= 2:
        # Check normals
        n = faces.normal[:, 0]           # normal, only first Gauss point
        p = d.coors[faces.conec[:, 0]]   # any (first) face point
        # v = d.coors[d.conec[:, d.etype.fopp]]  # face opposite point
        # v = v.reshape(-1, v.shape[-1])
        v = d.ecoors_mean.repeat(len(d.etype.faces), axis=0)  # element center
        s = np.sign(np.einsum('ij,ij->i', n, v-p))  # +1 out, -1 in
        # Inverse faces conec when 's' is negative, i.e. make normals outward
        fconec[s < 0] = fconec[s < 0][:, d.etype.btype.iconec]
    # Be sure fconec is unique
    edges = None
    if d.etype.ndime == 3:  # Check with edges only for 3D
        edges = d.etype.btype.faces
    fconec = fconec[unique_faces(fconec, edges)]
    # Ok, now we can identify boundary elements (with outward normals!)
    bconec = fconec[unique_rows(fconec, sort=True)]
    # For completness we add also inversed boundary elements fo faces
    ibconec = bconec[:, d.etype.btype.iconec]
    # Create final index of face elements
    fconec = np.concatenate([fconec, ibconec])
    fidx = EIndex(fconec, nidx=d.eidx.nidx, edges=edges)
    # Populate index with available masks
    fidx.g['BOUNDARY'] = bconec
    for k, v in d.eidx.iteritems():
        fidx[k] = fconec0[v].reshape(-1, d.etype.faces.shape[1])
    faces = d.btype(fidx, d.etype.btype)
    return faces


def unique_faces(faces, edges=None):
    """
    Search for unique faces - return boolean mask
    """
    n = len(faces)
    uni = unique_rows
    if edges is None:
        return uni(faces)
    fedges = faces[:, edges].reshape(-1, edges.shape[1])
    return uni(fedges).reshape(n, -1).all(1)


def find_faces(fconec1, fconec2, edges=None):
    """
    Finds positions of faces2 in faces1 as boolean array
    """
    n = len(fconec1)
    uni = unique_rows
    join = np.concatenate
    if edges is None:
        return ~uni(join([fconec1, fconec2]))[:n]
    e1 = fconec1[:, edges].reshape(-1, edges.shape[1])
    e2 = fconec2[:, edges].reshape(-1, edges.shape[1])
    return ~uni(join([e1, e2]))[:len(e1)].reshape(n, -1).all(1)


def Domain(coors, conec, etype=None, egroups=None, ngroups=None):
    if not isinstance(conec, EIndex):
        # conec can be np.array or GlobalEIndex
        # coors can be np.array, GlobalNIndex or NIndex
        eidx = EIndex(conec, nidx=coors)
    else:
        # coors are ignored
        eidx = conec
    eidx.nidx.g.update(ngroups)
    eidx.g.update(egroups)
    etype = guess_etype(eidx.nidx.g.coors, eidx.g.conec, etype)
    dtype = guess_dtype(eidx.nidx.g.coors.shape[1], etype.ndime)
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
    def __init__(self, eidx, etype):
        if not isinstance(eidx, EIndex):  # assume eidx is coors and conec
            eidx = EIndex(eidx[1], nidx=eidx[0])
        self.eidx = eidx
        self.etype = guess_etype(eidx.nidx.g.coors, eidx.g.conec, etype)
        if self.btype is not None:  # compute faces
            fconec = self.eidx.conec_g[:, self.etype.faces]
            fconec = fconec.reshape(-1, fconec.shape[-1])  # reshape to 2D
            # fconec = fconec[unique_rows(fconec)]           # uniqify faces
            fidx = EIndex(fconec, nidx=self.eidx.nidx)
            self.faces = self.btype(fidx, self.etype.btype)
            # TODO: here should be a check for normal directions (in or out?)
            blst = unique_rows(fconec, sort=True)
            self.boundary = self.faces[blst]

    def __getitem__(self, key):
        subeidx = self.eidx.subindex(key)
        return self.__class__(subeidx, self.etype)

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
    def garea(self):
        return self.gvol

    @property
    def area(self):
        return self.vol


class Curve(BaseDomain):
    """
    1D line
    """
    @property
    def glength(self):
        return self.gvol

    @property
    def length(self):
        return self.vol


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
