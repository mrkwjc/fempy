# -*- coding: utf-8 -*-
"""
Created on Tue Jun  3 12:35:53 2014

@author: mwojc
"""
from fempy.compat import builtins
from fempy.backends import np
from fempy.fields.nfields import nScalar, nVector
from fempy.fields.gfields import gScalar, gVector, gTensor, gMatrix
from fempy.fields.efields import eScalar
from fempy.fields.algebra import normalize
from fempy.domain.elems import guess_etype
import fempy.domain.tools as tools
import fempy.domain.index as index

# We will use cached property as default throughout domains
property = tools.cached_property


def Domain(coors, conec, etype=None, egroups=None, ngroups=None):
    """
    Factory of finite element method domains

    Arguments:
    coors   -   node coordinates, indices are node numbers, possibly more
                coordinates then needed (by conec) can be given
    conec   -   connectivity array from which nodes being used are determined,
                if this is an EIndex object than it is used directly (coors
                is ignored)
    etype   -   string with element name or element class/module
    egroups -   element groups dictionary (global)
    ngroups -   node groups dictionary (global)

    Returns:
    FEM domain, one of: Volume, Surface, Surface3D, Curve, Curve2D, Curve3D,
    Points
    """
    etype = guess_etype(coors, conec, etype)
    dtype = guess_dtype(coors.shape[1], etype.ndime)
    d = dtype(coors, conec, etype)
    if egroups is not None:
        d.egroups.update_g(egroups)
    if ngroups is not None:
        d.ngroups.update_g(ngroups)
    return d


class BaseDomain(object):
    """
    Base FEM domain consisting in elements of the same type.
    """
    def __init__(self, coors, conec, etype=None, **kwargs):
        self.etype = guess_etype(coors, conec, etype)
        self.index = index.DomainIndex(coors, conec, self)
        self.egroups = index.EGroups(self)
        self.ngroups = index.NGroups(self)
        self.init(**kwargs)

    def init(self, **kwargs):
        rtol = kwargs.get('rtol', 1e-8)
        _bbox(self, rtol)
        _outin(self)
        _rigid_fix(self, rtol)

    def subdomain(self, key):
        lst = self.egroups[key]
        subdomain = self.__class__(self.index, lst, etype=self.etype)
        return subdomain

    def __getitem__(self, key):
        return self.subdomain(key)

    @property
    def assemble(self):
        return index.AssembleInfo(self.index)

    @property
    def faces(self):
        return self.index.create_faces()

    @property
    def boundary(self):
        return None if self.faces is None else self.faces['boundary']

    @property
    def exterior(self):
        d = self
        # bidx = d.ngroups.ngroup('boundary', boolean=True)
        bidx = d.ngroups.ngroup(self.boundary, boolean=True)
        bconec = bidx[d.conec]
        extidx = bconec.any(1)
        return d.subdomain(extidx)

    @property
    def interior(self):
        d = self
        # bidx = d.ngroups.ngroup('boundary', boolean=True)
        bidx = d.ngroups.ngroup(self.boundary, boolean=True)
        bconec = bidx[d.conec]
        intidx = ~bconec.any(1)  # ~extidx  !
        return d.subdomain(intidx)

    @property
    def parent(self):
        if self.index.parent is not None:
            return self.index.parent.domain

    @property
    def root(self):
        return self.index.root.domain

    @property
    def superroot(self):
        if self.index.superdomain is None:
            return self.root
        else:
            return self.index.superdomain.root

    @property
    def is_superroot(self):
        return self is self.superroot

    @property
    def is_face_domain(self):
        return self.index.is_face_index()

    @property
    def dims(self):
        d = [self]
        while d[0].faces is not None:
            d = [d[0].faces] + d
        return d

    @property
    def levels(self):
        h = [self]
        while not h[0].parent is None:
            h = [h[0].parent] + h
        return h

    @property
    def ndime(self):
        return self.index.nidx.root.glob.coors.shape[1]

    @property
    def nnode(self):
        return self.index.nidx.n

    @property
    def nedim(self):
        return self.etype.ndime

    @property
    def nenod(self):
        return self.etype.nnode

    @property
    def nelem(self):
        return self.index.n

    @property
    def ngauss(self):
        return self.etype.ngauss

    @property   # @tools.hierarchical_field
    def coors(self):
        return nVector(self, self.index.nidx.coors)
    xyz = coors
    xi = coors

    @property
    def x(self):
        return nScalar(self, self.coors[:, 0])

    @property
    def y(self):
        if self.ndime >= 2:
            return nScalar(self, self.coors[:, 1])

    @property
    def z(self):
        if self.ndime >= 3:
            return nScalar(self, self.coors[:, 2])

    @property
    def XC(self):
        d = self
        return np.einsum('egi,eg->i', d.coors.ongauss, d.gvol)/d.vol

    @property
    def xic(self):
        return self.xi - self.XC

    @property
    def conec(self):
        return self.index.conec

    @property
    def ndeg(self):
        ndeg = np.bincount(self.conec.ravel())
        return nScalar(self, ndeg)

    @property
    def ecoors(self):
        return self.coors[self.conec]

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
        # return evol
        return eScalar(self, evol)

    @property
    def vol(self):
        return self.gvol.sum()

    @property
    def nvol(self):
        from fempy.fields.operators import lform
        return lform(gScalar(self, 1.))

    @property
    def dx(self):
        dx = np.power(self.gvol, 1./self.ndime)
        # return dot(gVector(self, 1.), dx)
        dx = np.tile(dx, self.ndime).reshape(dx.shape + (self.ndime,))
        return gVector(self, dx)

#
#    @property
#    def nvolu(self):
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
        blacklist = ['faces', 'boundary', 'assemble']
        tools.invalidate_caches(self, blacklist=blacklist)
        # invalidate caches in blacklisted attributes
        for name in blacklist:
            obj = self.__dict__.get(name, None)
            if obj is not None:
                obj.invalidate_caches()

    def update(self, disp=None):
        if disp is not None:
            # self.coors += disp
            self.index.nidx.coors_update(disp)
        self.invalidate_caches()

    def preview(self):
        from fempy.geometry import gmsh_io
        gmsh_io.preview_domain(self)

    # ### Axisymmetry specific code
    # TODO: the below attributes should not be visible in 3D
    @builtins.property
    def axis(self):
        if not hasattr(self, '_axis'):
            self._axis = None
        return self._axis

    @axis.setter
    def axis(self, ax):
        if self.ndime > 2 and ax is not None:
            raise AttributeError("Can't set 'axis' attribute for 3D domains")
        # If ax is None (back to plane surface)
        if ax is None:
            self._axis = None
            self.ngroups.pop('axis', None)  # removes 'axis' group if exists
            self.invalidate_caches()
            return
        # Otherwise (if 'auto' set minimum x coordinate).
        x = self.coors[..., 0]
        if ax in ['auto', 'minx']:
            ax = float(np.min(x))  # CC ax can be an array here
        assert isinstance(ax, (float, int)), "Axis must be a number" \
                                             " (x coordinate)"
        assert (x >= ax).all(), "All x coordinates must be greater than axis"
        self._axis = float(ax)  # CC ax can be an array here
        # when axis is changed other things change
        self.invalidate_caches()
        # set the same axis to the faces and boundary
        if self.faces is not None:
            self.faces.axis = ax
        if self.boundary is not None:
            self.boundary.axis = ax
        # Set 'axis' ngroup
        rn = self.radiusn  # always > 0
        # idx = rn < np.spacing(rn)*2  # CC spacing not implemented in cupy
        idx = rn < float(np.finfo(rn.dtype.type(1.)).eps*10)
        self.ngroups['axis'] = idx

    @property
    def radius(self):
        if self.axis is None:
            return None
        radius = self.gcoors[..., 0] - self.axis
        return gScalar(self, radius)
    radiusg = radius

    @property
    def radiusn(self):
        if self.axis is None:
            return None
        radiusn = self.coors[..., 0] - self.axis
        return nScalar(self, radiusn)


class Volume(BaseDomain):
    """
    3D volume
    """


class Surface(BaseDomain):
    """
    2D surface
    """
    def subdomain(self, key):
        subdomain = BaseDomain.subdomain(self, key)
        subdomain.thickness[:] = self.thickness[key]
        subdomain.axis = self.axis
        # TODO: how to properly inherit data in subdomain? Question relevant
        # also for Curve and Points
        return subdomain

    @property
    def _gvol(self):
        return super(Surface, self).gvol

    @property
    def thickness(self):
        # TODO: we should keep the boundary thickness always compatibile
        # superdomain concept is necessary here!
        if self.axis is not None:
            return 2*np.pi * self.radius
        if not hasattr(self, '_thickness'):
            self._thickness = gScalar(self, 1.)
        return self._thickness

    @builtins.property
    def gvol(self):
        return self._gvol * self.thickness


#class Surface(BaseDomain):
#    """
#    2D surface
#    """
#    @property
#    def gvol(self):
#        return super(Surface, self).gvol * self.thickness
#
#    @tools.hierarchical_field
#    def thickness(self):
#        return gScalar(self, 1.)


class Curve(BaseDomain):
    """
    1D line
    """
    def subdomain(self, key):
        subdomain = BaseDomain.subdomain(self, key)
        subdomain.cross[:] = self.cross[key]
        subdomain.axis = self.axis
        return subdomain

    @property
    def _gvol(self):
        return super(Curve, self).gvol

    @property
    def thickness(self):
        if self.axis is not None:
            return 2*np.pi * self.radius
        if not hasattr(self, '_thickness'):
            self._thickness = gScalar(self, 1.)
        return self._thickness

    @property
    def width(self):
        if not hasattr(self, '_width'):
            self._width = gScalar(self, 1.)
        return self._width

    @builtins.property
    def cross(self):
        return self.thickness * self.width

    @builtins.property
    def gvol(self):
        return self._gvol * self.cross


class Points(BaseDomain):
    """
    0D points (dummy elements)
    """
    def subdomain(self, key):
        subdomain = BaseDomain.subdomain(self, key)
        subdomain.gvol[:] = self.gvol[key]
        subdomain.axis = self.axis
        return subdomain

    @property
    def gvol(self):
        if self.axis is not None:
            return 2*np.pi * self.radius
        if not hasattr(self, '_gvol'):
            self._gvol = gScalar(self, 1.)
        return self._gvol


class Surface3D(Surface):
    """
    3D surface with tangents and normals
    """
    @property
    def faces(self):
        # TODO: after invalidating caches this is not recalled
        faces = super(Surface3D, self).faces  # Curve3D, set the orientation...
        if faces.parent is None:
            t = np.einsum('eni, bgnj -> ebgij',
                          self.ecoors, self.etype.bgshpd)
            n = normalize(np.cross(t[..., 0], t[..., 1]))
            n = n.reshape(-1, *n.shape[2:])
            faces.orientation[:] = n.reshape(faces.orientation.shape)
        else:
            # OK! This is the way of inheriting parent values
            faces.orientation[:] = faces.parent.orientation[faces.index.msk]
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
    def init(self, **kwargs):
        super().init()
        self.orientation = gVector(self, np.random.rand(3))
        if self.parent is not None:
            self.orientation[:] = self.parent.orientation[self.index.msk]

#    @property
#    def orientation(self):
#        if not hasattr(self, '_orientation'):
#            self._orientation = gVector(self, np.random.rand(3))
#        return self._orientation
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


# search for bounding box
def _bbox(domain, rtol=1e-8):
    # Discover domain edges
    d = domain
    nd = d.ndime
    if nd == 0:
        return
    if len(d.coors) == 0:
        domain.bbox = None
        return
    if nd >= 1:
        minx = d.coors[..., 0].min()
        maxx = d.coors[..., 0].max()
        tolx = (maxx-minx) * rtol
        d.ngroups.local['__left__'] = np.abs(d.coors[..., 0] - minx) <= tolx
        d.ngroups.local['__right__'] = np.abs(d.coors[..., 0] - maxx) <= tolx
        if d.is_superroot:
            d.ngroups['__LEFT__'] = d.ngroups.local['__left__']
            d.ngroups['__RIGHT__'] = d.ngroups.local['__right__']
    if nd >= 2:
        miny = d.coors[..., 1].min()
        maxy = d.coors[..., 1].max()
        toly = (maxy-miny) * rtol
        d.ngroups.local['__bottom__'] = np.abs(d.coors[..., 1] - miny) <= toly
        d.ngroups.local['__top__'] = np.abs(d.coors[..., 1] - maxy) <= toly
        if d.is_superroot:
            d.ngroups['__BOTTOM__'] = d.ngroups.local['__bottom__']
            d.ngroups['__TOP__'] = d.ngroups.local['__top__']
    if nd == 3:
        minz = d.coors[..., 2].min()
        maxz = d.coors[..., 2].max()
        tolz = (maxz-minz) * rtol
        d.ngroups.local['__back__'] = np.abs(d.coors[..., 2] - minz) <= tolz
        d.ngroups.local['__front__'] = np.abs(d.coors[..., 2] - maxz) <= tolz
        if d.is_superroot:
            d.ngroups['__BACK__'] = d.ngroups.local['__back__']
            d.ngroups['__FRONT__'] = d.ngroups.local['__front__']
    if nd == 1:
        bbox = [(minx,), (maxx,)]
    if nd == 2:
        bbox = [(minx, miny), (maxx, maxy)]
    if nd == 3:
        bbox = [(minx, miny, minz), (maxx, maxy, maxz)]
    domain.bbox = np.asarray(bbox)
    return


def _outin(domain):
    # TODO outer-inner should be on egroups not ngroups
    d = domain
    b = d.boundary
    f = d.faces
    if f is None:
        return
    elif d.etype.ndime == 1:
        f.ngroups.local['__inner__'] = []
        f.ngroups.local['__outer__'] = f.ngroups['boundary']
    else:
        # Discover outer and inner boundaries
        edges = b.faces if d.etype.ndime == 3 else b
        if len(edges.conec) == 0:
            f.ngroups.local['__outer__'] = []
            f.ngroups.local['__inner__'] = []
            return
        # Below line raises error in CUPY if len(edges.conec) == 0
        # segments = edges.conec[:, edges.etype.segments].reshape(-1, 2)
        segments = edges.index.conec_on(b.index)[:, edges.etype.segments]
        segments = segments.reshape(-1, 2)
        if d.etype.name in ['hexa27', 'hexa27r']:
            # this includes internal quad9 node to segments
            # otherwise the __outer__, __inner__ face elements
            # cannot be re-constructed from node index.
            # this hack will disappear if __outer__, __inner__ will be
            # properly implemented using directly face elements (not nodes!)
            si1 = b.conec[:, (0, -1)]
            si2 = b.conec[:, (1, -1)]
            segments = np.concatenate((segments, si1, si2))
        # edge_conec = tools.duplicate_rows(edges.conec, sort=True)
        # edge_conec = edge_conec.reshape(-1, b.etype.nfaces)
        import networkx as nx
        g = nx.Graph()
        g.add_edges_from(segments.tolist())  # tolist just for CUPY
        # cycles = nx.cycle_basis(g)
        cycles = [list(c) for c in nx.connected_components(g)]
        if len(cycles) == 0:
            f.ngroups.local['__outer__'] = []
            f.ngroups.local['__inner__'] = []
        elif len(cycles) == 1:
            idx = b.index.nidx.lst[cycles[0]]  # on parent (faces)
            f.ngroups.local['__outer__'] = idx  # cycles[0]
            f.ngroups.local['__inner__'] = []
        else:  # search for outer boundary
            bx = b.coors[:, 0]
            bxmin = np.inf
            for i, c in enumerate(cycles):
                bxmin_c = bx[c].min()
                if bxmin_c < bxmin:
                    bxmin = bxmin_c
                    idx = i
            cycles = [b.index.nidx.lst[c] for c in cycles]  # on parent
            f.ngroups.local['__outer__'] = cycles.pop(idx)
            f.ngroups.local['__inner__'] = [item for cycle in cycles
                                            for item in cycle]
    if d.is_superroot:
        f.ngroups['__OUTER__'] = f.ngroups.local['__outer__']
        f.ngroups['__INNER__'] = f.ngroups.local['__inner__']


def _rigid_fix(domain, rtol=1e-8):
    # Locate boundary points for rigid body movement fix
    d = domain
    nd = d.ndime
    if len(d.coors) == 0:
        return
    tol = abs(d.coors.max()-d.coors.min()) * rtol
    # first point
    if nd >= 1:
        x = d.coors[:, 0]
        idx = np.nonzero(np.abs(x - x.min()) < tol)[0]
        if len(idx) > 1:
            y = d.coors[:, 1][idx]
            idx = idx[np.abs(y - y.min()) < tol]
        if len(idx) > 1:
            z = d.coors[:, 2][idx]
            idx = idx[np.abs(z - z.min()) < tol]
        d.ngroups.local['__fix0__'] = idx
        if d.is_superroot:
            d.ngroups['__FIX0__'] = idx
    # second point
    if nd >= 2:
        y = d.coors[:, 1]
        idx = np.nonzero(np.abs(y - y.min()) < tol)[0]
        if len(idx) > 1:
            x = d.coors[:, 0][idx]
            idx = idx[np.abs(x - x.max()) < tol]
        if len(idx) > 1:
            z = d.coors[:, 2][idx]
            idx = idx[np.abs(z - z.min()) < tol]
        d.ngroups.local['__fix1__'] = idx
        if d.is_superroot:
            d.ngroups['__FIX1__'] = idx
    # third point
    if nd >= 3:
        z = d.coors[:, 2]
        idx = np.nonzero(np.abs(z - z.max()) < tol)[0]
        if len(idx) > 1:
            y = d.coors[:, 1][idx]
            idx = idx[np.abs(y - y.min()) < tol]
        if len(idx) > 1:
            x = d.coors[:, 0][idx]
            idx = idx[np.abs(x - x.min()) < tol]
        d.ngroups.local['__fix2__'] = idx
        if d.is_superroot:
            d.ngroups['__FIX2__'] = idx


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
