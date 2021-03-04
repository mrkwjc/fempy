# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.rve.elastic.tangent import tangent_cijkl, homogenize
from fempy.models.elastic import PlaneStrain
from fempy.fields.algebra import dot, tensordot
from fempy.backends import  np


class RVE(PlaneStrain):
    def init(self, **kwargs):
        PlaneStrain.init(self)
        self.ev(20000, 0.3)
        self.EPS = np.array([[0.0001, 0.0001], [0.0001, -0.0001]])
        self.setup()

    def setup(self, *args, **kwargs):
        d = self.domain
        b = d.boundary
        # Discover outer and inner boundaries
        edges = b.faces if d.ndime == 3 else b
        segments = edges.conec[:, edges.etype.segments].reshape(-1, 2)
        import networkx as nx
        g = nx.Graph()
        g.add_edges_from(segments)
        # cycles = nx.cycle_basis(g)
        cycles = [list(c) for c in nx.connected_components(g)]
        if len(cycles) == 0:
            raise ValueError("Wrong domain - no boundary")
        elif len(cycles) == 1:
            b.ngroups['outer'] = cycles[0]
            b.ngroups['inner'] = []
        else:  # search for outer boundary
            bx = b.coors[:, 0]
            bxmin = np.inf
            for i, c in enumerate(cycles):
                bxmin_c = bx[c].min()
                if bxmin_c < bxmin:
                    bxmin = bxmin_c
                    idx = i
            b.ngroups['outer'] = cycles.pop(idx)
            # print cycles
            # b.ngroups['inner'] = cycles
        self.outer = 'outer'
        self.inner = 'inner'
        # Discover possible boundary edges
        bcoors = b.coors
        minx = bcoors[..., 0].min()
        maxx = bcoors[..., 0].max()
        miny = bcoors[..., 1].min()
        maxy = bcoors[..., 1].max()
        tolx = (maxx-minx) * 1e-8
        toly = (maxy-miny) * 1e-8
        if 'left' not in b.ngroups:
            b.ngroups['left'] = \
                np.abs(bcoors[..., 0] - minx) <= tolx
        if 'right' not in b.ngroups:
            b.ngroups['right'] = \
                np.abs(bcoors[..., 0] - maxx) <= tolx
        if 'bottom' not in b.ngroups:
            b.ngroups['bottom'] = \
                np.abs(bcoors[..., 1] - miny) <= toly
        if 'top' not in b.ngroups:
            b.ngroups['top'] = \
                np.abs(bcoors[..., 1] - maxy) <= toly
        if d.ndime == 3:
            minz = bcoors[..., 2].min()
            maxz = bcoors[..., 2].max()
            tolz = (maxz-minz) * 1e-8
            if 'back' not in b.ngroups:
                b.ngroups['back'] = \
                    np.abs(bcoors[..., 2] - minz) <= tolz
            if 'front' not in b.ngroups:
                b.ngroups['front'] = \
                    np.abs(bcoors[..., 2] - maxz) <= tolz
        # Set min and max coordinates
        self.xmin = minx
        self.xmax = maxx
        self.ymin = miny
        self.ymax = maxy
        # Discover points for fixing
        bcoors = b.coors
        tol = abs(bcoors.max()-bcoors.min()) * 1e-8
        # first point
        idx = np.nonzero(np.abs(bcoors.T[0] -
                                bcoors.T[0].min()) < tol)[0]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors.T[1][idx] -
                             bcoors.T[1][idx].min()) < tol]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors.T[2][idx] -
                             bcoors.T[2][idx].min()) < tol]
        b.ngroups['x0'] = idx
        # second point
        idx = np.nonzero(np.abs(bcoors.T[1] -
                                bcoors.T[1].min()) < tol)[0]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors.T[0][idx] -
                             bcoors.T[0][idx].max()) < tol]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors.T[2][idx] -
                             bcoors.T[2][idx].min()) < tol]
        b.ngroups['x1'] = idx
        # more points if 3D
        if self.domain.ndime == 3:
            # third point
            idx = np.nonzero(np.abs(bcoors.T[1] -
                                    bcoors.T[1].max()) < tol)[0]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors.T[0][idx] -
                                 bcoors.T[0][idx].min()) < tol]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors.T[2][idx] -
                                 bcoors.T[2][idx].min()) < tol]
            b.ngroups['x2'] = idx
            # fourth point
            idx = np.nonzero(np.abs(bcoors.T[2] -
                                    bcoors.T[2].max()) < tol)[0]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors.T[0][idx] -
                                 bcoors.T[0][idx].max()) < tol]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors.T[1][idx] -
                                 bcoors.T[1][idx].max()) < tol]
            b.ngroups['x3'] = idx
        else:
            b.ngroups['x2'] = []
            b.ngroups['x3'] = []

    @property
    def x0(self):
        return self.domain.coors['x0']

    @property
    def VOL_outer(self):
        outb = self.domain.boundary[self.outer]
        ni = outb.normal
        xi = outb.gcoors
        vi = outb.gvol
        return 0.5*np.einsum('egi,egi,eg->egi', xi, ni, vi).sum()

    @property
    def VOL_P(self):
        return self.VOL - self.VOL_M

    @property
    def VOL_M(self):
        return self.domain.vol

    @property
    def VOL(self):
        return self.VOL_outer

    @property
    def B(self):
        from fempy.fields.nfields import nVector
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        b = self.domain.boundary[self.outer]
        n = b.normal
        opu = operator(nVector(b))
        opb = np.einsum('egnij,egk->egnijk', opu, n)
        opb = 0.5 * (opb + opb.swapaxes(-1, -2))
        B = lform(gScalar(b, 1.), opb)
        return B

    @property
    def D(self):
        from fempy.fields.nfields import nVector
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        b = self.domain.boundary[self.outer]
        n = b.normal
        opu = operator(nVector(b))
        opb = np.einsum('egnij,egk->egnijk', opu, n)
        opb = 0.5 * (opb - opb.swapaxes(-1, -2))
        B = lform(gScalar(b, 1.), opb)
        return B

    @property
    def U(self):
        x = self.domain.coors - self.x0
        U = dot(self.EPS, x)
        return U

#    @property
#    def U1(self):
#        x = self.domain.coors - self.x0
#        EPS = self.EPS.copy()
#        EPS[0, 1] *= 2
#        EPS[1, 0] = 0
#        U = dot(EPS, x)
#        return U

    @property
    def CIJKL(self):
        return tangent_cijkl(self)

    @property
    def CIJKL_H(self):
        return homogenize(self.CIJKL)

    @property
    def LAME_H(self):
        CIJKL = self.CIJKL_H
        lam = CIJKL[0, 0, 1, 1]
        mu = CIJKL[0, 1, 0, 1]
        return lam, mu

    @property
    def YOUNG_POISSON_H(self):
        lam, mu = self.LAME_H
        E = mu*(3*lam+2*mu)/(lam+mu)
        v = lam/(2*(lam+mu))
        return E, v

    @property
    def SIGMA(self):
        SIGMA = np.einsum('egij,eg->ij', self.sigma, self.domain.gvol)/self.VOL
        return SIGMA

    @property
    def EPS2(self):
        ieps = np.einsum('nijk,ni->njk', self.B, self.u).sum(0)
        ieps = ieps/self.VOL_outer
        return ieps

    @property
    def EPS3(self):
        from fempy.fields.operators import onboundary, ongauss
        ui = ongauss(onboundary(self.u))
        ni = ui.domain.normal[self.outer]
        vi = ui.domain.gvol[self.outer]
        ui = ui[self.outer]
        ieps = 0.5*(np.einsum('egi,egj,eg->egij', ui, ni, vi) +
                    np.einsum('egi,egj,eg->egji', ui, ni, vi)).sum(0).sum(0)
        ieps = ieps/self.VOL_outer
        return ieps

    @property
    def ROT(self):
        ieps = np.einsum('nijk,ni->njk', self.D, self.u).sum(0)
        return ieps/self.VOL_outer

    @property
    def ENERGY(self):
        return np.tensordot(self.EPS, self.SIGMA)

    @property
    def energy(self):
        m = self
        return (tensordot(m.eps, m.sigma)*m.domain.gvol).sum()/m.VOL_outer

    @property
    def hill(self):
        return self.ENERGY - self.energy


if __name__ == "__main__":
    pass
