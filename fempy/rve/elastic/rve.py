# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.rve.elastic.tangent import (tangent_cijkl, tangent_cijkl_func,
                                       homogenize)
from fempy.models.elastic import PlaneStrain
from fempy.fields.algebra import dot, tensordot
import numpy as np


class RVE(PlaneStrain):
    def init(self, components=None, **kwargs):
        self.components = components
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
            b.ngroups['inner'] = [item for cycle in cycles for item in cycle]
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
        idx = np.nonzero(np.abs(bcoors[:, 0] -
                                bcoors[:, 0].min()) < tol)[0]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors[:, 1][idx] -
                             bcoors[:, 1][idx].min()) < tol]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors[:, 2][idx] -
                             bcoors[:, 2][idx].min()) < tol]
        b.ngroups['x0'] = idx
        # second point
        idx = np.nonzero(np.abs(bcoors[:, 1] -
                                bcoors[:, 1].min()) < tol)[0]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors[:, 0][idx] -
                             bcoors[:, 0][idx].max()) < tol]
        if len(idx) > 1:
            idx = idx[np.abs(bcoors[:, 2][idx] -
                             bcoors[:, 2][idx].min()) < tol]
        b.ngroups['x1'] = idx
        # more points if 3D
        if self.domain.ndime == 3:
            # third point
            idx = np.nonzero(np.abs(bcoors[:, 1] -
                                    bcoors[:, 1].max()) < tol)[0]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors[:, 0][idx] -
                                 bcoors[:, 0][idx].min()) < tol]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors[:, 2][idx] -
                                 bcoors[:, 2][idx].min()) < tol]
            b.ngroups['x2'] = idx
            # fourth point
            idx = np.nonzero(np.abs(bcoors[:, 2] -
                                    bcoors[:, 2].max()) < tol)[0]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors[:, 0][idx] -
                                 bcoors[:, 0][idx].max()) < tol]
            if len(idx) > 1:
                idx = idx[np.abs(bcoors[:, 1][idx] -
                                 bcoors[:, 1][idx].max()) < tol]
            b.ngroups['x3'] = idx
        else:
            b.ngroups['x2'] = []
            b.ngroups['x3'] = []
        self._VOL=None
        self.x0 = self.domain.coors['x0']

    # @property
    # def outer(self):
    #     return 'outer'

    # @property
    # def inner(self):
    #     return 'inner'

    # @property
    # def x0(self):
    #     return self.domain.coors['x0']

    @property
    def VOL_outer(self):
        outb = self.domain.boundary[self.outer]
        ni = outb.normal
        xi = outb.gcoors - self.x0
        vi = outb.gvol
        vout = np.einsum('egi,egj,eg->egij', xi, ni, vi).sum((0, 1))
        return vout  # 0.5*np.einsum('egi,egi,eg->egi', xi, ni, vi).sum()

    @property
    def VOL_P(self):
        return self.VOL - self.VOL_M

    @property
    def VOL_M(self):
        return self.domain.vol

    @property
    def VOL(self):
        return self.VOL_outer[0, 0] if self._VOL is None else self._VOL

    def VOLfunc(self, group=None, subdomain=None):
        d = self.domain
        if subdomain is not None:
            d = d[subdomain]
        outb = d.boundary
        if group is not None:
            outb = outb[group]
        ni = outb.normal
        xi = outb.gcoors - self.x0
        vi = outb.gvol
        vout = np.einsum('egi,egj,eg->egij', xi, ni, vi).sum((0, 1))
        return vout  # 0.5*np.einsum('egi,egi,eg->egi', xi, ni, vi).sum()

    @property
    def Nint(self):
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        op = operator(self.u)
        return lform(gScalar(self.u.domain, 1.), op)

    def Nintfunc(self, group=None):
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        u = self.u.subfield(group) if group is not None else self.u
        op = operator(u)
        return lform(gScalar(u.domain, 1.), op)

    # @property
    # def Nint2(self):
    #     from fempy.fields.gfields import gScalar
    #     from fempy.fields.operators import operator, lform
    #     op = operator(self.u)
    #     opb = np.einsum('egnij,egk->egnijk', op, self.domain.gcoors)
    #     return lform(gScalar(self.u.domain, 1.), opb)


    def Nfunc(self, group=None, subdomain=None):
        from fempy.fields.nfields import nVector
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        d = self.domain
        if subdomain is not None:
            d = d[subdomain]
        b = d.boundary
        if group is not None:
            b = b[group]
        n = b.normal
        opu = operator(nVector(b))
        opb = np.einsum('egnij,egk->egnijk', opu, n)
        N = lform(gScalar(b, 1.), opb)
        return N

    def Efunc(self, group=None, subdomain=None):
        from fempy.fields.nfields import nVector
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        d = self.domain
        if subdomain is not None:
            d = d[subdomain]
        b = d.boundary
        if group is not None:
            b = b[group]
        n = b.normal
        opu = operator(nVector(b))
        opb = np.einsum('egnij,egk->egnijk', opu, n) + \
            np.einsum('egnij,egk->egnikj', opu, n)
        N = lform(gScalar(b, 0.5), opb)
        return N

    def Nopfunc(self, group=None, subdomain=None):
        from fempy.fields.nfields import nVector
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        d = self.domain
        if subdomain is not None:
            d = d[subdomain]
        b = d.boundary
        if group is not None:
            b = b[group]
        n = b.normal
        opu = operator(nVector(b))
        opb = np.einsum('egnij,egk->egnijk', opu, n)
        return opb

    def Bfunc(self, group=None, subdomain=None):
        N = self.Nfunc(group, subdomain)
        B = 0.5 * (N + N.swapaxes(-2, -1))
        # B += 0.5*np.einsum('...mk,...ml->...kl', N, N)
        return B

    def Bopfunc(self, group=None, subdomain=None):
        N = self.Nopfunc(group, subdomain)
        B = 0.5 * (N + N.swapaxes(-2, -1))
        return B

    def Sfunc(self, group=None):
        from fempy.fields.nfields import nVector
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        if group is None:
            group = self.outer
        b = self.domain.boundary[group]
        n = b.normal
        opu = operator(nVector(b))
        opb = np.einsum('egnij,egk->egnijk', opu, n)
        cijklb = self.cijkl.onboundary.subfield(group)  # group == None ?
        opb = np.einsum('egijkl,egnakl->egnaij', cijklb, opb)
        N = lform(gScalar(b, 1.), opb)
        return N

    def SIGMA_star_func(self, group=None):
        if group is None:
            group = self.outer
        ub = self.U.onboundary.subfield(group)
        n = ub.domain.normal
        EPSn1 = np.einsum('...i,...j->...ij', ub.ongauss, n)
        EPSn2 = np.einsum('...i,...j->...ji', ub.ongauss, n)
        EPSn = 0.5*(EPSn1 + EPSn2)
        cijklb = self.cijkl.onboundary.subfield(group)  # group == None ?
        return np.einsum('...ijkl,...kl->...ij', cijklb, EPSn).sum((0,1))

#    def Sfunc(self, group=None):
#        from fempy.fields.nfields import nVector
#        from fempy.fields.gfields import gScalar
#        from fempy.fields.operators import operator, lform, small_strain
#        b = self.domain.boundary
#        ub = self.u.onboundary.subfield(group)
#        if group is not None:
#            b = b[group]
##        n = b.normal
##        opu = operator(nVector(b))
##        opb = np.einsum('egnij,egk->egnijk', opu, n)
#        opb = small_strain(ub)
#        cijklb = self.cijkl.onboundary.subfield(group)  # group == None ?
#        opb = np.einsum('egijkl,egnakl->egnaij', cijklb, opb)
#        N = lform(gScalar(b, 1.), opb)
#        return N
#
#    def SIGMA_star_func(self, group=None):
#        if group is None:
#            group = self.outer
##        ub = self.u.onboundary.subfield(group)
##        n = ub.domain.normal
##        EPSn1 = np.einsum('...i,...j->...ij', ub.ongauss, n)
##        EPSn2 = np.einsum('...i,...j->...ji', ub.ongauss, n)
##        EPSn = 0.5*(EPSn1 + EPSn2)
#        EPSn = self.EPS
#        cijklb = self.cijkl.onboundary.subfield(group)  # group == None ?
#        return np.einsum('...ijkl,...kl->...ij', cijklb, EPSn).sum((0,1))


    @property
    def SIGMA_star(self):
        return self.SIGMA_star_func(self.outer)


    @property
    def S(self):
        return self.Sfunc(self.outer)

    @property
    def N(self):
        return self.Nfunc(self.outer)

    @property
    def B(self):
        return self.Bfunc(self.outer)
#        N = self.N
#        B = 0.5 * (N + N.swapaxes(-2, -1))
#        return B

    @property
    def Nop(self):
        return self.Nopfunc(self.outer)

    @property
    def Bop(self):
        return self.Bopfunc(self.outer)

    @property
    def D(self):
        N = self.N
        D = 0.5 * (N - N.swapaxes(-2, -1))
        return D

    def Dfunc(self, group=None):
        N = self.Nfunc(group)
        D = 0.5 * (N - N.swapaxes(-2, -1))
        return D

#    
#    @property
#    def B(self):
#        from fempy.fields.nfields import nVector
#        from fempy.fields.gfields import gScalar
#        from fempy.fields.operators import operator, lform
#        b = self.domain.boundary[self.outer]
#        n = b.normal
#        opu = operator(nVector(b))
#        opb = np.einsum('egnij,egk->egnijk', opu, n)
#        opb = 0.5 * (opb + opb.swapaxes(-1, -2))
#        B = lform(gScalar(b, 1.), opb)
#        return B
#
#    @property
#    def D(self):
#        from fempy.fields.nfields import nVector
#        from fempy.fields.gfields import gScalar
#        from fempy.fields.operators import operator, lform
#        b = self.domain.boundary[self.outer]
#        n = b.normal
#        opu = operator(nVector(b))
#        opb = np.einsum('egnij,egk->egnijk', opu, n)
#        opb = 0.5 * (opb - opb.swapaxes(-1, -2))
#        B = lform(gScalar(b, 1.), opb)
#        return B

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

    def _CIJKLfunc(self, group=None):
        return tangent_cijkl_func(self, group=group)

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
    def CIJKL1(self):
        r = np.einsum('egijkl,eg->ijkl',
                      self.cijkl, self.domain.gvol)/self.VOL
        return r

    def _EPSfunc(self, group=None):
        eps = self.eps[group] if group is not None else self.eps
        # d = eps.domain
        d = self.domain[group] if group is not None else self.domain
        V = d.vol
        r = np.einsum('egij,eg->ij', eps, d.gvol)/V
        return r

    def _SIGMAfunc(self, group=None):
        sigma = self.sigma[group] if group is not None else self.sigma
        # d = eps.domain
        d = self.domain[group] if group is not None else self.domain
        V = d.vol
        r = np.einsum('egij,eg->ij', sigma, d.gvol)/V
        return r


    @property
    def Uij1(self):
        from fempy.fields.operators import grad
        r = np.einsum('egij,eg->ij', grad(self.u), self.domain.gvol)/self.VOL
        return r

    @property
    def EPS1(self):
        r = np.einsum('egij,eg->ij', self.eps, self.domain.gvol)/self.VOL
        return r

    @property
    def EPS2(self):
        ieps = np.einsum('nijk,ni->njk', self.B, self.u).sum(0)
        # ieps = ieps/self.VOL_outer
        # from fempy.rve.elastic.tangent import recover_E
        # ieps = 2*recover_E(ieps, self.VOL_outer) #/self.VOL
        from scipy.linalg import solve_lyapunov
        ieps = 2*solve_lyapunov(self.VOL_outer.T, ieps)
        return ieps

    def EPS2_func(self, group=None):
        B = self.Bfunc(group=group)
        V = self.VOLfunc(group=group)
        ieps = np.einsum('nijk,ni->njk', B, self.u).sum(0)
        # ieps = ieps/self.VOL_outer
        # from fempy.rve.elastic.tangent import recover_E
        # ieps = 2*recover_E(ieps, self.VOL_outer) #/self.VOL
        from scipy.linalg import solve_lyapunov
        ieps = 2*solve_lyapunov(V.T, ieps)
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
#        ieps = ieps/self.VOL_outer
        from scipy.linalg import solve_lyapunov
        ieps = 2*solve_lyapunov(self.VOL_outer.T, ieps)
        return ieps

    @property
    def ROT(self):
        ieps = np.einsum('nijk,ni->njk', self.D, self.u).sum(0)
        from scipy.linalg import solve_lyapunov
        ieps = 2*solve_lyapunov(self.VOL_outer.T, ieps)
        return ieps

    @property
    def etilde(self):
        return self.eps - self.EPS

    @property
    def utilde(self):
        return self.u - self.U

    @property
    def stilde(self):
        return self.sigma - self.SIGMA

    @property
    def utilde_outer(self):
        return self.utilde.onboundary.subfield(self.outer)

    @property
    def etilde_outer(self):
        from fempy.fields.algebra import tensordot
        beps = tensordot(self.B.onboundary, self.utilde.onboundary,
                         axes=([0], [0]))
        return beps.ongauss.subfield(self.outer)

    @property
    def eps_outer(self):
        from fempy.fields.algebra import tensordot
        beps = tensordot(self.B.onboundary, self.u.onboundary,
                         axes=([0], [0]))
        return beps.ongauss.subfield(self.outer)

    @property
    def sigma_outer(self):
        cijklb = self.cijkl.onboundary.subfield(self.outer)
        return tensordot(cijklb, self.eps_outer)

    @property
    def stilde_outer(self):
        cijklb = self.cijkl.onboundary.subfield(self.outer)
        return tensordot(cijklb, self.etilde_outer)

    @property
    def ENERGY(self):
        return np.tensordot(self.EPS1, self.SIGMA)

    @property
    def energy(self):
        m = self
        return (tensordot(m.eps, m.sigma)*m.domain.gvol).sum()/m.VOL

    @property
    def hill(self):
        return self.ENERGY - self.energy


if __name__ == "__main__":
    pass
