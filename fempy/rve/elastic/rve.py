# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.rve.elastic.tangent import (tangent_cijkl, tangent_cijkl_func,
                                       isotropize)
from fempy.models.elastic import PlaneStrain, LinearElastic3D
from fempy.fields.algebra import dot, tensordot
from fempy.backends import np
from fempy.domain.tools import cached_property


class SVE:
    def setup(self, ellsize=None, VOL=None, outer=None, **kwargs):
    # def __init__(self, model, lsize=None, VOL=None, outer=None):
        """
        General SVE class. Specific problems should inherit from here.

        Parameters
        ----------
        model : Model instance
            Model implements physical problem in 2D or 3D
        lsize : float or None
            Microscopic length scale, if None use self.VOL**(-self.ndime)
        VOL : float or None
            Volume of SVE, if None it is computed from domain (this
            parameter becomes important when internal voids are present
            and they cross boundary, so there's no way to compute SVE
            volume reliably)
        outer : str or None
            group name of the outer boundary, if None, outer boundary will
            be found and called 'outer'
        Returns
        -------
        None.

        """
        d = self.domain
        nd = d.ndime
        #
        self.outer = '__OUTER__' if outer is None else outer
        self.inner = 'BOUNDARY^__OUTER__'
        d.ngroups['outer'] = d.ngroups[self.outer]
        d.ngroups['inner'] = d.ngroups[self.inner]
        #
        # if d.boundary['__outer__'].nelem > 0 and VOL is None:
        #    raise TypeError("Holes cross outer boundary! Please provide VOL.")
        self._VOL = VOL
        self.ellsize = self.VOL**(1./nd) if ellsize is None else ellsize
        self.outer_components = ['outer']

    @property
    def VOL_outer(self):
        #  def Vij(self):
        outb = self.domain.boundary[self.outer]
        ni = outb.normal
        xi = outb.gcoors - self.domain.XC
        vi = outb.gvol
        vout = np.einsum('egi,egj,eg->egij', xi, ni, vi).sum((0, 1))
        return vout

    @property
    def VOL(self):
        return self.VOL_outer[0, 0] if self._VOL is None else self._VOL

    @property
    def VOL_P(self):
        return self.VOL - self.VOL_M

    @property
    def VOL_M(self):
        return self.domain.vol

    def VOLfunc(self, group=None, subdomain=None):
        d = self.domain
        if subdomain is not None:
            d = d[subdomain]
        outb = d.boundary
        if group is not None:
            outb = outb[group]
        ni = outb.normal
        xi = outb.gcoors - self.domain.XC
        vi = outb.gvol
        vout = np.einsum('egi,egj,eg->egij', xi, ni, vi).sum((0, 1))
        return vout  # 0.5*np.einsum('egi,egi,eg->egi', xi, ni, vi).sum()
    Vij = VOLfunc


class ElasticSVE(SVE):
    # FROM HERE NOT GENERAL, OPERATORS FOR SMALL STRAIN
    @property
    def EPS(self):
        if not hasattr(self, '_EPS'):
            nd = self.domain.ndime
            self._EPS = np.zeros((nd, nd))
        return self._EPS

    @EPS.setter
    def EPS(self, eps):
        if not hasattr(self, '_EPS'):
            nd = self.domain.ndime
            self._EPS = np.zeros((nd, nd))
        eps = np.asarray(eps)
        assert eps.shape == self._EPS.shape  # test dimension
        assert np.allclose(eps.T, eps)       # test symmetry
        self._EPS[:] = eps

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

    def Bfunc(self, group=None, subdomain=None):
        N = self.Nfunc(group, subdomain)
        B = 0.5 * (N + N.swapaxes(-2, -1))
        # B += 0.5*np.einsum('...mk,...ml->...kl', N, N)
        return B

    def Dfunc(self, group=None, subdomain=None):
        N = self.Nfunc(group, subdomain)
        D = 0.5 * (N - N.swapaxes(-2, -1))
        # D -= 0.5*np.einsum('...mk,...ml->...kl', N, N)
        return D

    @property
    def N(self):
        return self.Nfunc(self.outer)

    @property
    def B(self):
        return self.Bfunc(self.outer)

    @property
    def D(self):
        return self.Bfunc(self.outer)

    @property
    def U(self):
        x = self.domain.coors - self.domain.XC
        U = dot(self.EPS, x)
        return U

    def _CIJKLfunc(self, group=None):
        return tangent_cijkl_func(self, group=group)

    @property
    def CIJKL_A(self):
        r = np.einsum('egijkl,eg->ijkl',
                      self.cijkl, self.domain.gvol)/self.VOL
        return r

    @property
    def CIJKL_T(self):
        return tangent_cijkl(self)

    @property
    def CIJKL_I(self):
        return isotropize(self.CIJKL)

    @property
    def LAME(self):
        CIJKL = self.CIJKL_I
        lam = CIJKL[0, 0, 1, 1]
        mu = CIJKL[0, 1, 0, 1]
        return lam, mu

    @property
    def YOUNG_POISSON(self):
        lam, mu = self.LAME
        E = mu*(3*lam+2*mu)/(lam+mu)
        v = lam/(2*(lam+mu))
        return E, v

    @property
    def KAPPA_MU(self):
        E, v = self.YOUNG_POISSON
        kappa = E/(3*(1.-2.*v))
        mu = E/(2*(1.+v))
        return kappa, mu

    def _SIGMAfunc(self, group=None):
        sigma = self.sigma[group] if group is not None else self.sigma
        # d = eps.domain
        d = self.domain[group] if group is not None else self.domain
        V = d.vol
        r = np.einsum('egij,eg->ij', sigma, d.gvol)/V
        return r

    @property
    def SIGMA(self):
        SIGMA = np.einsum('egij,eg->ij', self.sigma, self.domain.gvol)/self.VOL
        return SIGMA

    def _EPSfunc(self, group=None):
        eps = self.eps[group] if group is not None else self.eps
        # d = eps.domain
        d = self.domain[group] if group is not None else self.domain
        V = d.vol
        r = np.einsum('egij,eg->ij', eps, d.gvol)/V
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

    def EPS2func(self, group=None):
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
    def ENERGY(self):
        return np.tensordot(self.EPS1, self.SIGMA)

    @property
    def energy(self):
        m = self
        return (tensordot(m.eps, m.sigma)*m.domain.gvol).sum()/m.VOL

    @property
    def hill(self):
        return self.ENERGY - self.energy
    
    @property
    def hill2(self):
        gvol = self.domain.boundary.gvol
        dik = self.dik
        ut = self.utilde.onboundary.ongauss
        return np.einsum('eg, egij, egi, egj', gvol, dik, ut, ut)/self.VOL

# class ElasticSVE_ubc(ElasticSVE):
    @property
    def cijklb(self):  # just to call this once (inefficient in 3D CUPY)
        if not hasattr(self, '_cijklb'):
            self._cijklb = self.cijkl.onboundary.subfield(self.outer).copy()
        return self._cijklb

    def dik_update(self):
        # cijklb = self.cijkl.onboundary.subfield(self.outer)
        cijklb = self.cijklb
        b = cijklb.domain
        n = b.normal
        self.dik[:] = np.einsum('...ijkl,...j,...l', cijklb, n, n)/self.ellsize
        self.udik[:] = self.U.onboundary.ongauss

    @property
    def F(self):
        from fempy.fields.nfields import nVector
        from fempy.fields.gfields import gScalar
        from fempy.fields.operators import operator, lform
        b = self.domain.boundary
        dik = self.dik
        opu = operator(nVector(b))
        x = b.gcoors - self.domain.XC
        opb = np.einsum('egnij,egjk,egl->egnikl', opu, dik, x)
        F = lform(gScalar(b, 1.), opb)
        return F

    def jaclm_func(self, outer='outer'):
        nd = self.domain.ndime
        B0 = self.Bfunc(outer).reshape(-1, nd**2).T
        if nd == 2:
            B = B0[[0, 1, 3]]
            B[1] += B0[2]                
        else:  # 3
            B = B0[[0, 1, 2, 4, 5, 8]]
            B[1] = B[1]*2
            B[2] = B[2]*2
            B[4] = B[4]*2
        return B

    def rhslm_func(self, outer='outer'):
        nd = self.domain.ndime
        VOL_outer = self.VOLfunc(outer)
        EPS0 = np.dot(self.EPS, VOL_outer)
        # EPS = (EPS/2. + EPS.T/2.).ravel()
        if nd == 2:
            EPS0 = EPS0.ravel()
            EPS = EPS0[[0, 1, 3]]
            EPS[1] += EPS0[2]
        else:  # 3
            EPS0 = EPS0.ravel()
            EPS = EPS0[[0, 1, 2, 4, 5, 8]]
            EPS[1] = EPS[1]*2
            EPS[2] = EPS[2]*2
            EPS[4] = EPS[4]*2
        return EPS

    @property
    def jaclm(self):
        # return self.jaclm_func()
        jaclm = []
        for out in self.outer_components:
            jaclm += [self.jaclm_func(out)]
        #if self.outer_components[0] == '__left__+__right__':
        #    return np.concatenate(tuple(jaclm))[[0,1,4,5]]
        return np.concatenate(tuple(jaclm))

    @property
    def rhslm(self):
        # return self.rhslm_func()
        rhslm = []
        for out in self.outer_components:
            rhslm += [self.rhslm_func(out)]
        #if self.outer_components[0] == '__left__+__right__':
        #    return np.concatenate(tuple(rhslm))[[0,1,4,5]]
        return np.concatenate(tuple(rhslm))

    @property
    def RIJKL(self):
        b = self.domain.boundary
        dik = self.dik
        x = b.gcoors - self.domain.XC
        gvol = b.gvol
        Rijkl = np.einsum('egik,egl,egj,eg->ijkl', dik, x, x, gvol)
        return Rijkl

    @property
    def CIJKL(self):
        if not self.solver.preconditioner.exact:
            return self.CIJKL_T
        nd = self.domain.ndime
        B = np.reshape(self.B, (-1, nd**2))
        F = np.reshape(self.F, (-1, nd**2))
        P = self.solver.P
        M = self.Mlm
        I = np.eye(nd**2)
        V = self.VOL

        PB = P*B
        PF = P*F

        part1 = self.RIJKL.reshape(nd**2, nd**2)
        part2 = np.dot(F.T, PF)
        FT_P_B = np.dot(F.T, PB) - V*I
        BT_P_F = np.dot(B.T, PF) - V*I
        part3_right = np.dot(M, BT_P_F)
        part3 = np.dot(FT_P_B, part3_right)

        CIJKL = (part1 - part2 + part3)/V
        return CIJKL.reshape((nd, nd, nd, nd))

    def CIJKL_CS0(self, maxiter=10, group=slice(None)):
        from fempy.rve.elastic.tangent import tangent_cijkl_func
        C = self.CIJKL_A
        cserr = []
        for i in range(maxiter):
            if 'E' in self.domain.egroups:
                self.cijkl['E'] = C
            self.cijklb[:] = C
            self.update()
            self.solver.update()
            self.solve()
            Cnew = tangent_cijkl_func(self, group=group)
            cserr += [np.linalg.norm(C-Cnew)]
            print(cserr[-1])
            C = Cnew
        self.cserr0 = cserr
        return C

    def CIJKL_CS(self, maxiter=10):
        C = self.CIJKL_A
        cserr = []
        for i in range(maxiter):
            if 'E' in self.domain.egroups:
                self.cijkl['E'] = C
            self.cijklb[:] = C
            self.update()
            self.solver.update()
            self.solve()
            Cnew = tangent_cijkl(self)
            cserr += [np.linalg.norm(C-Cnew)]
            print(cserr[-1])
            C = Cnew
        self.cserr = cserr
        return C

    # @property
    # def Mlm(self, K):
    #     nd = self.domain.ndime
    #     K = self.solver.Mlm
    #     # * self.VOL  #self.VOL_outer**2 / self.VOL
    #     if nd == 2:
    #         M = np.array([K[0, 0], K[0, 1], K[0, 1], K[0, 2],
    #                       K[1, 0], K[1, 1], K[1, 1], K[1, 2],
    #                       K[1, 0], K[1, 1], K[1, 1], K[1, 2],
    #                       K[2, 0], K[2, 1], K[2, 1], K[2, 2]])
    #         M = M.reshape((4, 4))
    #     else:  # 3
    #         # 3-->1, 6-->2, 7-->5
    #         # 4-->3, 5-->4, 8-->5
    #         M = np.array([K[0, 0], K[0, 1], K[0, 2], K[0, 1], K[0, 3], K[0, 4], K[0, 2], K[0, 4], K[0, 5],
    #                       K[1, 0], K[1, 1], K[1, 2], K[1, 1], K[1, 3], K[1, 4], K[1, 2], K[1, 4], K[1, 5],
    #                       K[2, 0], K[2, 1], K[2, 2], K[2, 1], K[2, 3], K[2, 4], K[2, 2], K[2, 4], K[2, 5],
    #                       K[1, 0], K[1, 1], K[1, 2], K[1, 1], K[1, 3], K[1, 4], K[1, 2], K[1, 4], K[1, 5],
    #                       K[3, 0], K[3, 1], K[3, 2], K[3, 1], K[3, 3], K[3, 4], K[3, 2], K[3, 4], K[3, 5],
    #                       K[4, 0], K[4, 1], K[4, 2], K[4, 1], K[4, 3], K[4, 4], K[4, 2], K[4, 4], K[4, 5],
    #                       K[2, 0], K[2, 1], K[2, 2], K[2, 1], K[2, 3], K[2, 4], K[2, 2], K[2, 4], K[2, 5],
    #                       K[4, 0], K[4, 1], K[4, 2], K[4, 1], K[4, 3], K[4, 4], K[4, 2], K[4, 4], K[4, 5],
    #                       K[5, 0], K[5, 1], K[5, 2], K[5, 1], K[5, 3], K[5, 4], K[5, 2], K[5, 4], K[5, 5]])
    #         M = M.reshape((9, 9))
    #     return M

    def _expand(self, K):
        nd = self.domain.ndime
        # * self.VOL  #self.VOL_outer**2 / self.VOL
        if nd == 2:
            M = np.array([K[0, 0], K[0, 1], K[0, 1], K[0, 2],
                          K[1, 0], K[1, 1], K[1, 1], K[1, 2],
                          K[1, 0], K[1, 1], K[1, 1], K[1, 2],
                          K[2, 0], K[2, 1], K[2, 1], K[2, 2]])
            M = M.reshape((4, 4))
        else:  # 3
            # 3-->1, 6-->2, 7-->5
            # 4-->3, 5-->4, 8-->5
            M = np.array([K[0, 0], K[0, 1], K[0, 2], K[0, 1], K[0, 3], K[0, 4], K[0, 2], K[0, 4], K[0, 5],
                          K[1, 0], K[1, 1], K[1, 2], K[1, 1], K[1, 3], K[1, 4], K[1, 2], K[1, 4], K[1, 5],
                          K[2, 0], K[2, 1], K[2, 2], K[2, 1], K[2, 3], K[2, 4], K[2, 2], K[2, 4], K[2, 5],
                          K[1, 0], K[1, 1], K[1, 2], K[1, 1], K[1, 3], K[1, 4], K[1, 2], K[1, 4], K[1, 5],
                          K[3, 0], K[3, 1], K[3, 2], K[3, 1], K[3, 3], K[3, 4], K[3, 2], K[3, 4], K[3, 5],
                          K[4, 0], K[4, 1], K[4, 2], K[4, 1], K[4, 3], K[4, 4], K[4, 2], K[4, 4], K[4, 5],
                          K[2, 0], K[2, 1], K[2, 2], K[2, 1], K[2, 3], K[2, 4], K[2, 2], K[2, 4], K[2, 5],
                          K[4, 0], K[4, 1], K[4, 2], K[4, 1], K[4, 3], K[4, 4], K[4, 2], K[4, 4], K[4, 5],
                          K[5, 0], K[5, 1], K[5, 2], K[5, 1], K[5, 3], K[5, 4], K[5, 2], K[5, 4], K[5, 5]])
            M = M.reshape((9, 9))
        return M

    @property
    def Mlm(self):
        K = self.solver.Mlm
        nd = self.domain.ndime        
        step = 3 if nd == 2 else 6
        n = len(self.outer_components)
        M = [[None]*n for i in range(n)]
        for i in range(n):
            for j in range(i, n):
                Mij = self._expand(K[step*i:step*(i+1), step*j:step*(j+1)])
                M[i][j] = Mij
                M[j][i] = Mij.T
        return np.block(M)

    # def solve(self, **kwargs):
    #     self.solver.update()
    #     self.solve(self, **kwargs)
    #     return self.u.copy()


class PlaneStrainSVE(PlaneStrain, ElasticSVE):
    pass


class LinearElastic3DSVE(LinearElastic3D, ElasticSVE):
    pass


if __name__ == "__main__":
    # from fempy.geometry.shapes import Rectangles, Circles
    # # d = Rectangles(a=[1., .5], b=[1., .5], elsize=0.05).gmsh.domain(order=2)
    # d = Circles(r=[1000., 500.], elsize=100., hole=False).gmsh.domain(order=1)

    # m = PlaneStrainSVE(d)  #, lsize=100)
    # m.ev(20000, 0.3, 'D0')
    # m.ev(2, 0.3, 'D1')
    # m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
    # m.solve()  # verbose=True)
    # m.preview('u')

    from fempy.geometry import Box
    g = Box()  # ball_in_ball(hole=True)
    g.options.Mesh.CharacteristicLengthFactor = .5
    # g.options.Mesh.OptimizeNetgen = 1
    g.options.Mesh.Algorithm = 6  # Frontal
    g.options.Mesh.Algorithm3D = 4  # Frontal
    d = g.domain(1)
    m = LinearElastic3DSVE(d, ellsize=0.01)
    m.ev(20000, 0.3)
    # m.ev(2, 0.3, 'D1')
    m.EPS = np.array([[0.0001, 0.0001, -0.0001],
                      [0.0001, -0.0001, 0.0001],
                      [-0.0001, 0.0001, 0.0001]])
    m.solve()  # verbose=True)
    m.preview('u')
