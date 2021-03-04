# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.rve.elastic.rve import RVE
import numpy as np


class MKBC(RVE):
#    def bcs_update(self):
#        self.bcs['x1'] = True
##        self.bcs['(x<x.min()+0.0001)*(y>y.max()-0.0001)', 0] = True
#        self.bcs['x0', 1] = True

#    def lhs_update(self):
#        EPS = np.dot(self.EPS, self.VOL_outer)
#        ROT = EPS #(EPS-EPS.T)/2.
#        x1 = self.domain.coors['x1']-self.x0
#        u1 = np.dot(ROT, x1[0])
#        self.u['x1', 1] = u1.T[1]

#    @property
#    def jac(self):
#        idx = self.domain.ngroups['x0'][0]
#        idxi = self.u.nipos['rect'].ravel()
#        print(idxi)
#        jac = super(MKBC, self).jac
#        jac[idxi, idxi] = jac[idxi, idxi].A[0] * 1.001
#        return jac

#    @property
#    def jacb(self):
#        from fempy.fields.operators import onboundary, qform, small_strain
#        cijklb = onboundary(self.cijkl)
#        idx = self.domain.boundary.egroups[self.outer]  # idx is int-array
#        idx = self.domain.boundary.index[idx]      # idx is bool-array
#        cijklb[~idx] = 0.
#        bub = small_strain(onboundary(self.u))
#        return qform(cijklb, bub)

#    @property
#    def jacb(self):
#        from fempy.fields.nfields import nVector
#        from fempy.fields.gfields import gScalar
#        from fempy.fields.operators import operator, onboundary, qform, nabla
#        b = self.domain.boundary[self.outer]
#        cijklb0 = onboundary(self.cijkl)
#        cijklb = cijklb0.__class__(b, cijklb0[self.outer]) * 1.
#        n = b.normal
#        opu = operator(nVector(b))
#        opb = np.einsum('egnij,egk->egnijk', opu, n)
#        opb = 0.5 * (opb + opb.swapaxes(-1, -2))
#        opn = nabla(nVector(b))
#        opn[:] = opb
#        return qform(cijklb, opn)

#    @property
#    def jacb(self):
#        from fempy.fields.nfields import nVector
#        from fempy.fields.gfields import gScalar
#        from fempy.fields.operators import operator, onboundary, qform, nabla
#        cijklb = self.cijkl.onboundary.subfield(self.outer)
#        ub = self.u.onboundary.subfield(self.outer)
#        b = self.domain.boundary[self.outer]
#        cijklb0 = onboundary(self.cijkl)
#        cijklb = cijklb0.__class__(b, cijklb0[self.outer]) * 1.
#        n = b.normal
#        opu = operator(nVector(b))
#        opb = np.einsum('egnij,egk->egnijk', opu, n)
#        opb = 0.5 * (opb + opb.swapaxes(-1, -2))
#        opn = nabla(nVector(b))
#        opn[:] = opb
#        return qform(cijklb, opn)        

#    @property
#    def jacb(self):
#        from fempy.fields.operators import small_strain_n, qform, nabla_n
#        ub = self.u.onboundary.subfield(self.outer)
#        opb = nabla_n(ub)
#        opn = small_strain_n(ub)
#        cijklb = self.cijkl.onboundary.subfield(self.outer) * 1.
#        # cijklb = 5*dot(cijklb, np.random.rand(*cijklb.pshape))
#        # cijklb['top+bottom'] *= 1000
#        return qform(cijklb, opn, opn)

    @property
    def dik(self):
        from fempy.fields.operators import gTensor, dot
        from fempy.fields.algebra import tensordot
        from scipy.linalg import fractional_matrix_power
        cijklb = self.cijkl.onboundary.subfield(self.outer)
        domain = cijklb.domain
        n = domain.normal
        dik = gTensor(domain, np.einsum('...ijkl,...j,...l', cijklb, n, n))
        # djk = gTensor(domain, np.einsum('...ijkl,...i,...l', cijklb, n, n))
        dil = gTensor(domain, np.einsum('...ijkl,...j,...k', cijklb, n, n))
        #djl = gTensor(domain, np.einsum('...ijkl,...i,...k', cijklb, n, n))
        # dik[:] = np.ones((2,2))*20000 #
        #diks = 1.*(dik + djk + dil + djl) #*1000  # *1/np.sqrt(self.VOL)
        # d = tensordot(cijklb, np.eye(2))
        # return dot(dik, fractional_matrix_power(self.VOL_outer, -0.5).real)  
        #return dik/np.sqrt(self.VOL)
        #return dik*(domain.vol/self.VOL)
        #dik = gTensor(domain, np.einsum('...ijkl,kl', cijklb, np.eye(2)))
        return dot(dik, 1./np.sqrt(self.VOL)) * 1 # 000000000001

    @property
    def jacb(self):
        from fempy.fields.operators import operator, qform
        ub = self.u.onboundary.subfield(self.outer)
        op = operator(ub)
        return qform(self.dik, op, op)

#    @property
#    def jacb(self):
#        idx = self.u.nipos[self.outer].ravel()
#        jac = RVE.jac.fget(self)
#        from scipy import sparse
#        jac2 = sparse.csc_matrix(jac.shape, dtype=float)
##        jac2[idx, idx] = jac.diagonal()[idx]  # jac[idx, idx].A[0]
#        jac2[idx] = jac[idx]
##        jac2[:, idx] = jac[:, idx]
#        return jac2 #/np.sqrt(self.VOL)

#    @property
#    def jacb(self):
#        from fempy.fields.operators import onboundary, qform, small_strain
#        cijklb = onboundary(self.cijkl)
#        idx = self.domain.boundary.egroups[self.outer]  # idx is int-array
#        idx = self.domain.boundary.index[idx]           # idx is bool-array
#        cijklb[~idx] = 0.
#        bub = small_strain(onboundary(self.u))
#        return qform(cijklb, bub) *np.sqrt(self.VOL)


    @property
    def jac(self):
        return RVE.jac.fget(self) + self.jacb

    @property
    def rhs(self):
        rhs = RVE.rhs.fget(self)
#        from fempy.fields.algebra import dot
#        rhs += (self.jacb*self.U.ravel()).reshape(rhs.shape)
#        EPS = np.dot(self.EPS, np.linalg.inv(self.VOL_outer))*self.VOL
#        x = self.domain.coors - self.x0
#        U = dot(EPS, x)
        U = self.U
#        U = dot(self.VOL_outer/self.VOL, U)
        rhs = (self.jacb*U.ravel()).reshape(rhs.shape)
        return rhs


#    @property
#    def jaclm(self):
#        B0 = self.B.reshape(-1, 4)
#        B0 = B0.T[[0, 1, 2, 3]]
#        D0 = self.D.reshape(-1, 4)
#        D0 = D0.T[[1]]
#        # B0[1] = B0[1]*2
#        # return B0
#        return np.concatenate((B0, D0))
#
#    @property
#    def rhslm(self):
#        EPS = np.dot(self.EPS, self.VOL_outer)
#        # EPS = 0.5*(EPS + EPS.T)
#        rhs0 = EPS.ravel()[[0, 1, 2, 3]]  # * self.VOL_outer
#        # rhs0 = self.EPS.ravel()[[0, 1, 3]] * self.VOL_outer
#        # rhs0[1] = rhs0[1]*2
#        #return rhs0
#        return np.concatenate((rhs0, [0.]))

#    @property
#    def jaclm(self):
#        B0 = self.B.reshape(-1, 4)
#        B = B0.T[[0, 1, 3]]
#        B[1] += B0.T[2]
#        D0 = self.D.reshape(-1, 4)
#        D = D0.T[[1]]
#        return np.concatenate((B, D))
#        # return B
#
#    @property
#    def rhslm(self):
#        N = np.dot(self.EPS, self.VOL_outer)
#        E = 0.5*(N + N.T)
#        R = 0.5*(N - N.T)
#        e = E.ravel()[[0, 1, 3]]
#        e[1] += E.ravel()[2]
#        r = R.ravel()[[1]]
#        return np.concatenate((e, r))        
#        # rhs0[1] = rhs0[1]*2
#        # return rhs0


#    def rhs_update(self):
#        self.f['x0'] = -np.array([[-0.65203872,  1.90761326]])
#        self.f['x1'] = -np.array([[-9.05525654e-16, -2.00461907e+00]])

    @property
    def jaclm(self):
#        return self.N.reshape(-1, 4).T
        B = self.B.reshape(-1, 4).T
        B0 = B[[0, 1, 3]]
        B0[1] += B[2]
        return B0

    @property
    def rhslm(self):
#        return np.dot(self.EPS, self.VOL_outer).ravel()
        EPS = np.dot(self.EPS, self.VOL_outer)
        EPS = (EPS/2. + EPS.T/2.).ravel()
        EPS0 = EPS[[0, 1, 3]]
        EPS0[1] += EPS[2]
        return EPS0

#    @property
#    def jaclm(self):
##        return self.N.reshape(-1, 4).T
#        B = self.B.reshape(-1, 4).T
#        B0 = B[[0, 1, 3]]
#        B0[1] += B[2]
#        B = self.Bfunc('inclusion').reshape(-1, 4).T
#        B1 = B[[0, 1, 3]]
#        B1[1] += B[2]
#        return np.concatenate((B0, B1))
#
#    @property
#    def rhslm(self):
##        return np.dot(self.EPS, self.VOL_outer).ravel()
#        EPS = np.dot(self.EPS, self.VOL_outer)
#        EPS = (EPS/2. + EPS.T/2.).ravel()
#        EPS0 = EPS[[0, 1, 3]]
#        EPS0[1] += EPS[2]
#        EPS = np.dot(self.EPS, self.VOLfunc('inclusion'))
#        EPS = (EPS/2. + EPS.T/2.).ravel()
#        EPS1 = EPS[[0, 1, 3]]
#        EPS1[1] += EPS[2]
#        return np.concatenate((EPS0, EPS1))

#    @property
#    def CIJKL(self):
#        K = self.solver.Mlm * self.VOL_outer**2 / self.VOL  # 3x3 matrix
#        CIJKL = np.array([K[0, 0], K[0, 1], K[0, 1], K[0, 2],
#                          K[1, 0], K[1, 1], K[1, 1], K[1, 2],
#                          K[1, 0], K[1, 1], K[1, 1], K[1, 2],
#                          K[2, 0], K[2, 1], K[2, 1], K[2, 2]])
#        return CIJKL.reshape((2, 2, 2, 2))
#
#    @property
#    def SIGMA(self):
#        lmbd = -self.lhslm * self.VOL_outer / self.VOL
#        SIGMA = np.array([[lmbd[0], lmbd[1]],
#                          [lmbd[1], lmbd[2]]])
#        return SIGMA

#    @property
#    def CIJKL(self):
#        # K = self.solver.Mlm * self.VOL_outer**2 / self.VOL  # 3x3 matrix
#        C = self.solver.Mlm.reshape((2, 2, 2, 2))
#        V = self.VOL_outer
#        CIJKL = np.einsum('ipkn,jp,ln->ijkl', C, V, V) / self.VOL
#        return CIJKL
##
#    @property
#    def SIGMA(self):
##        lmbd = -self.lhslm * self.VOL_outer / self.VOL
##        SIGMA = np.array([[lmbd[0], lmbd[1]],
##                          [lmbd[1], lmbd[2]]])
#        nd = self.domain.ndime
#        lmbd = -self.lhslm.reshape(nd, nd)
#        SIGMA = np.dot(lmbd, self.VOL_outer.T) / self.VOL
#        return SIGMA

    def remove_rigid_rotation(self, **opts):
        from fempy.fields.algebra import dot
        m = self
        m.u[:] = m.u + dot(m.domain.coors-m.x0, m.ROT)  # remove rigid rotation

    def solve(self, **kwargs):
        RVE.solve(self, **kwargs)
        # self.remove_rigid_rotation()
        return self.u.copy()


if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangles, Circles
    d = Rectangles(a=[10., 5.], b=[10., 5.], elsize=0.5, hole=True).gmsh.domain(order=1)
    # d = Circles(r=[1000., 500.], elsize=100., hole=True).gmsh.domain(order=1)

    m = MKBC(d)
    m.ev(20000, 0.3, 'D0')
#    m.ev(2, 0.3, 'D1')
    m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
    m.solve()  # verbose=True)
    m.preview('u')
