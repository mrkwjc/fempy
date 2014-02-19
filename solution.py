# -*- coding: utf-8 -*-
"""
Created on Fri Oct 11 11:31:22 2013

@author: mwojc
"""
import numpy as np
from scipy.linalg import solve


class Solution(object):
    def __init__(self, m, ndofs=2, lagrange=None):
        self.m = m
        self.ndofs = ndofs
        self.lagrange = lagrange
        self.K = np.zeros((m.ncoors, m.ncoors, ndofs, ndofs))
        self.F = np.zeros((m.ncoors, ndofs))
        self.U = np.zeros((m.ncoors, ndofs))
        self.B = np.zeros((m.ncoors, ndofs, ndofs, ndofs))  # ??????
        self.LARGE = 10e30  # np.nan_to_num(np.inf)

    def update_K(self, k, con):
        if len(k.shape) == 2:
            k = k.reshape(k.shape + (1, 1))
        self.K[np.ix_(con, con)] += k

    def update_F(self, f, con):
        self.F[con] += f

    def integrate_F(self, belems, val):
        if isinstance(belems, str):
            belems = self.m.boundary.elems(belems)
        for be in belems:
            iforce = be.inorm() * val  # integrate pressures to nodes
            self.F[be.con] += iforce   # assemble pressures

    def integrate_flux(self, belems, val):
        #if isinstance(belems, str):
        #    belems = self.m.boundary.egroups[belems]
        for be in self.m.boundary.elems(belems):
            iflux = - np.array(map(np.linalg.norm, be.inorm())) * val  # - !!
            self.F[be.con] += iflux.reshape((len(be.con), 1))

    def solve(self):
        size = self.m.ncoors*self.ndofs
        K = np.einsum('MNij -> MiNj', self.K).reshape((size, size))
        F = self.F.reshape(size)
        U = solve(K, F)
        self.U[:] = U.reshape((self.m.ncoors, self.ndofs))
        return self.U

    def fix_dofs(self, nodes, dofs=None, values=None, stiffness=None):
        if isinstance(nodes, str):
            nodes = self.m.boundary.ngroups[nodes]
        if isinstance(nodes, (int, float)):
            nodes = np.array([nodes])
        if not isinstance(nodes, np.ndarray):
            nodes = np.array(nodes)

        if dofs is None:
            dofs = np.arange(self.ndofs)
        if isinstance(dofs, (int, float)):
            dofs = np.array([dofs])
        if not isinstance(dofs, np.ndarray):
            dofs = np.array(dofs)

        if values is None:
            values = np.zeros((len(nodes), len(dofs)))
        if isinstance(values, (int, float)):
            values = np.array([values])
        if not isinstance(values, np.ndarray):
            values = np.array(values)
        if values.shape == dofs.shape:
            values = np.array([values]*len(nodes))
        elif values.shape == (len(nodes),) and len(dofs) == 1:
            values = values.reshape((len(nodes), 1))
        elif values.shape == (len(nodes), len(dofs)):
            pass
        else:
            raise ValueError("Wrong shape of 'values'.")

        if stiffness is None:
            stiffness = np.zeros((len(nodes), len(dofs))) + self.LARGE
        if isinstance(stiffness, (int, float)):
            stiffness = np.array([stiffness])
        if not isinstance(stiffness, np.ndarray):
            stiffness = np.array(stiffness)
        if stiffness.shape == dofs.shape:
            stiffness = np.array([stiffness]*len(nodes))
        elif stiffness.shape == (len(nodes),) and len(dofs) == 1:
            stiffness = stiffness.reshape((len(nodes), 1))
        elif stiffness.shape == (len(nodes), len(dofs)):
            pass
        else:
            raise ValueError("Wrong shape of 'stiffness'.")

        for dof, val, stiff in zip(dofs, values.T, stiffness.T):
            self.K[nodes, nodes, dof, dof] = stiff
            self.F[nodes, dof] = val*stiff

    def update_B(self, ib, con):
        self.B[np.ix_(con, range(self.ndofs))] += ib

    def homogenize_linear_elastic(self, EPS=None, ldofs=[0, 1, 3]):
        size = self.m.ncoors*self.ndofs
        K = np.einsum('MNij -> MiNj', self.K).reshape((size, size))
        B = self.B.reshape((size, self.ndofs*self.ndofs))
        #F = self.F.reshape(size)

        # Get only independent equations (otherwise SINGULAR MATRIX!)
        B = B[:, ldofs]

        # Stack Lagrange multipliers part
        lsize = size + 3
        LKg = np.zeros((lsize, lsize))
        LKg[:size, :size] = K
        LKg[size:, :-3] = B.T  # bottom
        LKg[:size, -3:] = B  # right side

        f = np.zeros(size + 3)
#        EPS = array([[-0.01,  0.015],
#                    [ 0.015, 0.1]])/50. # arbitrary deformation

        EPSr = EPS.reshape(2*2)[ldofs]
        f[-3:] = EPSr * self.m.vol

        # Solve
        ug = solve(LKg, f)
        self.U[:] = ug[:-3].reshape((self.m.ncoors, self.ndofs))
        lmbd = ug[-3:]
        SIGMA = -np.array([[lmbd[0], lmbd[1]/2.], [lmbd[1]/2., lmbd[2]]])
        # Lagrange multipliers calculated - THEY ARE AVERAGED STRESSES - SIGMA!

        iKg = np.linalg.inv(K)  # SLOW!!!!!
        Bg = self.B.reshape((size, self.ndofs*self.ndofs))  # !!!
        vol = self.m.vol
        iCij = np.einsum('ai, ij, jb -> ab', Bg.T, iKg, Bg)/vol
        iCij2 = np.delete(iCij, 2, 0)
        iCij2 = np.delete(iCij2, 2, 1)
        Cij2 = np.linalg.inv(iCij2)
        #print np.einsum('ij, j -> i', Cij2, [EPS[0,0], EPS[0,1], EPS[1,1]])
        Cij2[1] /= 2
        Cij2[:, 1] /= 2
        #Cij2[1,1] *=2
        Cij = np.insert(Cij2, 2, Cij2[1], axis=0)
        Cij = np.insert(Cij, 2, Cij[:, 1], axis=1)
        #print np.einsum('ij, j -> i', Cij, EPS.reshape(4))
        nd = self.ndofs
        C = Cij.reshape((nd, nd, nd, nd))
        return SIGMA, C

    def homogenize_darcy_flow(self, DP=[0., 0., 0.], pref=0.,
                              outer_boundary=[],
                              inner_boundary=[]):
        size = self.m.ncoors*self.ndofs
        ndime = self.m.ndime

        # First apply reference presure at some boundary point
        # This modifies K and F so have to be here!
        self.fix_dofs(self.m.boundary.nodes()[0], values=pref)

        # Prepare K and B
        K = np.einsum('MNij -> MiNj', self.K).reshape((size, size))
        B = np.zeros((size, ndime))
        # Integrating over domain
        vol = 0.
        for e in self.m.elems():
            ib = np.einsum('gnk, g -> nk', e.cshpd, e.gvol)
            B[np.ix_(e.con, range(ndime))] += ib
            vol += e.gvol

        # Integrating only on boundary.
        # WARNING: this gives wrong results if the boundary element is
        #          a part of hole, then it seems normal
        #          should be taken with "-" sign
#        if outer_boundary == []:
#            outer_boundary = ['__all__']
#        for bmrk in outer_boundary:
#            for e in self.m.belems[bmrk]:
#                ib = np.einsum('nk, gk, g -> nk',
#                               e.norm(), e.gshp, e.gweights)
#                B[np.ix_(e.con, range(ndime))] += ib
#        for bmrk in inner_boundary:
#            for e in self.m.belems[bmrk]:
#                ib = np.einsum('nk, gk, g -> nk',
#                               -e.norm(), e.gshp, e.gweights)
#                B[np.ix_(e.con, range(ndime))] += ib

        # Stack Lagrange multipliers part
        lsize = size + ndime
        LKg = np.zeros((lsize, lsize))
        LKg[:size, :size] = K
        LKg[size:, :-ndime] = B.T  # bottom
        LKg[:size, -ndime:] = B  # right side

        # RHS - apply macro pressure gradient
        f = np.zeros(size + ndime)
        f[:-ndime] = self.F.flatten()
        f[-ndime:] = np.array(DP) * vol  # self.m.vol

#       Solve
        sol = solve(LKg, f)
        self.U[:] = sol[:-ndime].reshape((self.m.ncoors, self.ndofs))
        Q = sol[-ndime:]  # macro velocity

#       Calculate effective permeability
        iK = np.linalg.inv(K)
        # vol = self.m.vol
        iKAPPA = np.einsum('ai, ij, jb -> ab', B.T, iK, B)/vol
        KAPPA = np.linalg.inv(iKAPPA)

##       Testing
#        m = self.m
#        pressures = self.U.T[0]
#        ivelocities = np.zeros(m.ndime)
#        idpressures = np.zeros(m.ndime)
#        for e in m.elems_all:
#            pe = pressures[e.con]
#            dpe = np.einsum('n, gnj -> gj', pe.flatten(), e.cshpd)
#            idpe = np.einsum('gj, g -> j', dpe, e.gvol)
#            ivi = np.einsum('ij, j -> i', e.mat.kappa(e.ndime), -idpe)
#            idpressures += idpe
#            ivelocities += ivi
#        iDP = idpressures/m.vol
#        iQ = ivelocities/m.vol
#        np.testing.assert_almost_equal(iDP, DP)
#        np.testing.assert_almost_equal(iQ, Q)
#        np.testing.assert_almost_equal(-np.dot(KAPPA, DP), Q)

        return Q, KAPPA
