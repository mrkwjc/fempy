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
        self.B = np.zeros((m.ncoors, ndofs, ndofs, ndofs)) #??????
        self.LARGE = 10e30 #np.nan_to_num(np.inf)

    def update_K(self, k, con):
        self.K[np.ix_(con, con)] += k
        
    def update_F(self, f, con):
        self.F[con] += f
        
    def integrate_F(self, belems, val):
        if isinstance(belems, str):
            belems = self.m.belems[belems]
            for be in belems:
                iforce = be.inorm() * val # integrate pressures to nodes
                self.F[be.con] += iforce    # assemble pressures
        
    def solve(self):
        size = self.m.ncoors*self.ndofs
        K = np.einsum('MNij -> MiNj', self.K).reshape((size, size))
        F = self.F.reshape(size)
        U = solve(K, F)
        self.U[:] = U.reshape((self.m.ncoors, self.ndofs))
        return self.U

    def fix_dofs(self, nodes, dofs=None, values=None, stiffness=None):
        if isinstance(nodes, str):
            nodes = self.m.bnodes[nodes]
        if not isinstance(nodes, list):
            nodes = [nodes]
        if dofs is None:
            dofs = range(self.ndofs)
        if not isinstance(dofs, list):
            dofs = [dofs]
        if values is None:
            values = [0.]*len(dofs)
        if not isinstance(values, list):
            values = [values]
        if stiffness is None:
            stiffness = [self.LARGE]*len(dofs)
        if not isinstance(stiffness, list):
            stiffness = [stiffness]

        for nod in nodes:
            for dof, val, stiff in zip(dofs, values, stiffness):
                self.K[nod, nod, dof, dof] = stiff
                self.F[nod, dof] = val*stiff

    def update_B(self, ib, con):
        self.B[np.ix_(con, range(self.ndofs))] += ib

    def homogenize(self, EPS=None, ldofs=[0, 1, 3]):
        size = self.m.ncoors*self.ndofs
        K = np.einsum('MNij -> MiNj', self.K).reshape((size, size))
        B = self.B.reshape((size, self.ndofs*self.ndofs))
        F = self.F.reshape(size)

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

        iKg = np.linalg.inv(K)  #SLOW!!!!!
        Bg = self.B.reshape((size, self.ndofs*self.ndofs))  #!!!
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
        