# -*- coding: utf-8 -*-
"""
Created on Thu Sep 19 14:27:46 2013

@author: mwojc
"""
import numpy as np

class LinearElastic(object):
    def __init__(self, E=1.0, v=0.):
        self.E = float(E)
        self.v = float(v)

    @property
    def lam(self):
        E = self.E
        v = self.v
        return (E*v)/((1.+v)*(1.-2.*v))

    @property
    def mu(self):
        E = self.E
        v = self.v
        return E/(2*(1.+v))

    def c(self, ndime=2):
        c = np.zeros((ndime,)*4)
        lam = self.lam
        mu = self.mu
        for i in xrange(ndime):
            for j in xrange(ndime):
                c[i, i, j, j] += lam
                c[j, i, j, i] += mu
                c[j, i, i, j] += mu
        return c

    def b(self, e):
        b = np.zeros((e.ngauss, e.nnode, e.ndime, e.ndime, e.ndime))
        for i in xrange(e.ndime):
            for j in xrange(e.ndime):
                if i == j:
                    b[:, :, i, i, j] = e.cshpd[:, :, i]
                else:
                    b[:, :, i, i, j] = 0.5*e.cshpd[:, :, j]
                    b[:, :, j, i, j] = 0.5*e.cshpd[:, :, i]
        return b
        
    def ib(self, e):
        b = self.b(e)  # calculated again! TODO: optimize!
        ib = np.einsum('gnkij, g -> nkij', b, e.gvol)
        return ib
    
    def ke(self, e, ue=None):
        """
        Calculates small strain tensor operator and creates element stiffness
        matrix.
        """
        # small strain tensor operator
        b = self.b(e)
        # stiffness matrix for Gauss points
        c = self.c(e.ndime)
        k = np.einsum('gmaij, ijkl, gnbkl -> gmnab', b, c, b)
        ik = np.einsum('gmnab, g -> mnab', k, e.gvol)  # integrated
        return ik
        
    def epsilon(self, e, ue):
        uij = np.einsum('ni, gnj -> gij', ue, e.cshpd)
        uji = np.einsum('nj, gni -> gij', ue, e.cshpd)
        eps = 0.5*(uij + uji)
        return eps

    def sigma(self, e, ue):
        eps = self.epsilon(e, ue)
        c = self.c(e.ndime)        
        sig = np.einsum('ijkl, gkl -> gij', c, eps)
        return sig

#class Assembler(object):
#    def __init__(self, nnode, ndof, lagrange=0, sym=False):
#        """
#        Creates global matrix and rhs vector and provides methods
#        to update them.
#        
#        Each node can have different number of DOFs.
#        """        
#        self.nnode = nnode
#        if isinstance(ndof, int):
#            ndof = np.array([ndof]*nnode)  # Create list of ndofs
#        self.ndof = ndof
#        self.size = ndof.sum() + lagrange
#        self.A = np.array((self.size, self.size))
#        self.b = np.array(self.size)
#
#    def update(self, conec, k):
#        pass
#
#    def update_lagrange(self, conec, lk):
#        pass
#    
#    def update_rhs(self, conec, rhs):
#        pass
#    
#    def update_rhs_lagrange(self, conec, lrhs)
#
#    def clean(self):
#        pass
#
#    def 