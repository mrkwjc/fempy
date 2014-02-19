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

    def c(self, ndime=3):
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
        s = e.shp
        b = np.zeros((s.ngauss, s.nnode, s.ndime, s.ndime, s.ndime))
#        for i in xrange(e.ndime):
#            for j in xrange(e.ndime):
#                if i == j:
#                    b[:, :, i, i, j] = e.cshpd[:, :, i]
#                else:
#                    b[:, :, i, i, j] = 0.5*e.cshpd[:, :, j]
#                    b[:, :, j, i, j] = 0.5*e.cshpd[:, :, i]
        for i in xrange(s.ndime):
            b[..., i, i, :] += 0.5*e.cshpd
            b[..., i, :, i] += 0.5*e.cshpd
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
        c = self.c(e.shp.ndime)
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
        c = self.c(e.shp.ndime)
        sig = np.einsum('ijkl, gkl -> gij', c, eps)
        return sig


class DarcyFlow(object):
    def __init__(self, k=None, mi=1.5680e-3, rho=999.972, g=9.80665,
                 kappa=None):
        # mi and rho are given for water for temperature +4 Celsius
        # mi - dynamic viscosity [kg/(m*s)]
        # rho - density [kg/m3]
        # g - gravity acceleration [m/s2]
        if (k is None and kappa is None) or \
           (k is not None and kappa is not None):
            raise ValueError("Hydraulic conductivity k [m/s] OR \
                              permeablility kappa [m2] have to be given.")

        if k is not None:
            kappa = (np.array(k)*mi)/(rho*g)

        kappa = np.array(kappa)
        shp = kappa.shape
        if shp not in [(), (2, ), (3, ), (2, 2), (3, 3)]:
            raise ValueError("Wrong permeability shape: %s" % k)
        self.__kappa = kappa

    def kappa(self, ndime=3):
        shp = self.__kappa.shape
        lshp = len(shp)
        if lshp == 0:
            return np.eye(ndime)*self.__kappa
        elif lshp == 1:
            if shp[0] == ndime:
                kappa = np.zeros((ndime, ndime))
                idx = range(ndime)
                kappa[idx, idx] = self.__kappa # set diagonal
            else:
                raise ValueError("Dimension mismatch.")
        else:
            if shp[0] == ndime:
                kappa = self.__kappa
            else:
                raise ValueError("Dimension mismatch.")
        return kappa

    def ke(self, e, ue=None):
        """
        Calculates operator for Darcy flow
        """
        b = e.cshpd
        c = self.kappa(e.shp.ndime)
        k = np.einsum('gmi, ij, gnj -> gmn', b, c, b)
        ik = np.einsum('gmn, g -> mn', k, e.gvol)  # integrated
        return ik

    def pressure_gradients(self, e, pe=None, integrate=False):
        """
        Calculates pressure gradients
        """
        dpe = np.einsum('n, gni -> gi', pe.flatten(), e.cshpd)
        if integrate:
            dpe = np.einsum('gi, g -> i', dpe, e.gvol)
        return dpe
    
    def velocities(self, e, pe=None):
        """
        Calculates operator for Darcy flow
        """
        c = self.kappa(e.shp.ndime)
        dpe = np.einsum('n, gni -> gi', pe.flatten(), e.cshpd)
        vi = np.einsum('gi, ij -> gj', -dpe, c)
        return vi


if __name__=="__main__":
    d = DarcyFlow(k=0.01)
    d = DarcyFlow(k=[0.01, 0.02])
    d = DarcyFlow(k=[0.01, 0.02, 0.03])
    d = DarcyFlow(k=[[0.01, 0.02], [0.02, 0.03]])
    d = DarcyFlow(k=[[0.1, 0.2, 0.3], [0.2, 0.4, 0.5], [0.3, 0.5, 0.6]])
    d = DarcyFlow(kappa=0.01)
    d = DarcyFlow(kappa=[0.01, 0.02])
    d = DarcyFlow(kappa=[0.01, 0.02, 0.03])
    d = DarcyFlow(kappa=[[0.01, 0.02], [0.02, 0.03]])
    d = DarcyFlow(kappa=[[0.1, 0.2, 0.3], [0.2, 0.4, 0.5], [0.3, 0.5, 0.6]])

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