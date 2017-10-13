# -*- coding: utf-8 -*-
"""
Created on Wed May 18 12:07:58 2016

@author: mwojc
"""
from fempy.models.models import Model
from fempy.fields.nfields import nScalar
from fempy.fields.gfields import gScalar, gTensor
from fempy.fields.operators import dot, grad, operator, onboundary, nabla
from fempy.fields.operators import qform, lform, integrate, ongauss
# import numpy as np


class Heat(Model):
    def init(self, **kwargs):
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.T = nScalar(d)           # temperature
        self.bcs = nScalar(d, False)  # Dirichlet boundary conditions mask
        # on domain integration points
        self.kij = gTensor(d)         # heat conductivity
        self.cp = gScalar(d)          # heat capacity at constant pressure
        self.rho = gScalar(d)         # material density
        self.h = gScalar(d)           # heat source
        # on boundary
        self.q = gScalar(b)           # right hand side explicit flux
        self.Text = gScalar(b)        # external temperature on boundary
        self.alpha = gScalar(b)       # heat transfer coefficient
        self.beta = 5.67036713131e-8  # W/(m**2 * K**4) - Stefan-Boltzmann
        self.epsilon = gScalar(b)     # surface emissivity
        self.gamma = gScalar(b)       # linearized radiation coefficient

        # temperature is our unknown, the rest we define as properties
        self.lhs = self.T

    def gamma_(self):
        Tb = ongauss(onboundary(self.T))
        Te = self.Text
        b = self.beta
        e = self.epsilon
        self.gamma[:] = (Tb**3 + Te*(Tb**2) + (Te**2)*Tb + Te**3) * b * e

    @property
    def rhs(self):
        T = self.T
        Tb = onboundary(T)
        # Assemble sources
        source = dot(self.rho, self.h)
        qs = -lform(source, operator(T))
        # Assemble convective heat transfer on boundary
        transfer = dot(-self.alpha, self.Text)  # ongauss(Tb) - self.Text)
        qt = -lform(transfer, operator(Tb))
        # Assemble radiation at boundary
        radiation = dot(-self.gamma, self.Text)
        qr = -lform(radiation, operator(Tb))
        return -lform(self.q) + qs + qt + qr

    @property
    def jac(self):
        K1 = qform(self.kij, nabla(self.T))  # the same trial and test
        K2 = qform(self.alpha, operator(onboundary(self.T)))
        K3 = qform(self.gamma, operator(onboundary(self.T)))
        return K1 + K2 + K3

    @property
    def gradT(self):
        return grad(self.T)

    @property
    def Q(self):
        return -dot(self.kij, self.gradT)

    @property
    def lop(self):
        L1 = -integrate(self.Q)
        L2 = lform(dot(self.alpha, ongauss(onboundary(self.T))))
        L3 = lform(dot(self.gamma, ongauss(onboundary(self.T))))
        return L1 + L2 + L3

#    def kij_from_scalar(self, k, egroups=None):
#        """
#        Set kij diagonal with isotropic scalar conductivity value
#        """
#        k = np.array(k).reshape(-1, 1)
#        for i in range(self.domain.ndime):
#            if egroups is None:
#                self.kij[..., i, i] = k
#            else:
#                self.kij[egroups, ..., i, i] = k


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')

