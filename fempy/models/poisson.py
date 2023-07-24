# -*- coding: utf-8 -*-
"""
Created on Wed May 18 12:07:58 2016

@author: mwojc
"""
from fempy.models.model import Model
from fempy.fields.nfields import nScalar
from fempy.fields.gfields import gScalar, gTensor
from fempy.fields.operators import dot, grad, operator, onboundary, nabla
from fempy.fields.operators import qform, lform, ongauss
from fempy.backends import np


class Poisson(Model):
    """
    Solves Poisson equation

        (aij*p,j),i = h

    in 2D or 3D domain, where aij*p,j = qi.

    Possible boundary conditons:
        p[bcs] = value
        qi*ni  = qext
        qi*ni  = alpha*(p-pext)

    If h=0 (defalut) this is Laplace equation
    """

    def init(self, **kwargs):
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.p = nScalar(d)             # unknown function
        self.bcs = nScalar(d, False)    # Dirichlet boundary conditions mask
        self.bcseq = None               # linear constraints
        self.f = nScalar(d)             # explicit, integrated rhs part
        # on domain integration points
        self.aij = gTensor(d)           # parameter tensor
        self.h = gScalar(d)             # source term
        # on boundary
        self.qext = gScalar(b)          # explicit flux at boundary (if not 0)
        self.pext = gScalar(b)          # function p outside boundary
        self.alpha = gScalar(b)         # boundary transfer coefficient

        # p is lhs
        self.lhs = self.p

    def set_aij(self, a, egroups=None):
        if isinstance(a, (int, float)):
            a = np.eye(self.domain.ndime)*a
        if egroups is None:
            egroups = slice(None, None, None)
        self.aij[egroups] = a

    @property
    def rhs(self):
        p = self.p
        pb = onboundary(p)
        # Assemble sources
        qs = lform(self.h, operator(p))
        # Assemble convective heat transfer on boundary
        transfer = dot(self.alpha, self.pext)
        qt = lform(transfer, operator(pb))
        return lform(self.qext) + qs + qt + self.f

    @property
    def lop(self):
        L1 = lform(self.qi, nabla(self.p))
        L2 = lform(dot(self.alpha, ongauss(onboundary(self.p))))
        return L1 + L2

    @property
    def jac(self):
        K1 = qform(self.aij, nabla(self.p))
        K2 = qform(self.alpha, operator(onboundary(self.p)))
        return K1 + K2

    @property
    def pj(self):
        return grad(self.p)

    @property
    def qi(self):
        return dot(self.aij, self.pj)


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
