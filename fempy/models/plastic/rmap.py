# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.fields.fields import Field
from fempy.fields.algebra import dot, tensordot
from fempy.backends import np


class ReturnMapping:
    def __init__(self, F, G, tol=1e-7):
        self.F = F
        self.G = G
        self.tol = tol
        self.ai = None  # all plastic points
        self.i = None   # last plastic points

    def sigma_ep(self, psigma, dsigma, cijkl):
        # we should operate on 3D tensors
        tsigma = psigma + dsigma   # trial stress
        pf = self.F.f(psigma)       # previous f
        f = self.F.f(tsigma)        # trial f
        i = f > self.tol
        self.i = i
        self.ai = i if self.ai is None else self.ai + i
        depsp = np.zeros_like(dsigma)  # plastic strain rate
        # Start return algorithm, described in Brannon, 2001 [p. 22]
        # This needs well behaved F and G, for example algorithm fails
        # for simplest pressure dependent criteria when apex is involved
        n = 0
        while i.any():
            n += 1
            eta = Field(1./(1-pf[i]/f[i]), 1)
            isigma = eta*psigma[i] + (1-eta)*tsigma[i]  # intermediate stress
            B = self.F.df(isigma)
            M = self.G.df(isigma)
            C = cijkl[i]
            A = tensordot(C, M)
            gamma = tensordot(B, dsigma[i])/tensordot(A, B)
            depsp[i] += eta*dot(gamma, M)
            # record trials as previous values
            psigma = tsigma.copy()
            pf = f.copy()
            # compute new trial values
            dsigma[i] = -eta*dot(gamma, A)
            tsigma[i] += dsigma[i]
            f = self.F.f(tsigma)
            i = f >= 1e-7
        return tsigma, depsp, n

    def cijkl_ep(self, psigma, cijkl):
        # sigma_ep must be called first otherwise cijkl is simply returned
        i = self.i
        if i is not None and i.any():
            cijkl = cijkl.copy()   # remove this copy!
            B = self.F.df(psigma[i])
            M = self.G.df(psigma[i])
            C = Field(cijkl[i], 1)
            A = tensordot(C, M)
            # cijkl_yield = tensordot(tensordot(A, B, 0), C)
            # cijkl_yield = C - dot(cijkl_yield, 1./tensordot(A, B))
            cijkl_yield = np.einsum('...ij,...kl,...klmn->...ijmn', A, B, C)
            cijkl_yield = C - cijkl_yield/tensordot(A, B)
            cijkl[i] = cijkl_yield
        return cijkl

# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
