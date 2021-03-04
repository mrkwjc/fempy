# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.rve.elastic.rve import RVE
from fempy.rve.elastic.uniform import Uniform
from fempy.rve.elastic.mkbc import MKBC


class Dual(RVE):
    def init(self, alpha=0.5):
        self.alpha = alpha
        RVE.init(self)  # calls setup where uniform and mkbc should be set
        self.uniform = Uniform(self.domain)
        self.mkbc = MKBC(self.domain)
        self.uniform.cijkl3D = self.cijkl3D
        self.mkbc.cijkl3D = self.cijkl3D
        self.uniform.EPS = self.EPS
        self.mkbc.EPS = self.EPS
        self.theta = 0.

#    @property
#    def utilde(self):
#        return self.mkbc.u - self.uniform.u
#
#    @property
#    def rtilde(self):
#        return self.uniform.lop - self.mkbc.lop
#
#    @property
#    def SIGMA(self):
#        return self.uniform.SIGMA*(1-self.alpha) + self.mkbc.SIGMA*self.alpha
#
#    @property
#    def CIJKL(self):
#        return self.uniform.CIJKL*(1-self.alpha) + self.mkbc.CIJKL*self.alpha
#
#    def solve(self, **kwargs):
#        self.uniform.solve(**kwargs)
#        self.mkbc.solve(**kwargs)
#        self.u[:] = self.uniform.u + self.utilde * self.alpha

#     THE BELOW IS GENERAL, NOT ONLY ELASTIC, SOLUTION IS SEARCHED AGAIN
    @property
    def utilde(self):
        return self.mkbc.u - self.uniform.u

    @property
    def rtilde(self):
        return self.uniform.lop - self.mkbc.lop

    @property
    def du(self):
        import numpy as np
        out = self.outer
#         SIGMA = self.uniform.SIGMA - self.mkbc.SIGMA
#         SIGMA = SIGMA/np.linalg.norm(SIGMA)
        c = np.cos(self.theta); s = np.sin(self.theta)
        SIGMA = [[c, -s], [s, c]]
        return np.einsum('ij,nj->ni', SIGMA, self.utilde[out]) *self.alpha
        #return -self.utilde[out]*self.alpha
        #r = np.abs(self.rtilde[out])
        #r /= r.max()*self.alpha
       #return r*m.utilde[out]

    def lhs_update(self):
        out = self.outer
        self.u[out] = self.uniform.u[out] + self.du #self.utilde[out] * self.alpha

    def bcs_update(self):
        self.bcs[self.outer] = True

    def solve(self, **kwargs):
        self.uniform.solve(**kwargs)
        self.mkbc.solve(**kwargs)
        RVE.solve(self, **kwargs)
        return self.u.copy()


if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangles
    d = Rectangles(elsize=0.05, hole=True).gmsh.domain(order=2)
    m = Dual(d, alpha=0.5)
    m.ev(20000, 0.3)
    m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
    m.solve()
    m.preview(('u', 'utilde'))
