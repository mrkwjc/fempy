# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.rve.elastic.rve import RVE
from fempy.backends import  np


class MKBC(RVE):
    def bcs_update(self):
        self.bcs['x0'] = True
        self.bcs['x1', 1] = True

    @property
    def jaclm(self):
        B0 = self.B.reshape(-1, 4)
        B0 = B0.T[[0, 1, 3]]
        B0[1] = B0[1]*2
        return B0

    @property
    def rhslm(self):
        rhs0 = self.EPS.ravel()[[0, 1, 3]] * self.VOL
        rhs0[1] = rhs0[1]*2
        return rhs0

    @property
    def CIJKL(self):
        K = self.solver.Mlm * self.VOL_outer**2 / self.VOL  # 3x3 matrix
        CIJKL = np.array([K[0, 0], K[0, 1], K[0, 1], K[0, 2],
                          K[1, 0], K[1, 1], K[1, 1], K[1, 2],
                          K[1, 0], K[1, 1], K[1, 1], K[1, 2],
                          K[2, 0], K[2, 1], K[2, 1], K[2, 2]])
        return CIJKL.reshape((2, 2, 2, 2))

    @property
    def SIGMA(self):
        lmbd = -self.lhslm * self.VOL_outer / self.VOL
        SIGMA = np.array([[lmbd[0], lmbd[1]],
                          [lmbd[1], lmbd[2]]])
        return SIGMA

    def remove_rigid_rotation(self, **opts):
        from fempy.fields.algebra import dot
        m = self
        m.u[:] = m.u + dot(m.domain.coors-m.x0, m.ROT)  # remove rigid rotation

    def solve(self, **kwargs):
        RVE.solve(self, **kwargs)
        self.remove_rigid_rotation()
        return self.u.copy()


if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangles
    d = Rectangles(elsize=0.05, hole=True).gmsh.domain(order=2)
    m = MKBC(d)
    m.ev(20000, 0.3)
    m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
    m.solve()  # verbose=True)
    m.preview('u')
