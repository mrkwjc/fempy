# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.rve.elastic.rve import RVE


class Uniform(RVE):
    def lhs_update(self):
        self.u[self.outer] = self.U[self.outer]

    def bcs_update(self):
        self.bcs[self.outer] = True


if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangles
    d = Rectangles(elsize=0.05, hole=True).gmsh.domain(order=2)
    m = Uniform(d)
    m.ev(20000, 0.3)
    m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
    m.solve()
    m.preview('u')
