# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.models.elastic import PlaneStrain
from fempy.rve.elastic.rve import SVE as RVE
from fempy.rve.elastic.tangent import tangent_cijkl
from fempy.fields.algebra import dot, tensordot
import numpy as np


class Periodic(PlaneStrain, RVE):
    def setup_model(self):
        d = self.domain
        left = d.ngroups.ngroup('__left__', sortby='y').tolist()
        right = d.ngroups.ngroup('__right__', sortby='y').tolist()
        bottom = d.ngroups.ngroup('__bottom__', sortby='x').tolist()
        top = d.ngroups.ngroup('__top__', sortby='x').tolist()
        x = self.domain.coors
        assert np.allclose(x[left, 1], x[right, 1])
        assert np.allclose(x[top, 0], x[bottom, 0])
        self.periodic = left+bottom, right+top
        self.EPS = np.zeros((2, 2))

    @property
    def U(self):
        x = self.domain.coors - self.domain.XC
        U = dot(self.EPS, x)
        return U

    @property
    def SIGMA(self):
        SIGMA = np.einsum('egij,eg->ij', self.sigma, self.domain.gvol)/self.VOL
        return SIGMA

    @property
    def CIJKL(self):
        return tangent_cijkl(self)

    def periodic_update(self):
        # set periodicity constraints
        master, slave = self.periodic
        U = self.U
        dU = U[slave] - U[master]
        self.bcseq = [[master, slave, [-1., 1., dU]]]
        # set Dirichlet bcs at two master points
        # fixed = master[[0, -1]]  ##self.domain.ngroups['left*bottom + left*top']
        # fixed = 'left*bottom + left*top + bottom_left*bottom_right + top_left*top_right + right*bottom + right*top'
        # self.bcs[fixed] = True
        # self.lhs[fixed] = U[fixed]
        self.bcs['__left__*__bottom__'] = True
#        self.lhs['left*bottom'] = U['left*bottom']
#        self.bcs['left*top', 0] = True
#        self.lhs['left*top', 0] = U['left*top', 0]


if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangles
    g = Rectangles([23, 20, 14], [33, 30, 24], elsize=0.5,
                   periodic=True, lb=(0,0))
    d = g.gmsh.domain(order=2)
    m = Periodic(d)
    m.ev(5., 0.35, 'D0')
    m.ev(205., 0.3, 'D1')
    m.ev(128., 0.3, 'D2')
    m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
    m.solve()
    m.preview()
