# -*- coding: utf-8 -*-
"""
Created on Sun Oct 27 12:05:21 2013

@author: mwojc
"""

import numpy as np
from igakit.nurbs import NURBS
from igakit.igalib import iga as _iga


class PATCH(NURBS):
    def __init__(self, knots, control=None, fields=None, weights=None,
                 qorder=None):

        if isinstance(knots, NURBS):
            self._array = knots._array.copy()
            self._knots = tuple(k.copy() for k in knots.knots)
        else:
            NURBS.__init__(self, knots, control=None,
                           fields=None, weights=None)

        self.quadrature(qorder=qorder)

    def quadrature(self, qorder=None):
        # m,n,o  - element indices
        # p,q,r  - quadrature points indices
        # s,t,u  - points per element
        # i,j,k  - dimensions
        if qorder is None:
            qorder = self.degree
        # 2D case
        nelx, nely = map(len, self.spans())
        px, py = self.degree
        Ux, Uy = self.knots
        nx, ny = self.shape
        dim = self.dim
        weights = self.weights
        points = self.points[..., :2]  # Bi - controls divided by weights (2D)
        nqpx, nqpy = qorder
        Ox, Jx, Wx, X, Nx = _iga.BasisData(px, Ux, d=1, q=nqpx)  # d=1, v and d
        Oy, Jy, Wy, Y, Ny = _iga.BasisData(py, Uy, d=1, q=nqpy)

        # basis functions and derivatives - parametric space
        N0 = np.einsum('mpsd, nqtd -> mnpqst', Nx[..., :1], Ny[..., :1])
        N1 = np.zeros(N0.shape + (2,))
        N1[..., 0] = np.einsum('mpsd, nqtd -> mnpqst', Nx[..., 1:], Ny[..., :1])
        N1[..., 1] = np.einsum('mpsd, nqtd -> mnpqst', Nx[..., :1], Ny[..., 1:])

        # get element info (w, Bi, Jxy)
        elems = [(i, j) for i in range(nelx) for j in range(nely)]
        w = np.zeros((nelx, nely, px+1, py+1))  # weights
        Bi = np.zeros((nelx, nely, px+1, py+1, 2))  # element points (2D)
        Wxy = np.einsum('p, q -> pq', Wx, Wy)
        qweights = np.zeros((nelx, nely, nqpx, nqpy))
        eidx = {}
        for ex, ey in elems:
            ox = Ox[ex]
            oy = Oy[ey]
            conx = np.arange(ox, ox+px+1)
            cony = np.arange(oy, oy+py+1)
            eidx[(ex,ey)] = np.ix_(conx, cony, conx, cony)
            ix, iy = np.ix_(conx, cony)
            w[ex, ey] = weights[ix, iy]
            Bi[ex, ey] = points[ix, iy]
            jxy = Jx[ex]*Jy[ey]
            qweights[ex, ey] = Wxy * jxy

        # basis functions and derivatives - physical space
        # rationalize (only if w.any() != 1. ???)
        # shp
        R0 = np.einsum('mnpqst, mnst -> mnpqst', N0, w)
        W0 = np.einsum('mnpqst -> mnpq', R0)
        R0 = np.einsum('mnpqst, mnpq -> mnpqst', R0, 1./W0)
        # shpd
        R1 = np.einsum('mnpqsti, mnst -> mnpqsti', N1, w)
        W1 = np.einsum('mnpqsti -> mnpqi', R1)
        R0xW1 = np.einsum('mnpqst, mnpqi -> mnpqsti', R0, W1)
        R1 = np.einsum('mnpqsti, mnpq -> mnpqsti', R1-R0xW1, 1./W0)

        # jacobian, inverse, volumes
        jac = np.einsum('mnpqsti, mnstj -> mnpqij', R1, Bi)
        jac.shape = (nelx*nely*nqpx*nqpy, 2, 2)  # 2D
        ijac = np.array(map(np.linalg.inv, jac))  ### SLOW!
        detj = np.array(map(np.linalg.det, jac))  ### SLOW!
        ijac.shape = (nelx, nely, nqpx, nqpy, 2, 2)
        detj.shape = (nelx, nely, nqpx, nqpy)
        qvol = detj * qweights
        evol = np.einsum('mnpq -> mn', qvol)
        vol = qvol.sum()

        # coordinates of integration points
        cshp = np.einsum('mnpqst, mnstj -> mnpqj', R0, Bi)
        # cartesian derivatives
        cshpd = np.einsum('mnpqij, mnpqsti -> mnpqstj', ijac, R1)

        self.qorder = qorder
        self.qweights = qweights
        self.eidx = eidx
        self.shp = R0
        self.shpd = R1
        self.jac = jac
        self.ijac = ijac
        self.detj = detj
        self.qvol = qvol
        self.evol = evol
        self.vol = vol
        self.cshp = cshp
        self.cshpd = cshpd

        # Small strain tensor
        b = np.zeros(cshpd.shape + (dim, dim))
        uij = 0.5 * cshpd
        for i in range(dim):
            b[..., i, i, :] += uij
            b[..., i, :, i] += uij
        self.b = b

        return vol



if __name__ == '__main__':
    from fempy.iga.shapes import rectangle_with_hole
    nrb = rectangle_with_hole()
    #nrb.refine(0, [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
    #nrb.refine(1, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])
    patch = PATCH(nrb)
