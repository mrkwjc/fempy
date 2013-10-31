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

        self.quadrature(qorder = qorder)

    def quadrature(self, qorder=None):
        if qorder is None:
            qorder = self.degree
        # 2D case
        nelx, nely = map(len, self.spans())
        px, py = self.degree
        Ux, Uy = self.knots
        nx, ny = self.shape
        # dim = self.dim
        weights = self.weights
        points = self.points[..., :2]  # Bi - controls divided by weights (2D)
        nqpx, nqpy = qorder
        Ox, Jx, Wx, X, Nx = _iga.BasisData(px, Ux, d=1, q=nqpx)  # d=1, v and d
        Oy, Jy, Wy, Y, Ny = _iga.BasisData(py, Uy, d=1, q=nqpy)

        # basis functions and derivatives - parametric space
        N0 = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., :1], Ny[..., :1])
        N1 = np.zeros(N0.shape + (2,))
        N1[..., 0] = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., 1:], Ny[..., :1])
        N1[..., 1] = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., :1], Ny[..., 1:])

        # get element info (w, Bi, Jxy)
        elems = [(i, j) for i in range(nelx) for j in range(nely)]
        w = np.zeros((nelx, nely, px+1, py+1))  # weights
        Bi = np.zeros((nelx, nely, px+1, py+1, 2))  # element points (2D)
        Wxy = np.einsum('q, Q -> qQ', Wx, Wy)
        qweights = np.zeros((nelx, nely, nqpx, nqpy))
        for ex, ey in elems:
            ox = Ox[ex]
            oy = Oy[ey]
            conx = np.arange(ox, ox+px+1)
            cony = np.arange(oy, oy+py+1)
            ix, iy = np.ix_(conx, cony)
            w[ex, ey] = weights[ix, iy]
            Bi[ex, ey] = points[ix, iy]
            jxy = Jx[ex]*Jy[ey]
            qweights[ex, ey] = Wxy * jxy

        # basis functions and derivatives - physical space
        # rationalize
        # shp
        R0 = np.einsum('rRqQpP, rRpP -> rRqQpP', N0, w)
        W0 = np.einsum('rRqQpP -> rRqQ', R0)
        R0 = np.einsum('rRqQpP, rRqQ -> rRqQpP', R0, 1./W0)
        # dshp
        R1 = np.einsum('rRqQpPi, rRpP -> rRqQpPi', N1, w)
        W1 = np.einsum('rRqQpPi -> rRqQi', R1)
        R0xW1 = np.einsum('rRqQpP, rRqQi -> rRqQpPi', R0, W1)
        R1 = np.einsum('rRqQpPi, rRqQ -> rRqQpPi', R1-R0xW1, 1./W0)

        # jacobian, inverse, volumes
        jac = np.einsum('rRqQpPi, rRpPj -> rRqQij', R1, Bi)
        jac.shape = (nelx*nely*nqpx*nqpy, 2, 2)  # 2D
        ijac = np.array(map(np.linalg.inv, jac))
        detj = np.array(map(np.linalg.det, jac))
        ijac.shape = (nelx, nely, nqpx, nqpy, 2, 2)
        detj.shape = (nelx, nely, nqpx, nqpy)
        qvol = detj * qweights
        evol = np.einsum('rRqQ -> rR', qvol)
        vol = qvol.sum()

        # coordinates of integration points
        cshp = np.einsum('rRqQpP, rRpPj -> rRqQj', R0, Bi)
        # cartesian derivatives
        cshpd = np.einsum('rRqQij, rRqQpPi -> rRqQpPj', ijac, R1)

        self.qorder = qorder
        self.qweights = qweights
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

        return vol, evol
                

    def basis2a(self, quadrature=(3, 3)):
        # 2D case
        nelx, nely = map(len, self.spans())
        px, py = self.degree
        Ux, Uy = self.knots
        nx, ny = self.shape
        dim = self.dim
        weights = self.weights
        points = self.points[..., :2] # Bi - controls divided by weights
        nqpx, nqpy = quadrature
        Ox, Jx, Wx, X, Nx = _iga.BasisData(px, Ux, d=1, q=nqpx)  # d=1, v and d
        Oy, Jy, Wy, Y, Ny = _iga.BasisData(py, Uy, d=1, q=nqpy)

        # basis functions and derivatives
        N0 = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., :1], Ny[..., :1])
        N1 = np.zeros(N0.shape + (2,))
        N1[..., 0] = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., 1:], Ny[..., :1])
        N1[..., 1] = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., :1], Ny[..., 1:])
        
        elems = [(i, j) for i in range(nelx) for j in range(nely)]
        qpoints = [(i, j) for i in range(nqpx) for j in range(nqpy)]
        qweights = [i*j for i in Wx for j in Wy]

        jacobian = np.zeros((nelx, nely, nqpx, nqpy, dim, dim))

        evol = []
        for ex, ey in elems:
            ox = Ox[ex]
            oy = Oy[ey]
            conx = np.arange(ox, ox+px+1)
            cony = np.arange(oy, oy+py+1)
            ix, iy = np.ix_(conx, cony)            
            w = weights[ix, iy]
            Bi = points[ix, iy]

            # Rationalize
            N0e = N0[ex, ey]
            R0 = np.einsum('qQpP, pP -> qQpP', N0e, w)
            W0 = np.einsum('qQpP -> qQ', R0)
            R0 = np.einsum('qQpP, qQ -> qQpP', R0, 1./W0)
            
            N1e = N1[ex, ey]
            R1 = np.einsum('qQpPi, pP -> qQpPi', N1e, w)
            W1 = np.einsum('qQpPi -> qQi', R1)
            R0xW1 = np.einsum('qQpP, qQi -> qQpPi', R0, W1)
            R1 = np.einsum('qQpPi, qQ -> qQpPi', R1-R0xW1, 1./W0)
            # Get jacobian
            ipoints = np.einsum('qQpP, pPj -> qQj', R0, Bi)
            jac = np.einsum('qQpPi, pPj -> qQij', R1, Bi) # N1[ex, ey]) #
            #jac2 = np.einsum('pPi, qQpPj -> qQij', pxy, N1[ex, ey])
            #ijac = np.zeros_like(jac)
            #ijac[qp] = np.linalg.inv(jac[qp])
            jacobian[ex, ey] = jac
            Jxy = Jx[ex]*Jy[ey]
            v = 0
#            if (ex, ey) == (0,0): 
#                print mpxy[...,0]
            for qp, qw in zip(qpoints, qweights):
                #ijac = np.linalg.inv(jac[qp])
                #jxy = np.linalg.det(ijac)
                detj = np.linalg.det(jac[qp])
                #print ex, ey, qp, detj
                v +=  detj * qw * Jxy
            evol.append(v)
        vol = sum(evol)
                
        return vol, evol
        
    def basis2b(self, quadrature=(3,3)):
        # 2D case
        nelx, nely = map(len, self.spans())
        px, py = self.degree
        Ux, Uy = self.knots
        nx, ny = self.shape
        dim = self.dim
        points = self.points[..., :2] # 2D
        weights = self.weights
        nqpx, nqpy = quadrature
        Ou, Ju, Wu, Xu, Nu = _iga.BasisData(px, Ux, d=1, q=nqpx)  # d=1, v and d
        Ov, Jv, Wv, Xv, Nv = _iga.BasisData(py, Uy, d=1, q=nqpy)
        
        srf = self
        W = srf.control[:,:,-1]
        outer = np.outer
        det = np.linalg.det
        evol = []
        for eu in range(len(Ou)):
            for ev in range(len(Ov)):

                Lu,Ru = Ou[eu],Ou[eu]+srf.degree[0]+1
                Lv,Rv = Ov[ev],Ov[ev]+srf.degree[1]+1
                Wl    = W[Lu:Ru,Lv:Rv]
                
                v = 0.
                for qu in range(len(Wu)):
                    for qv in range(len(Wv)):
                        N   = outer(Nu[eu,qu,:,0],Nv[ev,qv,:,0])
                        dNu = outer(Nu[eu,qu,:,1],Nv[ev,qv,:,0])
                        dNv = outer(Nu[eu,qu,:,0],Nv[ev,qv,:,1])
    
                        w   = (  N*Wl).sum()
                        dwu = (dNu*Wl).sum()
                        dwv = (dNv*Wl).sum()

                        R   =  N*Wl / w
                        dRu = (-R*dwu + dNu*Wl) / w
                        dRv = (-R*dwv + dNv*Wl) / w
    
                        dXdu = (srf.control[Lu:Ru,Lv:Rv,0]*dRu).sum()
                        dXdv = (srf.control[Lu:Ru,Lv:Rv,0]*dRv).sum()
                        dYdu = (srf.control[Lu:Ru,Lv:Rv,1]*dRu).sum()
                        dYdv = (srf.control[Lu:Ru,Lv:Rv,1]*dRv).sum()
    
                        jac = [[dXdu, dXdv], [dYdu, dYdv]]                    
                        wgt = Ju[eu]*Jv[ev]*Wu[qu]*Wv[qv]
                        v += det(jac) * wgt
#                        if (eu, ev) == (0,0): 
#                            print qu, qv, srf.control[Lu:Ru,Lv:Rv,0]
                evol.append(v)
        return sum(evol), evol

#def patch_from_nurbs(nrb, copy=False):
    

#from igakit.cad import bilinear
#nrb = bilinear()
#nrb.refine(0, [0.2, 0.4, 0.6, 0.8])
#nrb.refine(1, [0.2, 0.4, 0.6, 0.8])
#nrb.elevate(0, 1)
#nrb.elevate(1, 1)
from fempy.isogeo.shapes import rectangle, rectangle_with_hole
from igakit.cad import circle

nrb = rectangle_with_hole()
nrb.refine(0, [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9])
nrb.refine(1, [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

#nrb=rectangle()

#crv = circle()
#nrb = extrude(crv, displ=1, axis=2)

patch = PATCH(nrb)
vol1, evol1 = patch.quadrature((2,2))
#vol2, evol2 = patch.basis1((2,2))

print vol1 #, vol2
#pxy1.shape=(9,2)


#from igakit.plot import plt
#plt.use('mayavi')
##plt.use('matplotlib')
#
#plt.figure()
#plt.cpoint(nrb)
#plt.cwire(nrb)#, mode='tube')
#plt.kpoint(nrb)
#plt.kwire(nrb)#, mode='tube')
##plt.points(pxy1, scale_factor=0.1)
#plt.plot(nrb, opacity=0.1)

#plt.figure()
#plt.kplot(nrb, color=(0,0,1))
#plt.plot(nrb)