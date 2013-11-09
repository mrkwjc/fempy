# -*- coding: utf-8 -*-
"""
Created on Tue Oct 22 19:20:23 2013

@author: mwojc
"""
import numpy as np
from igakit.igalib import iga
from igakit.igalib import bsp
from matplotlib import pylab as plt
from mpl_toolkits.mplot3d import Axes3D


#def test_fem_2d(VERB=0, PLOT=0):
"""
 -Laplacian(u(x,y)) = f(x,y)  in  0 < x,y < 1
            u(x,y)  = 0       on  x,y = 0,1
"""
def forcing(x,y):
    return x**2 + y**2

# geometry, order & continuity
nelx = 5; px = 3; Cx = px-1
nely = 5; py = 3; Cy = py-1
Ux = iga.KnotVector(nelx,px,Cx)
Uy = iga.KnotVector(nely,py,Cy)
nx = len(Ux)-(px+1)
ny = len(Uy)-(py+1)

# quadrature and basis data
nqpx = 3
nqpy = 3
Ox,Jx,Wx,X,Nx = iga.BasisData(px,Ux,d=1,q=nqpx)
Oy,Jy,Wy,Y,Ny = iga.BasisData(py,Uy,d=1,q=nqpy)


def test_integration():
    Px = iga.Greville(px, Ux)
    Py = iga.Greville(py, Uy)
    Pxy = np.array([(x, y) for x in Px for y in Py])
    Pxy.shape = (nx, ny, 2)
    elems = [(i, j) for i in range(nelx) for j in range(nely)]
    svol = []
    for ex, ey in elems:
        # basis functions and derivatives
        N0 = np.einsum('qpd, QPd -> qQpP', Nx[ex, ..., :1], Ny[ey, ..., :1])
        N1 = np.zeros(N0.shape + (2,))
        N1[..., 0] = np.einsum('qpd, QPd -> qQpP', Nx[ex, ..., 1:], Ny[ey, ..., :1])
        N1[..., 1] = np.einsum('qpd, QPd -> qQpP', Nx[ex, ..., :1], Ny[ey, ..., 1:])
        conx = np.arange(ex, ex+px+1)
        cony = np.arange(ey, ey+py+1)
        pxy = Pxy[np.ix_(conx, cony)]
        jac = np.einsum('pPi, qQpPj -> qQij', pxy, N1)
        qpoints = [(i, j) for i in range(nqpx) for j in range(nqpy)]
        qweights = [i*j for i in Wx*Jx[ex] for j in Wy*Jy[ey]]
        v = 0        
        for qp, qw in zip(qpoints, qweights):
            v += np.linalg.det(jac[qp]) * qw
        svol.append(v)
    return svol


def test_assemble0():
    K = np.zeros((nx,ny,nx,ny))
    F = np.zeros((nx,ny))
    elems = [(i, j) for i in range(nelx) for j in range(nely)]

    for ex, ey in elems:
        # basis functions and derivatives
        N0 = np.einsum('qpd, QPd -> qQpP', Nx[ex, ..., :1], Ny[ey, ..., :1])
        N1 = np.zeros(N0.shape + (2,))
        N1[..., 0] = np.einsum('qpd, QPd -> qQpP', Nx[ex, ..., 1:], Ny[ey, ..., :1])
        N1[..., 1] = np.einsum('qpd, QPd -> qQpP', Nx[ex, ..., :1], Ny[ey, ..., 1:])
        
        # element stiffness
#        Kab = np.einsum('qQabi, qQcdi -> qQabcd', N1, N1) # get operator
#        Ke = np.einsum('qQabcd, q, Q -> abcd', Kab, Wx, Wy) * Jx[ex] * Jy[ey] # integrate
        Ke = np.einsum('qQabi, qQcdi, q, Q -> abcd', N1, N1, Wx, Wy) * Jx[ex] * Jy[ey] # get operator
        
        forces = forcing(*np.meshgrid(X[ex], Y[ey])).reshape(nqpx, nqpy)
#        Fa = np.einsum('qQab, qQ -> qQab', N0, forces)
#        Fe = np.einsum('qQab, q, Q -> ab', Fa, Wx, Wy) * Jx[ex] * Jy[ey] # integrate
        Fe = np.einsum('qQab, qQ, q, Q-> ab', N0, forces, Wx, Wy) * Jx[ex] * Jy[ey] # integrate

        # stiffness assembly
        conx = np.arange(ex, ex+px+1)
        cony = np.arange(ey, ey+py+1)
        K[np.ix_(conx, cony, conx, cony)] += Ke
        F[np.ix_(conx, cony)] += Fe
    return K, F


def test_assemble1():
    K = np.zeros((nx,ny,nx,ny))
    F = np.zeros((nx,ny))
    # basis functions and derivatives
    N0 = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., :1], Ny[..., :1])
    N1 = np.zeros(N0.shape + (2,))
    N1[..., 0] = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., 1:], Ny[..., :1])
    N1[..., 1] = np.einsum('rqpd, RQPd -> rRqQpP', Nx[..., :1], Ny[..., 1:])
    
    # element stiffness
    Kab = np.einsum('rRqQabi, rRqQcdi -> rRqQabcd', N1, N1) # get operator
    Ke = np.einsum('rRqQabcd, r, R, q, Q -> rRabcd', Kab, Jx, Jy, Wx, Wy) # integrate
    
    forces = forcing(*np.meshgrid(X,Y)).reshape(nelx,nqpx,nely,nqpy)
    #forces = np.einsum('ijkl -> ik)
    Fa = np.einsum('rRqQab, rqRQ -> rRqQab', N0, forces)  # rqRQ
    Fe = np.einsum('rRqQab, r, R, q, Q -> rRab', Fa, Jx, Jy, Wx, Wy) # integrate
    
    # stiffness assembly
    elems = [(i, j) for i in range(nelx) for j in range(nely)]
    for ex, ey in elems:
        conx = np.arange(ex, ex+px+1)
        cony = np.arange(ey, ey+py+1)
        K[np.ix_(conx, cony, conx, cony)] += Ke[ex, ey]
        F[np.ix_(conx, cony)] += Fe[ex, ey]
    return K, F


def test_assemble2():
    # global matrix and vector
    K = np.zeros((nx,ny,nx,ny))
    F = np.zeros((nx,ny))
    
        # element loop
    for ex in range(nelx):
        for ey in range(nely):
            Ke = np.zeros((px+1,py+1,px+1,py+1))
            Fe = np.zeros((px+1,py+1))
            # quadrature loop
            for qx in range(nqpx):
                for qy in range(nqpy):
                    # basis functions
                    N0 = np.zeros((px+1,py+1))
                    N1 = np.zeros((px+1,py+1,2))
                    for ax in range(px+1):
                        for ay in range(py+1):
                            N0[ax,ay]   = Nx[ex,qx,ax,0]*Ny[ey,qy,ay,0]
                            N1[ax,ay,0] = Nx[ex,qx,ax,1]*Ny[ey,qy,ay,0]
                            N1[ax,ay,1] = Nx[ex,qx,ax,0]*Ny[ey,qy,ay,1]
                    # stiffness matrix
                    Kab = np.zeros((px+1,py+1,px+1,py+1))
                    for ax in range(px+1):
                        for ay in range(py+1):
                            Na_x, Na_y = N1[ax,ay]
                            for bx in range(px+1):
                                for by in range(py+1):
                                    Nb_x, Nb_y = N1[bx,by]
                                    Kab[ax,ay,bx,by] = Na_x*Nb_x + Na_y*Nb_y
                    # force vector
                    x, y = X[ex,qx], Y[ey,qy]
                    Fa = np.zeros((px+1,py+1))
                    for ax in range(px+1):
                        for ay in range(py+1):
                            Na = N0[ax,ay]
                            Fa[ax,ay] = Na * forcing(x,y)
                    #
                    J = Jx[ex]*Jy[ey]
                    W = Wx[qx]*Wy[qy]
                    Ke += Kab * J*W
                    Fe += Fa  * J*W
            # global matrix and vector assembly
            ox = Ox[ex]
            oy = Oy[ey]
            for ax in range(px+1):
                for ay in range(py+1):
                    Ax = ox + ax
                    Ay = oy + ay
                    for bx in range(px+1):
                        for by in range(py+1):
                            Bx = ox + bx
                            By = oy + by
                            K[Ax,Ay,Bx,By] += Ke[ax,ay,bx,by]
                    F[Ax,Ay] += Fe[ax,ay]
    return K, F

K, F = test_assemble0()
#iK = np.linalg.inv(K.reshape((nx*ny,nx*ny)))

# boundary conditions (homogeneous)
for Ax in (0, -1):
    for Ay in range(ny):
        K[Ax,Ay,  :, :] = 0
        K[ :, :, Ax,Ay] = 0
        K[Ax,Ay, Ax,Ay] = 1
        F[Ax,Ay] = 0
for Ay in (0, -1):
    for Ax in range(nx):
        K[Ax,Ay,  :, :] = 0
        K[ :, :, Ax,Ay] = 0
        K[Ax,Ay, Ax,Ay] = 1
        F[Ax,Ay] = 0

# solve linear system
K.shape = (nx*ny,nx*ny)
F.shape = (nx*ny,)
X = np.linalg.solve(K,F)
X.shape = (nx,ny)

# interpolate solution
x = np.linspace(Ux[0],Ux[-1],25)
y = np.linspace(Uy[0],Uy[-1],25)
z = bsp.Evaluate2(px,Ux,py,Uy,X,x,y)
x, y = np.meshgrid(x,y)
z.shape = z.shape[:-1]

# surface plot solution
#    if not PLOT: return
from matplotlib import cm
fig = plt.figure()
ax = fig.add_subplot(111, projection='3d')
plt.title("Poisson 2D (FEM)")
plt.xlabel('X')
plt.ylabel('Y')
ax.plot_surface(x,y,z, rstride=1, cstride=1,
                cmap=cm.jet, antialiased=True)
                    
#test_fem_2d(VERB=1, PLOT=1)