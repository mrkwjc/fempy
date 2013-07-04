# -*- coding: utf-8 -*-
import numpy as np
from scipy.sparse import linalg as splinalg
from fempy.meshes import rectangle, circle
#from fempy.elems import Tria3n1g as elem
from fempy.elems import Tria6n3g as elem
from fempy.elems import Line3n2g as belem

# create mesh (elType=2 - 3-noded triangle, elType=2 - 6-noded triangle)
m = rectangle(1., 1., elSizeFactor=0.05, elType=9, dofsPerNode=1)
k = [[0.001, 0], [0, 0.001]]

# Assemble matrix
A = np.zeros((m.ncoors, m.ncoors))  # , m.ndof, m.ndof))
f = np.zeros((m.ncoors,))  # m.ndof))
vol = 0.
for con in m.conec:
    x = m.coors[con]
    e = elem(x)
    a = np.einsum('gmi, ij, gnj -> gmn', e.cshpd, k, e.cshpd)
    a = np.einsum('gmn, g -> mn', a, e.gweights)
    A[np.ix_(con, con)] += a  # .reshape((e.nnode, e.nnode, 1, 1))
    vol += e.vol

# Apply Dirichlet conditions - pressure
LARGE = A.max() * 1e15
#for nod in m.bnodes_all:
#    A[nod, nod] = LARGE
#    f[nod] = LARGE * (0.1)*m.coors[nod].sum()
#for nod in m.bnodes[21]:
#    A[nod, nod] = LARGE
#for nod in m.bnodes[23]:
#    A[nod, nod] = LARGE
#    f[nod] = LARGE * (0.1)
for nod in np.concatenate((m.bnodes[21], m.bnodes[23])):
    A[nod, nod] = LARGE  # x lock
    f[nod] = 0 #LARGE * (0.1)*m.coors[nod, 1]
# Apply Neumann Bcs - Lagrange multipliers
Aq = np.zeros((m.ncoors, m.ncoors))  # , m.ndof, m.ndof))
fq = np.zeros((m.ncoors,))  # m.ndof))
for bcon in np.concatenate((m.bconec[22], m.bconec[24])):
    bx = m.coors[bcon]
    be = belem()
    xn = be.norm(bx)
    # Assemble operator
    # first we need cartesian derivatives of boundary in 2D
#    jac = np.zeros((2, 2, 2))
#    jac[:, 0, [0]] = np.einsum('ni, gnj -> gij', bx[:, [0]], be.gshpd)[:, 0]
#    jac[:, 1, [1]] = np.einsum('ni, gnj -> gij', bx[:, [1]], be.gshpd)[:, 0]
#    jac[0,0,0]=1e-15
#    jac[1,0,0]=1e-15
#    ijac = np.array([np.linalg.inv(j) for j in jac])
#    ijac[0,0,0]=0
#    ijac[1,0,0]=0
#    gshpd = np.zeros((2,3,2))
#    gshpd[:,:,0] = be.gshpd[:,:,0]
#    gshpd[:,:,1] = be.gshpd[:,:,0]
#    cshpd = np.einsum('gij, gni -> gnj', ijac, gshpd)


    aqi = np.einsum('ij, gnj -> gni', k, be.gshpd)  # velocity vector
    aq = np.einsum('gni, gi, g -> n', aqi, xn, be.gweights)  # *normal
    Aq[np.ix_(bcon, bcon)] += np.diag(aq)
    # Assemble RHS
    q = np.einsum('gn, ni -> gni', be.gshp, [[-0.1, -0.1]]*be.nnode)
    q = np.einsum('gni, gi, g -> n', q, xn, be.gweights)
    f[bcon] += q
#bnodq = np.concatenate((m.bnodes[22], m.bnodes[24]))
#Aq = Aq[bnodq]
#fq = fq[bnodq]
## Stack Lagrange multipliers part
#Ag = np.zeros((m.ncoors + len(bnodq),)*2)
#Ag[:m.ncoors, :m.ncoors] = A
#Ag[m.ncoors:, :-len(bnodq)] = Aq  # bottom
#Ag[:m.ncoors, -len(bnodq):] = Aq.T  # right side
#fg = np.zeros((m.ncoors + len(bnodq),))
#fg[:m.ncoors] = f
#fg[m.ncoors:] = fq

# Solve problem
p = splinalg.spsolve(A, f)
#pg = np.linalg.solve(Ag, fg)
#p = pg[:m.ncoors]
#lmbd = pg[m.ncoors:]
v = []
for con in m.conec:
    x = m.coors[con]
    e = elem(x)
    pe = p[con]
    dpe = np.einsum('n, gni -> gi', pe, e.cshpd)
    vi = -np.einsum('gi, ij -> gj', dpe, k)
    v += [vi]
v = np.array(v)  # [nconec, ngauss, ndime, ndime]


# View
from fempy.view import FempyView
view = FempyView(m.coors, m.conec, mesh_visible=False)
view.point_scalars(p, name='p')
#view.cell_scalars(v[:, 0, 0], name='vx')
view.cell_vectors(v[:, 0, :], name='v',  # proper Gauss point repr is needed!
                  scale_factor=0.05,
                  color_mode = 'no_coloring')

