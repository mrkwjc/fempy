# -*- coding: utf-8 -*-
import numpy as np
from scipy.sparse import linalg as splinalg
from fempy.meshes import rectangle, circle
from fempy.elems import Tria3n1g as elem
from fempy.elems import Line2n1g as belem
#from fempy.elems import Tria6n3g as elem
#from fempy.elems import Line3n2g as belem

# create mesh (elType=2 - 3-noded triangle, elType=2 - 6-noded triangle)
m = rectangle(1., 1., elSizeFactor=0.05, elType=2, dofsPerNode=1)
#m = circle(1., elSizeFactor=0.1, elType=9, dofsPerNode=2)
k = [[1, 0], [0, 1.]]

# Assemble matrix
A = np.zeros((m.ncoors, m.ncoors))  # , m.ndof, m.ndof))
B = np.zeros((m.ncoors, m.ndime))
f = np.zeros((m.ncoors,))  # m.ndof))
vol = 0.
for con in m.conec:
    x = m.coors[con]
    e = elem(x)
    a = np.einsum('gmi, ij, gnj -> gmn', e.cshpd, k, e.cshpd)
    a = np.einsum('gmn, g -> mn', a, e.gweights)
    A[np.ix_(con, con)] += a  # .reshape((e.nnode, e.nnode, 1, 1))
    b = np.einsum('gmi, g -> mi', e.cshpd, e.gvol)
    B[np.ix_(con, range(m.ndime))] += b  # .reshape((e.nnode, e.nnode, 1, 1))
    vol += e.vol
A0 = A.copy()

# Apply Neumann BCs
#for bcon in np.concatenate((m.bconec[22], m.bconec[24])):
#    xx = m.coors[bcon]
#    be = belem()
#    # The convention for positive flux is from inside the cell to outside
#    iq = be.isnorm2(xx, -0.1)
#    f[bcon] -= iq
for bcon in m.bconec[21]:
    xx = m.coors[bcon]
    be = belem()
    # The convention for positive flux is from inside the cell to outside
    iq = be.isnorm2(xx, 1)
    #A[bcon,bcon] -= iq    
    f[bcon] -= iq
for bcon in m.bconec[23]:
    xx = m.coors[bcon]
    be = belem()
    # The convention for positive flux is from inside the cell to outside
    iq = be.isnorm2(xx, -1)
    #A[bcon,bcon] -= iq        
    f[bcon] -= iq
# Apply Dirichlet conditions - pressure
LARGE = A.max() * 1e15
nod = m.bnodes[21][0]
A[nod, nod] = LARGE
f[nod] = 0
#for nod in np.concatenate((m.bnodes[21], )): #m.bnodes[23])):
#    A[nod, nod] = LARGE  # x lock
#    f[nod] = 0  # LARGE * (0.1)*m.coors[nod, 1]
#for nod in np.concatenate((m.bnodes[23], )): #m.bnodes[23])):
#    A[nod, nod] = LARGE  # x lock
#    f[nod] = 0.5*LARGE  # LARGE * (0.1)*m.coors[nod, 1]

# Solve problem
p = splinalg.spsolve(A, f)
v = np.zeros((m.ncoors, m.ndime))
for con in m.conec:
    x = m.coors[con]
    e = elem(x)
    pe = p[con]
    #dpe = np.einsum('n, gni -> gi', pe, e.cshpd)
    #vi = np.einsum('gi, ij -> gj', -dpe, k)  # minus is necessary
    dpe = np.einsum('n, gni -> gni', pe, e.cshpd)
    gvi = np.einsum('gni, ij -> gnj', -dpe, k)  # minus is necessary
    nvi = np.einsum('gnj, g -> nj', gvi, e.gvol)
    v[np.ix_(con, range(m.ndime))] += nvi
#v = np.array(v)  # [nconec, ngauss, ndime, ndime]


# View
from fempy.view import FempyView
view = FempyView(m.coors, m.conec, mesh_visible=False)
view.point_scalars(p, name='p')
#view.cell_scalars(v[:, 0, 0], name='vx')
#view.cell_vectors(v[:, 0, :], name='v',  # proper Gauss point repr is needed!
#                  scale_factor=0.05,
#                  color_mode = 'no_coloring')
view.cell_vectors(v, name='v',  # proper Gauss point repr is needed!
                  scale_factor=0.05,
                  color_mode = 'no_coloring')
