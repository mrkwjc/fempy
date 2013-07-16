# -*- coding: utf-8 -*-
import numpy as np
from scipy.sparse import linalg as splinalg
from fempy.meshes import rectangle, circle
from fempy.elems import Tria3n1g as elem
from fempy.elems import Line2n1g as belem
#from fempy.elems import Tria6n3g as elem
#from fempy.elems import Line3n2g as belem

# create mesh (elType=2 - 3-noded triangle, elType=2 - 6-noded triangle)
m = rectangle(1., 1., elSizeFactor=0.1, elType=2, dofsPerNode=1)
k = [[0., 0], [0, 1.]]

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
A0 = A.copy()
# Apply Dirichlet conditions - pressure
#LARGE = A.max() * 1e15
#for nod in m.bnodes_all:
#    A[nod, nod] = LARGE
#    f[nod] = LARGE * (0.1)*m.coors[nod].sum()
for nod in m.bnodes[21]:
    A[nod, nod] = LARGE
for nod in m.bnodes[23]:
    A[nod, nod] = LARGE
    f[nod] = LARGE * (1)

# Solve problem
p = splinalg.spsolve(A, f)
v = []
for con in m.conec:
    x = m.coors[con]
    e = elem(x)
    pe = p[con]
    dpe = np.einsum('n, gni -> gi', pe, e.cshpd)
    vi = np.einsum('gi, ij -> gj', -dpe, k)
    v += [vi]
v = np.array(v)  # [nconec, ngauss, ndime, ndime]


# View
from fempy.view import FempyView
view = FempyView(m.coors, m.conec, mesh_visible=False)
view.point_scalars(p, name='p')
view.cell_vectors(v[:, 0, :], name='v',  # proper Gauss point repr is needed!
                  scale_factor=0.05,
                  color_mode = 'no_coloring')
#view.cell_scalars(v[:, 0, 0], name='vx')
