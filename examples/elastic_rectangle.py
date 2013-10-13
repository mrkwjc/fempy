# -*- coding: utf-8 -*-
import numpy as np
from scipy.sparse import linalg as splinalg
from fempy.meshes import rectangle, circle
#from fempy.elems import Tria3n1g as elem
from fempy.elems import Tria6n3g as elem
from fempy.elems import Line3n2g as belem
from fempy.mats import Hookean

# create mesh (elType=2 - 3-noded triangle, elType=2 - 6-noded triangle)
m = rectangle(1., 1., elSizeFactor=0.05, elType=9, dofsPerNode=2)
#m = circle(1., elSizeFactor=0.1, elType=9, dofsPerNode=2)

c = Hookean(E=1., v=0.2).c(ndime=m.ndime)

# Elastic stiffness assemble
K = np.zeros((m.ncoors, m.ncoors, m.ndime, m.ndime))
f = np.zeros((m.ncoors, m.ndime))
vol = 0.
for con in m.conec:
    x = m.coors[con]
    e = elem(x)
    k = e.ke(c)
    K[np.ix_(con, con)] += k
    vol += e.vol

## Apply Dirichlet conditions - simple shear
#LARGE = K.max() * 1e15
#for nod in m.bnodes[21]:  # bottom
#    K[nod, nod, [0, 1], [0, 1]] = LARGE  # xy lock
#for nod in np.concatenate((m.bnodes[22], m.bnodes[24])):  # left, right
#    K[nod, nod, 0, 0] = LARGE  # x lock
#    K[nod, nod, 1, 1] = LARGE  # x lock
#    f[nod, 0] = LARGE * (0.1*m.coors[nod, 1])  # direct shear
#for nod in m.bnodes[23]:  # top
#    K[nod, nod, [0, 1], [0, 1]] = LARGE  # y lock
#    f[nod, 0] = LARGE * (0.1)  # prescribed displacement

# Apply Dirichlet conditions - pressure
LARGE = np.nan_to_num(np.inf) # K.max() * 1e15
for nod in m.bnodes['bottom']:  # bottom
    K[nod, nod, [0, 1], [0, 1]] = LARGE  # xy lock
#for nod in np.concatenate((m.bnodes[22], m.bnodes[24])):  # left, right
#    K[nod, nod, 0, 0] = LARGE  # x lock
#for bcon in m.bconec[23]:  # top
for bcon in np.concatenate((m.bconec['right'], m.bconec['left'])):  # top
    #K[nod, nod, [0, 1], [0, 1]] = LARGE  # y lock
    xx = m.coors[bcon]
    be = belem()
    iforce = be.isnorm(xx, -0.1)  # integrate pressures to nodes
    #print iforce
    f[bcon] += iforce  # assemble pressures


# Solve problem
# reshape K
Kg = np.einsum('MNij -> MiNj', K).reshape((m.ncoors*m.ndime, m.ncoors*m.ndime))
fg = f.reshape(m.ncoors*m.ndime)

ug = splinalg.spsolve(Kg, fg)  # , use_umfpack=False)
u = ug.reshape((m.ncoors, m.ndime))

# calculate strains and stresses
eps = []
sigma = []
for con in m.conec:
    x = m.coors[con]
    e = elem(x)
    ue = u[con]
    epsi = np.einsum('nk, gnkij -> gij', ue, e.b)
    sigmai = np.einsum('ijkl, gkl -> gij', c, epsi)
    eps += [epsi]
    sigma += [sigmai]
eps = np.array(eps)
sigma = np.array(sigma)  # [nconec, ngauss, ndime, ndime]

# View
from fempy.view import FempyView
view = FempyView(m.coors + u, m.conec, mesh_visible=True)
#view.point_scalars(np.sqrt((u**2).sum(1)), name='|u|')
view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
