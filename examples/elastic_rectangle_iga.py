# -*- coding: utf-8 -*-
import numpy as np
from fempy.iga.patch import PATCH
from igakit.cad import grid
from fempy.physics import LinearElastic
from fempy.solution import Solution

nrb = grid((10,10), degree=2, continuity=1, limits=(0.0, 1.0))
patch = PATCH(nrb)
mat = LinearElastic(E=20000., v=0.35)

b = patch.b         # small strain operator
c = mat.c(ndime=2)  # elastic tensor

ke = np.einsum('mnpqstaij, ijkl, mnpqSTAkl -> mnpqstSTaA', b, c, b)
ike = np.einsum('mnpqstSTaA, mnqp -> mnstSTaA', ke, patch.qvol)
ncx, ncy = patch.shape
ndof = 2
K = np.zeros((ncx, ncy, ncx, ncy, ndof, ndof))
for e, idx in patch.eidx.iteritems():
    K[idx] += ike[e]
K = np.einsum('stSTaA -> staSTA', K)
K = K.reshape((ncx*ncy*ndof, ncx*ncy*ndof)) # Square assembled K
np.testing.assert_almost_equal(K, K.T)

#from igakit.plot import plt
#plt.use('mayavi')
#plt.figure()
#plt.kplot(nrb, color=(0,0,1))
#plt.plot(nrb)
#plt.use('matplotlib')
#plt.figure()
#plt.cpoint(nrb)
#plt.cwire(nrb)#, mode='tube')
#plt.kpoint(nrb)
#plt.kwire(nrb)#, mode='tube')
#plt.plot(nrb, opacity=0.1)



#
#m = Rectangle(1., 1., elSizeFactor=0.05, elType='tri3')
#sol = Solution(m, ndofs=2)
#
## Elastic stiffness assemble
#mat = LinearElastic(E=20000., v=0.35)
#for e in m.elems_all:
#    k = mat.ke(e)
#    sol.update_K(k, e.con)
#
## Fix bottom and integrate forces at sides
#sol.fix_dofs('bottom')
#sol.integrate_F('left', -10.)
#sol.integrate_F('right', -10.)
#
## Solve problem
#u = sol.solve()
#
## Calculate stresses
#sigma = []
#for e in m.elems_all:
#    ue = u[e.con]
#    sig = mat.sigma(e, ue)
#    sigma += [sig]
#sigma = np.array(sigma)
#
## View
#from fempy.view import FempyView
#view = FempyView(m.coors + u*500, m.conec, mesh_visible=True)
#view.point_scalars(np.sqrt((u**2).sum(1)), name='|u|')
##view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
 
