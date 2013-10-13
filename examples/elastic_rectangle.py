# -*- coding: utf-8 -*-
import numpy as np
from fempy.meshes import Rectangle
from fempy.physics import LinearElastic
from fempy.solution import Solution

#m = Rectangle(1., 1., elSizeFactor=0.05, elType='tri3')
m = Rectangle(1., 1., elSizeFactor=0.05, elType='tri3')
sol = Solution(m, ndofs=2)

# Elastic stiffness assemble
mat = LinearElastic(E=20000., v=0.35)
for e in m.elems_all:
    k = mat.ke(e)
    sol.update_K(k, e.con)

#sol.assemble_K()
sol.fix_dofs('bottom')
sol.integrate_F('left', -10.)
sol.integrate_F('right', -10.)
#sol.fix_dofs('top', 0, 0.1)

# Solve problem
u = sol.solve()

# calculate stresses
sigma = []
for e in m.elems_all:
    ue = u[e.con]
    sig = mat.sigma(e, ue)
    sigma += [sig]
sigma = np.array(sigma)

# View
from fempy.view import FempyView
view = FempyView(m.coors + u*500, m.conec, mesh_visible=True)
view.point_scalars(np.sqrt((u**2).sum(1)), name='|u|')
#view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
