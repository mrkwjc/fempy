# -*- coding: utf-8 -*-
import numpy as np
from fempy.geometry import Rectangle
from fempy.physics import LinearElastic
from fempy.solution import Solution

geometry = Rectangle(elsize_factor=0.5)
m = geometry.gmsh.domain()
sol = Solution(m, ndofs=2)

# Elastic stiffness assemble
mat = LinearElastic(E=20000., v=0.35)
for e in m.elems():
    k = mat.ke(e)
    sol.update_K(k, e.con)

# Fix bottom and integrate forces at sides
sol.fix_dofs('bottom')
sol.integrate_F('left', -10.)
sol.integrate_F('right', -10.)

# Solve problem
u = sol.solve()

# Calculate stresses
sigma = []
for e in m.elems():
    ue = u[e.con]
    sig = mat.sigma(e, ue)
    sigma += [sig]
sigma = np.array(sigma)

# View
from fempy.view import FempyView
view = FempyView(m.coors() + u*500, m.conec(), mesh_visible=True)
view.point_scalars(np.sqrt((u**2).sum(1)), name='|u|')
#view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
