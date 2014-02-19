# -*- coding: utf-8 -*-
import numpy as np
from fempy.geometry import Rectangle
from fempy.physics import LinearElastic
from fempy.solution import Solution

geometry = Rectangle(elsize_factor=0.5)
m = geometry.gmsh.domain()
sol = Solution(m, ndofs=2)

# Elastic stiffness assemble
from random import uniform
for e in m.elems():
    mat = LinearElastic(E=uniform(1000., 100000.), v=uniform(0.05, 0.45))
    e.mat = mat
    k = mat.ke(e)
    sol.update_K(k, e.con)

## Apply Dirichlet conditions
n1 = m.boundary.nodes('bottom')[0]
n2 = m.boundary.nodes('top')[0]
sol.fix_dofs(n1, [0, 1])
sol.fix_dofs(n2, [0])

# Assemble B matrix for homogenisation
for e in m.elems():
    ib = e.mat.ib(e)
    sol.update_B(ib, e.con)

# Solve problem
EPS = np.array([[-0.01,  0.015],
                [0.015, 0.1]])/50.  # arbitrary deformation
SIGMA, C = sol.homogenize_linear_elastic(EPS)
u = sol.U

# calculate stresses
sigma = []
for e in m.elems():
    ue = u[e.con]
    sig = mat.sigma(e, ue)
    sigma += [sig]
sigma = np.array(sigma)

# View
from fempy.view import FempyView
view = FempyView(m.coors() + u*50, m.conec(), mesh_visible=True)
view.point_scalars(np.sqrt((u**2).sum(1)), name='|u|')
#view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
