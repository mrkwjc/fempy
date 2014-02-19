# -*- coding: utf-8 -*-
import numpy as np
from fempy.geometry import FlowRVE
from fempy.physics import LinearElastic
from fempy.solution import Solution


d50 = 0.25  # mm
hc = 300  # mm
rc = 14./hc  # http://pl.wikipedia.org/wiki/Zjawiska_kapilarne
r = d50/2.
h = rc

geometry = FlowRVE(r=r, h=h, elsize_factor=1.)
m = geometry.gmsh.domain()
sol = Solution(m, ndofs=2)

# Assemble elastic stiffness and B matrix for homogenisation
from random import uniform
for e in m.elems():
    mat = LinearElastic(E=uniform(1000., 100000.), v=uniform(0.05, 0.45))
    e.mat = mat
    k = mat.ke(e)
    ib = mat.ib(e)
    sol.update_K(k, e.con)
    sol.update_B(ib, e.con)

## Apply Dirichlet conditions
n1 = m.boundary.nodes('left')[0]
n2 = m.boundary.nodes('top')[0]
sol.fix_dofs(n1, [0, 1])
sol.fix_dofs(n2, [0])

# Solve problem
EPS = np.array([[-0.01, 0.015],
                [0.015, 0.1]])/50.  # arbitrary deformation
SIGMA, C = sol.homogenize_linear_elastic(EPS)

# View
u = sol.U
from fempy.view import FempyView
view = FempyView(m.coors() + u*100, m.conec(), mesh_visible=True)
view.point_scalars(np.sqrt((u**2).sum(1)), name='|u|')
