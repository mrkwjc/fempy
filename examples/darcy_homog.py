# -*- coding: utf-8 -*-
import numpy as np
from fempy.geometry import Rectangle
from fempy.physics import DarcyFlow
from fempy.solution import Solution

geometry = Rectangle(elsize_factor=0.5)
m = geometry.gmsh.domain()
sol = Solution(m, ndofs=1)

# Assemble global matrix
import random
for e in m.elems():
    kx = random.uniform(0.0, 10.)
    ky = random.uniform(0.0, 10.)
    kxy = kyx = random.uniform(0.1, 1.)
    mat = DarcyFlow(kappa=[[kx, kxy], [kyx, ky]])
    e.mat = mat
    k = mat.ke(e)
    sol.update_K(k, e.con)

# Get macro velocities and effective permeability giving macro pressure grad.
Q, KAPPA = sol.homogenize_darcy_flow(DP=[-0.2, 0.1])

# Calculate velocities
pressures = sol.U.T[0]
velocities = []
for e in m.elems():
    pe = pressures[e.con]
    vi = e.mat.velocities(e, pe)
    velocities += [vi]
velocities = np.array(velocities)  # [nconec, ngauss, ndime]

# View
from fempy.view import FempyView
view = FempyView(m.coors(), m.conec(), mesh_visible=False)
view.point_scalars(pressures, name='p')
# proper Gauss point repr is needed!
view.cell_vectors(velocities[:, 0, :], name='v',  # at first Gauss point
                  scale_factor=0.05,
                  color_mode='no_color')
