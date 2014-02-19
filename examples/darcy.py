# -*- coding: utf-8 -*-
import numpy as np
from fempy.geometry import Rectangle
from fempy.physics import DarcyFlow
from fempy.solution import Solution

geometry = Rectangle(elsize_factor=0.5)
m = geometry.gmsh.domain()
sol = Solution(m, ndofs=1)


# Assemble global matrix
mat = DarcyFlow(kappa=[[1., 0], [0, 1.]])
for e in m.elems():
    k = mat.ke(e)
    sol.update_K(k, e.con)

# Apply pressures on top and right side (Dirichlet BCs)
sol.fix_dofs('top',   values=1)
sol.fix_dofs('right', values=1)

# Apply velocities (fluxes) on bottom and right sides (Neumann BCs)
sol.integrate_flux('left',     1.)
sol.integrate_flux('bottom',   1.)

# Solve
pressures = sol.solve()
#
# Calculate velocities
velocities = []
for e in m.elems():
    pe = pressures[e.con]
    vi = mat.velocities(e, pe)
    velocities += [vi]
velocities = np.array(velocities)  # [nconec, ngauss, ndime]
#
# View
from fempy.view import FempyView
view = FempyView(m.coors(), m.conec(), mesh_visible=False)
view.point_scalars(pressures, name='p')
view.cell_vectors(velocities[:, 0, :], name='v',  # at first Gauss point
                  scale_factor=0.05,
                  color_mode='no_color')
