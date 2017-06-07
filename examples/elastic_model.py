# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.geometry.shapes import Rectangle
from fempy.models.elastic import PlaneStrain

d = Rectangle(elsize=0.05).gmsh.domain(order=1)
m = PlaneStrain(d)
# material
m.ev(20000, 0.3)
# gravity
m.rho[:] = 2.
m.gravity[:] = [0., -9.81]
# pressures
m.q['right'] = [-10, 0.]
m.p['left'] = -10.
# dirichlet bcs
m.u['top', 1] = -0.0005
m.bcs['top', 1] = True
m.bcs['bottom'] = True
# solve
from fempy.solvers.precon import ILUPreconditioner as Preconditioner
from fempy.solvers.linear import LGMRESSolver as LSolver
m.preconditioner = Preconditioner(m)
m.lsolver = LSolver()
m.solve()
sigma = m.sigma

# View
from fempy.view import FempyView
#d.coors += m.u*500  # add displacements to mesh
view = FempyView(d, m.u*500, mesh_visible=True)
view.cell_scalars(sigma[..., 0, 1, 1], name='Syy', legend=True)
#from fempy.fields.operators import onnodes
#view.point_scalars(onnodes(sigma)[..., 1, 1], name='Syy', legend=True)
