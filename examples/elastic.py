# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.geometry import Rectangle
from fempy.physics import LinearElastic
from fempy.fields.nfields import nVector
from fempy.fields.gfields import gScalar, gVector, gTensor4
from fempy.fields.operators import dot, grad, nabla  # , operator, onboundary
from fempy.fields.operators import qform, lform, dirichlet  # , onnodes
from fempy.fields.algebra import transpose, tensordot
from fempy.solvers.direct import LUSolver


d = Rectangle(elsize=0.05).gmsh.domain(2)

# Assemble stiffness matrix
u = nVector(d)  # trial and test vector (on the same function space 'd')
nu = nabla(u)
bu = 0.5*(nu + transpose(nu))  # small strain operator
cijkl = gTensor4(d, LinearElastic(20000., 0.3).c(2))
K = qform(cijkl, bu)  # the same trial and test

# Assemble body forces - weight
rho = gScalar(d, 2.)
gravity = gVector(d, [0., -9.81])
weight = dot(rho, gravity)
F = lform(weight)

# Assemble boundary pressures (given vector)
q = gVector(d.boundary)
q['right'] = [-10, 0.]
F += lform(q)  # operator(onboundary(u)))

# Assemble boundary pressures (given scalar normal pressure)
p = gScalar(d.boundary)
p['left'] = -10.
n = d.boundary.normal
f = dot(p, n)
F += lform(f)  # operator(onboundary(u)))

# Dirichlet BC's
r = dirichlet(u)
u['top', 1] = -0.0005
r['top', 1] = True
r['bottom'] = True

# Solve (linear)
u, R = LUSolver(K, r).solve(F, u, residuals=True)

# Strains and stresses
du = grad(u)
eps = 0.5*(du + transpose(du))
sigma = tensordot(cijkl, eps)

# View
from fempy.view import FempyView
#d.eidx.nidx.g.coors += u*500  # add displacements to mesh
view = FempyView(d, u*500, mesh_visible=True)
view.cell_scalars(sigma[..., 0, 1, 1], name='Syy', legend=True)
# view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')
# view.point_scalars(onboundary(onnodes(sigma))[:, 1, 1], name='Syy')
# view.add_lines(d.boundary.coors, d.boundary.conec)
# view.cell_scalars(sigma[:, 0, 1, 1], name='Syy', legend=True)
