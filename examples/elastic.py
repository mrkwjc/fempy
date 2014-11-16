# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.geometry import Rectangle
from fempy.physics import LinearElastic
from fempy.fields import nVector, gScalar, gVector, gTensor4
from fempy.fields import dot, grad, nabla
from fempy.forms import qform, lform, solve

d = Rectangle(elsize=0.05).gmsh.domain()  # function space

## Assemble stiffness matrix
u = v = nVector(d)  # trial and test vector (on the same function space 'd')
nu = nv = nabla(u)
euij = evkl = 0.5*(nu + nu.T)
cijkl = gTensor4(d, LinearElastic(20000., 0.3).c(2))
K = qform(cijkl, euij, evkl)

#cijkl = gTensor4(d, LinearElastic(20000., 0.3).c(2))
#epso = 0.5*(d.egnijk + d.egnikj)  # small strain tensor operator
#K = qform(cijkl, epso)

## Assemble body forces - weight
rho = gScalar(d, 0.)
gravity = gVector(d, [0., -9.81])
weight = dot(rho, gravity)
F = lform(weight, v)

#rho = d.gscalar(0.)
#gravity = d.gvector([0., -9.81])
#weight = fp.dot(rho, gravity)

## Assemble boundary pressure
p = gScalar(d.boundary)
p['left'] = 10.
p['right'] = 10.
n = d.boundary.normal
f = dot(p, n)
F += lform(f)

## Dirichlet BC's
#u.dirichlet('bottom', 0, 0.)
#r = nVector(d, False)
#u['bottom', 0] = 0.
#r['bottom', 0] = True
#u.dirichlet = {'bottom': (0, 0.)}
bcs = {'bottom': (0, 0.)}

## Solve
U = solve(K, F, bcs)

## Strain
du = grad(U)
eps = 0.5*(du + du.T)
sigma = dot(cijkl, eps)

###     View
from fempy.view import FempyView
view = FempyView(d.coors + U*500, d.conec, mesh_visible=True)
#view.point_scalars(np.sqrt((U**2).sum(1)), name='|u|')
#view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
view.point_scalars(sigma.n[:, 1, 1], name='Syy')
