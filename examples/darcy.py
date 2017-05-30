# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.geometry import Rectangle
from fempy.fields.gfields import gScalar, gTensor
from fempy.fields.nfields import nScalar
from fempy.fields.operators import dot, grad, nabla, qform, lform, dirichlet
from fempy.fields.operators import onnodes
# from fempy.solution import solve
from fempy.solvers.direct import LUSolver


d = Rectangle(elsize_factor=0.5).gmsh.domain(order=2)

# Assemble stiffness matrix
p = nScalar(d)
kij = gTensor(d, [[1., 0], [0, 1.]])
K = qform(kij, nabla(p))

# Assemble flux
q = gScalar(d.boundary)
q['left + bottom'] = 1.
Q = -lform(q)

# Dirichlet BC's - prescribed pressures
r = dirichlet(p)
p['top + right'] = 1.
r['top + right'] = True

# Solve
# P, R = solve(K, Q, p, r)
P, R = LUSolver(K, r).solve(Q, p, residuals=True)

# Retrieve velocities
V = -dot(kij, grad(P))
# Q2 = lform(V, nabla(p))

#### View
from fempy.view import FempyView
view = FempyView(d, mesh_visible=False)
view.point_scalars(P, name='p')
view.point_vectors(onnodes(V), name='v',
                   scale_factor=0.05,
                   color_mode='no_color')
