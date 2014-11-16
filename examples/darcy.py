# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.geometry import Rectangle
from fempy.fields import gScalar, gTensor, dot, grad
import numpy as np
from fempy.forms import qform, lform, solve


d = Rectangle(elsize_factor=0.5).gmsh.domain(order=1)

## Assemble stiffness matrix
kij = gTensor(d, [[1., 0], [0, 1.]])
K = qform(kij)

## Assemble flux
q = gScalar(d.boundary)
q['left'] = 1.
q['bottom'] = 1.
Q = -lform(q)

# Dirichlet BC's - prescribed pressures
bcs = {'top':   1.,
       'right': 1.}

## Solve
P = solve(K, Q, bcs)

## Retrieve velocities
V = -dot(kij, grad(P))

#### View
from fempy.view import FempyView
view = FempyView(d.coors, d.conec, mesh_visible=False)
view.point_scalars(P, name='p')
view.point_vectors(V.n, name='v',
                   scale_factor=0.05,
                   color_mode='no_color')
