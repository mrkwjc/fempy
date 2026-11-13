# -*- coding: utf-8 -*-
"""
Homogenization of conductivity on a 2D statistical volume element (SVE):
a unit square matrix 'D0' with an (almost insulating) circular inclusion
'D1'. Effective conductivity tensors obtained with different boundary
conditions are compared. They should satisfy:

    average >= kinematic >= periodic >= static

with the generalized and self-consistent estimates in between.

@author: mwojc
"""
from fempy.backends import np
from fempy.geometry.shapes import Rectangle, Circle
from fempy.rve.poisson.poisson import PoissonSVE

# Geometry: square matrix with a circular inclusion (20% volume fraction)
a = 1.
matrix = Rectangle(a=a, b=a, elsize=0.05*a, group='D0')
inclusion = Circle(r=a*0.2821, center=[0.1, 0.1], elsize=0.05*a, group='D1')
matrix.add_hole(inclusion)
d = (matrix + inclusion).gmsh.domain(order=2)

# Isotropic conductivities: 1 in matrix, 0.001 in inclusion
m = PoissonSVE(d)
m.aij[:, ..., 0, 0] = 1.
m.aij[:, ..., 1, 1] = 1.
m.aij['D1', ..., 0, 0] = 0.001
m.aij['D1', ..., 1, 1] = 0.001

# Effective conductivity for various boundary conditions
np.set_printoptions(precision=4, suppress=True)
Pj = [1., 0.]  # macroscopic gradient used for the fluctuation field p
print("Arithmetic average:\n", m.AIJav)
for method in ['solve_kinematic', 'solve_static', 'solve_generalized',
               'solve_self_consistent', 'solve_periodic']:
    AIJ, p = getattr(m, method)(Pj)
    print("%s:\n" % method, AIJ)

# Field p for the last method (periodic) and gradient Pj
m.preview('p')

# Other domains to try:
# from fempy.geometry.shapes import Rectangles, Circles, Box
# d = Rectangles(a=[1., .5], b=[1., .5], elsize=0.05).gmsh.domain(order=2)
# d = Circles(r=[1., .5], elsize=.05, hole=False).gmsh.domain(order=2)
# d = Box().gmsh.domain(2)  # 3D: set also m.aij[:, ..., 2, 2]
