# -*- coding: utf-8 -*-
"""
Linear elastic 3D statistical volume element (SVE) loaded by a prescribed
macroscopic strain EPS.

@author: mwojc
"""
from fempy.backends import np
from fempy.geometry import Box
from fempy.rve.elastic.rve import LinearElastic3DSVE

g = Box()
g.options.Mesh.CharacteristicLengthFactor = .5
g.options.Mesh.Algorithm = 6  # Frontal
g.options.Mesh.Algorithm3D = 4  # Frontal
d = g.domain(1)

m = LinearElastic3DSVE(d, ellsize=0.01)
m.ev(20000, 0.3)
m.EPS = np.array([[0.0001, 0.0001, -0.0001],
                  [0.0001, -0.0001, 0.0001],
                  [-0.0001, 0.0001, 0.0001]])
m.solve()
m.preview('u')

# 2D plane strain variant (two materials, groups 'D0' and 'D1'):
# from fempy.geometry.shapes import Circles
# from fempy.rve.elastic.rve import PlaneStrainSVE
# d = Circles(r=[1000., 500.], elsize=100., hole=False).gmsh.domain(order=1)
# m = PlaneStrainSVE(d)
# m.ev(20000, 0.3, 'D0')
# m.ev(2, 0.3, 'D1')
# m.EPS[:] = [[0.0001, 0.0001], [0.0001, -0.0001]]
# m.solve()
# m.preview('u')
