# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:17:33 2016

@author: mwojc
"""
from fempy.models.heat import Heat
from fempy.solvers.tools import model_test
import numpy as np


class Test_Heat(object):
    def test_heat_2D_p2(self):
        from fempy.geometry import Rectangle
        d = Rectangle(0.3, 0.1, elsize_factor=0.5).gmsh.domain(order=1)

        m = Heat(d)

        m.kij[:] = [[1., 0], [0, 1.]]

        m.alpha['left + bottom'] = 8.
        m.epsilon['left + bottom'] = 0.85
        m.Text['left + bottom'] = 293.15

        m.alpha['right + top'] = 25.
        m.epsilon['right + top'] = 0.85
        m.Text['right + top'] = 1273.15

        model_test(m, x0=np.loadtxt('heat/2D_p2.sol'))

    def test_heat_2D_s1(self):
        from fempy.geometry import Rectangle
        d = Rectangle(0.3, 0.1, elsize_factor=0.5).gmsh.domain(order=2)
        m = Heat(d)
        m.kij[:] = [[1., 0], [0, 1.]]

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        model_test(m, x0=np.loadtxt('heat/2D_s1.sol'))

    def test_heat_3D_p2(self):
        from fempy.geometry import Gmsh
        from pygmsh import Geometry
        pg = Geometry()
        pg.add_box(0, 0.3, 0, 0.1, 0, 0.1, 0.0125)
        g = Gmsh(pg, entities={2: {19: 'right',
                                   20: 'top',
                                   21: 'front',
                                   22: 'back',
                                   23: 'bottom',
                                   24: 'left'}})
        d = g.domain(order=1)
        m = Heat(d)
        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left+bottom'] = 8.
        m.epsilon['left+bottom'] = 0.85
        m.Text['left+bottom'] = 293.15

        m.alpha['right+top'] = 25.
        m.epsilon['right+top'] = 0.85
        m.Text['right+top'] = 1273.15

        model_test(m, x0=np.loadtxt('heat/3D_p2.sol'))

    def test_heat_3D_s1(self):
        from fempy.geometry import Gmsh
        from pygmsh import Geometry
        pg = Geometry()
        pg.add_box(0, 0.3, 0, 0.1, 0, 0.1, 0.0125)
        g = Gmsh(pg, entities={2: {19: 'right',
                                   20: 'top',
                                   21: 'front',
                                   22: 'back',
                                   23: 'bottom',
                                   24: 'left'}})
        d = g.domain(order=1)
        m = Heat(d)
        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        model_test(m, x0=np.loadtxt('heat/3D_s1.sol'))

    def test_heat_3D(self):
        from fempy.geometry import Gmsh
        from pygmsh import Geometry
        pg = Geometry()
        pg.add_box(0, 0.3, 0, 0.1, 0, 0.1, 0.0125)
        g = Gmsh(pg, entities={2: {19: 'right',
                                   20: 'top',
                                   21: 'front',
                                   22: 'back',
                                   23: 'bottom',
                                   24: 'left'}})
        d = g.domain(order=1)
        m = Heat(d)
        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left+bottom+front'] = 8.
        m.epsilon['left+bottom+front'] = 0.85
        m.Text['left+bottom+front'] = 293.15

        m.alpha['right+top+back'] = 25.
        m.epsilon['right+top+back'] = 0.85
        m.Text['right+top+back'] = 1273.15

        model_test(m, x0=np.loadtxt('heat/3D.sol'))

    def test_heat_1D(self):
        from fempy.geometry import Point, Line
        A = Point([0, 0, 0], groups='left', elsize=0.0125)
        B = Point([0.3, 0, 0], groups='right', elsize=0.0125)
        AB = Line(A, B, groups='line')
        d = AB.gmsh.domain(2)

        m = Heat(d)
        m.kij[:] = [[1.]]

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        model_test(m, x0=np.loadtxt('heat/1D.sol'))

if __name__ == '__main__':
    import pytest
    pytest.main([str(__file__), '-v'])  # Run tests from current file
