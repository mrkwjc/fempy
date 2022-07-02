# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:17:33 2016

@author: mwojc
"""
import numpy
from fempy.backends import np
from fempy.compat import pickle
from fempy.domain.domain import Domain
from fempy.models.heat import Heat
from fempy.solvers.tools import model_test
from fempy.tests import testdata


class Test_Heat(object):
    def test_heat_2D_p2(self):
        coors = numpy.loadtxt(testdata + '/heat/2D_p2.coors')
        conec = numpy.loadtxt(testdata + '/heat/2D_p2.conec', dtype=int)
        d = Domain(coors, conec)
        d.ngroups['left'] = d.ngroups['x < x.min()+1e-7']
        d.ngroups['right'] = d.ngroups['x > x.max()-1e-7']
        d.ngroups['bottom'] = d.ngroups['y < y.min()+1e-7']
        d.ngroups['top'] = d.ngroups['y > y.max()-1e-7']
        m = Heat(d)

        m.kij[:] = [[1., 0], [0, 1.]]

        m.alpha['left + bottom'] = 8.
        m.epsilon['left + bottom'] = 0.85
        m.Text['left + bottom'] = 293.15

        m.alpha['right + top'] = 25.
        m.epsilon['right + top'] = 0.85
        m.Text['right + top'] = 1273.15

        model_test(m, x0=numpy.loadtxt(testdata + '/heat/2D_p2.sol'), strict=True)

    def test_heat_2D_s1(self):
        coors = numpy.loadtxt(testdata + '/heat/2D_s1.coors')
        conec = numpy.loadtxt(testdata + '/heat/2D_s1.conec', dtype=int)
        d = Domain(coors, conec)
        d.ngroups['left'] = d.ngroups['x < x.min()+1e-7']
        d.ngroups['right'] = d.ngroups['x > x.max()-1e-7']
        m = Heat(d)

        m.kij[:] = [[1., 0], [0, 1.]]

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        model_test(m, x0=numpy.loadtxt(testdata + '/heat/2D_s1.sol'), strict=True)

    def test_heat_3D_p2(self):
        coors = numpy.loadtxt(testdata + '/heat/3D_p2.coors')
        conec = numpy.loadtxt(testdata + '/heat/3D_p2.conec', dtype=int)
        d = Domain(coors, conec)
        d.ngroups['left'] = d.ngroups['x < x.min()+1e-7']
        d.ngroups['right'] = d.ngroups['x > x.max()-1e-7']
        d.ngroups['bottom'] = d.ngroups['y < y.min()+1e-7']
        d.ngroups['top'] = d.ngroups['y > y.max()-1e-7']
        m = Heat(d)

        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left+bottom'] = 8.
        m.epsilon['left+bottom'] = 0.85
        m.Text['left+bottom'] = 293.15

        m.alpha['right+top'] = 25.
        m.epsilon['right+top'] = 0.85
        m.Text['right+top'] = 1273.15

        model_test(m, x0=numpy.loadtxt(testdata + '/heat/3D_p2.sol'), strict=True)

    def test_heat_3D_s1(self):
        coors = numpy.loadtxt(testdata + '/heat/3D_s1.coors')
        conec = numpy.loadtxt(testdata + '/heat/3D_s1.conec', dtype=int)
        d = Domain(coors, conec)
        d.ngroups['left'] = d.ngroups['x < x.min()+1e-7']
        d.ngroups['right'] = d.ngroups['x > x.max()-1e-7']
        m = Heat(d)

        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        model_test(m, x0=numpy.loadtxt(testdata + '/heat/3D_s1.sol'), strict=True)

    def test_heat_3D(self):
        coors = numpy.loadtxt(testdata + '/heat/3D.coors')
        conec = numpy.loadtxt(testdata + '/heat/3D.conec', dtype=int)
        d = Domain(coors, conec)
        d.ngroups['left'] = d.ngroups['x < x.min()+1e-7']
        d.ngroups['right'] = d.ngroups['x > x.max()-1e-7']
        d.ngroups['bottom'] = d.ngroups['y < y.min()+1e-7']
        d.ngroups['top'] = d.ngroups['y > y.max()-1e-7']
        d.ngroups['back'] = d.ngroups['z < z.min()+1e-7']
        d.ngroups['front'] = d.ngroups['z > z.max()-1e-7']
        m = Heat(d)

        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left+bottom+front'] = 8.
        m.epsilon['left+bottom+front'] = 0.85
        m.Text['left+bottom+front'] = 293.15

        m.alpha['right+top+back'] = 25.
        m.epsilon['right+top+back'] = 0.85
        m.Text['right+top+back'] = 1273.15

        model_test(m, x0=numpy.loadtxt(testdata + '/heat/3D.sol'), strict=True)

    def test_heat_1D(self):
        coors = numpy.loadtxt(testdata + '/heat/1D.coors')[:, None]
        conec = numpy.loadtxt(testdata + '/heat/1D.conec', dtype=int)
        d = Domain(coors, conec)
        d.ngroups['left'] = d.ngroups['x < x.min()+1e-7']
        d.ngroups['right'] = d.ngroups['x > x.max()-1e-7']
        m = Heat(d)

        m.kij[:] = [[1.]]

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        model_test(m, x0=numpy.loadtxt(testdata + '/heat/1D.sol'), strict=True)


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
