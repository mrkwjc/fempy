# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:17:33 2016

@author: mwojc
"""
from fempy.domain import Domain
import fempy.models.elastic as elastic
from fempy.solvers.tools import model_test
from fempy.testing import testdata
import numpy as np
# import cPickle as pickle


class Test_Elastic(object):
    def test_plane_strain_1(self):
        coors = np.loadtxt(testdata + '/elastic/plane_strain_1.coors')
        conec = np.loadtxt(testdata + '/elastic/plane_strain_1.conec',
                           dtype=int)
        sol = np.loadtxt(testdata + '/elastic/plane_strain_1.sol')

        d = Domain(coors, conec)
        d.eidx.nidx.g._vars['tol'] = 1e-7
        m = elastic.PlaneStrain(d)
        # material
        m.ev(30000., 0.2)
        m.gravity[:] = [0., -9.80665]
        m.rho[:] = 20./9.80665
        # boundary conditions
        m.bcs['x<tol', 0] = True       # left
        m.bcs['x>2-tol', 0] = True     # right
        m.bcs['y<tol'] = True          # bottom
        # load
        m.p['(y>1-tol)*(x>1-tol)'] = -100.

        m.solve()
        # m.preview()

        assert np.allclose(m.lhs, sol)
        model_test(m, x0=sol)

    def test_axisymmetry_1(self):
        coors = np.loadtxt(testdata + '/elastic/axisymmetry_1.coors')
        conec = np.loadtxt(testdata + '/elastic/axisymmetry_1.conec',
                           dtype=int)
        sol = np.loadtxt(testdata + '/elastic/axisymmetry_1.sol')

        d = Domain(coors, conec)
        d.eidx.nidx.g._vars['tol'] = 1e-7
        m = elastic.Axisymmetry(d)
        # material
        m.ev(30000., 0.2)
        m.gravity[:] = [0., -9.80665]
        m.rho[:] = 20./9.80665
        # boundary conditions
        m.bcs['x<tol', 0] = True       # left
        m.bcs['x>2-tol', 0] = True     # right
        m.bcs['y<tol'] = True          # bottom
        # load
        m.p['(y>1-tol)*(x>1-tol)'] = -100.

        m.solve()
        # m.preview()

        assert np.allclose(m.lhs, sol)
        model_test(m, x0=sol)


if __name__ == '__main__':
    import pytest
    pytest.main([str(__file__), '-v'])  # Run tests from current file
