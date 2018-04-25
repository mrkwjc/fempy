# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:17:33 2016

@author: mwojc
"""
from fempy.domain.domain import Domain
import fempy.models.elastic as elastic
from fempy.solvers.tools import model_test
from fempy.testing import testdata
import common
import numpy as np
# import cPickle as pickle


class Test_Elastic(object):
    def test_mesh1_strain(self):
        coors = np.loadtxt(testdata + '/elastic/mesh1.coors')
        conec = np.loadtxt(testdata + '/elastic/mesh1.conec',
                           dtype=int)
        sol = np.loadtxt(testdata + '/elastic/mesh1.pstrain.sol')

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
        assert np.allclose(m.jac_times_lhs, m.lop)
        model_test(m, x0=sol)

    def test_mesh1_axisym(self):
        coors = np.loadtxt(testdata + '/elastic/mesh1.coors')
        conec = np.loadtxt(testdata + '/elastic/mesh1.conec',
                           dtype=int)
        sol = np.loadtxt(testdata + '/elastic/mesh1.axisym.sol')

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
        assert np.allclose(m.jac_times_lhs, m.lop)
        model_test(m, x0=sol)

    def test_mesh2_pstrain(self):
        coors = np.loadtxt(testdata + '/elastic/mesh2.coors')
        conec = np.loadtxt(testdata + '/elastic/mesh2.conec',
                           dtype=int)
        sol = np.loadtxt(testdata + '/elastic/mesh2.pstrain.sol')

        d = Domain(coors, conec)
        d.eidx.nidx.g._vars['tol'] = 1e-7
        d.eidx.nidx.g._vars['r'] = 2./2.
        m = elastic.PlaneStrain(d)
        m.ev(30000, 0.2)
        # boundary conditions
        m.bcs['(np.abs(x)<tol)*(np.abs(y)<r+tol)', 0] = True
        m.bcs['(np.abs(y)<tol)*(np.abs(x)<r+tol)', 1] = True
        # load
        m.p['(x<x.min()+tol)'] = 100.  # bottom
        m.p['(x>x.max()-tol)'] = 100.  # top

        m.solve()
        # m.preview()

        assert np.allclose(m.lhs, sol)
        assert np.allclose(m.jac_times_lhs, m.lop)
        model_test(m, x0=sol)

    def test_simple_pstrain(self):
        sol = np.loadtxt(testdata + '/elastic/simple.pstrain.sol')
        d = common.Simple2D().domain2Dmv([0.1, 0.1])
        m = elastic.PlaneStrain(d)
        m.ev(1000., 0.25)
        m.bcs['l', 0] = True
        m.bcs['c1'] = True
        m.p['r'] = 5.
        m.solve()
        # m.preview()
        assert np.allclose(m.lhs, sol, atol=1e-7)
        assert np.allclose(m.jac_times_lhs, m.lop)
        model_test(m, x0=sol)

    def test_simple_pstress(self):
        sol = np.loadtxt(testdata + '/elastic/simple.pstress.sol')
        d = common.Simple2D().domain2Dmv([0.1, 0.1])
        m = elastic.PlaneStress(d)
        m.domain.thickness[:] = 0.1
        m.domain.boundary.thickness[:] = 0.1
        m.ev(1000., 0.25)
        m.bcs['l', 0] = True
        m.bcs['c1'] = True
        m.p['r'] = 5.
        m.solve()
        # m.preview()
        assert np.allclose(m.lhs, sol)
        assert np.allclose(m.jac_times_lhs, m.lop)
        model_test(m, x0=sol)

    def test_simple_axisym(self):
        sol = np.loadtxt(testdata + '/elastic/simple.axisym.sol')
        d = common.Simple2D().domain2Dmv([0.1, 0.1])
        m = elastic.Axisymmetry(d)
        m.ev(1000., 0.25)
        m.bcs['l', 0] = True
        m.bcs['c1'] = True
        m.p['r'] = 5.
        m.solve()
        # m.preview()
        assert np.allclose(m.lhs, sol)
        assert np.allclose(m.jac_times_lhs, m.lop)
        model_test(m, x0=sol)

    def test_simple_3D(self):
        sol = np.loadtxt(testdata + '/elastic/simple.3D.sol')
        d = common.Simple3D().domain3D
        m = elastic.LinearElastic3D(d)
        m.ev(1000., 0.25)
        m.bcs['left', 1] = True
        m.bcs['bottom*left'] = True
        m.p['right'] = 5.
        m.solve()
#        m.preview()
        assert np.allclose(m.lhs, sol, atol=1e-7)
        assert np.allclose(m.jac_times_lhs, m.lop)
        model_test(m, x0=sol)


if __name__ == '__main__':
    import pytest
    pytest.main([str(__file__), '-v'])  # Run tests from current file
