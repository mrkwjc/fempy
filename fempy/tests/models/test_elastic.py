# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 11:17:33 2016

@author: mwojc
"""
from fempy.backends import np
from fempy.domain.domain import Domain
import fempy.models.elastic as elastic
from fempy.solvers.tools import model_test
from fempy.tests import testdata, common
from fempy.fields.algebra import tensordot


class Test_Elastic(object):
    def test_mesh1_strain(self):
        coors = np.loadtxt(testdata + '/elastic/mesh1.coors')
        conec = np.loadtxt(testdata + '/elastic/mesh1.conec',
                           dtype=int)
        sol = np.loadtxt(testdata + '/elastic/mesh1.pstrain.sol')

        d = Domain(coors, conec)
        m = elastic.PlaneStrain(d)
        # material
        m.ev(30000., 0.2)
        m.gravity[:] = [0., -9.80665]
        m.rho[:] = 20./9.80665
        # boundary conditions
        m.bcs['x<1e-7', 0] = True       # left
        m.bcs['x>2-1e-7', 0] = True     # right
        m.bcs['y<1e-7'] = True          # bottom
        # load
        m.p['(y>1-1e-7)*(x>1-1e-7)'] = -100.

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
        m = elastic.Axisymmetry(d)
        # material
        m.ev(30000., 0.2)
        m.gravity[:] = [0., -9.80665]
        m.rho[:] = 20./9.80665
        # boundary conditions
        m.bcs['x<1e-7', 0] = True       # left
        m.bcs['x>2-1e-7', 0] = True     # right
        m.bcs['y<1e-7'] = True          # bottom
        # load
        m.p['(y>1-1e-7)*(x>1-1e-7)'] = -100.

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
        # tol = 1e-7
        # r = 2./2.
        m = elastic.PlaneStrain(d)
        m.ev(30000, 0.2)
        # boundary conditions
        m.bcs['(np.abs(x)<1e-7)*(np.abs(y)<1.+1e-7)', 0] = True
        m.bcs['(np.abs(y)<1e-7)*(np.abs(x)<1.+1e-7)', 1] = True
        # load
        m.p['(x<x.min()+1e-7)'] = 100.  # bottom
        m.p['(x>x.max()-1e-7)'] = 100.  # top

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
        # test 3D
        E1 = tensordot(m.sigma3D, m.eps3D)
        E2 = tensordot(m.sigma, m.eps)
        assert np.allclose(E1, E2)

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
        # test 3D
        E1 = tensordot(m.sigma3D, m.eps3D)
        E2 = tensordot(m.sigma, m.eps)
        assert np.allclose(E1, E2)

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
        # test 3D
        E1 = tensordot(m.sigma3D, m.eps3D)
        E2 = tensordot(m.sigma, m.eps) + m.sigmaz * m.epsz
        assert np.allclose(E1, E2)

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
        # test 3D
        E1 = tensordot(m.sigma3D, m.eps3D)
        E2 = tensordot(m.sigma, m.eps)
        assert np.allclose(E1, E2)

    def test_thermal_plane_strain(self):
        class Thermal3D(elastic.LinearElastic3D):
            def setup_domain(self):
                from fempy.geometry.shapes import Box
                self.geometry = Box(10, 1, 10, elsize=0.5)
                self.domain = self.geometry.gmsh.domain()

            def setup_model(self):
                self.bcs['bottom'] = [False, True, False]
                self.bcs['top'] = [False, True, False]
                self.bcs['bottom*left*back'] = [True, True, True]
                self.bcs['right*bottom*back'] = [False, True, True]
                self.ev(20000., 0.3)
                self.alpha(1e-4)
                self.T[:] += 3.

        class Thermal2DPlaneStrain(elastic.PlaneStrain):
            def setup_domain(self):
                from fempy.geometry.shapes import Rectangle
                self.geometry = Rectangle(10, 10, lb=(0, 0), elsize=0.5)
                self.domain = self.geometry.gmsh.domain()

            def setup_model(self):
                self.bcs['bottom_left'] = [True, True]
                self.bcs['bottom_right'] = [False, True]
                self.ev(20000., 0.3)
                self.alpha(1e-4)
                self.T[:] += 3.

        m3D = Thermal3D()
        m3D.solve()
#        from fempy.geometry.gmsh_io import preview_field
#        preview_field(m3D.sigma[..., 1, 1], name='sigmaz', d=m3D.domain)
        assert np.allclose(m3D.sigma[..., 1, 1], -6.)
        assert np.allclose(m3D.res.sum(), 0.)
        assert np.allclose(m3D.res['~(bottom+top)'], 0.)
        assert np.allclose(m3D.jac_times_lhs, m3D.lop)

        m2D = Thermal2DPlaneStrain()
        m2D.solve()
        # from fempy.geometry.gmsh_io import preview_field
        # preview_field(m2D.sigmaz, name='sigmaz', d=m2D.domain)
        assert np.allclose(m2D.sigmaz, -6.)
        assert np.allclose(m2D.res.sum(), 0.)
        assert np.allclose(m2D.res['~(bottom_left+bottom_right)'], 0.)
        assert np.allclose(m2D.jac_times_lhs, m2D.lop)

    def test_thermal_plane_strain_dist(self):
        class Thermal3D(elastic.LinearElastic3D):
            def setup_domain(self):
                from fempy.geometry.shapes import Box
                self.geometry = Box(10, 1, 10, elsize=0.5)
                self.domain = self.geometry.gmsh.domain(1)

            def setup_model(self):
                self.bcs['bottom'] = [False, True, False]
                self.bcs['top'] = [False, True, False]
                self.bcs['bottom*left*back'] = [True, True, True]
                self.bcs['right*bottom*back'] = [False, True, True]
                self.ev(20000., 0.3)
                self.alpha(1e-4)
                self.T[:] += 1*self.domain.gcoors[..., 0]

        class Thermal2DPlaneStrain(elastic.PlaneStrain):
            def setup_domain(self):
                from fempy.geometry.shapes import Rectangle
                self.geometry = Rectangle(10, 10, lb=(0, 0), elsize=0.5)
                self.domain = self.geometry.gmsh.domain(1)

            def setup_model(self):
                self.bcs['bottom_left'] = [True, True]
                self.bcs['bottom_right'] = [False, True]
                self.ev(20000., 0.3)
                self.alpha(1e-4)
                self.T[:] += 1*self.domain.gcoors[..., 0]

        m3D = Thermal3D()
        m3D.solve()
#        from fempy.geometry.gmsh_io import preview_field
#        preview_field(m3D.sigma[..., 1, 1], name='sigmaz', d=m3D.domain)
        assert np.allclose(m3D.res.sum(), 0.)
        assert np.allclose(m3D.res['~(bottom+top)'], 0.)
        assert np.allclose(m3D.jac_times_lhs, m3D.lop)

        m2D = Thermal2DPlaneStrain()
        m2D.solve()
#        from fempy.geometry.gmsh_io import preview_field
#        preview_field(m2D.sigmaz, name='sigmaz', d=m2D.domain)
        assert np.allclose(m2D.res.sum(), 0.)
        assert np.allclose(m2D.res['~(bottom_left+bottom_right)'], 0.)
        assert np.allclose(m2D.jac_times_lhs, m2D.lop)

        # Solutions should be close
        assert np.allclose(m2D.u.max(), m3D.u.max(), 4)

    def test_thermal_plane_stress(self):
        class Thermal3D(elastic.LinearElastic3D):
            def setup_domain(self):
                from fempy.geometry.shapes import Box
                self.geometry = Box(10, 1, 10, elsize=0.5)
                self.domain = self.geometry.gmsh.domain()

            def setup_model(self):
                # self.bcs['left'] = [False, True, False]
                # self.bcs['right'] = [False, True, False]
                self.bcs['bottom*left*back'] = [True, True, True]
                self.bcs['right*bottom*back'] = [False, False, True]
                self.bcs['left*top*back'] = [True, False, False]
                self.bcs['bottom*left*front'] = [False, True, False]
                # self.bcs['abc'] = [True, True, True]
                self.ev(20000., 0.3)
                self.alpha(1e-4)
                self.T[:] += 3.

        class Thermal2DPlaneStress(elastic.PlaneStress):
            def setup_domain(self):
                from fempy.geometry.shapes import Rectangle
                self.geometry = Rectangle(10, 10, lb=(0, 0), elsize=0.5)
                self.domain = self.geometry.gmsh.domain()

            def setup_model(self):
                self.bcs['bottom_left'] = [True, True]
                self.bcs['bottom_right'] = [False, True]
                self.ev(20000., 0.3)
                self.alpha(1e-4)
                self.T[:] += 3.

        m3D = Thermal3D()
        m3D.solve()
#        from fempy.geometry.gmsh_io import preview_field
#        preview_field(m3D.eps[..., 1, 1], name='epsz', d=m3D.domain)
        assert np.allclose(m3D.eps[..., 1, 1], 0.0003)

        m2D = Thermal2DPlaneStress()
        m2D.solve()
#        from fempy.geometry.gmsh_io import preview_field
#        preview_field(m2D.epsz, name='epsz', d=m2D.domain)
        assert np.allclose(m2D.epsz, 0.0003)

    def test_rigid_fix_3D(self):
        d = common.BoxWithBall(hole=True)
        from fempy.models import LinearElastic3D
        m = LinearElastic3D(d)
        m.ev(10000, 0.2)
        m.gravity[:] = [0., -9.80655, 0.]
        m.rho[:] = 1
        m.bcs['__fix0__', (0, 1, 2)] = True
        m.bcs['__fix1__', (   1, 2)] = True
        m.bcs['__fix2__', (   1   )] = True
        m.solve()
        assert np.abs(m.u).max() < 1.  # finite solution

    def test_rigid_fix_2D(self):
        d = common.SquareWithCircle(hole=True)
        from fempy.models import PlaneStrain
        m = PlaneStrain(d)
        m.ev(10000, 0.2)
        m.gravity[:] = [0., -9.80655]
        m.rho[:] = 1
        m.bcs['__fix0__', (0, 1)] = True
        m.bcs['__fix1__', (   1)] = True
        m.solve()
        # m.preview()
        assert np.abs(m.u).max() < 1.  # finite solution

    def test_dik_3D(self):
        d = common.BoxWithBall(hole=True)
        from fempy.models import LinearElastic3D
        m = LinearElastic3D(d)
        m.ev(10000, 0.2)
        m.gravity[:] = [0., -9.80655, 0.]
        m.rho[:] = 1
        #
        cijklb = m.cijkl.onboundary.subfield('__BOTTOM__')
        x = d.boundary.coors.ongauss - d.XC
        b = cijklb.domain
        n = b.normal
        m.dik['__BOTTOM__'] = np.einsum('...ijkl,...j,...l', cijklb, n, n)
        m.udik['__BOTTOM__', :, 1] = -np.abs(x['__BOTTOM__', :, 0]) * 0.1
        m.solve()
        # m.preview()
        assert np.allclose(m.jac_times_lhs, m.lop)
        # from fempy.fields.operators import ongauss, onboundary, lform, dot
        # L2 = lform(dot(m.dik, ongauss(onboundary(m.u)) - m.udik))
        # assert np.allclose(L2, m.res.onboundary)

    def test_dik_2D_pstrain(self):
        d = common.SquareWithCircle(hole=True)
        from fempy.models import PlaneStrain
        m = PlaneStrain(d)
        m.ev(10000, 0.2)
        m.gravity[:] = [0., -9.80655]
        m.rho[:] = 1
        #
        cijklb = m.cijkl.onboundary.subfield('__BOTTOM__')
        x = d.boundary.coors.ongauss - d.XC
        b = cijklb.domain
        n = b.normal
        m.dik['__BOTTOM__'] = np.einsum('...ijkl,...j,...l', cijklb, n, n)
        m.udik['__BOTTOM__', :, 1] = -np.abs(x['__BOTTOM__', :, 0]) * 0.1
        m.solve()
        # m.preview()
        assert np.allclose(m.jac_times_lhs, m.lop)
        # from fempy.fields.operators import ongauss, onboundary, lform, dot
        # L2 = lform(dot(m.dik, ongauss(onboundary(m.u)) - m.udik))
        # assert np.allclose(L2, m.res.onboundary)

    def test_dik_2D_pstress(self):
        d = common.SquareWithCircle(hole=True)
        from fempy.models import PlaneStress
        m = PlaneStress(d)
        m.ev(10000, 0.2)
        m.gravity[:] = [0., -9.80655]
        m.rho[:] = 1
        #
        cijklb = m.cijkl.onboundary.subfield('__BOTTOM__')
        x = d.boundary.coors.ongauss - d.XC
        b = cijklb.domain
        n = b.normal
        m.dik['__BOTTOM__'] = np.einsum('...ijkl,...j,...l', cijklb, n, n)
        m.udik['__BOTTOM__', :, 1] = -np.abs(x['__BOTTOM__', :, 0]) * 0.1
        m.solve()
        # m.preview()
        assert np.allclose(m.jac_times_lhs, m.lop)
        # from fempy.fields.operators import ongauss, onboundary, lform, dot
        # L2 = lform(dot(m.dik, ongauss(onboundary(m.u)) - m.udik))
        # assert np.allclose(L2, m.res.onboundary)

    def test_dik_2D_axisymmetry(self):
        d = common.SquareWithCircle(hole=True)
        from fempy.models import Axisymmetry
        m = Axisymmetry(d)
        m.ev(10000, 0.2)
        m.gravity[:] = [0., -9.80655]
        m.rho[:] = 1
        #
        cijklb = m.cijkl.onboundary.subfield('__BOTTOM__')
        x = d.boundary.coors.ongauss - d.XC
        b = cijklb.domain
        n = b.normal
        m.dik['__BOTTOM__'] = np.einsum('...ijkl,...j,...l', cijklb, n, n)
        m.udik['__BOTTOM__', :, 1] = -np.abs(x['__BOTTOM__', :, 0]) * 0.1
        m.solve()
        # m.preview()
        assert np.allclose(m.jac_times_lhs, m.lop)

    def test_isotropy_3D(self):
        d = common.BoxWithBall(hole=False, order=2, elsize=0.2)
        m = elastic.LinearElastic3D(d)
        m.bcs['left', 0] = True
        m.bcs['bottom', 1] = True
        m.bcs['front+back', 2] = True
        m.u['front', 2] = 0.001
        m.ev(10000, 0.2)
        m.solve()

        e22 = 0.001
        e00 = m.u['right', 0].mean()
        e11 = m.u['top', 1].mean()

        assert np.allclose(-e00/e22, 0.2, rtol=1e-5)
        assert np.allclose(-e11/e22, 0.2, rtol=1e-5)

    def test_orthotropy_3D(self):
        d = common.BoxWithBall(hole=False, order=2, elsize=0.2)
        m = elastic.LinearElastic3D(d)
        m.bcs['left', 0] = True
        m.bcs['bottom', 1] = True
        m.bcs['front+back', 2] = True
        m.u['front', 2] = 0.001
        C = elastic.orthotropic_cijkl(1, 2, 3, 0.3, 0.5, 0.7, 2, 1, 4)
        m.cijkl3D[:, :] = C
        m.solve()
        # m.preview()

        e22 = 0.001
        e00 = m.u['right', 0].mean()
        e11 = m.u['top', 1].mean()

        assert np.allclose(-e00/e22, 0.5, rtol=1e-5)
        assert np.allclose(-e11/e22, 0.7, rtol=1e-5)

        # print(-e00/e22, 0.5)
        # print(-e11/e22, 0.7)

    def test_transverse_isotropy_plane_strain_isoplane(self):
        from fempy.geometry.shapes import Rectangle
        d = Rectangle(elsize=0.2).gmsh.domain(order=2)
        m = elastic.PlaneStrain(d)
        m.bcs['left', 0] = True
        m.bcs['bottom+top', 1] = True
        m.u['top', 1] = 0.001
        C = elastic.transverse_isotropic_cijkl(1, 2, 0.2, 0.35, 4, axis=3)
        m.cijkl3D[:, :] = C
        m.solve()
        e00_a = m.u['right', 0].mean()

        d = Rectangle(elsize=0.2).gmsh.domain(order=2)
        m = elastic.PlaneStrain(d)
        m.bcs['left+right', 0] = True
        m.bcs['bottom', 1] = True
        m.u['right', 0] = 0.001
        C = elastic.transverse_isotropic_cijkl(1, 2, 0.2, 0.35, 4, axis=3)
        m.cijkl3D[:, :] = C
        m.solve()
        e11_b = m.u['top', 1].mean()

        assert np.allclose(e00_a, e11_b)

    def test_transverse_isotropy_plane_strain_orthoplane(self):
        from fempy.geometry.shapes import Rectangle
        d = Rectangle(elsize=0.2).gmsh.domain(order=2)
        m = elastic.PlaneStrain(d)
        m.bcs['left', 0] = True
        m.bcs['bottom+top', 1] = True
        m.u['top', 1] = 0.001
        C = elastic.transverse_isotropic_cijkl(1, 2, 0.2, 0.35, 4, axis=1)
        m.cijkl3D[:, :] = C
        m.solve()
        e00_a = m.u['right', 0].mean()
        s_a = m.sigmaz.mean()

        d = Rectangle(elsize=0.2).gmsh.domain(order=2)
        m = elastic.PlaneStrain(d)
        m.bcs['left+right', 0] = True
        m.bcs['bottom', 1] = True
        m.u['right', 0] = 0.001
        C = elastic.transverse_isotropic_cijkl(1, 2, 0.2, 0.35, 4, axis=2)
        m.cijkl3D[:, :] = C
        m.solve()
        e11_b = m.u['top', 1].mean()
        s_b = m.sigmaz.mean()

        assert np.allclose(e00_a, e11_b)
        assert np.allclose(s_a, s_b)

    def test_tria_quad(self):
        from fempy.models.elastic import PlaneStrain
        m = PlaneStrain(common.Square(7), order=1)
        assert m.domain.etype.name == 'tria3'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.5925e-2)

        m = PlaneStrain(common.Square(7, order=2))
        assert m.domain.etype.name == 'tria6'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.5925e-2)

        m = PlaneStrain(common.Square(7, order=1, quads=True))
        assert m.domain.etype.name == 'quad4'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.5925e-2)

        m = PlaneStrain(common.Square(7, order=1.5, quads=True))
        assert m.domain.etype.name == 'quad8'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.5925e-2)

        m = PlaneStrain(common.Square(7, order=2, quads=True))
        assert m.domain.etype.name == 'quad9'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.5925e-2)

    def test_hexa_tetra(self):
        from fempy.models.elastic import LinearElastic3D
        m = LinearElastic3D(common.Box(7, order=1))
        assert m.domain.etype.name == 'tetr4'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__*__back__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.75e-2)

        m = LinearElastic3D(common.Box(7, order=2))
        assert m.domain.etype.name == 'tetr10'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__*__back__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.75e-2)

        m = LinearElastic3D(common.Box(7, order=1, hexa=True))
        assert m.domain.etype.name == 'hexa8'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__*__back__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.75e-2)

        m = LinearElastic3D(common.Box(7, order=1.5, hexa=True))
        assert m.domain.etype.name == 'hexa20'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__*__back__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.75e-2)

        m = LinearElastic3D(common.Box(7, order=2, hexa=True))
        assert m.domain.etype.name == 'hexa27'
        m.ev(20000, 0.3)
        m.bcs['__bottom__', 1] = True
        m.bcs['__bottom__*__left__*__back__'] = True
        m.p['__top__'] = -50.
        m.solve()
        assert np.allclose(m.u['__top__', 1], -1.75e-2)


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
