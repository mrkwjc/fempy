# -*- coding: utf-8 -*-
"""
Created on Wed May 18 12:07:58 2016

@author: mwojc
"""
from fempy.models.models import Model
from fempy.fields.nfields import nScalar
from fempy.fields.gfields import gScalar, gTensor
from fempy.fields.operators import dot, grad, operator, onboundary, nabla
from fempy.fields.operators import qform, lform, integrate, onnodes, ongauss
import numpy as np


class Heat(Model):
    def init(self, domain, **kwargs):
        self.domain = domain
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.T = nScalar(d)           # unknown temperature
        self.bcs = nScalar(d, False)  # Dirichlet boundary conditions mask
        # on domain integration points
        self.kij = gTensor(d)         # heat conductivity
        self.cp = gScalar(d)          # heat capacity at constant pressure
        self.rho = gScalar(d)         # material density
        self.h = gScalar(d)           # heat source
        # on boundary
        self.q = gScalar(b)           # right hand side explicit flux
        self.Text = gScalar(b)        # external temperature on boundary
        self.alpha = gScalar(b)       # heat transfer coefficient
        self.beta = 5.67036713131e-8  # W/(m**2 * K**4) - Stefan-Boltzmann
        self.epsilon = gScalar(b)     # surface emissivity

#
#    def kij_(self, T, t):
#        T = ongauss(nScalar(self.domain, T))
#        kij = self.kij
#        T0 = 293.15; k0 = 1.4
#        T1 = 1273.15; k1 = 1.0
#        a = (k1 - k0) / (T1 - T0)
#        I = np.eye(self.domain.ndime)
#
#        kij[..., 0, 0] = k0 + a * (T - T0)
#        kij[..., 1, 1] = k0 + a * (T - T0)
#        kij[T <= T0] = I * k0
#        kij[T >= T1] = I * k1

#    def dkij(self):
#        dkij = np.zeros_like(self.kij)
#        T0 = 293.15; k0 = 1.4
#        T1 = 1273.15; k1 = 1.0
#        a = (k1 - k0) / (T1 - T0)
#        dkij[..., 0, 0] = a
#        dkij[..., 1, 1] = a
#        return dkij

    def kij_from_scalar(self, k, egroups=None):
        """
        Set kij diagonal with isotropic scalar conductivity value
        """
        n = range(self.domain.ndime)
        kij = np.eye(n) * k
        if egroups is None:
            self.kij[:] = kij
        else:
            self.kij[egroups] = kij

    @property
    def gamma(self):
        Tp = self.T  # if not hasattr(self, 'Tp') else self.Tp
        Tb = ongauss(onboundary(Tp))
        Te = self.Text
        b = self.beta
        e = self.epsilon
        gamma = (Tb**3 + Te*(Tb**2) + (Te**2)*Tb + Te**3) * b * e
        return gamma

    @property
    def lhs(self):
        return self.T

    @property
    def rhs(self):
        # print 'called rhs'
        T = self.T
        Tb = onboundary(T)
        # Assemble sources
        source = dot(self.rho, self.h)
        qs = -lform(source, operator(T))
        # Assemble convective heat transfer on boundary
        transfer = dot(-self.alpha, self.Text)  # ongauss(Tb) - self.Text)
        qt = -lform(transfer, operator(Tb))
        # Assemble radiation at boundary
        radiation = dot(-self.gamma, self.Text)
        qr = -lform(radiation, operator(Tb))
        return -lform(self.q) + qs + qt + qr

    @property
    def jac(self):
        # print 'called jac'
        K1 = qform(self.kij, nabla(self.T))
        K2 = qform(self.alpha, operator(onboundary(self.T)))
        K3 = qform(self.gamma, operator(onboundary(self.T)))
        # print self.T[0]
        return K1 + K2 + K3  # the same trial and test

    @property
    def gradT(self):
        return grad(self.T)

    @property
    def Q(self):
        return -dot(self.kij, self.gradT)

    @property
    def lop(self):
        # print 'called lop'
        L1 = -integrate(self.Q)
        L2 = lform(dot(self.alpha, ongauss(onboundary(self.T))))
        L3 = lform(dot(self.gamma, ongauss(onboundary(self.T))))
        # print L3[0]
        return L1 + L2 + L3

#    def preview(self):
#        from fempy.view import FempyView
#        view = FempyView(self.domain, mesh_visible=False)
#        view.point_scalars(self.T, name='T')
#        view.point_vectors(onnodes(self.Q), name='Q',
#                           scale_factor=0.005,
#                           color_mode='no_color')

#    @property
#    def jaclm(self):
#        B = np.zeros_like(self.T)
#        B['bottom_right'] = 1.
#        B['top_right'] = -5.
#        return np.array([B])
#
#    @property
#    def rhslm(self):
#        rhslm = np.zeros(1)
#        rhslm[:] = 10
#        return rhslm


if __name__ == '__main__':
#    from fempy.testing import testmodule
#    testmodule(__file__, '-v')

    def test_p2():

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

        m.T[:] = 293.15
        m.bcs['left'] = True
        # m.update(m.T)
        from fempy.solvers import linear
        m.solver.lsolver = linear.UmfpackSolver
        m.solve(verbose=True)
        m.preview()
        return m

    def test_s1():
        from fempy.geometry import Rectangle
        d = Rectangle(0.3, 0.1, elsize_factor=0.5).gmsh.domain(order=2)
        m = Heat(d)
        m.kij[:] = gTensor(d, [[1., 0], [0, 1.]])

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        m.solve(verbose=True)
        m.preview()
        return m

    def test_p2_3D():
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
        d = g.domain(order=2)
        m = Heat(d)
        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left+bottom'] = 8.
        m.epsilon['left+bottom'] = 0.85
        m.Text['left+bottom'] = 293.15

        m.alpha['right+top'] = 25.
        m.epsilon['right+top'] = 0.85
        m.Text['right+top'] = 1273.15

        m.solve(verbose=True)
        m.preview()
        return m

    def test_s1_3D():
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
        d = g.domain(order=2)
        m = Heat(d)
        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left'] = 8.
        m.epsilon['left'] = 0.85
        m.Text['left'] = 293.15

        m.alpha['right'] = 25.
        m.epsilon['right'] = 0.85
        m.Text['right'] = 1273.15

        m.solve(verbose=True)
        m.preview()
        return m

    def test_3D():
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
        d = g.domain(order=2)
        m = Heat(d)
        m.kij[:] = [[1., 0, 0], [0, 1., 0], [0, 0, 1.]]

        m.alpha['left+bottom+front'] = 8.
        m.epsilon['left+bottom+front'] = 0.85
        m.Text['left+bottom+front'] = 293.15

        m.alpha['right+top+back'] = 25.
        m.epsilon['right+top+back'] = 0.85
        m.Text['right+top+back'] = 1273.15

        m.solve(verbose=True)
        m.preview()
        return m

    def test_1D():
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

        m.solve(verbose=True)
        m.preview()
        return m

    # test_s1()
    m = test_p2()
    #test_s1_3D()
    #m = test_p2_3D()
    # m = test_3D()
    #test_1D()
