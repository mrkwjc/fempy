# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.physics import LinearElastic
from fempy.fields.nfields import nVector
from fempy.fields.gfields import gScalar, gVector, gTensor4
from fempy.fields.operators import dot, grad, nabla, operator, onboundary
from fempy.fields.operators import qform, lform
from fempy.fields.algebra import transpose, tensordot
# from scipy.sparse import linalg as splinalg
from fempy.solvers.direct import LUSolver


class Model(object):
    def __init__(self, domain, *args, **kwargs):
        self.domain = domain
        self.init(*args, **kwargs)
        self.setup(*args, **kwargs)

    def init(self, *args, **kwargs):
        pass

    @property
    def lhs(self):
        raise NotImplementedError

    @property
    def rhs(self):
        raise NotImplementedError

    @property
    def jac(self):
        return None

    def setup(self, *args, **kwargs):
        pass

    def update(self):
        raise NotImplementedError

    def lusetup(self, **kwargs):
        self.solver = LUSolver(self.jac, self.bcs, **kwargs)

    def lusolve(self, **kwargs):
        x, r = self.solver.solve(self.rhs, self.lhs, residuals=True, **kwargs)
        self.lhs[:] = x
        self.res[:] = r
        return x, r

    def solve(self, *args, **kwargs):
        self.lusetup(*args, **kwargs)
        return self.lusolve()


class LinearElasticModel(Model):
    def init(self):
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.u = nVector(d)           # unknown displacements
        self.f = nVector(d)           # right hand side forces
        self.res = nVector(d)         # residuals
        self.bcs = nVector(d, False)  # Dirichlet boundary conditions
        # on domain integration points
        self.cijkl = gTensor4(d)      # material tensor
        self.rho = gScalar(d)         # material density
        self.gravity = gVector(d)     # gravity vector
        # on boundary integration points
        self.p = gScalar(b)           # normal pressures on boundary
        self.t = gScalar(b)           # tangential pressures on boundary
        self.q = gVector(b)           # surface pressures on global coordinates

    @property
    def lhs(self):
        return self.u

    @property
    def rhs(self):
        u = self.u
        b = self.domain.boundary
        # Assemble body forces - weight
        weight = dot(self.rho, self.gravity)
        fw = lform(weight, operator(u))
        # Assemble normal boundary pressures
        npress = dot(self.p, b.normal)
        fn = lform(npress, operator(onboundary(u)))
        # Assemble tangential boundary pressures
        tpress = dot(self.t, b.tangent)
        ft = lform(tpress, operator(onboundary(u)))
        # Assemble surface pressures defined directly on Cartesian coordinates
        fq = lform(self.q, operator(onboundary(u)))
        return self.f + fw + fn + ft + fq

    @property
    def jac(self):
        # Assemble stiffness matrix
        nu = nabla(self.u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        return qform(self.cijkl, bu, bu)  # the same trial and test

    @property
    def epsigma(self):
        du = grad(self.lhs)
        eps = 0.5*(du + transpose(du))
        sigma = tensordot(self.cijkl, eps)
        return eps, sigma

#    def residual(self, u):
#        nu = nabla(self.u)
#        bu = 0.5*(nu + transpose(nu))  # small strain operator
#        return lform(self.sigma, bu)

if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangle
    d = Rectangle(elsize_factor=0.5).gmsh.domain(1)
    m = LinearElasticModel(d)
    m.cijkl[:] = LinearElastic(20000., 0.3).c(2)

    m.rho[:] = 2.
    m.gravity[:] = [0., -9.81]
    #m.p['left, right'] = 10.
    #m.t['top'] = 10.
    m.q['top'] = [0, 10]

    m.u['top', 1] = -0.0005
    m.bcs['top', 1] = True
    m.bcs['bottom'] = True

    u, res = m.solve()
    eps, sigma = m.epsigma

    # View
    from fempy.view import FempyView
    d.coors += u*500  # add displacements to mesh
    view = FempyView(d, mesh_visible=True)
    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy', legend=True)
    # view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')
