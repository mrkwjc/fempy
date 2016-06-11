# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.physics import LinearElastic
from fempy.fields.nfields import nVector
from fempy.fields.gfields import gScalar, gVector, gTensor4, gField
from fempy.fields.operators import dot, grad, nabla, operator, onboundary
from fempy.fields.operators import qform, lform, integrate
from fempy.fields.algebra import transpose, tensordot
from fempy.solvers.precon import LUPreconditioner
from fempy.solvers.linear import LGMRESSolver
from fempy.solvers.nonlin import NewtonKrylov
import numpy as np


class Model(object):
    def __init__(self, domain, **kwargs):
        self.domain = domain
        self.preconditioner = LUPreconditioner(self)
        self.lsolver = LGMRESSolver()
        self.nsolver = NewtonKrylov(self)
        self.init(**kwargs)

    def init(self, **kwargs):
        pass

    @property
    def x(self):
        raise NotImplementedError

    @property
    def nlmbd(self):
        c = self.c(self.x)
        if c is not None:
            nl = len(c)
            if not hasattr(self, 'lmbd'):
                self.lmbd = np.zeros(nl)
            if self.lmbd is None:
                self.lmbd = np.zeros(nl)
            if len(self.lmbd) != nl:
                self.lmbd = np.zeros(nl)
        else:
            nl = 0
            self.lmbd = None
        return nl

    def r(self, x):
        return np.zeros_like(x, dtype=np.bool)

    def J(self, x):
        return None

    def R(self, x):
        J = self.J(x)
        if J is not None:
            return J*x.ravel()
        else:
            raise NotImplementedError

    def b(self, x):
        return np.zeros_like(x)

    def B(self, x):
        return None

    def c(self, x):
        return None

    def _lagrange(self, x, B=None, c=None):
        if B is None:
            B = self.B(x)
        if c is None:
            c = self.c(x)
        return B, c

    def _resx(self, x):
        res = self.R(x).ravel() - self.b(x).ravel()
        res[self.r(x).ravel()] = 0.
        return res

    def _resl(self, x, B=None, c=None):
        B, c = self._lagrange(x, B, c)
        if B is not None:
            return np.dot(B, x.ravel()) - c
        else:
            return None

    def _resxl(self, x, lmbd, B=None, c=None):
        B, c = self._lagrange(x, B, c)
        if B is not None:
            return np.dot(B.T, lmbd)
        else:
            return None

    @property
    def rxx(self):
        return self._resx(self.x)

    @property
    def rxlmbd(self):
        return self._resxl(self.x, self.lmbd)

    @property
    def rx(self):
        return self.rxx + self.rxlmbd

    @property
    def rlmbd(self):
        return self._resl(self.x)

    def nsolve(self, **opts):
        return self.nsolver.solve(**opts)

    def solve(self, **opts):
        return self.nsolve(**opts)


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
        if b is not None:
            self.p = gScalar(b)           # normal pressures on boundary
            self.t = gScalar(b)           # tangential pressures on boundary
            if d.ndime == 3:
                self.t = gField(b, [0, 0.])
            self.q = gVector(b)           # pressures on global coordinates

    def B(self, x):
        B = np.ones((1, self.u.size)) + 100000*x.ravel()**2
        B[:, self.bcs.ravel()] = 0
        return B

    def c(self, x):
        return np.ones(1)

    @property
    def x(self):
        return self.u

    def r(self, x):
        return self.bcs

    def b(self, x):
        u = x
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

    def J(self, x):
        # Assemble stiffness matrix
        u = x
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        return qform(self.cijkl, bu, bu)  # the same trial and test

    def epsigma(self, u):
        du = grad(u)
        eps = 0.5*(du + transpose(du))
        sigma = tensordot(self.cijkl, eps)
        return eps, sigma

    def R(self, x):
        eps, sigma = self.epsigma(x)
        return integrate(sigma)


if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangle
    d = Rectangle(elsize_factor=0.5).gmsh.domain(1)
    m = LinearElasticModel(d)
    m.cijkl[:] = LinearElastic(20000., 0.3).c(2)

    m.rho[:] = 2.
    m.gravity[:] = [0., -9.81]
    #m.p['left, right'] = 10.
    #m.t['top'] = 10.
    #m.q['top'] = [0, 10]

#    m.u['top', 1] = -0.005
#    m.bcs['top', 1] = True
    m.bcs['bottom'] = True

    #s = LUSolver(m)
    
    # for i in range(21):
    #    u, res = m.solve()
    #u1, res = m.solve()
    #u = m.nsolve_lagrange(verbose=True, maxiter=100)
    #s = ModelSolverLU(m)
    #u = s.solve(verbose=True)
    #s = NonLinearSolver(m)
    #u = s.solve()
    u = m.solve(verbose = True)    
    eps, sigma = m.epsigma(u)

    # View
    from fempy.view import FempyView
    d.coors += u*50  # add displacements to mesh
    view = FempyView(d, mesh_visible=True)
    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy', legend=True)
    # view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')
