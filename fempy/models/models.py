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
        self.init(domain, **kwargs)

    def init(self, domain, **kwargs):
        pass

    def update(self, lhs):
        self.lhs[:] = lhs.reshape(self.lhs.shape)

    @property
    def lhs(self):
        raise NotImplementedError

    @property
    def rhs(self):
        raise NotImplementedError

    @property
    def bcs(self):
        raise NotImplementedError

    @property
    def jac(self):
        return None

    @property
    def lop(self):
        J = self.jac
        if J is not None:
            lhs = self.lhs
            return J*lhs.ravel()
        else:
            raise NotImplementedError

    @property
    def jaclm(self):
        return None

    @property
    def rhslm(self):
        return None

    @property
    def lmbd(self):
        c = self.rhslm
        if c is not None:
            nl = len(c)
            if not hasattr(self, '_lmbd'):
                self._lmbd = np.zeros(nl)
            if self._lmbd is None:
                self._lmbd = np.zeros(nl)
            if len(self._lmbd) != nl:
                self._lmbd = np.zeros(nl)
        else:
            self._lmbd = None
        return self._lmbd

    @lmbd.setter
    def lmbd(self, lmbd):
        self._lmbd = lmbd

    @property
    def nlmbd(self):
        lmbd = self.lmbd
        if lmbd is None:
            return 0
        else:
            return len(lmbd)

    def _lagrange(self, lhs, B=None, c=None):
        if B is None:
            B = self.jaclm
        if c is None:
            c = self.rhslm
        return B, c

    def _resx(self, lhs):
        res = self.lop.ravel() - self.rhs.ravel()
        res[self.bcs.ravel()] = 0.
        return res

    def _resl(self, lhs, B=None, c=None):
        B, c = self._lagrange(lhs, B, c)
        if B is not None:
            return np.dot(B, lhs.ravel()) - c
        else:
            return None

    def _resxl(self, lhs, lmbd, B=None, c=None):
        B, c = self._lagrange(lhs, B, c)
        if B is not None:
            return np.dot(B.T, lmbd)
        else:
            return None

    @property
    def rxx(self):
        return self._resx(self.lhs)

    @property
    def rxlmbd(self):
        return self._resxl(self.lhs, self.lmbd)

    @property
    def rx(self):
        return self.rxx + self.rxlmbd

    @property
    def rlmbd(self):
        return self._resl(self.lhs)

    def nsolve(self, **opts):
        return self.nsolver.solve(**opts)

    def solve(self, **opts):
        return self.nsolve(**opts)


class LinearElasticModel(Model):
    def init(self, domain, **kwargs):
        self.domain = domain
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.u = nVector(d)           # unknown displacements
        self.f = nVector(d)           # right hand side forces
        self.res = nVector(d)         # residuals
        self.bc = nVector(d, False)  # Dirichlet boundary conditions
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

    @property
    def jaclm(self):
        B = np.ones((1, self.u.size)) + 100000*self.u.ravel()**2
        B[:, self.bcs.ravel()] = 0
        return B

    @property
    def rhslm(self):
        return np.ones(1)

    @property
    def lhs(self):
        return self.u

    @property
    def bcs(self):
        return self.bc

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
        u = self.lhs
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        return qform(self.cijkl, bu, bu)  # the same trial and test

    def epsigma(self, u):
        du = grad(u)
        eps = 0.5*(du + transpose(du))
        sigma = tensordot(self.cijkl, eps)
        return eps, sigma

    @property
    def lop(self):
        eps, sigma = self.epsigma(self.lhs)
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
