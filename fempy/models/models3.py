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
# from scipy.sparse import linalg as splinalg
from fempy.solvers.linear import * #LGMRESSolver, DirectSolver, GMRESSolver
from scipy.optimize import newton_krylov
from scipy.sparse import linalg as splinalg
from scipy import sparse
import numpy as np


class Preconditioner(object):
    def __init__(self, model, **opts):
        self.model = model
        self.opts = opts

    def solver_setup(self, J0):
        self.solver = None

    def update(self, xall, f=None):
        m = self.model
        x, lmbd = self.model.nsolver.splitx(xall)
        J = m.J(x)
        B = m.B(x)
        r = m.r(x).ravel()
        if J is not None:
            J0 = J[~r]
            J0 = J0[:, ~r]
            self.J0 = J0
            self.solver_setup(J0)
        else:
            self.J0 = None
            self.solver = None
        if B is not None:
            B0 = B[:, ~r]
            self.B0 = B0
        else:
            self.B0 = None
        self.r = r
        self.n0 = len(r) - r.sum()
        self.nl = m.nlmbd

    @property
    def M0(self):
        if self.solver is not None:
            if isinstance(self.solver, (splinalg.LinearOperator,
                                        sparse.spmatrix)):
                return self.solver
            else:
                n0 = self.n0
                return splinalg.LinearOperator((n0, n0),
                                               matvec=self.solver.solve)
        else:
            return None


class NonePreconditioner(Preconditioner):
    def update(self, xall, f=None):
        m = self.model
        x, lmbd = self.model.nsolver.splitx(xall)
        B = m.B(x)
        r = m.r(x).ravel()
        self.J0 = None
        self.solver = None
        if B is not None:
            B0 = B[:, ~r]
            self.B0 = B0
        else:
            self.B0 = None
        self.r = r
        self.n0 = len(r) - r.sum()
        self.nl = m.nlmbd


class LUPreconditioner(Preconditioner):
    def solver_setup(self, J0):
        self.solver = splinalg.splu(J0, **self.opts)


class ILUPreconditioner(Preconditioner):
    def solver_setup(self, J0):
        self.solver = splinalg.spilu(J0, **self.opts)


class DiagPreconditioner(Preconditioner):
    def solver_setup(self, J0):
        M0 = J0.__class__(J0.shape, dtype=np.float)
        M0.setdiag(1./J0.diagonal())
        self.solver = M0


class NonLinearSolver(object):
    def __init__(self, model, lsolver=None, preconditioner=None, **opts):
        self.model = model
        if lsolver is None:
            lsolver = DirectSolver()
        if preconditioner is None:
            preconditioner = LUPreconditioner(model)
        self.lsolver = lsolver
        self.preconditioner = preconditioner
        self.opts = opts

    @property
    def xall(self):
        m = self.model
        nl = m.nlmbd
        if nl:
            if not m.lmbd:
                m.lmbd = np.zeros(nl)
        xall = self.joinx(m.x, m.lmbd)
        return xall

    @xall.setter
    def xall(self, xall):
        m = self.model
        x, lmbd = self.splitx(xall)
        m.x[:] = x.reshape(m.x.shape)
        if lmbd:
            if not m.lmbd:
                m.lmbd = lmbd
            else:
                m.lmbd[:] = lmbd

    def splitx(self, xall, field=True):
        m = self.model
        nl = m.nlmbd
        if nl:
            x = xall[:-nl]
            lmbd = xall[-nl:]
        else:
            x = xall
            lmbd = None
        if field:
            x = m.x.factory(x.reshape(m.x.shape))
        return x, lmbd

    def joinx(self, x, lmbd):
        if lmbd is not None:
            xall = np.append(x.ravel(), lmbd)
        else:
            xall = x.ravel()
        return xall

    def resall(self, xall):
        m = self.model
        x, lmbd = self.splitx(xall)
        res1 = m._resx(x)
        if lmbd is None:
            return res1
        B, c = m._lagrange(x)
        res2 = m._resxl(x, lmbd, B, c)
        res3 = m._resl(x, B, c)
        resall = self.joinx(res1+res2, res3)
        return resall

    def solve(self):
        raise NotImplementedError


class NewtonKrylov(NonLinearSolver):
    def solve(self):
        F = self.resall
        xin = self.xall
        method = self.lsolver.solvem
        M = self.preconditioner
        M.update(xin)
        opts = self.opts

        xall = newton_krylov(F, xin, method=method, inner_M=M, verbose=True, **opts)

        self.xall = xall
        return self.model.x.copy()


class Model(object):
    def __init__(self, domain, nsolver=None, **kwargs):
        self.domain = domain
        if nsolver is None:
            nsolver = NewtonKrylov(self)
        self.nsolver = nsolver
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
    def reac(self, x, res=None):
        if res is None:
            res = self._resx()
        np.zeros_like(res)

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

    def solve(self):
        return self.nsolver.solve()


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

    @property
    def epsigma(self):
        du = grad(self.u)
        eps = 0.5*(du + transpose(du))
        sigma = tensordot(self.cijkl, eps)
        return eps, sigma

#    def residual(self):
#        eps, sigma = self.epsigma
#        return integrate(sigma) - self.rhs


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
    u = m.solve()    
    eps, sigma = m.epsigma

    # View
    from fempy.view import FempyView
    d.coors += u*50  # add displacements to mesh
    view = FempyView(d, mesh_visible=True)
    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy', legend=True)
    # view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')
