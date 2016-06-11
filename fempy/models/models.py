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
from fempy.solvers.direct import LgmresSolver as LUSolver
from scipy.optimize import newton_krylov
from scipy.sparse import linalg as splinalg
import numpy as np





class NonLinearSolver(object):
    def __init__(self, model, lsolver=None, **kwargs):
        self.model = model
        self.lsolver = LUSolver(model.jac, model.bcs, model.lagrange, **kwargs)
        # self.options = options

    def lsetup(self):
        m = self.model
        l = self.lsolver
        m.update()
        l.setup(m.jac, m.bcs, m.lagrange)

    def lsolve(self):
        m = self.model
        l = self.lsolver
        x = m.lhs.copy()
        b = m.rhs
        x = l.solve(b, x)
        m.lhs[:] = x
        if l.lagrange is not None:
            m.lmbd = l.lmbd
        return x

    def _residual(self, x):
        m = self.model
        l = self.lsolver
        if l.lagrange is None:
            m.lhs[~m.bcs] = x
            res = m.residual().ravel()[~m.bcs.ravel()]
        else:
            x, lmbd = x[:l.n0], x[l.n0:]
            m.lhs[~m.bcs] = x
            res = m.residual().ravel()[~m.bcs.ravel()]
            # Get LM originated residuals
            # x related
            B, c = m.lagrange
            B0 = B[:, ~m.bcs.ravel()]  # dense matrix k x n
            B0T = B0.T
            res += np.dot(B0T, lmbd).ravel()
            # lmbd related
            cres = np.dot(B0, x) - c
            #  Final residual
            res = np.append(res, cres)
        return res

    def _lsolve(self, A, b0, x0=None, **kwargs):
        l = self.lsolver
        if l.lagrange is None:
            x = l._solve(b0, x0, **kwargs)
        else:
            b0, cres = b0[:l.n0], b0[l.n0:]
            B, c = l.lagrange
            l.lagrange = B, cres
            if x0 is None:
                x0 = np.zeros_like(b0)
            x = l._solve_lagrange(b0, x0, **kwargs)
            x = np.append(x, l.lmbd)
        return x, 0

    def _update(self, x, f):
        m = self.model
        l = self.lsolver

        if l.lagrange is None:
            m.lhs[~m.bcs] = x
        else:
            x, lmbd = x[:l.n0], x[l.n0:]
            m.lhs[~m.bcs] = x
            m.lmbd = lmbd
        self.lsetup()

    def solve(self, **kwargs):
        self.lsetup()
        m = self.model
        l = self.lsolver

        F = self._residual
        method = self._lsolve
        update = self._update

        xin = m.lhs[~m.bcs].copy()
        if l.lagrange is not None:
            xin = np.append(xin, l.lmbd)  # TODO: lmbd starting point?

        xout = newton_krylov(F, xin, method=method, callback=update, **kwargs)

        if l.lagrange is None:
            m.lhs[~m.bcs] = xout
        else:
            xout, lmbd = xout[:l.n0], xout[l.n0:]
            m.lhs[~m.bcs] = xout
            m.lmbd = lmbd
        return m.lhs.copy()

    def ssolve(self, xtol=1e-5, maxiter=100, **kwargs):
        m = self.model
        self.lsetup()
        x0 = self.lsolve()
        for i in range(maxiter):
            self.lsetup()
            x = self.lsolve()
            xdiff = np.abs(x - x0)[~m.bcs]
            xref = x[~m.bcs]
            xdiv = xdiff/xref
            print '%s:   xtol: %10.5e' % (i, xdiv.max())
            if np.all(xdiv < xtol):
                return x
            x0 = x.copy()
        raise ValueError("No convergence in %s iterations" % maxiter)


class Model(object):
    def __init__(self, domain, *args, **kwargs):
        self.domain = domain
        self.init(*args, **kwargs)

    def init(self, *args, **kwargs):
        """ Define all necessary data fields and opertators here
        """
        pass

    def setup(self, *args, **kwargs):
        """ Prepare here data fields for calculation.
        """
        pass

    def update(self):
        """ Update solution and (possibly) fields and operators.
        """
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

    @property
    def ijac(self):
        return None

    @property
    def lagrange(self):
        return None

    def A(self, lhs):
        return self.jac * lhs.ravel()
        
#    def operator(self, lhs):
#        return self.jac * lhs.ravel()

    def residual(self):
        raise NotImplementedError
        # return self.jac * self.lhs.ravel() - self.rhs.ravel()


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

    @property
    def lagrange(self):
        #B = np.random.rand(3, self.u.size)  # Three additional equations
        #c = np.random.rand(3)  # right hand side for them
        B = np.ones((1, self.u.size)) + 100000*self.lhs.ravel()**2  # Three additional equations
        #B = np.ones((1, self.u.size)) + 100*self.lhs.ravel()  # Three additional equations
        c = np.ones(1)  # right hand side for them
        B[:, self.bcs.ravel()] = 0
        B[:, self.bcs.ravel()] = 0
        return B, c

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

    def residual(self):
        eps, sigma = self.epsigma
        return integrate(sigma) - self.rhs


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

    #m.u['top', 1] = -0.005
    #m.bcs['top', 1] = True
    m.bcs['bottom'] = True

    #s = LUSolver(m)

    # for i in range(21):
    #    u, res = m.solve()
    #u1, res = m.solve()
    #u = m.nsolve_lagrange(verbose=True, maxiter=100)
    #s = ModelSolverLU(m)
    #u = s.solve(verbose=True)
    s = NonLinearSolver(m)
    u = s.solve(verbose=True)
    eps, sigma = m.epsigma

    # View
    from fempy.view import FempyView
    #d.coors += u #*500  # add displacements to mesh
    view = FempyView(d, mesh_visible=True)
    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy', legend=True)
    # view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')
