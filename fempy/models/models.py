# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.physics import LinearElastic
from fempy.fields.nfields import nVector
from fempy.fields.gfields import gScalar, gVector, gTensor4, gField
from fempy.fields.operators import dot, grad, nabla, operator, onboundary
from fempy.fields.operators import qform, lform
from fempy.fields.algebra import transpose, tensordot
# from scipy.sparse import linalg as splinalg
from fempy.solvers.direct import LUSolver
from scipy.optimize import newton_krylov
import numpy as np


class ModelSolverLU(object):
    def __init__(self, model, **kwargs):
        self.model = model
        self.lsolver = LUSolver(model.jac, model.bcs, **kwargs)

    def update(self, **kwargs):
        self.lsolver.setup(self.model.jac, self.model.bcs, **kwargs)

    def lsolve(self, **kwargs):
        x = self.model.lhs.copy()
        b = self.model.rhs
        lagrange = self.model.lagrange
        x = self.lsolver.solve(b, x, lagrange=lagrange, **kwargs)
        return x

    def _updatex(self, x=None):
        if u is not None:
            self.model.lhs[~self.model.bcs] = x
        self.model.update()

    def _residual_rhs(self, x):
        self._updatex(x)
        return self.model.residual().ravel()[~self.model.bcs.ravel()]

    def _callback(self, x, f):
        self._updatex(x)
        self.update()

    def nsolve(self, **kwargs):
        F = self._residual
        xin = self.lhs[~self.bcs].ravel()
        method = self.solver.nsolve
        cb = self._callback

        xout = newton_krylov(F, xin, method=method, callback=cb, **kwargs)

        self.lhs[~self.bcs] = xout
        return self.lhs.copy()
    
#    def solve(self, **kwargs):
        

    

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

    def update(self, lhs=None):
        """ Update solution and (possibly) fields and operators.
        """
        if lhs is not None:
            self.lhs[:] = lhs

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

    def residual(self, lhs=None):
        self.update(lhs)
        return self.jac * self.lhs.ravel() - self.rhs.ravel()

    def lusetup(self, **kwargs):
        self.solver = LUSolver(self.jac, self.bcs, self.lagrange, **kwargs)

    def lusolve(self, **kwargs):
        x, r = self.solver.solve(self.rhs, self.lhs, residuals=True, **kwargs)
        self.lhs[:] = x
        self.res[:] = r
        if self.lagrange is not None:
            self.lmbd = self.solver.lmbd
        return x, r

    def solve(self, *args, **kwargs):
        self.lusetup(*args, **kwargs)
        return self.lusolve()

    def _update(self, u=None, f=None):
        """ Update only unknowns.
        """
        if u is not None:
            self.lhs[~self.bcs] = u
        self.update()

    def _residual(self, u):
        self._update(u)
        bcsr = self.bcs.ravel()
        res = self.residual().ravel()[~bcsr]
#        if self.solver.lagrange is not None:
#            #self.solver.lagrange = self.lagrange
#            self.solve()
#            lmbd = self.solver.lmbd
#            res += np.dot(self.solver.B0T, lmbd).ravel()
#            print lmbd, u[100], res[100]
        return res

    def _callback(self, u=None, f=None):
        self._update(u, f)
        self.solve()

    def nsolve(self, **kwargs):
        self._callback()

        F = self._residual
        xin = self.lhs[~self.bcs].ravel()
        method = self.solver.nsolve
        cb = self._callback

        xout = newton_krylov(F, xin, method=method, callback=cb, **kwargs)

        self.lhs[~self.bcs] = xout
        return self.lhs.copy()

    def _callback_lagrange(self, u=None, f=None):
        self.solve()

    def _residual_lagrange(self, ulmbd):
        n = len(self.lhs[~self.bcs])
        u, lmbd = ulmbd[:n], ulmbd[n:]
        res = self._residual(u)
        B, c = self.lagrange
        B0 = B[:, ~self.bcs.ravel()]  # dense matrix k x n
        B0T = B0.T
        #self.solver.lagrange = self.lagrange
        # self.solve()
        # print lmbd
        res += np.dot(B0T, lmbd).ravel()
        reslmbd = np.dot(B0, u) - c   
        return np.append(res, reslmbd)

    def nsolve_lagrange(self, **kwargs):
        self._callback()

        F = self._residual_lagrange
        xin = self.lhs[~self.bcs].ravel()
        xin = np.append(xin, np.zeros_like(self.lmbd))
        method = self.solver.nsolve
        cb = self._callback_lagrange

        n = len(self.lhs[~self.bcs])
        xout = newton_krylov(F, xin, method=method, callback=cb, **kwargs)

        n = len(self.lhs[~self.bcs])
        self.lhs[~self.bcs] = xout[:n]
        self.lmbd = xout[n:]
        return self.lhs.copy()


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
        B = np.ones((1, self.u.size)) + 10*self.lhs.ravel()  # Three additional equations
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

#    def residual(self, u):
#        nu = nabla(self.u)
#        bu = 0.5*(nu + transpose(nu))  # small strain operator
#        return lform(self.sigma, bu)

if __name__ == "__main__":
    from fempy.geometry.shapes import Rectangle
    d = Rectangle(elsize_factor=0.5).gmsh.domain(1)
    m = LinearElasticModel(d)
    m.cijkl[:] = LinearElastic(20000., 0.3).c(2)

    #m.rho[:] = 2.
    #m.gravity[:] = [0., -9.81]
    #m.p['left, right'] = 10.
    #m.t['top'] = 10.
    #m.q['top'] = [0, 10]

    m.u['top', 1] = -0.005
    m.bcs['top', 1] = True
    m.bcs['bottom'] = True

    #s = LUSolver(m)

    #for i in range(5):
    #    u, res = m.solve()
    #u1, res = m.solve()
    u = m.nsolve_lagrange(verbose=True, maxiter=100)
    eps, sigma = m.epsigma

    # View
    from fempy.view import FempyView
    #d.coors += u #*500  # add displacements to mesh
    view = FempyView(d, mesh_visible=True)
    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy', legend=True)
    # view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')
