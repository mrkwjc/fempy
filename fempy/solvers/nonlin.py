# -*- coding: utf-8 -*-
"""
Created on Fri Jun 10 19:09:58 2016

@author: mwojc
"""
from scipy.optimize import newton_krylov
from scipy.optimize.nonlin import Jacobian, nonlin_solve
import numpy as np


class MyJacobian(Jacobian):
    def __init__(self, model):
        self.model = model

    def update(self, x, F):
        # print 'updated'
        self.model.preconditioner.update(x, F)

    def _split(self, v):
        nlmbd = self.model.nlmbd
        bcsr = self.model.bcs.ravel()
        b = v
        rhslm = None
        if nlmbd > 0:
            b = v[:nlmbd]
            rhslm = v[nlmbd:]
        b0 = b[~bcsr]
        bbcs = b[bcsr]
        return b, b0, bbcs, rhslm

    def _join(self, x0, xbcs, lmbd):
        bcsr = self.model.bcs.ravel()
        x = np.zeros_like(bcsr, dtype=np.float)
        x[~bcsr] = x0
        x[bcsr] = xbcs
        if lmbd is not None:
            return np.append(x, lmbd)
        return x

    def solve(self, v, tol=0.):
        # print 'solved'
        b, b0, bbcs, rhslm = self._split(v)
        p = self.model.preconditioner
        A0 = p.J0 if p.J0 is not None else p.A0
        M0 = p.M0
        B0 = p.B0
        x0 = self.model.lsolver.solve(A0, b0, x0=None,
                                      M0=M0, B0=B0, c=rhslm, tol=tol)
        lmbd = self.model.lsolver.lmbd
        xbcs = self.model.lhs[self.model.bcs]
        xbcs[:] = 0
        x = self._join(x0, xbcs, lmbd)
        return x

    def matvec(self, x):
        p = self.model.preconditioner
        return p.Jall * x
#        x, x0, xbcs, lmbd = self._split(x)
#        p = self.model.preconditioner
#        # xbcs[:] = self.model.lhs[p.bcsr]
#        if p.J0 is not None:
#            bbcs1 = p.Jbcs * xbcs
#            bbcs2 = p.Jbcs.T * x
#            b0 = p.J0 * x0 + bbcs1[~p.bcsr]
#            bbcs = bbcs2 + bbcs1[p.bcsr]
#        else:
#            xtmp = self.model.lhs.copy()
#            self.model.lhs[:] = x.reshape(self.model.lhs.shape)
#            b = self.model.lop
#            self.model.lhs[:] = xtmp
#            b0 = b[~p.bcsr]
#            bbcs = b[p.bcsr]
#        if p.B0 is not None:


class NewtonRaphson(object):
    def __init__(self, model, **opts):
        self.model = model
        self.options = opts

    def solve(self, eps=1e-5, maxiter=100, maxval=10000., **opts):
        m = self.model
        x0 = m.xall    # initial point
        f = m.resall   # residuals
        # newton-raphson algorithm
        N = 0
        xx = x0
        fxx = f(xx)
        while N < maxiter:
            print 'Iteration: %i' % (N + 1)  #, xx[0], fxx[0]
            m.preconditioner.update()
            xn = xx - 0.85*m.preconditioner*fxx  # #0.85*m.lsolve(fxx, xx) #* 0.81
            fxn = f(xn)
            if (abs(fxn) < eps).all():
                return xn
            if (abs(fxx) > maxval).all():
                print 'Solution diverges at iteration: %i' % (N + 1)
                break
            N += 1
            xx = xn.copy()
            fxx = fxn.copy()
        print 'No convergence'
        return xx


class NonLinearSolver(object):
    def __init__(self, model, **opts):
        self.model = model
        self.options = opts

    def solve(self, **opts):
        raise NotImplementedError

    def callback(self, x, f):
        self.model.lsolver.update(x)


class NewtonSolver(NonLinearSolver):
    def __init__(self, model, **opts):
        self.model = model
        self.options = opts

#    def resall(self, xall):
#        self.model.xall = xall
#        


    def solve(self, **opts):
        m = self.model
        F = m.resall
        xin = m.xall
        jac = MyJacobian(m)
        jac.update(xin, F)
        options = self.options.copy()
        options.update(opts)
        xall = nonlin_solve(F, xin, 'krylov', callback=self.callback, **options)
        return xall


class NewtonKrylov(NonLinearSolver):
    def solve(self, **opts):
        # print 'called nsolve'
        m = self.model
        F = m.resall
        xin = m.xall
        method = m.lsolver.method
        M = m.lsolver.preconditioner.M # ten sam!
        options = self.options.copy()
        options.update(opts)

        # print 'calling N-K'
        xall = newton_krylov(F, xin, method=method, inner_M=M,
                             callback=self.callback, **options)

        return xall


class SimpleIteration(NonLinearSolver):
    def solve(self, xtol=1e-5, maxiter=100, verbose=False, **inner_opts):
        m = self.model
        x0 = m.lsolve(**inner_opts)
        for i in range(maxiter):
            x = m.lsolve(**inner_opts)
            xdiff = np.abs(x - x0)[~m.bcs]
            xref = x[~m.bcs]
            xdiv = xdiff/xref
            if verbose:
                print '%s:   xtol: %10.5e' % (i, xdiv.max())
            if np.all(xdiv < xtol):
                if m.lsolver.lmbd is not None:
                    return np.append(x.ravel(), m.lsolver.lmbd)
                return x.ravel()
            x0 = x.copy()
        raise ValueError("No convergence in %s iterations" % maxiter)


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
