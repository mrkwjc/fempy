# -*- coding: utf-8 -*-
"""
Created on Fri Jun 10 19:09:58 2016

@author: mwojc
"""
import numpy as np
from scipy.optimize import newton_krylov
import linear


class NonLinearSolver(object):
    lsolver = linear.IterativeSolver

    def __init__(self, model, **options):
        self.model = model
        self.options = options
        self.lsolver = self.lsolver

    def __setattr__(self, name, value):
        if name == 'lsolver':
            m = self.model
            L = value
            value = L(m) if type(L) is type else L
        object.__setattr__(self, name, value)

    def residual(self, x=None):
        return self.lsolver.residual(x)

    def residual0(self, x=None):
        # clear residuals where solution is known
        r = self.residual(x)
        bcsr = self.model.bcs.ravel()
        n = len(bcsr)
        r[:n][bcsr] = 0.
        return r

    def callback(self, x, f=None):
        if hasattr(self.model, 'callback'):
            self.model.callback(x, f)
        #self.model.update(x)
        self.lsolver.update(x)  # without x should be ok

    def solve(self, **options):
        opts = self.options.copy()
        opts.update(options)

        self.lsolver.solve(maxiter=1)

        F = self.residual0
        x0 = self.lsolver.x  # x getter is here
        method = self.lsolver.method
        M = self.lsolver.M

        x = newton_krylov(F, x0, method=method, inner_M=M,
                          callback=self.callback, **opts)

        self.lsolver.x = x  # x setter is here
        return self.model.lhs.copy()


class NewtonKrylovSolver(NonLinearSolver):
    pass


class SimpleIterationSolver(NonLinearSolver):
    lsolver = linear.DirectSolver

    def solve(self, xtol=1e-5, maxiter=10, verbose=False, raise_error=False,
              **inner_opts):
        opts = {}
        for k, v in inner_opts.iteritems():
            if 'inner_' in k:
                opts[k[6:]] = v
            else:
                opts[k] = v
        m = self.model
        ls = self.lsolver
        x0 = ls.solve(**opts)
        for i in range(maxiter):
            ls.update()
            x = ls.solve(**opts)
            xdiff = np.abs(x - x0)[~m.bcs]
            xref = x[~m.bcs]
            xdiv = xdiff/xref
            if verbose:
                print '%s:   xtol: %10.5e' % (i, xdiv.max())
            if np.all(xdiv < xtol):
                if m.lhslm is not None:
                    return np.append(x.ravel(), m.lhslm)
                return x.ravel()
            x0 = x.copy()
        if raise_error:
            raise ValueError("No convergence in %s iterations" % maxiter)
        else:
            import warnings
            warnings.warn(("No convergence in %s iterations" % maxiter))


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
