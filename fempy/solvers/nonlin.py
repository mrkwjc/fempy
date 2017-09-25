# -*- coding: utf-8 -*-
"""
Created on Fri Jun 10 19:09:58 2016

@author: mwojc
"""
from scipy.optimize import newton_krylov
from linear import IterativeSolver


class NonLinearSolver(object):
    lsolver = IterativeSolver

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

    def callback(self, x, f):
        if hasattr(self.model, 'callback'):
            self.model.callback(x, f)
        self.lsolver.update(x)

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


class NewtonKrylov(NonLinearSolver):
    pass


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
