# -*- coding: utf-8 -*-
"""
Created on Fri Jun 10 19:09:58 2016

@author: mwojc
"""
import numpy as np
from scipy.optimize import newton_krylov
import linear


class NonLinearSolver(linear.IterativeSolver):
    def callback(self, x, f=None):
        if hasattr(self.model, 'callback'):
            self.model.callback(x, f)
        self.update(x)

    def solve(self, **options):
        self.lsolve(maxiter=1)
        # self.update()

        options = self.getopts(options)
        F = self.residual
        x0 = self.x
        method = self.method
        M = self.M

        x = newton_krylov(F, x0, method=method.method, inner_M=M,
                          callback=self.callback, **options)
        self.x = x


class NewtonKrylovSolver(NonLinearSolver):
    pass


class SimpleIterationSolver(NonLinearSolver):
    def solve(self, xtol=1e-5, maxiter=10, verbose=False, raise_error=False,
              **options):
        options = self.getopts(options)
        opts = {}
        for k, v in options.iteritems():
            if 'inner_' in k:
                opts[k[6:]] = v
        self.lsolve(**opts)
        x0 = self.x
        for i in range(maxiter):
            self.update()
            self.lsolve(**opts)
            x = self.x.copy()
            dxnorm = np.linalg.norm(np.abs(x - x0))
            if verbose:
                print '%s:   xtol: %s' % (i, dxnorm)
            if np.allclose(x, x0, rtol=xtol):
                return
            x0 = x.copy()
        if raise_error:
            raise ValueError("No convergence in %s iterations" % maxiter)
        else:
            import warnings
            warnings.warn(("No convergence in %s iterations" % maxiter))


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
