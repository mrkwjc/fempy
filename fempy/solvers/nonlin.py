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
#        if not hasattr(self, 'K'):  # not initialized yet?
#            self.update()
        self.lsolve(maxiter=1)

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


#class SimpleIterationSolver(NonLinearSolver):
#    lsolver = linear.DirectSolver
#
#    def solve(self, xtol=1e-5, maxiter=10, verbose=False, raise_error=False,
#              **inner_opts):
#        opts = {}
#        for k, v in inner_opts.iteritems():
#            if 'inner_' in k:
#                opts[k[6:]] = v
#            else:
#                opts[k] = v
#        m = self.model
#        ls = self.lsolver
#        x0 = ls.solve(**opts)
#        for i in range(maxiter):
#            ls.update()
#            x = ls.solve(**opts)
#            xdiff = np.abs(x - x0)[~m.bcs]
#            xref = x[~m.bcs]
#            xdiv = xdiff/xref
#            if verbose:
#                print '%s:   xtol: %10.5e' % (i, xdiv.max())
#            if np.all(xdiv < xtol):
#                if m.lhslm is not None:
#                    return np.append(x.ravel(), m.lhslm)
#                return x.ravel()
#            x0 = x.copy()
#        if raise_error:
#            raise ValueError("No convergence in %s iterations" % maxiter)
#        else:
#            import warnings
#            warnings.warn(("No convergence in %s iterations" % maxiter))


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
