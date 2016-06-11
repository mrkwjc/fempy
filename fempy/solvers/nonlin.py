# -*- coding: utf-8 -*-
"""
Created on Fri Jun 10 19:09:58 2016

@author: mwojc
"""
from scipy.optimize import newton_krylov
# import numpy as np


class NonLinearSolver(object):
    def __init__(self, model, **opts):
        self.model = model
        self.options = opts

    def solve(self, **opts):
        raise NotImplementedError


class NewtonKrylov(NonLinearSolver):
    def solve(self, **opts):
        F = self.model.resall
        xin = self.model.xall
        method = self.model.lsolver.solvem
        M = self.model.preconditioner
        M.update(xin)
        options = self.options.copy()
        options.update(opts)

        xall = newton_krylov(F, xin, method=method, inner_M=M, **options)

        self.model.xall = xall
        return self.model.lhs.copy()


#class SimpleIteration(NonLinearSolver):
#    def solve(self, xtol=1e-5, maxiter=100):
#        m = self.model
#        self.lsetup()
#        x0 = self.lsolve()
#        for i in range(maxiter):
#            self.lsetup()
#            x = self.lsolve()
#            xdiff = np.abs(x - x0)[~m.bcs]
#            xref = x[~m.bcs]
#            xdiv = xdiff/xref
#            print '%s:   xtol: %10.5e' % (i, xdiv.max())
#            if np.all(xdiv < xtol):
#                return x
#            x0 = x.copy()
#        raise ValueError("No convergence in %s iterations" % maxiter)


# if __name__ == '__main__':
#    from fempy.testing import testmodule
#    testmodule(__file__, '-v')
