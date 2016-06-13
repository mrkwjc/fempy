# -*- coding: utf-8 -*-
"""
Created on Fri Jun 10 19:09:58 2016

@author: mwojc
"""
from scipy.optimize import newton_krylov
import numpy as np


class NonLinearSolver(object):
    def __init__(self, model, **opts):
        self.model = model
        self.options = opts

    def solve(self, **opts):
        raise NotImplementedError


class NewtonKrylov(NonLinearSolver):
    def solve(self, **opts):
        m = self.model
        F = m.resall
        xin = m.xall
        method = m.lsolver.solvem
        M = m.preconditioner
        M.update(xin)
        options = self.options.copy()
        options.update(opts)

        xall = newton_krylov(F, xin, method=method, inner_M=M, **options)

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


# if __name__ == '__main__':
#    from fempy.testing import testmodule
#    testmodule(__file__, '-v')
