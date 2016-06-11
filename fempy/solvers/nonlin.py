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

    def solve(self, **opts):
        raise NotImplementedError


class NewtonKrylov(NonLinearSolver):
    def solve(self, **opts):
        F = self.resall
        xin = self.xall
        method = self.model.lsolver.solvem
        M = self.model.preconditioner
        M.update(xin)
        options = self.options.copy()
        options.update(opts)

        xall = newton_krylov(F, xin, method=method, inner_M=M, **options)

        self.xall = xall
        return self.model.x.copy()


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
