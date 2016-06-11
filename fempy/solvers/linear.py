# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg


class LinearSolver(object):
    def __init__(self, **opts):
        self.opts = opts

    def linsolve(self, A0, b0, x0=None, M0=None, **opts):
        raise NotImplementedError

    def solve_multi(self, A0, b0, x0=None, M0=None, **kwargs):
        if b0.ndim == 1:  # just in case...
            return self.linsolve(A0, b0, x0, M0, **kwargs)
        zipped = [(bi, x0) for bi in b0.T]
        xres = [self.linsolve(A0, bi, xi, M0, **kwargs) for bi, xi in zipped]
        return np.asarray(xres).T

    def solve_lm(self, A0, b0, x0=None, M0=None, B0=None, c=None, **kwargs):
        if B0 is None:  # just in case...
            return self.solve_multi(A0, b0, x0, M0, **kwargs)
        if c is None:
            c = np.zeros(len(B0))
        B0T = B0.T
        xb = self.solve_multi(A0, B0T, x0=None, M0=M0, **kwargs)
        xf = self.solve_multi(A0, b0, x0, M0, **kwargs)
        A_lmbd = np.dot(B0, xb)
        b_lmbd = (np.dot(B0, xf).T - c).T
        lmbd = np.linalg.solve(A_lmbd, b_lmbd)
        b1 = b0 - np.dot(B0T, lmbd)
        x0 = self.solve_multi(A0, b1, x0, M0, **kwargs)
        self.A_lmbd = A_lmbd
        self.b_lmbd = b_lmbd
        self.lmbd = lmbd
        return x0

    def solve(self, A0, b0, x0=None, M0=None, B0=None, c=None, **kwargs):
        opts = self.opts.copy()
        opts.update(kwargs)
        return self.solve_lm(A0, b0, x0, M0, B0, c, **opts)

    def solvem(self, A, ball, xall=None, M=None, **kwargs):
        if M is None:
            return self.solve(A, ball, xall, **kwargs)
        if xall is None:
            xall = np.zeros_like(ball)

        bcs = M.bcs
        nl = M.nl
        if nl:
            b, c = ball[:-nl], ball[-nl:]
            lhs = xall[:-nl]
        else:
            b = ball
            lhs = xall
            c = None
        b0 = b[~bcs]
        x0 = lhs[~bcs]
        M0 = M.M0
        B0 = M.B0

        self._A = A
        self._bcs = bcs
        self._lhs = lhs
        self.model = M.model
        n0 = M.n0
        A0 = splinalg.LinearOperator((n0, n0), matvec=self._A0)

        # Solve
        # self.lmbd = lmbd
        x0 = self.solve(A0, b0, x0, M0, B0, c, **kwargs)
        lhs[~bcs] = x0
        if nl:
            xall[:-nl] = lhs
            xall[-nl:] = self.lmbd

        info = 0
        if hasattr(self, 'info'):
            info = self.info
        return xall, info

    def _A0(self, x0):
#        J0 = self.model.preconditioner.J0
#        if J0 is not None:
#            return J0*x0
#        self.model.lhs[self.]
        lhs = self.model.lhs.factory(self._lhs.reshape(self.model.lhs.shape))
        bcs = self._bcs.reshape(lhs.shape)
        lhs[~bcs] = x0
        self.model.update(lhs)
        res = self.model.lop
        res0 = res.ravel()[~bcs.ravel()]
        return res0


class LGMRESSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        x0, info = splinalg.lgmres(A0, b0, x0=x0, M=M0, **kwargs)
        self.info = info
        return x0


class CGSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        x0, info = splinalg.cg(A0, b0, x0=x0, M=M0, **kwargs)
        self.info = info
        return x0


class BICGSTABSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        x0, info = splinalg.bicgstab(A0, b0, x0=x0, M=M0, **kwargs)
        self.info = info
        return x0


class DirectSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        if M0 is None:
            raise ValueError("Sorry, inverse of Jacobian is None...")
        return M0*b0


# if __name__ == '__main__':
#    from fempy.testing import testmodule
#    testmodule(__file__, '-v')
