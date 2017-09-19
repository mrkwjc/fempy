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
        self.lmbd = None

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
        # # #  Slow for iterative solvers!
        xb = self.solve_multi(A0, B0T, x0=None, M0=M0, **kwargs)
        # # #  Slow for iterative solvers!
        xf = self.solve_multi(A0, b0, x0, M0, **kwargs)
        A_lmbd = np.dot(B0, xb)
        b_lmbd = (np.dot(B0, xf).T - c).T
        self.A_lmbd = A_lmbd
        self.b_lmbd = b_lmbd
        lmbd = np.linalg.solve(A_lmbd, b_lmbd)
        b1 = b0 - np.dot(B0T, lmbd)
        x0 = self.solve_multi(A0, b1, x0, M0, **kwargs)
        self.lmbd = lmbd
        return x0

    def solve(self, A0, b0, x0=None, M0=None, B0=None, c=None, **kwargs):
        opts = self.opts.copy()
        opts.update(kwargs)
        return self.solve_lm(A0, b0, x0, M0, B0, c, **opts)

    def solvem(self, A, ball, xall=None, M=None, **kwargs):
        opts = self.opts.copy()
        opts.update(kwargs)
        if M is None:
            raise ValueError('Preconditioner M must be not None')
        if xall is None:
            xall = np.zeros_like(ball)

        A0 = M.J0 if M.J0 is not None else M.A0  # M.A0?
        B0 = M.B0
        M0 = M.M0
        b = ball[:M.n]
        b0 = b[~M.bcsr]
        x = xall[:M.n]
        x0 = x[~M.bcsr]

        c = None
        if B0 is not None:  # Lagrange multipiers
            c = ball[M.n:]
            # lmbd = xall[M.n:]

        # Solve
        x0 = self.solve(A0, b0, x0, M0, B0, c, **opts)

        x[~M.bcsr] = x0
        if B0 is not None:
            xall[:M.n] = x
            xall[M.n:] = self.lmbd
        else:
            xall = x

        info = 0
        if hasattr(self, 'info'):
            info = self.info
        return xall, info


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


class CGSSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        x0, info = splinalg.cgs(A0, b0, x0=x0, M=M0, **kwargs)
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

#    def solve_multi(self, A0, b0, x0=None, M0=None, **kwargs):
#        if b0.ndim == 1:  # just in case...
#            return self.linsolve(A0, b0, x0, M0, **kwargs)
#        zipped = [(bi, x0) for bi in b0.T]
#        xres = [self.linsolve(A0, bi, xi, M0, **kwargs) for bi, xi in zipped]
#        return np.asarray(xres).T


class AMGCGSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        from pyamg import krylov
        x0, info = krylov.cg(A0, b0, x0=x0, M=M0, **kwargs)
        self.info = info
        return x0

if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
