# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg


class LinearSolver(object):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        raise NotImplementedError

    def solve_multi(self, A0, b0, x0=None, M0=None, **kwargs):
        if b0.ndim == 1:  # just in case...
            return self.linsolve(A0, b0, x0, M0, **kwargs)
        zipped = [(bi, x0) for bi in b0.T]
        xres = [self.linsolve(A0, bi, xi, M0, **kwargs) for bi, xi in zipped]
        return np.asarray(xres).T

    def solve_lm(self, A0, b0, x0=None, M0=None, B0=None, c=None, **kwargs):
        if B0 is None:
            return self.solve_multi(A0, b0, x0, M0, **kwargs)
        if c is None:
            c = np.zeros(len(B0))
        B0T = B0.T
        xb = self.solve_multi(A0, B0T, x0, M0, **kwargs)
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
        return self.solve_lm(A0, b0, x0, M0, B0, c, **kwargs)

    def solvem(self, A, ball, xall=None, M=None, **kwargs):
        if M is None:
            return self.solve(A, ball, xall, **kwargs)
        if xall is None:
            xall = np.zeros_like(ball)

        r = M.r
        nl = M.nl
        if nl:
            b, c = ball[:-nl], ball[-nl:]
            x, lmbd = xall[:-nl], xall[-nl:]
        else:
            b = ball
            x = xall
            c = None
            lmbd = None
        b0 = b[~r]
        x0 = x[~r]
        M0 = M.M0
        B0 = M.B0

        self._A = A
        # self._A = splinalg.LinearOperator((len(xall),)*2,
        #                                  matvec=M.model.nsolver.resall)
        self._r = r
        self._x = x
        self.model = M.model
        n0 = M.n0
        A0 = splinalg.LinearOperator((n0, n0), matvec=self._A0)

        # Solve
        # self.lmbd = lmbd
        x0 = self.solve(A0, b0, x0, M0, B0, c, **kwargs)
        x[~r] = x0
        if nl:
            xall[:-nl] = x
            xall[-nl:] = self.lmbd

        return xall, 0

    def _A0(self, x0):
#        return self.model.nsolver.preconditioner.J0*x0
        A = self.model.R
        x = self.model.x.factory(self._x.reshape(self.model.x.shape))
        r = self._r.reshape(x.shape)
        x[~r] = x0
        res = A(x)
        res0 = res[~r.ravel()]
        return res0

#    def _A0(self, x0):
#        A = self._A
#        r = self._r
#        x = self._x
#        lmbd = self.lmbd
#        x[~r] = x0
#        if lmbd is not None:
#            xall = np.append(x, lmbd)
#        else:
#            xall = x
#        resall = A*xall
#        if lmbd is not None:
#            res = resall[:-len(lmbd)]
#        else:
#            res = resall
#        res0 = res[~r]
#        return res0


class LGMRESSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        x0, info = splinalg.lgmres(A0, b0, x0=x0, M=M0, **kwargs)
        return x0


#class GMRESSolver(LinearSolver):
#    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
#        x0, info = splinalg.gmres(A0, b0, x0=x0, M=M0, **kwargs)
#        return x0


class CGSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        x0, info = splinalg.cg(A0, b0, x0=x0, M=M0, **kwargs)
        return x0


#class CGSSolver(LinearSolver):
#    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
#        x0, info = splinalg.cgs(A0, b0, x0=x0, M=M0, **kwargs)
#        return x0


#class BICGSolver(LinearSolver):
#    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
#        x0, info = splinalg.bicg(A0, b0, x0=x0, M=M0, **kwargs)
#        return x0


class BICGSTABSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        x0, info = splinalg.bicgstab(A0, b0, x0=x0, M=M0, **kwargs)
        return x0


class DirectSolver(LinearSolver):
    def linsolve(self, A0, b0, x0=None, M0=None, **kwargs):
        if M0 is None:
            raise ValueError("Sorry, inverse of Jacobian is None...")
        return M0*b0


# if __name__ == '__main__':
#    from fempy.testing import testmodule
#    testmodule(__file__, '-v')
