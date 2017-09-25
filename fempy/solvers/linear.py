# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg
from scipy import sparse

LOP = splinalg.LinearOperator


def _append(*args):
    return np.concatenate([a for a in args if a is not None])


def _get_M_lm(iK, B, BT):
    return np.linalg.inv(np.dot(B, iK*BT)) if B is not None else None


def _solvelm(iK, B, BT, M_lm, b, c):
    if B is None:
        return iK*b, None
    else:
        # More elaborated for lagrange multipliers
        M_lm = _get_M_lm(iK, B, BT) if M_lm is None else M_lm
        b_lm = (np.dot(B, iK*b).T - c).T
        lm = np.dot(M_lm, b_lm)   # get lagrange multipliers
        x = iK*(b - np.dot(BT, lm))
        return x, lm


class LinearSolver(object):
    from precon import SuperILUPreconditioner as preconditioner
    preconditioner = preconditioner
    method = staticmethod(splinalg.lgmres)

    def __init__(self, model, **options):
        """
        Linear solver for fempy models.

        Solves effectively:

            K*u + B.T*v = b
            B*u         = c

        subject to:

            ui = ui0

        for some unknowns.

        Object 'model' MUST implement attributes:

            lop   - K*u, linear operator of the problem
            rhs   - b, right hand side of the problem

        Object 'model' MAY implement attributes:

            lhs   - u, left hand side of the problem
            bcs   - boolean mask, True where ui = ui0
            jac   - K, problem jacobian
            jaclm - B, lagrange multipliers jacobian
            rhslm - c, right hand side for lagrange multipliers
            lhslm - v, lagrange multipliers

        If the above are not implemented they will be created here.
        """
        self.model = model
        self.options = options
        if not hasattr(self, 'preconditioner'):
            self.preconditioner = None
        else:
            self.preconditioner = self.preconditioner
        self._test_model()

    def __setattr__(self, name, value):
        if name == 'preconditioner':
            P = value
            value = P() if type(P) is type else P
        object.__setattr__(self, name, value)

    def _test_model(self):
        m = self.model
        if not hasattr(m, 'lhs'):
            m.lhs = np.zeros_like(m.rhs)
        lhs = m.lhs
        if not hasattr(m, 'bcs'):
            m.bcs = np.zeros_like(lhs, dtype=bool)
        if not hasattr(m, 'jac'):
            m.jac = None
        if not hasattr(m, 'jaclm'):
            m.jaclm = None
        jaclm = m.jaclm
        if not hasattr(m, 'rhslm'):
            m.rhslm = None if jaclm is None else np.zeros(len(jaclm))
        if not hasattr(m, 'lhslm'):
            m.lhslm = None if jaclm is None else np.zeros(len(jaclm))
        self.xshape = lhs.shape
        self.n = len(lhs.ravel())
        # self.nlm = len(m.rhslm) if hasattr(m, 'rhslm') else 0
        self.nlm = len(jaclm) if jaclm is not None else 0
        self.dtype = lhs.dtype

    def _get_J_and_M(self):
        m = self.model
        dtype = self.dtype

        # Re-grab shape info from model
        bcs = m.bcs if hasattr(m, 'bcs') else np.zeros_like(m.rhs, dtype=bool)
        nbcs = bcs.sum()
        bcsr = bcs.ravel()
        n = len(bcsr)
        shapeK = (n, n)
        # nlm = len(m.rhslm) if hasattr(m, 'rhslm') else 0
        nlm = len(m.rhslm) if m.rhslm is not None else 0
        shapeJ = shapeM = (n + nlm, )*2
        self.xshape = bcs.shape
        self.n = n
        self.nlm = nlm

        # Grab jacobian info from model
        K = m.jac if hasattr(m, 'jac') else None
        B = m.jaclm if hasattr(m, 'jaclm') else None
        BT = B.T if B is not None else None
        iK = m.ijac if hasattr(m, 'ijac') else None

        # Establish jacobian: LOP or sparse matrix
        if K is None:
            if not hasattr(m, 'lop'):
                raise ValueError("Neither 'jac' nor 'lop' found in model")

            def matvec(x):
                self.x = x  # TODO: how to do this properly
                r = m.lop
                if B is not None:
                    c = m.rhslm
                    lm = m.lhslm
                    x = m.lhs.ravel()
                    rx = np.dot(BT, lm)
                    rlm = np.dot(B, x) - c
                    r = np.append(r + rx, rlm)
                return r
            J = LOP(shapeJ, dtype=dtype, matvec=matvec)
        else:
            J = K if B is None else sparse.bmat([[K, BT], [B, None]])
            # J = splinalg.aslinearoperator(J)

        # Now establish K inverse (approximate possibly)
        if iK is None:
            if hasattr(m, 'ilop'):  # ilop must be a method with single param
                iK = LOP(shapeK, matvec=m.ilop)
            else:
                if K is not None and self.preconditioner is not None:
                    if nbcs == 0:
                        iK = self.preconditioner(K)  # LOP
                    else:
                        K0 = K[~bcsr]
                        K0 = K0[:, ~bcsr]
                        # B0 = B[:, ~bcsr] if B is not None else None
                        # B0T = B0.T
                        iK0 = self.preconditioner(K0)  # LOP or sp matrix

                        def matvec(b):
                            b0 = b[~bcsr]
                            x0 = iK0*b0
                            x = np.zeros_like(b)
                            x[~bcsr] = x0
                            # x[bcsr] = xbcs  # should we set this here?
                            return x

                        iK = LOP(shapeK, dtype=dtype, matvec=matvec)
                        # M_lmbd = _get_M_lmbd(iK0, B0, B0T)
        if iK is None:
            M_lm = None
            M = None
        else:
            M_lm = _get_M_lm(iK, B, BT)

            def matvec(b):
                b, c = b[:n], b[n:]
                x, lmbd = _solvelm(iK, B, BT, M_lm, b, c)
                return _append(x, lmbd)

            M = LOP(shapeM, dtype=dtype, matvec=matvec)

        return J, M, M_lm

    def update(self, x=None):
        self.x = x
        self.J, self.M, self.M_lm = self._get_J_and_M()

    def residual(self, x=None):
        m = self.model
        self.x = x  # x setter is here -> sets x to model
        r = m.lop.ravel() - m.rhs.ravel()
        B = m.jaclm
        if B is not None:
            c = m.rhslm
            lm = m.lhslm
            x = m.lhs.ravel()
            rx = B.T.dot(lm)
            rlm = B.dot(x) - c
            r = np.append(r + rx, rlm)
        return r

    @property
    def b(self):
        m = self.model
        return _append(m.rhs.ravel(), m.rhslm)

    @property
    def x(self):
        m = self.model
        return _append(m.lhs.ravel(), m.lhslm)

    @x.setter
    def x(self, x):
        if x is None:
            return
        m = self.model
        m.lhs[:] = x[:self.n].reshape(self.xshape)  # TODO: how to do this?
        if self.nlm:
            m.lhslm[:] = x[self.n:]

    def solve(self, **options):
        opts = self.options.copy()
        opts.update(options)
        if not hasattr(self, 'J'):
            self.update()
        J = self.J
        M = self.M
        b = self.b
        x0 = self.x
        x, info = self.method(J, b, x0, M=M, **opts)
        self.info = info
        self.x = x
        return self.model.lhs.copy()


# ITERATIVE SOLVERS
class IterativeSolver(LinearSolver):
    pass


class LgmresSolver(IterativeSolver):
    method = staticmethod(splinalg.lgmres)


class GmresSolver(IterativeSolver):
    method = staticmethod(splinalg.gmres)


class CgSolver(IterativeSolver):
    method = staticmethod(splinalg.cg)


class CgsSolver(IterativeSolver):
    method = staticmethod(splinalg.cgs)


class BicgstabSolver(IterativeSolver):
    method = staticmethod(splinalg.bicgstab)


class MinresSolver(IterativeSolver):
    method = staticmethod(splinalg.minres)


# If pyamg is present
try:
    from pyamg import krylov
    from precon import AmgPreconditioner

    class AmgCgSolver(IterativeSolver):
        preconditioner = AmgPreconditioner
        method = staticmethod(krylov.cg)

    class AmgSteepestDescentSolver(IterativeSolver):
        preconditioner = AmgPreconditioner
        method = staticmethod(krylov.steepest_descent)

    class AmgMinimalResidualSolver(IterativeSolver):
        preconditioner = AmgPreconditioner
        method = staticmethod(krylov.minimal_residual)

    class AmgBicgstabSolver(IterativeSolver):
        preconditioner = AmgPreconditioner
        method = staticmethod(krylov.bicgstab)
except ImportError:
    pass


# DIRECT SOLVERS
class DirectSolver(LinearSolver):
    from precon import SuperLUPreconditioner as preconditioner
    preconditioner = preconditioner

    def method(self, A, b, x0=None, M=None, **kwargs):
        if M is None:
            raise ValueError("No jacobian, direct solver cannot handle this.")
        if x0 is not None:
            res = A*x0 - b
            x = x0 - M*res
        else:
            x = M*b
        return x, 0


class SuperLUSolver(DirectSolver):
    pass


# If umfpack is present
try:
    from precon import UmfpackPreconditioner

    class UmfpackSolver(DirectSolver):
        preconditioner = UmfpackPreconditioner
except ImportError:
    pass


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
