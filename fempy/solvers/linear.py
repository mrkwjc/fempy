# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg
from scipy.optimize.nonlin import KrylovJacobian

LOP = splinalg.LinearOperator


def _append(*args):
    return np.concatenate([a for a in args if a is not None])


def _get_M_lm(iK, B, BT, C=None):
    # [[iK, BT], [B, C]] == [[A-1, B], [C, D]] from many textbooks
    M_lm = np.linalg.inv(np.dot(B, iK*BT)) if B is not None else None
    if C is not None:
        M_lm += C  # np.eye(len(B))
    return M_lm
    # return np.linalg.inv(np.dot(B, iK*BT)) if B is not None else None


def _solvelm(iK, B, BT, M_lm, b, c, C=None):
    if B is None:
        return iK*b, None
    else:
        # More elaborated for lagrange multipliers
        M_lm = _get_M_lm(iK, B, BT, C=None) if M_lm is None else M_lm
        b_lm = (np.dot(B, iK*b).T - c).T
        lm = np.dot(M_lm, b_lm)   # get lagrange multipliers
        x = iK*(b - np.dot(BT, lm))
        return x, lm


def _get_iK(K, bcsr, pre):
    if bcsr.sum() == 0:
        iK = pre(K)  # LOP or sp matrix
    else:
        K0 = K[~bcsr]
        K0 = K0[:, ~bcsr]
        Kbcs = K[:, bcsr]
        iK0 = pre(K0)  # LOP or sp matrix

        def matvec0(b):
            bbcs = (Kbcs * b[bcsr])[~bcsr]  # b carries xbcs
            b0 = b[~bcsr] - bbcs
            x0 = iK0*b0
            x = b.copy()  # copies also xbcs
            x[~bcsr] = x0
            return x

        iK = LOP(K.shape, dtype=K.dtype, matvec=matvec0)
    return iK


def _get_M(K, B, bcsr, pre, C=None):
    iK = _get_iK(K, bcsr, pre)
#    if bcsr.sum() == 0:
#        iK = pre(K)  # LOP or sp matrix
#    else:
#        K0 = K[~bcsr]
#        K0 = K0[:, ~bcsr]
#        Kbcs = K[:, bcsr]
#        iK0 = pre(K0)  # LOP or sp matrix
#
#        def matvec0(b):
#            bbcs = (Kbcs * b[bcsr])[~bcsr]  # b carries xbcs
#            b0 = b[~bcsr] - bbcs
#            x0 = iK0*b0
#            x = b.copy()  # copies also xbcs
#            x[~bcsr] = x0
#            return x
#
#        iK = LOP(K.shape, dtype=K.dtype, matvec=matvec0)

    if B is not None:
        n = K.shape[0]
        N = n + B.shape[0]
        BT = B.T
        BT[bcsr] = 0.
        M_lm = _get_M_lm(iK, B, BT, C)

        def matvec(b):
            b, c = b[:n], b[n:]
            x, lmbd = _solvelm(iK, B, BT, M_lm, b, c, C)
            return _append(x, lmbd)

        M = LOP((N, N), dtype=K.dtype, matvec=matvec)
    else:
        M = iK
        M_lm = None
    return M, M_lm


class LinearSolver(object):
    direct = False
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
            if self.direct:
                if P is None or not P.exact:
                    raise ValueError("Direct solver needs exact "
                                     "preconditioner")
            value = P() if type(P) is type else P
        object.__setattr__(self, name, value)

    def _test_model(self):
        m = self.model
        # Warning: property is a class only attribute, not an instance!
#        if not hasattr(m, 'lop') and not hasattr(m, 'jac'):
#            raise AttributeError("Neither 'jac' nor 'lop' found in model")
#        if not hasattr(m, 'rhs'):
#            if hasattr(m, 'lop'):
#                r = m.lop
#            else:
#                r = m.jac
#            m.rhs = np.zeros(len(r), dtype=r.dtype)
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
        self.bcsr = None  # Will be set by update as m.bcs.copy().ravel()
        self.shapeK = (self.n, self.n)
        self.shapeJ = (self.n + self.nlm, )*2
        self.shapeB = (self.nlm, self.n)

    def _get_lop(self):
        NotImplementedError

    def _get_jac(self):
        NotImplementedError

    def _get_b(self):
        NotImplementedError

    def _get_x(self):
        NotImplementedError

    def _set_x(self):
        NotImplementedError

    def _get_J_and_M(self):
        m = self.model
        dtype = self.dtype

        # Re-grab shape info from model
        bcs = m.bcs if hasattr(m, 'bcs') else np.zeros_like(m.rhs, dtype=bool)
        nbcs = bcs.sum()
        bcsr = bcs.copy().ravel()
        n = len(bcsr)
        shapeK = (n, n)
        # nlm = len(m.rhslm) if hasattr(m, 'rhslm') else 0
        nlm = len(m.rhslm) if m.rhslm is not None else 0
        shapeJ = shapeM = (n + nlm, )*2
        self.xshape = bcs.shape
        self.n = n
        self.nlm = nlm
        self.bcsr = bcsr
        self.shapeK = shapeK
        self.shapeJ = shapeJ
        self.shapeB = (nlm, n)

        # Grab jacobian info from model
        K = m.jac if hasattr(m, 'jac') else None
        B = m.jaclm if hasattr(m, 'jaclm') else None
        if B is not None:
            BT = B.T
            BT[bcsr] = 0.  # make this immediately here
        else:
            BT = None
        iK = m.ijac if hasattr(m, 'ijac') else None

        self.K = K
        self.B = B

        # Establish jacobian: LOP or sparse matrix
        if K is None:
            if not hasattr(m, 'lop'):
                raise AttributeError("Neither 'jac' nor 'lop' found in model")
#            x0 = self.x
#            r0 = self.lop()

            def matvec(x):
                self.x = x  # TODO: how to do this properly
                x, lm = x[:n], x[n:]
                r = m.lop.ravel()
                r[bcsr] = x[bcsr]
                if B is not None:
                    rx = np.dot(BT, lm)
                    rx[bcsr] = 0.  # to add nothing to r
                    rlm = np.dot(B, x)
                    r = np.append(r + rx, rlm)
                return r
            #J = KrylovJacobian()
            #J.setup(x0, r0, matvec)
            J = LOP(shapeJ, dtype=dtype, matvec=matvec)
        else:
            def matvec(x):
                x, lm = x[:n], x[n:]
                r = K.dot(x)
                r[bcsr] = x[bcsr]
                if B is not None:
                    rx = BT.dot(lm)
                    rx[bcsr] = 0.  # to add nothing to r
                    rlm = B.dot(x)
                    r = np.append(r + rx, rlm)
                return r
            J = LOP(shapeJ, dtype=dtype, matvec=matvec)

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
                        Kbcs = K[:, bcsr]
                        iK0 = self.preconditioner(K0)  # LOP or sp matrix

                        def matvec(b):
                            bbcs = (Kbcs * b[bcsr])[~bcsr]  # b carries xbcs
                            b0 = b[~bcsr] - bbcs
                            x0 = iK0*b0
                            x = b.copy()  # copies also xbcs
                            x[~bcsr] = x0
                            return x

                        iK = LOP(shapeK, dtype=dtype, matvec=matvec)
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

    def update(self, x=None, t=None):
        # self.model.update(x)
        self.x = x
        self.J, self.M, self.M_lm = self._get_J_and_M()

    def lop(self, x=None):
        m = self.model
        self.x = x  # x setter is here -> sets x to model
        if hasattr(m, 'lop'):
            r = m.lop.ravel()
        else:
            x = self.x[:self.n]
            r = m.jac.dot(x)
        B = m.jaclm
        if B is not None:
            lm = m.lhslm
            x = m.lhs.ravel()
            rx = B.T.dot(lm)
            rlm = B.dot(x)
            r = np.append(r + rx, rlm)
        return r

    def residual(self, x=None):
        m = self.model
        self.x = x  # x setter is here -> sets x to model
        if hasattr(m, 'lop'):
            r = m.lop.ravel() - m.rhs.ravel()
        else:
            x = self.x[:self.n]
            r = m.jac.dot(x) - m.rhs.ravel()
        B = m.jaclm
        if B is not None:
            c = m.rhslm
            lm = m.lhslm
            x = m.lhs.ravel()
            rx = B.T.dot(lm)
            rlm = B.dot(x) - c
            r = np.append(r + rx, rlm)
        return r

    def residual0(self, x=None):
        # clear residuals where solution is known
        r = self.residual(x)
        bcsr = self.model.bcs.ravel()
        n = len(bcsr)
        r[:n][bcsr] = 0.
        return r

    @property
    def b(self):
        m = self.model
        rhs = m.rhs.copy().ravel()
        lhs = m.lhs.copy().ravel()
        bcsr = self.bcsr
        rhs[bcsr] = lhs[bcsr]
        return _append(rhs, m.rhslm)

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

    @property
    def bx(self):
        m = self.model
        rhs = m.rhs.copy().ravel()
        lhs = m.lhs.copy().ravel()
        bcsr = m.bcs.copy().ravel()
        # If bcs in model is changed - update automatically
        if not np.allclose(bcsr, self.bcsr):
            self.update()
        # Assign x to b at bcsr
        rhs[bcsr] = lhs[bcsr]
        return _append(rhs, m.rhslm), _append(lhs, m.lhslm)

    def solve(self, **options):
        opts = self.options.copy()
        opts.update(options)

        # If there's no jacobian - update automatically
        if not hasattr(self, 'J'):
            self.update()

        # Now we can solve:
        J = self.J
        M = self.M
        b, x0 = self.bx
        # x0 = self.x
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

    class AmgFgmresSolver(IterativeSolver):
        preconditioner = AmgPreconditioner
        method = staticmethod(krylov.fgmres)

    class AmgGmresSolver(IterativeSolver):
        preconditioner = AmgPreconditioner
        method = staticmethod(krylov.gmres)
except ImportError:
    pass


# DIRECT SOLVERS
class DirectSolver(LinearSolver):
    direct = True
    from precon import SuperLUPreconditioner as preconditioner
    preconditioner = preconditioner

    def method(self, A, b, x0=None, M=None, **kwargs):
        if M is None:
            raise ValueError("No jacobian, direct solver cannot handle this.")
#        if x0 is not None:
#            res = A*x0 - b
#            x = x0 - M*res
#        else:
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

#    m = M()
#    import copy
#    m2 = copy.deepcopy(m)
#
#    ls = SuperLUSolver(m)
#    ls = LgmresSolver(m)
#    x1 = m.lhs0.copy()
#    x2 = ls.solve()
#    print np.allclose (x1, x2)
#    print 'expected', x1
#    print 'solved  ', x2
#    #print 'M*b     ', ls.M*ls.b  # + Mbcs.lhs
#    print 'J*x     ', ls.J*ls.x
#    print 'b       ', m.rhs
