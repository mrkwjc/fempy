# -*- coding: utf-8 -*-
"""
Created on Sat Oct  7 10:44:36 2017

@author: mwojc
"""

import inspect
import numpy as np
import scipy.sparse
import scipy.optimize
import precon
import methods
from _solver import Solver


LOP = scipy.sparse.linalg.LinearOperator


def _append(*args):
    return np.concatenate([a for a in args if a is not None])


def _initialize(obj, msg='obj'):
    if inspect.isclass(obj):
        try:
            obj = obj()
        except:
            raise TypeError("Please, initialize {}...".format(msg))
    return obj


def _get_jac_times_lhs(model):
    # jac is always 2D?
    lhs = model.lhs
    r = lhs.copy()  # return same type as lhs
    r[:] = model.jac.dot(lhs.ravel()).reshape(lhs.shape)
    return r


def _get_loplm(model):
    # jaclm is always 2D?
    lhs = model.lhs
    lhslm = model.lhslm
    jaclm = model.jaclm
    rx = lhs.copy()  # return same type as lhs
    rx[:] = jaclm.T.dot(lhslm).reshape(lhs.shape)
    rlm = jaclm.dot(lhs.ravel())
    return rx, rlm


def _get_res(model):
    r = model.lop
    rhs = model.rhs
    if not hasattr(model, 'jaclm'):
        return r - rhs
    rx, rlm = model.loplm
    rhslm = model.rhslm
    return r + rx - rhs, rlm - rhslm


def _get_lop(model):
    r = model.lop
    if not hasattr(model, 'jaclm'):
        return r
    rx, rlm = model.loplm
    return r + rx, rlm


def _solvelm(P, B, BT, Mlm, bx, blm):
    blm = (B.dot(P.dot(bx)).T - blm).T
    lm = Mlm.dot(blm)  # get lagrange multipliers
    x = P.dot(bx - BT.dot(lm))
    return x, lm


def _identity_like(A):
    if A is None:
        return None
    n = A.shape[0]
    if scipy.sparse.issparse(A):
        I = scipy.sparse.eye(n, dtype=A.dtype, format=A.format)
    else:  # is dense
        I = np.eye(n, dtype=A.dtype)
    return I


# We derive from Solver only for proper options handling
# Jacobian uses direct linear solver (superlu from scipy)
class LinearSolver(Solver):
    default_preconditioner = precon.exact
    default_method = methods.direct

    def __init__(self, model, **options):
        # Assign and update model
        self.model = _initialize(model, 'model')
        if hasattr(self.model, 'update'):
            self.model.update()
        # Query model for all necessary data
        m = self.model
        if m is None:
            return
        # test for lop or jac
        if not hasattr(m, 'lop') and not hasattr(m, 'jac'):
            raise AttributeError("Neither 'jac' nor 'lop' found in model")
        # now we query for lhs
        if not hasattr(m, 'lhs'):
            if hasattr(m, 'rhs'):
                m.lhs = np.zeros_like(m.rhs)
            else:
                if hasattr(m, 'lop'):
                    m.lhs = np.zeros_like(m.lop)
                else:
                    jac = m.jac
                    m.lhs = np.zeros((jac.shape[0],), jac.dtype)
        # now jac and lop
        if not hasattr(m, 'lop'):   # only jac is given
            m.__class__.lop = property(_get_jac_times_lhs)
        if not hasattr(m, 'jac'):  # only lop is given
            m.jac = None  # solvers have to decide what to do without jac
        # create jac testing utility
        if not hasattr(m, 'jac_times_lhs'):
            m.__class__.jac_times_lhs = property(_get_jac_times_lhs)
        #  we test for rhs also
        if not hasattr(m, 'rhs'):
            m.rhs = np.zeros_like(m.lhs)
        # bcs is optional, we create it here, but we
        # should not rely on its existence in solvers
        if not hasattr(m, 'bcs'):
            m.bcs = np.zeros_like(m.lhs, dtype=bool)
        # now lagrange multipliers part, created only if jaclm exists in model
        if hasattr(m, 'jaclm'):
            if not hasattr(m, 'rhslm'):
                m.rhslm = np.zeros(len(m.jaclm))
            if not hasattr(m, 'lhslm'):
                m.lhslm = np.zeros(len(m.jaclm))
            if not hasattr(m, 'loplm'):
                m.__class__.loplm = property(_get_loplm)
        # create also residuals, this will be a tuple if Lagrange
        # multipliers are defined
        if not hasattr(m, 'res'):
            m.__class__.res = property(_get_res)
        # and also set time attribute
        if not hasattr(m, 'time'):
            m.time = 0.
        # now set preconditioner...
        if 'preconditioner' in options:
            preconditioner = options['preconditioner']
            del options['preconditioner']
        else:
            preconditioner = 'default'
        self.preconditioner = preconditioner
        # ... and linear solver
        if 'method' in options:
            method = options['method']
            del options['method']
        else:
            method = 'default'
        self.method = method
#        # ... and options
#        # ... recognize and set linear solver options
#        for key, value in options.items():
#            if key.startswith('inner_'):
#                self.method.options[key[6:]] = value
        self.options = options
        # update finally
        # self.update()

    @property
    def preconditioner(self):
        return self._preconditioner

    @preconditioner.setter
    def preconditioner(self, p):
        if p == 'default':
            p = _initialize(self.default_preconditioner)
        self._preconditioner = _initialize(p, 'preconditioner')

    @property
    def method(self):
        return self._method

    @method.setter
    def method(self, l):
        if l == 'default':
            l = _initialize(self.default_method)
        self._method = _initialize(l, 'linear solver')

    @property
    def x(self):
        m = self.model
        # query for lhs
        lhs = m.lhs
        self.nlhs = lhs.size
        self.shape_lhs = lhs.shape
        self.dtype = lhs.dtype
        lhs = lhs.copy().ravel()
        # Now for lhslm
        if not hasattr(m, 'lhslm'):
            self.nlm = 0
            x = lhs
        else:
            lhslm = m.lhslm
            self.nlm = len(lhslm)
            x = _append(lhs, lhslm)
        # And yet bcs can be set
        if hasattr(m, 'bcs'):
            bcs = m.bcs.ravel()
            self.nbcs = bcs.sum()
            if self.nbcs:
                self.bcsr = bcs
                self.x_bcsr = lhs[bcs]
        else:
            self.nbcs = 0
        self.n = len(x)
        self.shape = (self.n, )*2
        return x

    @x.setter
    def x(self, x):
        if x is None:
            return
        if not self.nlm:
            self.model.lhs[:] = x.reshape(self.shape_lhs)
        else:
            self.model.lhs[:] = x[:self.nlhs].reshape(self.shape_lhs)
            self.model.lhslm[:] = x[self.nlhs:]

    @property
    def b(self):
        m = self.model
        rhs = m.rhs.copy().ravel()
        if self.nbcs:
            rhs[self.bcsr] = self.x_bcsr  # x must be called first!
        b = rhs if not self.nlm else _append(rhs, m.rhslm)
        return b

    @property
    def l(self):
        m = self.model
        r = m.lop.ravel()
        rlm = None
        if self.nlm:
            rx, rlm = m.loplm
            r += rx.ravel()
        if self.nbcs:
            r[self.bcsr] = self.x_bcsr  # x must be called first! !!!
        return _append(r, rlm)

    @property
    def r(self):
        return self.l - self.b

    def _update_K(self):
        self.K = self.model.jac

    def _update_B(self):
        if self.nlm:
            self.B = self.model.jaclm
            # make sure B is zero at bcsr
            # this is done here because it is necessary in _update_Mlm and
            # _matvecJ
            if self.nbcs:
                self.B[:, self.bcsr] = 0.
            self.BT = self.B.T
        else:
            self.B = None
            self.BT = None

    def _update_P(self):
        K = self.K
        pre = self.preconditioner if hasattr(self, 'preconditioner') else None
        if K is None or pre is None:
            self.P = None
            return
        if not self.nbcs:
            P = pre(K)  # LOP or sp matrix
        else:
            bcsr = self.bcsr
            K0 = K[~bcsr]
            K0 = K0[:, ~bcsr]
            Kbcs = K[:, bcsr]
            P0 = pre(K0)  # LOP or sp matrix

            def matvec(b):
                bbcs = (Kbcs.dot(b[bcsr]))[~bcsr]  # b carries x at bcs
                b0 = b[~bcsr] - bbcs
                x0 = P0.dot(b0)
                x = b.copy()                    # copies also x at bcs
                x[~bcsr] = x0
                return x
            P = LOP(K.shape, dtype=K.dtype, matvec=matvec)  # LOP
        self.P = P

    def _update_Mlm(self):
        P = self.P
        if P is None:
            self.Mlm = None
            return
        B = self.B
        BT = self.BT
        if B is None:
            self.Mlm = None
            return
        Jlm = B.dot(P.dot(BT))           # Use preconditioner to inverse?
        if scipy.sparse.issparse(Jlm):   # Efficiency for many lms??
            Mlm = scipy.sparse.linalg.inv(Jlm)
        else:
            Mlm = np.linalg.inv(Jlm)
        self.Mlm = Mlm

    def _matvecJ(self, x):
        K = self.K
        if K is None:
            # then we do not update nothing in solver, just in model
            self.x = x
            self.update_model()  # or simply update :)?
            self.x  # l uses x_bcsr so we need to update...
            return self.l  # self.r + self.b
            # return self.residual(x)
        if not self.nlm:
            lx = K.dot(x)
            llm = None
        else:
            xx, xlm = x[:self.nlhs], x[self.nlhs:]
            B = self.B
            BT = self.BT
            lx = K.dot(xx) + BT.dot(xlm)
            llm = B.dot(xx)
        if self.nbcs:
            lx[self.bcsr] = x[:self.nlhs][self.bcsr]
        return _append(lx, llm)

    def _matvecM(self, b):
        P = self.P
        if not self.nlm:
            x = P.dot(b)
            lm = None
        else:
            bx, blm = b[:self.nlhs], b[self.nlhs:]
            B = self.B
            BT = self.BT
            Mlm = self.Mlm
            x, lm = _solvelm(P, B, BT, Mlm, bx, blm)
#        if self.nbcs:  # This is done in P and Mlm already...
#            x[self.bcsr] = b[self.bcsr]
        return _append(x, lm)

    @property
    def J(self):
        return LOP(self.shape, matvec=self._matvecJ)

    @property
    def M(self):
        if self.P is None:
            return None
        return LOP(self.shape, matvec=self._matvecM)

    def lop(self, x=None):
        self.update_model(x)  # ??? TODO: this is wrong becase of x_bcsr
        return self.l

    def residual(self, x=None):
        self.update_model(x)  # or update rather?
        self.x
        return self.r

    def lsolve(self, **options):
        if not hasattr(self, 'K'):  # not initialized yet?
            self.update()
        x0 = self.x
        b = self.b
        J = self.J
        M = self.M
        options = self.getopts(options)
        self.x, info = self.method.method(J, b, x0, M=M, **options)
    solve = lsolve

    def update(self, x=None, f=None):  # f is here for scipy compatibility
        # assign x to model and call its update if it exists
        self.update_model(x)
        # clear current data grab new data from model
        self.clear()
        self.x0 = self.x  # here we set also all shaping data
        self._update_K()
        self._update_B()
        self._update_P()
        self._update_Mlm()

    def clear(self):
        attrs = ['nlhs', 'shape_lhs', 'dtype', 'nlm', 'nbcs', 'shape', 'x0',
                 'K', 'P', 'B', 'BT', 'Mlm']
        for a in attrs:
            if hasattr(self, a):
                delattr(self, a)

    def update_model(self, x=None):
        self.x = x    # Should we move x.setter here?
        if hasattr(self.model, 'update'):
            self.model.update()


class DirectSolver(LinearSolver):
    pass


class LUSolver(LinearSolver):
    default_preconditioner = precon.lu


class UmfpackSolver(DirectSolver):
    default_preconditioner = precon.umfpack


class IterativeSolver(LinearSolver):
    default_preconditioner = precon.inexact
    default_method = methods.iterative


class LgmresSolver(LinearSolver):
    default_preconditioner = precon.inexact
    default_method = methods.lgmres


class GmresSolver(LinearSolver):
    default_preconditioner = precon.inexact
    default_method = methods.gmres


class CgsSolver(LinearSolver):
    default_preconditioner = precon.inexact
    default_method = methods.cgs


class BicgstabSolver(LinearSolver):
    default_preconditioner = precon.inexact
    default_method = methods.bicgstab


# if pyamg is present
try:
    #    class AmgBicgstabSolver(LinearSolver):
    #        default_preconditioner = precon.inexact
    #        default_method = methods.amg_bicgstab

    #    class AmgFgmresSolver(LinearSolver):
    #        default_preconditioner = precon.inexact
    #        default_method = methods.amg_fgmres
    #
    #    class AmgGmresSolver(LinearSolver):
    #        default_preconditioner = precon.inexact
    #        default_method = methods.amg_gmres
    pass
except:
    pass


# add utility functions for solving linear systems
def model_from_data(A, b, r=None, x0=None, B=None, c=None):
    class M(object):
        jac = A
        rhs = b
        if r is not None:
            bcs = r
        if x0 is not None:
            lhs = x0.copy()
        if B is not None:
            jaclm = B
        if c is not None:
            lhslm = c
    return M()


def dsolve(A, b, bcs=None, x0=None, B=None, c=None, **options):
    m = model_from_data(A, b, bcs, x0, B, c)
    s = DirectSolver(m, **options)
    s.solve()
    if B is not None:
        return m.lhs, m.lhslm
    return m.lhs


def isolve(A, b, bcs=None, x0=None, B=None, c=None, **options):
    m = model_from_data(A, b, bcs, x0, B, c)
    s = IterativeSolver(m, **options)
    s.solve()
    if B is not None:
        return m.lhs, m.lhslm
    return m.lhs


# class BDFSolver(LinearSolver):
#    def update_model(self, t, x):
#        self.model.time = t
#        LinearSolver.update_model(self, x)
#
#    def residual(self, t, x):
#        self.update_model(t, x)
#        return self.r
#
#    def update(self, t, x):
#        self.update_model()
#        self.clear()
#        self.x0 = self.x  # here we set also all shaping data
#        self._updateK()
#        self._updateB()
#        # self._update_P()
#        # self._update_Mlm()
#        self.K0 = self.K
#        self.B0 = self.B
#        self.BT0 = self.BT
#        self.I = _identity_like(self.K0)
#
#    def update_c(self, c):
#        self.c = c
#        self.K = self.I - c * self.K0 if self.K0 is not None else None
#        self.B = -c * self.B0 if self.B0 is not None else None
#        self.BT = -c * self.BT0 if self.BT0 is not None else None
#        self._update_P()
#        self._update_Mlm()
#
#    def step_solve(self, db):
#        J = self.J
#        M = self.M
#        # opts = self.get_opts()
#        dx, info = self.method(J, db, M=M)  # , **opts)
#        self.info = info
#        return dx
#
#    def solve(self, t0, t1, **options):
#        opts = self.get_opts(options)
#        sol = solve_ivp(self.residual, (t0, t1), self.x,
#                        method=BDF, jac=self, **opts)
#        self.model.sol = sol


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
