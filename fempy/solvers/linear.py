# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg
from scipy import sparse


class Preconditioner(object):
    def __init__(self, lsolver, **options):
        self.lsolver = lsolver
        self.options = options
        self.solver0 = None

    def update(self):
        self.solver0 = None

    def solve(self, b):
        M0 = self.M0
#        if M0 is None:
#            return None
        print 'called preconditioner'
        bcsr = self.lsolver.bcsr
        # xbcs = self.lsolver.xbcs
        n = len(bcsr)
        # Create result vector
        x = np.zeros_like(bcsr, dtype=b.dtype)
        # x[bcsr] = xbcs
        # Split b into b0 and c (lm part)
        b0, c = b[:n][~bcsr], b[n:]
        if len(c) == 0:
            x0 = M0*b0
            x[~bcsr] = x0
            return x
        # more elaborated for lagrange multipliers
        B0 = self.lsolver.B0
        B0T = B0.T
        A_lmbd = np.dot(B0, M0.B0T)   # in update !!!
        b_lmbd = (np.dot(B0, M0*b0).T - c).T
        lmbd = np.linalg.solve(A_lmbd, b_lmbd)
        x0 = M0*(b0 - np.dot(B0T, lmbd))
        x[~bcsr] = x0
        return np.concatenate((x, lmbd))

    @property
    def M0(self):
        if self.solver0 is None:
            return None
        if isinstance(self.solver0, (splinalg.LinearOperator,
                                     sparse.spmatrix)):
            return self.solver0
        else:
            shape = self.lsolver.J0.shape
            dtype = self.lsolver.J0.dtype
            return splinalg.LinearOperator(shape, dtype=dtype,
                                           matvec=self.solver0.solve)

    @property
    def M(self):
        if self.solver0 is None:
            return None
        m = self.lsolver.model
        shape = (m.nlhs + m.nlmbd, )*2
        dtype = self.lsolver.J0.dtype
        return splinalg.LinearOperator(shape, dtype=dtype, matvec=self.solve)


class SuperLUPreconditioner(Preconditioner):
    def update(self):
        self.solver0 = splinalg.splu(self.lsolver.J0, **self.options)


class SuperILUPreconditioner(Preconditioner):
    def update(self):
        self.solver0 = splinalg.spilu(self.lsolver.J0, **self.options)


class UmfpackPreconditioner(Preconditioner):
    def update(self):
        from scikits import umfpack as umf
        umf.assumeSortedIndices = self.lsolver.J0.has_sorted_indices
        self.solver0 = umf.splu(self.lsolver.J0)


class AMGPreconditioner(Preconditioner):
    def update(self):
        from pyamg import smoothed_aggregation_solver as sas
        self.solver0 = sas(self.lsolver.J0, **self.options).aspreconditioner()


class DiagPreconditioner(Preconditioner):
    def update(self):
        J0 = self.lsolver.J0
        M0 = J0.__class__(J0.shape, dtype=J0.dtype)
        M0.setdiag(1./J0.diagonal())
        self.solver0 = M0


class LinearSolver(object):
    def __init__(self, model, **options):
        self.model = model
        self.options = options
        self._setup()

    def _setup(self):
        self.preconditioner = Preconditioner(self)

    def update(self, x=None, res=None):
        m = self.model
        # Set variables
        m.xall = x
        # Get jacobian
        J = m.jac
        bcsr = m.bcs.ravel()
        self.bcsr = bcsr
        if J is not None:
            J0 = J[~bcsr]
            J0 = J0[:, ~bcsr]
            Jbcs = J[:, bcsr]
            xbcs = m.lhs.ravel()[bcsr]
            bbcs = (Jbcs * xbcs)[~bcsr]  # BC part of rhs
            self.J0 = J0
            self.Jbcs = Jbcs
            self.xbcs = xbcs
            self.bbcs = bbcs
            # update preconditioner
            self.preconditioner.update()
        else:  # It seems only lop is avilable, we'll use N - K for this
            self.J0 = None
            self.Jbcs = None
            self.xbcs = None
            self.bbcs = None
            self.preconditioner.solver0 = None
        # Get lagrange multipliers matrix
        B = m.jaclm
        if B is not None:
            B0 = B[:, ~bcsr]
            self.B0 = B0
        else:
            self.B0 = None

    def _linsolve(self, b0, x0):
        J0 = self.J0
        M0 = self.preconditioner.M0
        opts = self._opts
        x0, info = self.method(J0, b0, x0, M=M0, **opts)
        self.info = info
        return x0

    def _solve_multi(self, b0, x0):
        if b0.ndim == 1:
            return self._linsolve(b0, x0)
        if x0 is None:
            zipped = [(bi, x0) for bi in b0.T]
        else:
            if x0.ndim == 1:
                zipped = [(bi, x0) for bi in b0.T]
            else:
                zipped = zip(b0.T,  x0.T)
        xres = [self._linsolve(bi, xi) for bi, xi in zipped]
        return np.asarray(xres).T

    def _solve_lm(self, b0, x0, c):
        B0 = self.B0
        if B0 is None:
            return self._solve_multi(b0, x0)
        if c is None:
            c = np.zeros(len(B0))  # if someone forgot to set rhslm
        B0T = B0.T
        # # #  Slow for iterative solvers!
        # # #  This should be preconditioner part
        xb = self._solve_multi(B0T,
                               x0=None if not hasattr(self, 'xb') else self.xb)
        # # #  This should be preconditioner part
        # # #  Slow for iterative solvers!
        xf = self._solve_multi(b0, x0)
        A_lmbd = np.dot(B0, xb)
        b_lmbd = (np.dot(B0, xf).T - c).T
        self.xb = xb
        self.xf = xf
        self.A_lmbd = A_lmbd
        self.b_lmbd = b_lmbd
        lmbd = np.linalg.solve(A_lmbd, b_lmbd)
        b1 = b0 - np.dot(B0T, lmbd)
        x0 = self._solve_multi(b1, x0)
        self.lmbd = lmbd
        return x0

    def solve(self, b=None, x=None, **options):
        self._opts = self.options.copy()
        self._opts.update(options)
        m = self.model
        bcsr = m.bcs.ravel()
        if b is not None:
            b0, c = b[:m.nlhs][~bcsr], b[m.nlhs:]
            c = None if len(c) == 0 else c
        else:
            b0, c = m.rhs.ravel()[~bcsr], m.rhslm
        # Add part related to Dirichlet BCs
        # xbcs = m.lhs.ravel()[bcsr]
        b0 -= self.bbcs  # (self.Jbcs * xbcs)[~bcsr]
        if x is not None:
            x0 = x[:m.nlhs][~bcsr]
        else:
            x0 = m.lhs.ravel()[~bcsr]
        x1 = self._solve_lm(b0, x0, c)
        x = np.zeros_like(bcsr, dtype=b0.dtype)
        x[~bcsr] = x1
        x[bcsr] = self.xbcs
        if c is not None:
            x = np.concatenate((x, self.lmbd))
        return x


class DirectSolver(LinearSolver):
    def method(self, A, b, x0=None, M=None, **kwargs):
        if M is None:
            raise ValueError("No jacobian, direct solver cannot handle this")
        x = M*b
        return x, 0

    def _setup(self):
        try:
            from scikits import umfpack
            self.preconditioner = UmfpackPreconditioner(self)
        except:
            self.preconditioner = SuperLUPreconditioner(self)


class IterativeSolver(LinearSolver):
    method = staticmethod(splinalg.lgmres)

    def _setup(self):
        try:
            import pyamg
            self.preconditioner = AMGPreconditioner(self)
        except:
            self.preconditioner = SuperILUPreconditioner(self)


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


class AmgCgSolver(IterativeSolver):
    try:
        from pyamg import krylov
        method = staticmethod(krylov.cg)
    except ImportError:
        method = None


class AmgSteepestDescentSolver(IterativeSolver):
    try:
        from pyamg import krylov
        method = staticmethod(krylov.steepest_descent)
    except ImportError:
        method = None


class AmgMinimalResidualSolver(IterativeSolver):
    try:
        from pyamg import krylov
        method = staticmethod(krylov.minimal_residual)
    except ImportError:
        method = None


class AmgBicgstabSolver(IterativeSolver):
    try:
        from pyamg import krylov
        method = staticmethod(krylov.bicgstab)
    except ImportError:
        method = None


#    def solve_multi(self, A0, b0, x0=None, M0=None, **kwargs):
#        if b0.ndim == 1:  # just in case...
#            return self.linsolve(A0, b0, x0, M0, **kwargs)
#        zipped = [(bi, x0) for bi in b0.T]
#        xres = [self.linsolve(A0, bi, xi, M0, **kwargs) for bi, xi in zipped]
#        return np.asarray(xres).T

if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
