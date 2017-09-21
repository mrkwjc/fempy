# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
from scipy.sparse import linalg as splinalg
from scipy import sparse
import numpy as np


class Preconditioner(splinalg.LinearOperator):
    def __init__(self, model, **opts):
        self.model = model
        self.opts = opts

    def solver_setup(self, J0):
        self.solver = None

    def update(self, xall=None, rall=None):
        # print 'preconditioner updated'
        # print self.model.T[0]
        m = self.model
        if xall is not None:
            m.xall = xall
        J = m.jac
        B = m.jaclm
        bcs = m.bcs
        bcsr = bcs.ravel()
        if J is not None:
            J0 = J[~bcsr]
            J0 = J0[:, ~bcsr]
            Jbcs = J[:, bcsr]
            self.Jbcs = Jbcs
            self.J0 = J0
            self.solver_setup(J0)
        else:
            self.J0 = None
            self.solver = None
        if B is not None:
            B0 = B[:, ~bcsr]
            self.B0 = B0
        else:
            self.B0 = None
        self.bcs = bcs
        self.bcsr = bcsr
        self.n = len(bcsr)
        self.n0 = len(bcsr) - bcsr.sum()
        self.n = m.nlhs
        self.shape = (self.n, self.n)

    def _lop0(self, x0):
        m = self.model
        bcs = self.bcs
        m.lhs[~bcs] = x0
        # m.update()  # UPDATE
        return m.lop.ravel()[~self.bcsr]

    @property
    def A0(self):
        n0 = self.n0
        return splinalg.LinearOperator((n0, n0), dtype=self.dtype,
                                       matvec=self._lop0)

    @property
    def dtype(self):
        return self.model.lhs.dtype

    @property
    def M0(self):
        if self.solver is not None:
            if isinstance(self.solver, (splinalg.LinearOperator,
                                        sparse.spmatrix)):
                return self.solver
            else:
                n0 = self.n0
                return splinalg.LinearOperator((n0, n0), dtype=self.dtype,
                                               matvec=self.solver.solve)
        else:
            return None

    def _matvec(self, b):
        bcsr = self.model.bcs.ravel()
        x = self.model.lhs.copy()
        x[~bcsr] = self.M0*b[~bcsr]
        return x

    @property
    def M(self):
        n = self.n
        return splinalg.LinearOperator((n, n), dtype=self.dtype,
                                       matvec=self.matvec)


class NonePreconditioner(Preconditioner):
    def update(self, xall=None, rall=None):
        m = self.model
        self.J0 = None
        self.solver = None
        B = m.jaclm
        bcs = m.bcs
        bcsr = bcs.ravel()
        if B is not None:
            B0 = B[:, ~bcsr]
            self.B0 = B0
        else:
            self.B0 = None
        self.bcs = bcs
        self.bcsr = bcsr
        self.n0 = len(bcsr) - bcsr.sum()
        self.n = m.nlhs


class LUPreconditioner(Preconditioner):
    def solver_setup(self, J0):
        try:
            # raise ImportError
            from scikits import umfpack as umf
            umf.assumeSortedIndices = J0.has_sorted_indices
            umf.UMFPACK_ORDERING = umf.UMFPACK_ORDERING_AMD
            umf.UMFPACK_STRATEGY = umf.UMFPACK_STRATEGY_SYMMETRIC
            self.solver = umf.splu(J0)
        except ImportError:
            self.solver = splinalg.splu(J0, **self.opts)


class AMGPreconditioner(Preconditioner):
    def solver_setup(self, J0):
        from pyamg import smoothed_aggregation_solver
        self.solver = smoothed_aggregation_solver(J0, **self.opts)

    @property
    def M0(self):
        if self.solver is not None:
            return self.solver.aspreconditioner()
        else:
            return None


class ILUPreconditioner(Preconditioner):
    def solver_setup(self, J0):
        self.solver = splinalg.spilu(J0, **self.opts)


class DiagPreconditioner(Preconditioner):
    def solver_setup(self, J0):
        M0 = J0.__class__(J0.shape, dtype=np.float)
        M0.setdiag(1./J0.diagonal())
        self.solver = M0


# lu_default_opts = {'perm_spec': None,
#                    'diag_pivot_tresh': None,
#                    'drop_tol': None,
#                    'relax': None,
#                    'panel_size': None,
#                    'options': {}}
# ilu_default_opts = {'drop_tol': None,
#                    'fill_factor': None,
#                    'drop_rule': None,
#                    'perm_spec': None,
#                    'diag_pivot_tresh': None,
#                    'drop_tol': None,
#                    'relax': None,
#                    'panel_size': None,
#                    'options': {}}


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
