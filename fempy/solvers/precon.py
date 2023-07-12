# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
from fempy.backends import np
from fempy.backends import sparse
from fempy.solvers._solver import Solver

LOP = sparse.linalg.LinearOperator


class preconditioner(Solver):
    exact = False
    method = staticmethod(sparse.linalg.spilu)  # use this by default

    def inverse(self, A, **options):
        options = self.getopts(options)
        if not sparse.issparse(A):
            A = sparse.csc_matrix(A)
        iA = self.method(A, **options)
        if hasattr(iA, 'solve'):
            iA = LOP(A.shape, dtype=A.dtype, matvec=iA.solve)
        else:
            iA = sparse.linalg.aslinearoperator(iA)
        return iA
    __call__ = inverse

    def solve(self, A, b, **options):
        x = self.inverse(A, **options).dot(b)
        self.info = 0
        return x


# INEXACT PRECONDITIONERS
class inexact(preconditioner):
    pass


class ilu(inexact):
    pass


class diag(inexact):
    def method(self, A, **options):
        ### sadly cupy does not support diagonal() currently
        if np.cupy is not None:
            i = np.arange(A.shape[0])
            d = 1./A[i, i].ravel()
        else:
            d = 1./A.diagonal()
        ###
        return sparse.diags(d, 0, format='csc')


# if pyamg is present and not cupy
if np.cupy is None:
    try:
        from pyamg import smoothed_aggregation_solver as sas

        class amg_sas(inexact):
            def method(self, A, **options):
                A = sparse.csr_matrix(A)
                return sas(A, **options).aspreconditioner()
    except ImportError:
        pass


# EXACT PRECONDITIONERS
class exact(preconditioner):
    exact = True
    method = staticmethod(sparse.linalg.splu)


class lu(exact):
    pass


if sparse.linalg.usplu is not None:
    class umfpack(exact):
        exact = True
        method = staticmethod(sparse.linalg.usplu)

        # def method(self, A, **options):
        #     # Needed for large matrices
        #     A.indptr = A.indptr.astype(int)
        #     A.indices = A.indices.astype(int)
        #     return sparse.linalg.usplu(A)


if sparse.linalg.psplu is not None:
    class pypardiso(exact):
        exact = True
        method = staticmethod(sparse.linalg.psplu)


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


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
