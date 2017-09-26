# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
from scipy.sparse import linalg as splinalg
import scipy.sparse as sparse

LOP = splinalg.LinearOperator


class Preconditioner(object):
    exact = False
    method = staticmethod(splinalg.spilu)  # use this by default

    def __init__(self, **options):
        self.options = options

    def __call__(self, A, **options):
        opts = self.options.copy()
        opts.update(options)
        iA = self.method(A, **opts)
        if hasattr(iA, 'solve'):
            iA = LOP(A.shape, dtype=A.dtype, matvec=iA.solve)
        else:
            iA = splinalg.aslinearoperator(iA)
        return iA


class SuperLUPreconditioner(Preconditioner):
    exact = True
    method = staticmethod(splinalg.splu)


class SuperILUPreconditioner(Preconditioner):
    exact = False
    method = staticmethod(splinalg.spilu)


class DiagPreconditioner(Preconditioner):
    exact = False

    def method(self, A, **options):
        iA = sparse.csr_matrix(A.shape, dtype=A.dtype)
        iA.setdiag(1./A.diagonal())
        return iA


# If Umfpack is present
try:
    from scikits import umfpack as umf

    class UmfpackPreconditioner(Preconditioner):
        exact = True

        def method(self, A, **options):
            if hasattr(A, 'has_sorted_indices'):
                umf.assumeSortedIndices = A.has_sorted_indices
            return umf.splu(A, **options)

except ImportError:
    pass


# If pyamg is present
try:
    from pyamg import smoothed_aggregation_solver as sas

    class AmgPreconditioner(Preconditioner):
        exact = False

        def method(self, A, **options):
            return sas(A, **options).aspreconditioner()

except ImportError:
    pass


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
