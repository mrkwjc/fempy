from .interface import aslinearoperator, LinearOperator
from .isolve._cg import cg
from .isolve._bicgstab import bicgstab
from .dsolve.linsolve import cuspilu as spilu
from fempy.backends import np


class splu:
    def __init__(self, A, **kwargs):
        from scipy.sparse.linalg import splu
        self._LU = splu(A.get(), **kwargs)
    def solve(self, b):
        return np.asarray(self._LU.solve(np.asnumpy(b)))

    @property
    def L(self):
        raise NotImplementedError

    @property
    def U(self):
        raise NotImplementedError


try:
    from scikits import umfpack
    class usplu:
        def __init__(self, A, **kwargs):
            umfpack.assumeSortedIndices = A.has_sorted_indices
            self.umfpack = umfpack
            self._LU = umfpack.splu(A.get(), **kwargs)

        def solve(self, b):
            return np.asarray(self._LU.solve(np.asnumpy(b)))
    
        @property
        def L(self):
            raise NotImplementedError
    
        @property
        def U(self):
            raise NotImplementedError

except ImportError:
    usplu = None

