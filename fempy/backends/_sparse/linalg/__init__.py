from .isolve._bicgstab import bicgstab
from fempy.backends import np


try:
    from scikits import umfpack

    class usplu:
        def __init__(self, A, **kwargs):
            umfpack.assumeSortedIndices = A.has_sorted_indices
            self.umfpack = umfpack
            A = A.get()
            # Needed for large matrices
            A.indptr = A.indptr.astype(int)
            A.indices = A.indices.astype(int)
            self._LU = umfpack.splu(A, **kwargs)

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
