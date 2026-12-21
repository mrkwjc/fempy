"""
cuDSS uniform batches: B sparse matrices of one pattern (n x n, nnz
entries; their values differ) analysed once and factorized and solved
as one batch (CUDSS_CONFIG_UBATCH_SIZE), through nvmath's raw bindings
(nvmath.bindings.cudss; the high-level DirectSolver batches only
non-uniformly: an analysis per matrix), the device memory by the CUDA
runtime (cuda.bindings, a dependency of nvmath: no CuPy). Used by
CuDSS.batch for the batched solves of cells of one structure.

Requires cuDSS 1.x (nvmath-python >= 1.1): batches of any size (cuDSS
0.8 was wrong beyond 15 matrices a batch).
"""

import numpy as np


def _rt():
    from cuda.bindings import runtime
    return runtime


def _ok(res, what):
    err = res[0]
    if int(err) != 0:
        name = getattr(err, "name", str(err))
        if "MemoryAllocation" in name:
            raise MemoryError(f"CUDA {what}: {name}")
        raise RuntimeError(f"CUDA {what}: {name}")
    return res[1] if len(res) > 1 else None


class _Buffer:
    """Device memory of nbytes (freed with free() or on deletion)."""

    def __init__(self, nbytes):
        self.nbytes = int(nbytes)
        self.ptr = int(_ok(_rt().cudaMalloc(max(self.nbytes, 8)),
                           "cudaMalloc"))

    def put(self, a):
        a = np.ascontiguousarray(a)
        assert a.nbytes <= self.nbytes
        rt = _rt()
        _ok(rt.cudaMemcpy(self.ptr, a.ctypes.data, a.nbytes,
                          rt.cudaMemcpyKind.cudaMemcpyHostToDevice),
            "cudaMemcpy")

    def get(self, a):
        rt = _rt()
        _ok(rt.cudaMemcpy(a.ctypes.data, self.ptr, a.nbytes,
                          rt.cudaMemcpyKind.cudaMemcpyDeviceToHost),
            "cudaMemcpy")
        return a

    def free(self):
        if self.ptr:
            _rt().cudaFree(self.ptr)
            self.ptr = 0

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass


class UniformBatch:
    """
    'size' matrices of one CSR pattern (indptr, indices: n x n, sorted
    indices) of type mtype ("general": the full matrix; "symmetric":
    LDL^T, "spd": Cholesky, of the upper triangle given), on the GPU:
    factorize(values (size, nnz)) (the analysis at the first), solve(R
    (size, n, m)) -> X with the kept factorizations; same(values): the
    factorized ones. free() releases the GPU memory.
    """

    def __init__(self, indptr, indices, size, mtype, threading_lib=None):
        from nvmath import CudaDataType
        from nvmath.bindings import cudss as C
        self.C, self._DT = C, CudaDataType
        self.n = int(indptr.size - 1)
        self.nnz = int(indices.size)
        self.size = int(size)
        self.mtype = mtype
        self.indptr, self.indices = indptr, indices
        self._objs, self._bufs, self._dense = [], [], {}
        self._values = None             # (the factorized values, host)
        self.analysed = False
        self.factorizations = 0
        try:
            self.h = C.create()
            if threading_lib:
                C.set_threading_layer(self.h, threading_lib)
            self.cfg = C.config_create()
            self.data = C.data_create(self.h)
            b = np.array([self.size], np.int32)
            C.config_set(self.cfg, C.ConfigParam.UBATCH_SIZE, b.ctypes.data,
                         4)
            self._ip = self._buffer(np.asarray(indptr, np.int32))
            self._ix = self._buffer(np.asarray(indices, np.int32))
            self._v = _Buffer(8 * self.size * self.nnz)
            self._bufs.append(self._v)
            T, V = C.MatrixType, C.MatrixViewType
            typ, view = {"general": (T.GENERAL, V.FULL),
                         "symmetric": (T.SYMMETRIC, V.UPPER),
                         "spd": (T.SPD, V.UPPER)}[mtype]
            I32, F64 = self._DT.CUDA_R_32I, self._DT.CUDA_R_64F
            self.A = C.matrix_create_csr(
                self.n, self.n, self.nnz, self._ip.ptr, 0, self._ix.ptr,
                self._v.ptr, I32, I32, F64, typ, view, C.IndexBase.ZERO)
            self._objs.append(self.A)
        except BaseException:
            self.free()
            raise

    def _buffer(self, a):
        buf = _Buffer(a.nbytes)
        self._bufs.append(buf)
        buf.put(a)
        return buf

    def _pair(self, m):
        """The dense (X, R) matrices and their buffers for m columns."""
        hit = self._dense.get(m)
        if hit is None:
            C = self.C
            nb = 8 * self.size * self.n * m
            x, r = _Buffer(nb), _Buffer(nb)
            self._bufs += [x, r]
            F64, L = self._DT.CUDA_R_64F, C.Layout.COL_MAJOR
            X = C.matrix_create_dn(self.n, m, self.n, x.ptr, F64, L)
            R = C.matrix_create_dn(self.n, m, self.n, r.ptr, F64, L)
            self._objs += [X, R]
            hit = self._dense[m] = (X, R, x, r)
        return hit

    def _execute(self, phase, m=1):
        X, R, _, _ = self._pair(m)
        self.C.execute(self.h, phase, self.cfg, self.data, self.A, X, R)

    def same(self, values):
        return self._values is not None and \
            np.array_equal(self._values, values)

    def factorize(self, values):
        """Factorize the matrices of 'values' (size, nnz); an error if
        one is singular (cuDSS's info)."""
        C = self.C
        values = np.ascontiguousarray(values, dtype=np.float64)
        self._values = None
        self._v.put(values)
        if not self.analysed:
            self._execute(C.Phase.ANALYSIS)
            self.analysed = True
        self._execute(C.Phase.FACTORIZATION)
        self.factorizations += 1
        info = np.zeros(1, np.int32)
        C.data_get(self.h, self.data, C.DataParam.INFO, info.ctypes.data,
                   4, 0)
        if int(info[0]) != 0:
            raise ValueError(f"cudss: a factorization of the batch failed "
                             f"(info {int(info[0])}: singular matrix?)")
        self._values = values.copy()

    def solve(self, R):
        """X (size, n, m) for R (size, n, m) with the factorizations."""
        R = np.asarray(R, dtype=np.float64)
        m = R.shape[-1]
        _, _, x, r = self._pair(m)
        r.put(np.ascontiguousarray(np.swapaxes(R, 1, 2)))
        self._execute(self.C.Phase.SOLVE, m)
        X = x.get(np.empty((self.size, m, self.n)))
        return np.swapaxes(X, 1, 2)

    def free(self):
        C = self.C
        for o in self._objs:
            try:
                C.matrix_destroy(o)
            except Exception:
                pass
        self._objs, self._dense = [], {}
        for name, fn in (("data", lambda: C.data_destroy(self.h, self.data)),
                         ("cfg", lambda: C.config_destroy(self.cfg)),
                         ("h", lambda: C.destroy(self.h))):
            if getattr(self, name, None) is not None:
                try:
                    fn()
                except Exception:
                    pass
                setattr(self, name, None)
        for b in self._bufs:
            b.free()
        self._bufs = []
        self._values = None

    def __del__(self):
        try:
            self.free()
        except Exception:
            pass
