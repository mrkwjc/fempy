"""
Smoothed-aggregation AMG setup with the numerics on the JAX device, for
CG(precond="amg") (fempy.solvers), in two phases:

plan()      on the host, everything that depends on the pattern alone:
            the strength of connection (theta = 0: all blocks), standard
            aggregation and the tentative prolongators (pyamg; they
            depend on the near-nullspace, not on the matrix values), and
            for every level the symbolic part of the block-sparse
            products (SpGEMM): the patterns of P, R, A P and R A P, and
            for each block product the result block it adds to (numba,
            in parallel, when installed, else NumPy and SciPy, slower)
numerics()  on the device, one compiled function for all the levels:
            the Jacobi smoothing of the prolongators, the Galerkin
            products (block products summed by sorted scatter-adds in
            chunks of bounded size), spectral radii, block ELL storage,
            the inverse of the coarsest operator

A plan is reused while the pattern and the free dofs stay (a rebuild of
the hierarchy is then numerics() alone, without compiling again).

The hierarchy is pyamg's smoothed_aggregation_solver with
improve_candidates=None, except for the spectral radius of D^-1 A (power
iteration here, Arnoldi there).
"""

import functools
import os

import jax
import jax.numpy as jnp
import numpy as np

from fempy import _linalg
from fempy._jax import einsum

# Block products per chunk of the numeric SpGEMM (bounds device memory).
_CHUNK = 1 << 22

# Margin on the power-iteration estimates of the largest eigenvalue of
# the block-Jacobi preconditioned level operators (Chebyshev smoothing:
# an underestimate makes it diverge, an overestimate only weakens it).
_SAFE = 1.2

# Power iterations for the spectral radii.
_ITS = 30


# ------------------------------------------------------------- symbolic
# range until _numba_kernel() replaces it by numba.prange (numba stays an
# optional, lazily imported dependency).
prange = range


def _symbolic_kernel(ptrA, colsA, ptrB, colsB, nc, nchunk):
    """
    Symbolic C = A @ B (CSR block patterns, B with nc block columns),
    with a sparse accumulator per row, compiled by numba (plain Python is
    far too slow), in parallel over nchunk contiguous ranges of rows with
    about the same number of block products: the products per row and
    the blocks of C per row counted first, then each row written at its
    offsets (the result does not depend on nchunk). Returns (iA, iB,
    seg, ptrC, colsC): the block products A[iA] B[iB] add to the blocks
    seg (nondecreasing) of C, whose pattern is (ptrC, colsC), columns
    sorted within the rows.
    """
    nr = ptrA.size - 1
    q = np.zeros(nr + 1, np.int64)          # the first product of each row
    for i in prange(nr):
        s = 0
        for e in range(ptrA[i], ptrA[i + 1]):
            j = colsA[e]
            s += ptrB[j + 1] - ptrB[j]
        q[i + 1] = s
    q = np.cumsum(q)
    total = q[nr]
    bound = np.empty(nchunk + 1, np.int64)  # rows of the chunks
    for t in range(nchunk + 1):
        bound[t] = np.searchsorted(q[:nr], total * t // nchunk)
    bound[nchunk] = nr
    ptrC = np.zeros(nr + 1, np.int64)
    for t in prange(nchunk):                # blocks of C per row
        slot = np.full(nc, -1, np.int64)    # column -> last row seen
        for i in range(bound[t], bound[t + 1]):
            m = 0
            for e in range(ptrA[i], ptrA[i + 1]):
                j = colsA[e]
                for f in range(ptrB[j], ptrB[j + 1]):
                    c = colsB[f]
                    if slot[c] != i:
                        slot[c] = i
                        m += 1
            ptrC[i + 1] = m
    ptrC = np.cumsum(ptrC)
    iA = np.empty(total, np.int32)
    iB = np.empty(total, np.int32)
    seg = np.empty(total, np.int32)
    colsC = np.empty(ptrC[nr], np.int32)
    for t in prange(nchunk):
        slot = np.full(nc, -1, np.int64)    # column -> block of C
        cnt = np.empty(nc + 1, np.int64)    # products per block of a row
        for i in range(bound[t], bound[t + 1]):
            start = ptrC[i]
            nnz = start
            for e in range(ptrA[i], ptrA[i + 1]):  # the columns of row i
                j = colsA[e]
                for f in range(ptrB[j], ptrB[j + 1]):
                    c = colsB[f]
                    if slot[c] < start:
                        slot[c] = nnz
                        colsC[nnz] = c
                        nnz += 1
            colsC[start:nnz] = np.sort(colsC[start:nnz])
            for s in range(start, nnz):
                slot[colsC[s]] = s
            cnt[:nnz - start + 1] = 0
            for e in range(ptrA[i], ptrA[i + 1]):
                j = colsA[e]
                for f in range(ptrB[j], ptrB[j + 1]):
                    cnt[slot[colsB[f]] - start + 1] += 1
            for s in range(1, nnz - start + 1):
                cnt[s] += cnt[s - 1]
            for e in range(ptrA[i], ptrA[i + 1]):  # grouped by block
                j = colsA[e]
                for f in range(ptrB[j], ptrB[j + 1]):
                    s = slot[colsB[f]] - start
                    p = q[i] + cnt[s]
                    cnt[s] += 1
                    iA[p] = e
                    iB[p] = f
                    seg[p] = start + s
    return iA, iB, seg, ptrC, colsC


def _symbolic_numpy(ptrA, colsA, ptrB, colsB, nc):
    """_symbolic_kernel with NumPy and SciPy (the same result): all the
    block products listed, then grouped by a stable CSR -> CSC -> CSR
    conversion (counting sorts)."""
    import scipy.sparse as sp
    nr = ptrA.size - 1
    per = np.diff(ptrB)[colsA]                  # products per block of A
    total = int(per.sum())
    cum = np.r_[0, np.cumsum(per)]
    iA = np.repeat(np.arange(colsA.size, dtype=np.int32), per)
    iB = (np.repeat(ptrB[colsA] - cum[:-1], per)
          + np.arange(total)).astype(np.int32)
    X = sp.csr_matrix((np.arange(total), colsB[iB], cum[ptrA]),
                      shape=(nr, nc))
    X = X.tocsc().tocsr()
    order, cols, ptr = X.data, X.indices, X.indptr
    rows = np.repeat(np.arange(nr), np.diff(ptr))
    new = np.ones(total, bool)
    new[1:] = (cols[1:] != cols[:-1]) | (rows[1:] != rows[:-1])
    seg = (np.cumsum(new) - 1).astype(np.int32)
    ptrC = np.r_[0, np.cumsum(np.bincount(rows[new], minlength=nr))]
    return (iA[order], iB[order], seg, ptrC.astype(np.int64),
            cols[new].astype(np.int32))


# Block products below which the symbolic SpGEMM runs in one chunk
# (threads do not pay off).
_PARALLEL = 1 << 18


@functools.cache
def _numba_kernel():
    """_symbolic_kernel compiled by numba (parallel, cached on disk), or
    None."""
    global prange
    try:
        import numba
    except ImportError:
        return None
    prange = numba.prange
    return numba.njit(parallel=True, cache=True)(_symbolic_kernel)


def _threads():
    """Threads for the symbolic SpGEMM: numba's, at most the CPUs this
    process may run on."""
    import numba
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:                      # not on Linux
        cpus = os.cpu_count() or 1
    return max(1, min(numba.get_num_threads(), cpus))


def symbolic(ptrA, colsA, ptrB, colsB, nc, numba=None, nchunk=None):
    """
    Symbolic block SpGEMM, see _symbolic_kernel; numba: True/False
    forces the implementation, None uses numba if installed; nchunk: the
    row chunks of the numba kernel (None: one per thread, one for small
    products).
    """
    args = (np.asarray(ptrA, np.int64), np.asarray(colsA, np.int32),
            np.asarray(ptrB, np.int64), np.asarray(colsB, np.int32),
            int(nc))
    kernel = _numba_kernel() if numba is not False else None
    if kernel is None:
        if numba:
            raise ImportError("numba is not installed")
        return _symbolic_numpy(*args)
    if nchunk is None:
        ptrB, colsA = args[2], args[1]
        small = colsA.size < _PARALLEL and \
            np.diff(ptrB)[colsA].sum() < _PARALLEL
        nchunk = 1 if small else _threads()
    return kernel(*args, max(1, int(nchunk)))


# ----------------------------------------------------------------- plan
def _rows(ptr):
    return np.repeat(np.arange(ptr.size - 1, dtype=np.int32), np.diff(ptr))


def _ell_src(ptr):
    """Block ELL layout (nbr, w) of the CSR pattern ptr: the block at each
    position, nnz (a zero block) in the padding."""
    nnz = int(ptr[-1])
    w = max(int(np.diff(ptr).max(initial=0)), 1)
    rows = _rows(ptr)
    src = np.full((ptr.size - 1) * w, nnz, np.int32)
    src[rows * w + np.arange(nnz) - ptr[rows]] = np.arange(nnz)
    return src.reshape(-1, w)


def _ell(ptr, cols):
    """(src, C): _ell_src and the block columns of the ELL layout."""
    src = _ell_src(ptr)
    return src, jnp.asarray(np.append(cols, 0)[src].astype(np.int32))


def _product(ptrA, colsA, ptrB, colsB, nc):
    """Symbolic A @ B: (maps, ptr, cols); maps = (iA, iB, seg) padded to
    chunks (nchunk, chunk), seg = nnz (dropped) in the padding."""
    iA, iB, seg, ptr, cols = symbolic(ptrA, colsA, ptrB, colsB, nc)
    size = min(_CHUNK, max(iA.size, 1))
    pad = -(-max(iA.size, 1) // size) * size - iA.size
    maps = (np.pad(iA, (0, pad)).reshape(-1, size),
            np.pad(iB, (0, pad)).reshape(-1, size),
            np.pad(seg, (0, pad), constant_values=cols.size).reshape(-1, size))
    return maps, ptr, cols


def _transpose(ptr, cols, ncols):
    """Pattern of the transpose: (order, ptr, cols); block e of the
    transpose is block order[e] (transposed)."""
    rows = _rows(ptr)
    order = np.lexsort((rows, cols)).astype(np.int32)
    ptrT = np.r_[0, np.cumsum(np.bincount(cols, minlength=ncols))]
    return order, ptrT.astype(np.int64), rows[order]


def _smoothing(ptr, cols, T):
    """Plan of P = T - w D^-1 A T, T a tentative prolongator (scipy BSR):
    (arrays, ptrP, colsP)."""
    T.sort_indices()
    nc = T.shape[1] // T.blocksize[1]
    ptrT = T.indptr.astype(np.int64)
    maps, ptrP, colsP = _product(ptr, cols, ptrT, T.indices, nc)
    keys = _rows(ptrP).astype(np.int64) * nc + colsP
    tkeys = _rows(ptrT).astype(np.int64) * nc + T.indices
    pos = np.searchsorted(keys, tkeys)
    if not np.array_equal(keys[np.minimum(pos, keys.size - 1)], tkeys):
        raise ValueError("AMG: a matrix row without its diagonal block")
    return dict(maps=maps, t=T.data, pos=pos.astype(np.int32)), ptrP, colsP


class Plan:
    """
    The host part of an AMG setup (see plan()): 'arrays', one dict of
    NumPy arrays per level (and the coarsest), 'meta' the static sizes,
    'C' the block columns of the ELL levels (device).
    """

    def __init__(self, arrays, meta, C, omega):
        self.arrays, self.meta, self.C, self.omega = arrays, meta, C, omega


def plan(ptr, cols, B, symmetric, omega=4 / 3, max_coarse=10,
         max_levels=10):
    """
    Plan of the smoothed-aggregation hierarchy of the square block
    pattern (ptr, cols) (block CSR, the masked operator) with the
    near-nullspace B (n, m).
    """
    from pyamg.aggregation import fit_candidates, standard_aggregation
    import scipy.sparse as sp
    ptr, cols = np.asarray(ptr, np.int64), np.asarray(cols, np.int32)
    B = BH = np.asarray(B, float)
    arrays, meta, C = [], [], []
    while len(arrays) + 1 < max_levels and ptr.size - 1 > max_coarse:
        nb, rows = ptr.size - 1, _rows(ptr)
        diag = np.full(nb, cols.size, np.int32)     # zero block: none
        on = np.flatnonzero(rows == cols)
        diag[rows[on]] = on
        S = sp.csr_array((np.ones(cols.size), cols, ptr), shape=(nb, nb))
        agg = standard_aggregation(S)[0]
        T, B = fit_candidates(agg, B)
        lev = dict(rows=rows, cols=cols, diag=diag)
        lev["P"], ptrP, colsP = _smoothing(ptr, cols, T)
        nc = T.shape[1] // T.blocksize[1]
        if symmetric:
            lev["R"], ptrR, colsR = _transpose(ptrP, colsP, nc)
            colsPH = colsP
        else:
            order, ptrH, colsH = _transpose(ptr, cols, nb)
            TH, BH = fit_candidates(agg, BH)
            PH, ptrPH, colsPH = _smoothing(ptrH, colsH, TH)
            lev["H"] = dict(order=order, rows=_rows(ptrH), cols=colsH, P=PH)
            lev["R"], ptrR, colsR = _transpose(ptrPH, colsPH, nc)
        lev["AP"], ptrAP, colsAP = _product(ptr, cols, ptrP, colsP, nc)
        lev["RAP"], ptrN, colsN = _product(ptrR, colsR, ptrAP, colsAP, nc)
        (lev["sP"], cP), (lev["sR"], cR) = _ell(ptrP, colsP), _ell(ptrR, colsR)
        c = dict(P=cP, R=cR)
        if arrays:
            lev["sA"], c["A"] = _ell(ptr, cols)
        arrays.append(lev)
        C.append(c)
        meta.append((nb, colsP.size, colsPH.size, colsAP.size, colsN.size))
        ptr, cols = ptrN, colsN
    arrays.append(dict(rows=_rows(ptr), cols=cols))
    meta.append((ptr.size - 1,))
    return Plan(arrays, tuple(meta), C, float(omega))


# -------------------------------------------------------------- numeric
def _accumulate(a, b, maps, nnz, scale=None):
    """
    Blocks (nnz, r, t) summing the block products a[iA] b[iB] into seg,
    maps = (iA, iB, seg) in chunks; scale (nnzA, r): the rows of the
    blocks of a scaled first.
    """
    iA, iB, seg = maps
    out = jnp.zeros((nnz, a.shape[1], b.shape[2]), a.dtype)

    def body(c, out):
        x = a[iA[c]]
        if scale is not None:
            x = x * scale[iA[c]][:, :, None]
        prod = einsum("nij,njk->nik", x, b[iB[c]])
        return out.at[seg[c]].add(prod, indices_are_sorted=True,
                                  mode="drop")
    return jax.lax.fori_loop(0, iA.shape[0], body, out)


def _power(a, rows, cols, scale, nb):
    """
    Power-iteration estimate of the largest eigenvalue of S A, A block
    COO (a, rows, cols) with nb block rows, S the pointwise (nb, k) or
    block (nb, k, k) scaling.
    """
    def mv(x):
        y = jax.ops.segment_sum(einsum("nij,nj->ni", a, x[cols]), rows, nb,
                                indices_are_sorted=True)
        return einsum("nij,nj->ni", scale, y) if scale.ndim == 3 \
            else scale * y

    def step(_, x):
        return mv(x / jnp.linalg.norm(x))
    x = 1 + 0.5 * jnp.sin(jnp.arange(nb * a.shape[1], dtype=a.dtype))
    x = jax.lax.fori_loop(0, _ITS - 1, step, x.reshape(nb, -1))
    return jnp.linalg.norm(mv(x / jnp.linalg.norm(x)))


def _smooth(a, rows, cols, dinv, nb, omega, P, nnzP):
    """Blocks of P = T - omega / rho(D^-1 A) D^-1 A T (plan P)."""
    rho = _power(a, rows, cols, dinv, nb)
    t = P["t"].astype(a.dtype)
    out = _accumulate(a, t, P["maps"], nnzP, -(omega / rho) * dinv[rows])
    return out.at[P["pos"]].add(t)


def _ell_of(blocks, src):
    """Block ELL data (nbr, w, r, c) of blocks (nnz, r, c)."""
    z = jnp.zeros((1,) + blocks.shape[1:], blocks.dtype)
    return jnp.concatenate([blocks, z])[src]


@functools.partial(jax.jit, static_argnames=("meta", "dtype"))
def _numerics(a, arrays, meta, omega, dtype):
    """All the levels of a plan (arrays, meta) for the blocks a of the
    finest operator (in the order of its pattern)."""
    a = a.astype(dtype)
    levels = []
    for i, (lev, (nb, nnzP, nnzPH, nnzAP, nnzN)) in enumerate(
            zip(arrays[:-1], meta[:-1])):
        rows, cols = lev["rows"], lev["cols"]
        k = a.shape[1]
        D = jnp.concatenate([a, jnp.zeros((1, k, k), dtype)])[lev["diag"]]
        d = jnp.diagonal(D, axis1=1, axis2=2)
        dinv = jnp.where(d != 0, 1 / jnp.where(d != 0, d, 1), 0)
        P = _smooth(a, rows, cols, dinv, nb, omega, lev["P"], nnzP)
        if "H" in lev:                          # nonsymmetric: from A^T
            H = lev["H"]
            aH = jnp.swapaxes(a[H["order"]], 1, 2)
            PH = _smooth(aH, H["rows"], H["cols"], dinv, nb, omega, H["P"],
                         nnzPH)
        else:
            PH = P
        R = jnp.swapaxes(PH[lev["R"]], 1, 2)
        out = dict(P=_ell_of(P, lev["sP"]), R=_ell_of(R, lev["sR"]))
        if i:
            empty = jnp.all(D == 0, axis=(1, 2))[:, None, None]
            Di = _linalg.inv(jnp.where(empty, jnp.eye(k, dtype=dtype), D))
            out.update(A=_ell_of(a, lev["sA"]), Di=Di,
                       lmax=_SAFE * _power(a, rows, cols, Di, nb))
        levels.append(out)
        AP = _accumulate(a, P, lev["AP"], nnzAP)
        a = _accumulate(R, AP, lev["RAP"], nnzN)
    last = arrays[-1]
    nb, k = meta[-1][0], a.shape[1]
    dense = jnp.zeros((nb, k, nb, k), jnp.float64).at[
        last["rows"], :, last["cols"], :].set(a.astype(jnp.float64))
    return levels, jnp.linalg.pinv(dense.reshape(nb * k, nb * k))


def numerics(p, a, dtype=jnp.float32):
    """
    The hierarchy of the plan p for the blocks a (nnz, k, k) of the
    finest operator, in the format of fempy.solvers._vcycle: per level
    the block ELL prolongation P and restriction R and, below the
    finest, the operator A, its inverse diagonal blocks Di and the
    largest eigenvalue of Di A (with a margin); the dense inverse of the
    coarsest operator (float64).
    """
    arrays = p.arrays
    if isinstance(a, jax.core.Tracer):  # inside jax.jit: no constant folding
        from fempy._jax import jindex
        arrays = jax.tree_util.tree_map(jindex, arrays)
    levels, coarse = _numerics(a, arrays, p.meta, p.omega, jnp.dtype(dtype))
    out = []
    for lev, C in zip(levels, p.C):
        d = dict(P=(lev["P"], C["P"]), R=(lev["R"], C["R"]))
        if "A" in lev:
            d.update(A=(lev["A"], C["A"]), Di=lev["Di"], lmax=lev["lmax"])
        out.append(d)
    return dict(levels=out, coarse=coarse)


def options(opts):
    """
    The keyword arguments of setup() for the pyamg options 'opts'
    (smoothed_aggregation_solver), or None when they need pyamg's own
    setup.
    """
    out = {}
    for key, val in opts.items():
        if key in ("max_coarse", "max_levels"):
            out[key] = int(val)
        elif key == "improve_candidates":
            if val is not None:
                return None
        elif key == "strength":
            name, kw = (val, {}) if isinstance(val, str) else val
            if name != "symmetric" or kw.get("theta", 0.0) != 0:
                return None
        elif key == "aggregate":
            if val != "standard":
                return None
        elif key == "smooth":
            name, kw = (val, {}) if isinstance(val, str) else val
            if name != "jacobi" or set(kw) - {"omega"}:
                return None
            out["omega"] = float(kw.get("omega", 4 / 3))
        else:
            return None
    return out
