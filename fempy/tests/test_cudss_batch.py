"""
cuDSS uniform batches (fempy._cudss_batch.UniformBatch, CuDSS.batch,
the batched apparent tensors with solver="cudss"): matrices of one
pattern factorized and solved as one batch against SciPy (symmetric
indefinite, general, SPD; one and several right-hand sides), batches
in one, or in chunks under a cap (as after the GPU's memory ran out),
the factorizations kept,
other patterns and transposed unsymmetric solves in turn. GPU only.
"""

import numpy as np
import pytest
import scipy.sparse as sp

from fempy.solvers import CuDSS, _have_cudss

pytestmark = pytest.mark.skipif(
    not _have_cudss(), reason="cuDSS (nvmath-python, GPU) not available")


def pattern(n=200, seed=1):
    P = sp.random(n, n, 0.03, random_state=seed, format="csr")
    P = (P + P.T + sp.identity(n)).tocsr()
    P.data[:] = 1.0
    P.sort_indices()
    return P


def matrices(count, sym=True, n=200, seed=0):
    """count matrices of one pattern: symmetric indefinite or general."""
    rng = np.random.default_rng(seed)
    P = pattern(n)
    out = []
    for i in range(count):
        A = P.copy()
        A.data = rng.standard_normal(A.nnz)
        if sym:
            A = A + A.T
        A = (A + sp.identity(n) * (15.0 if i % 2 else -15.0)).tocsr()
        A.sort_indices()
        out.append(A)
    return out


def residual(As, Xs, Bs, transpose=False):
    return max(np.abs((A.T if transpose else A) @ X - B).max()
               for A, X, B in zip(As, Xs, Bs))


@pytest.mark.parametrize("mtype", ["symmetric", "general", "spd"])
def test_uniform_batch(mtype):
    from fempy._cudss_batch import UniformBatch
    As = matrices(6, sym=mtype != "general")
    if mtype == "spd":
        As = [(A @ A.T + sp.identity(A.shape[0])).tocsr() for A in As]
    Ms = [sp.triu(A).tocsr() if mtype != "general" else A for A in As]
    for M in Ms:
        M.sort_indices()
    assert all(np.array_equal(M.indices, Ms[0].indices) for M in Ms)
    ub = UniformBatch(Ms[0].indptr, Ms[0].indices, len(Ms), mtype)
    try:
        V = np.stack([M.data for M in Ms])
        rng = np.random.default_rng(2)
        for m in (1, 3):
            R = rng.standard_normal((len(As), As[0].shape[0], m))
            if not ub.same(V):
                ub.factorize(V)
            assert residual(As, ub.solve(R), R) < 1e-10
        assert ub.factorizations == 1
    finally:
        ub.free()


@pytest.mark.parametrize("cap, chunks", [(None, [(0, 20)]),
                                         (8, [(0, 7), (1, 7), (2, 7)])])
def test_batch_chunks_and_kept(cap, chunks):
    As = matrices(20)
    rng = np.random.default_rng(3)
    Bs = [rng.standard_normal((A.shape[0], 6)) for A in As]
    f = CuDSS()
    f._ub_cap = cap
    try:
        Xs = f.batch(As, Bs)
        assert residual(As, Xs, Bs) < 1e-10
        assert f.factorizations == 20
        assert sorted(f._ubs) == chunks
        Xs = f.batch(As, [B[:, :2] for B in Bs])  # (kept: solves only)
        assert f.factorizations == 20
        assert residual(As, Xs, [B[:, :2] for B in Bs]) < 1e-10
        b = Bs[0][:, 0]                     # (a vector: its shape back)
        assert f.batch(As[:2], [b, b])[0].shape == b.shape
    finally:
        f.free()
    assert not getattr(f, "_ubs", None)


def test_batch_in_turn():
    """Other patterns, a transposed unsymmetric solve: one by one."""
    rng = np.random.default_rng(4)
    f = CuDSS()
    try:
        As = matrices(2) + [sp.identity(200, format="csr") * 3.0]
        Bs = [rng.standard_normal(200) for _ in As]
        assert residual(As, f.batch(As, Bs), Bs) < 1e-10
        Ag = matrices(3, sym=False)
        Bs = [rng.standard_normal((200, 2)) for _ in Ag]
        assert residual(Ag, f.batch(Ag, Bs, transpose=True), Bs,
                        transpose=True) < 1e-10
        assert not getattr(f, "_ubs", None)
    finally:
        f.free()


def test_apparent_cudss():
    """The batched apparent tensors with solver="cudss": its uniform
    batches, the tensors of the cells in turn."""
    from fempy import solvers as S
    from fempy.homogenization import apparent
    from fempy.tests.test_stack import cells
    cs = cells("generalized", 4)
    C = apparent(cs, solver="cudss")
    assert S._SHARED["cudss"].__dict__.get("_ubs")
    np.testing.assert_allclose(C, apparent(cs, batch=False,
                                           solver="cudss"),
                               rtol=1e-11, atol=1e-12)
    S.free_shared()


def test_thread_without_a_context():
    """Calls in a thread with no CUDA context current (JAX on the CPU
    runs the host callbacks of the solves on such threads; JAX on the
    GPU makes its own context current in them): the GPU's context made
    current there, a solve, a kept one and a batch as in the thread
    that made the solver."""
    import threading
    As = matrices(3)
    rng = np.random.default_rng(5)
    Bs = [rng.standard_normal(A.shape[0]) for A in As]
    f = CuDSS()
    try:
        f(As[0], Bs[0])                     # (made in this thread)
        got = {}

        def run():
            try:
                got["one"] = f(As[1], Bs[1])            # (factorized)
                got["again"] = f._solve_kept(Bs[0])           # (kept: As[1])
                got["batch"] = f.batch(As, Bs)
            except Exception as e:
                got["error"] = e

        t = threading.Thread(target=run)
        t.start()
        t.join()
        assert "error" not in got, repr(got.get("error"))
        assert residual(As[1:2], [got["one"]], Bs[1:2]) < 1e-10
        assert residual(As[1:2], [got["again"]], Bs[:1]) < 1e-10
        assert residual(As, got["batch"], Bs) < 1e-10
    finally:
        f.free()
