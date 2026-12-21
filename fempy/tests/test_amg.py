import importlib.util

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from fempy import _amg, shapes, tensor as T
from fempy.assembly import energy, load, tangent
from fempy.fields import nField
from fempy.solvers import CG, _mask_blocks, _rigid_modes, dofs, solve

pyamg = pytest.mark.skipif(importlib.util.find_spec("pyamg") is None,
                           reason="pyamg not installed")
NUMBA = [False, pytest.param(True, marks=pytest.mark.skipif(
    importlib.util.find_spec("numba") is None,
    reason="numba not installed"))]
allc = np.allclose


def psi(u, gu, x):
    e = T.sym(gu)
    return 0.6 * T.tr(e) ** 2 + 0.8 * T.ddot(e, e)


def random_bsr(nbr, nbc, r, c, density, seed):
    rng = np.random.default_rng(seed)
    M = sp.random(nbr, nbc, density=density, random_state=rng, format="csr")
    M.data[:] = 1
    M = sp.kron(M, np.ones((r, c))).tobsr(blocksize=(r, c))
    M.data = rng.standard_normal(M.data.shape)
    M.sort_indices()
    return M


def ell_dense(E, ncols):
    """Dense array of a block ELL (V, C)."""
    V, C = map(np.asarray, E)
    nb, w, r, c = V.shape
    out = np.zeros((nb, r, ncols, c))
    for j in range(w):
        np.add.at(out, (np.arange(nb), slice(None), C[:, j], slice(None)),
                  V[:, j])
    return out.reshape(nb * r, ncols * c)


@pytest.mark.parametrize("numba", NUMBA)
def test_symbolic(numba):
    """Pattern of A @ B and the grouping of the block products."""
    A = random_bsr(30, 20, 1, 1, 0.15, 0).tolil()
    A[5, :] = 0                                         # an empty row
    A = A.tocsr()
    A.eliminate_zeros()
    B = random_bsr(20, 25, 1, 1, 0.2, 1).tocsr()
    iA, iB, seg, ptr, cols = _amg.symbolic(A.indptr, A.indices, B.indptr,
                                           B.indices, 25, numba=numba)
    ref = (sp.csr_matrix(A) @ sp.csr_matrix(B)).tocsr()
    ref.sort_indices()
    pat = sp.csr_matrix((np.ones(cols.size), cols, ptr), shape=(30, 25))
    assert np.array_equal(pat.indptr, ref.indptr)
    assert np.array_equal(pat.indices, ref.indices)
    assert np.all(np.diff(seg) >= 0)
    a, b = A.data.ravel(), B.data.ravel()
    vals = np.zeros(cols.size)
    np.add.at(vals, seg, a[iA] * b[iB])
    assert allc(vals, ref.data)


@pytest.mark.parametrize("nchunk", [None, 1, 3, 8, 500])
def test_symbolic_numba_numpy_equal(nchunk):
    """The numba kernel, in any number of row chunks (more than the rows
    too), gives NumPy's result exactly."""
    if importlib.util.find_spec("numba") is None:
        pytest.skip("numba not installed")
    A = random_bsr(200, 150, 1, 1, 0.05, 2).tolil()
    A[10:40, :] = 0                                     # empty rows
    A = A.tocsr()
    A.eliminate_zeros()
    B = random_bsr(150, 120, 1, 1, 0.05, 3)
    args = (A.indptr, A.indices, B.indptr, B.indices, 120)
    ref = _amg.symbolic(*args, numba=False)
    for x, y in zip(_amg.symbolic(*args, numba=True, nchunk=nchunk), ref):
        assert np.array_equal(x, y)


def elastic3d(n=6):
    d = shapes.box(nx=n)
    u = nField(d, [0.0, 0.0, 0.0])
    K = tangent(d, energy(psi), u)
    fixed = dofs(u, "left")
    free = np.ones(K.shape[0], bool)
    free[fixed] = False
    return d, u, K, fixed, free


@pyamg
@pytest.mark.parametrize("symmetric", [True, False])
def test_setup_levels(symmetric):
    """Each level: P = T - w D^-1 A T with T pyamg's tentative
    prolongator, R = P^T (symmetric), next operator R A P; the same
    level sizes as pyamg's."""
    import pyamg as pa
    from pyamg.aggregation import fit_candidates, standard_aggregation
    d, u, K, fixed, free = elastic3d()
    ptr, cols, data = _mask_blocks(K, free, 3)
    B = _rigid_modes(np.asarray(d.coors), 3)
    p = _amg.plan(ptr, cols, B, symmetric, max_coarse=4)
    H = _amg.numerics(p, data, jnp.float64)
    ml = pa.smoothed_aggregation_solver(
        sp.bsr_matrix((np.asarray(data), cols, ptr), shape=K.shape),
        B=B, symmetry="symmetric", improve_candidates=None, max_coarse=4)
    assert len(H["levels"]) == len(ml.levels) - 1
    A = sp.bsr_matrix((np.asarray(data), cols, ptr), shape=K.shape).toarray()
    Bl = B
    for i, lev in enumerate(H["levels"]):
        nc = lev["P"][0].shape[0]
        P = ell_dense(lev["P"], lev["R"][0].shape[0])
        R = ell_dense(lev["R"], nc)
        assert P.shape == ml.levels[i].P.shape
        if i > 0:
            assert allc(ell_dense(lev["A"], nc), A, atol=1e-10)
        k = A.shape[0] // nc
        S = sp.csr_array(np.abs(A).reshape(nc, k, nc, k).sum((1, 3)) > 0)
        Tt, Bl = fit_candidates(standard_aggregation(S)[0], Bl)
        Tt = Tt.toarray()
        DAT = (A / np.diag(A)[:, None]) @ Tt
        w = np.vdot(Tt - P, DAT) / np.vdot(DAT, DAT)    # omega / rho
        assert allc(P, Tt - w * DAT, atol=1e-10)
        if symmetric:
            assert allc(R, P.T)
        else:                   # R^T: the same smoothing with A^T
            DAT = (A.T / np.diag(A)[:, None]) @ Tt
            w = np.vdot(Tt - R.T, DAT) / np.vdot(DAT, DAT)
            assert allc(R.T, Tt - w * DAT, atol=1e-10)
        A = R @ A @ P
    assert allc(np.asarray(H["coarse"]), np.linalg.pinv(A), atol=1e-8)


@pyamg
def test_chunks(monkeypatch):
    """Block products in many chunks: the same hierarchy."""
    d, u, K, fixed, free = elastic3d(4)
    ptr, cols, data = _mask_blocks(K, free, 3)
    B = _rigid_modes(np.asarray(d.coors), 3)
    H = _amg.numerics(_amg.plan(ptr, cols, B, True, max_coarse=4), data,
                      jnp.float64)
    monkeypatch.setattr(_amg, "_CHUNK", 101)
    p = _amg.plan(ptr, cols, B, True, max_coarse=4)
    assert p.arrays[0]["AP"][0].shape[0] > 1
    H2 = _amg.numerics(p, data, jnp.float64)
    for a, b in zip(jax.tree.leaves(H), jax.tree.leaves(H2)):
        assert allc(a, b, atol=1e-12)


@pyamg
def test_cg_amg_plan_reused():
    """A rebuild with the same pattern reuses the plan."""
    d, u, K, fixed, free = elastic3d(6)
    r = -load(d.boundary["right"], [0.0, 0.0, -1.0])
    c = CG(precond="amg", rebuild=0.0)          # any growth: rebuild
    solve(K, r, fixed, solver=c)
    p = c._plan
    solve(1.5 * K, r, fixed, solver=c)
    solve(K, 2 * r, fixed, solver=c)
    assert c.setups >= 2 and c._plan is p
    solve(K, r, fixed[1:], solver=c)            # other free dofs
    assert c._plan is not p


@pyamg
@pytest.mark.parametrize("numba", NUMBA)
def test_cg_amg_device_vs_host(numba, monkeypatch):
    """The device setup (with numba or NumPy) and pyamg's own setup
    (forced by an option the device does not take) solve alike."""
    if not numba:
        monkeypatch.setattr(_amg, "_numba_kernel", lambda: None)
    d, u, K, fixed, free = elastic3d(8)
    r = -load(d.boundary["right"], [0.0, 0.0, -1.0])
    dev = CG(precond="amg")
    host = CG(precond="amg", diagonal_dominance=False)
    x = solve(K, r, fixed, solver=dev)
    y = solve(K, r, fixed, solver=host)
    assert allc(x.data, y.data, atol=1e-8 * abs(y.data).max())
    assert abs(dev.iterations - host.iterations) <= 2


def test_options():
    o = _amg.options
    assert o({}) == {}
    assert o(dict(improve_candidates=None, max_coarse=20)) == \
        dict(max_coarse=20)
    assert o(dict(smooth=("jacobi", {"omega": 1.0}))) == dict(omega=1.0)
    assert o(dict(strength=("symmetric", {"theta": 0.0}))) == {}
    for bad in (dict(improve_candidates="gauss_seidel"),
                dict(strength=("symmetric", {"theta": 0.1})),
                dict(aggregate="lloyd"), dict(smooth="energy"),
                dict(smooth=("jacobi", {"weighting": "local"})),
                dict(presmoother="jacobi")):
        assert o(bad) is None
