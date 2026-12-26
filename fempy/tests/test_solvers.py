import jax
import jax.numpy as jnp
import numpy as np
import pytest
import scipy.sparse as sp

from fempy import shapes, tensor as T
from fempy.assembly import (Matrix, energy, load, residual, tangent,
                            weak)
from fempy.fields import nField
from fempy.solvers import (AMG, CG, ConvergenceError, CuDSS, Pardiso,
                           SuperLU, _have_cudss, _have_pardiso,
                           _rigid_modes, dofs, newton, solve)

allc = np.allclose
pardiso = pytest.mark.skipif(not _have_pardiso(),
                             reason="pypardiso (MKL) not available")
amg = pytest.mark.skipif(
    __import__("importlib").util.find_spec("pyamg") is None,
    reason="pyamg not installed")
cudss = pytest.mark.skipif(not _have_cudss(),
                           reason="cuDSS (nvmath-python, GPU) not available")
SOLVERS = ["scipy", pytest.param("pardiso", marks=pardiso),
           pytest.param("cudss", marks=cudss), "auto", "cg",
           lambda A, b: sp.linalg.spsolve(A.tocsc(), b)]


def psi(u, gu, x):
    e = T.sym(gu)
    return 0.6 * T.tr(e) ** 2 + 0.8 * T.ddot(e, e)


def advection(v, gv, u, gu, x):
    """Non-symmetric: diffusion + advection along x."""
    return gu @ gv + 5.0 * gu[0] * v


def elastic():
    d = shapes.rectangle(2, 1, 6, 3, "quad8")
    u = nField(d, [0.0, 0.0])
    K = tangent(d, energy(psi), u)
    r = -load(d.boundary["right"], [0.0, -1.0])
    return d, u, K, r, dofs(u, "left")


def frozen(A):
    """A (CSR) with its values read-only throughout (a kept reduced K,
    solvers._reduced_csr)."""
    data = A.data.copy()
    data.flags.writeable = False
    F = sp.csr_matrix((data, A.indices, A.indptr), shape=A.shape)
    F.has_sorted_indices = A.has_sorted_indices
    return F


def convection():
    d = shapes.rectangle(1, 1, 5, 5, "tria6")
    u = nField(d, 0.0)
    K = tangent(d, weak(advection), u)
    return d, u, K, -load(d, 1.0), dofs(u, d.boundary.nodes)


def test_dofs():
    """Node-major numbering; groups by name, ids or a mask; components
    integers in range."""
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)      # left: nodes 0, 3
    u = nField(d, [0.0, 0.0])
    left = d.ngroup("left")
    assert np.array_equal(dofs(u, "left"),
                          np.sort(np.r_[2 * left, 2 * left + 1]))
    assert np.array_equal(dofs(u, "left", comps=1), np.sort(2 * left + 1))
    assert np.array_equal(dofs(u, left[::-1], comps=[1, 1]),
                          dofs(u, "left", comps=1))
    assert np.array_equal(dofs(u, d.x[:, 0] < 0.5, 0), 2 * left)
    assert np.array_equal(dofs(u), np.arange(2 * d.nnode))
    assert dofs(u, "left", comps=[]).size == 0
    assert np.array_equal(dofs(nField(d, 0.0), "left"), left)
    for bad in (2, -1, [0, 2]):
        with pytest.raises(ValueError, match="out of range"):
            dofs(u, "left", comps=bad)
    for bad in (0.5, [0.0, 1.0], True):
        with pytest.raises(ValueError, match="not integers"):
            dofs(u, "left", comps=bad)
    with pytest.raises(KeyError):
        dofs(u, "nope")


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("problem", [elastic, convection])
def test_solve(problem, solver):
    d, u, K, r, fixed = problem()
    du = solve(K, r, fixed, solver=solver)
    ref = solve(K, r, fixed, solver="scipy")
    assert isinstance(du, nField)
    assert allc(du.data, ref.data, atol=1e-10 * abs(ref.data).max())
    # K du = -r on the free dofs
    A = K.to_scipy()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    assert allc((A @ np.ravel(du.data) + np.ravel(r.data))[free], 0,
                atol=1e-10)
    # prescribed values
    du2 = solve(K, r, fixed, du_fixed=0.1, solver=solver)
    assert allc(np.ravel(du2.data)[fixed], 0.1)


MANY = SOLVERS + [pytest.param("amg", marks=amg),
                  pytest.param("cg-amg", marks=amg)]


@pytest.mark.parametrize("solver", MANY)
@pytest.mark.parametrize("problem", [elastic, convection])
def test_solve_many(problem, solver):
    """Several loads at once agree with separate solves: lists of
    nFields or flat arrays, columns (ndof, m), du_fixed shared or per
    load."""
    d, u, K, r, fixed = problem()
    rng = np.random.default_rng(3)
    loads = [r, r * 2.0, r._new(rng.random(r.shape)), r * 0.0]
    ref = [solve(K, q, fixed, solver="scipy") for q in loads]
    tol = 1e-9 * max(abs(x.data).max() for x in ref)
    out = solve(K, loads, fixed, solver=solver)
    assert isinstance(out, list) and len(out) == 4
    for x, y in zip(out, ref):
        assert isinstance(x, nField)
        assert allc(x.data, y.data, atol=tol)
    assert allc(out[3].data, 0)                 # a zero load
    flat = [np.ravel(q.data) for q in loads]
    cols = solve(K, np.stack(flat, 1), fixed, solver=solver)
    assert cols.shape == (K.shape[0], 4)
    assert allc(np.asarray(cols), np.stack([np.ravel(y.data) for y in ref],
                                           1), atol=tol)
    vals = rng.random((len(fixed), 2))          # du_fixed per load
    two = solve(K, flat[:2], fixed, du_fixed=vals, solver=solver)
    for i in range(2):
        one = solve(K, flat[i], fixed, du_fixed=vals[:, i], solver="scipy")
        assert allc(two[i], one, atol=tol)
        assert allc(np.asarray(two[i])[fixed], vals[:, i])
    shared = solve(K, flat[:2], fixed, du_fixed=0.1, solver=solver)
    assert allc(np.asarray(shared[1])[fixed], 0.1)


@pardiso
def test_pardiso_many_one_factorization():
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.to_scipy()[free][:, free].tocsr()
    B = np.random.default_rng(4).random((A.shape[0], 3))
    p = Pardiso()
    X = p(A, B)
    assert X.shape == B.shape and p.analyses == 1
    assert allc(A @ X, B, atol=1e-10)


def test_cg_block_columns():
    """Block CG / BiCGSTAB: columns converging at different iterations,
    a zero column, the slowest one reported; jax.grad through it."""
    for problem, sym in ((elastic, True), (convection, False)):
        d, u, K, r, fixed = problem()
        b = np.ravel(r.data)
        B = np.stack([b, np.zeros_like(b), b + 1e3 * np.random.default_rng(
            5).random(b.size)], 1)
        c = CG(symmetric=sym)
        X = solve(K, B, fixed, solver=c)
        its = []
        for i in range(3):
            x = solve(K, B[:, i], fixed, solver=c)
            its.append(c.iterations)
            assert allc(X[:, i], x, atol=1e-10 * abs(x).max() + 1e-300)
        assert allc(X[:, 1], 0)
        assert its[1] == 0
        solve(K, B, fixed, solver=c)
        assert abs(c.iterations - max(its)) <= 2     # (rounding)
    d, u, K, r, fixed = elastic()
    c = CG(symmetric=True)

    def compliance(s):          # two loads, c(s) = c0 / s
        du = solve(s * K, [r, r * 2.0], fixed, solver=c)
        return -jnp.vdot(r.data, du[0].data) - jnp.vdot(r.data, du[1].data)

    c1 = compliance(1.0)
    assert allc(jax.grad(compliance)(2.0), -c1 / 4.0, rtol=1e-8)


def test_unknown_solver():
    d, u, K, r, fixed = elastic()
    with pytest.raises(ValueError, match="unknown solver"):
        solve(K, r, fixed, solver="umfpack")


@pardiso
def test_eager_solves_keep_the_named_solver():
    """Eager solves by name use the solver kept per name. Separate calls
    of solve and of Model.solve thus analyse a pattern once. They
    factorize only new values. free_shared releases the solver."""
    from fempy import Dirichlet, Heat
    from fempy import materials as Ma
    from fempy import solvers as S
    d, u, K, r, fixed = elastic()
    S.free_shared()
    S._SHARED.pop("pardiso", None)
    x1 = solve(K, r, fixed, solver="pardiso")
    p = S._SHARED["pardiso"]
    assert p.analyses == 1 and p.factorizations == 1
    x2 = solve(2.0 * K, r, fixed, solver="pardiso")
    assert p.analyses == 1 and p.factorizations == 2
    assert allc(x2.data, x1.data / 2)
    solve(2.0 * K, r, fixed, solver="pardiso")      # the same matrix
    assert p.analyses == 1 and p.factorizations == 2
    h = shapes.rectangle(1.0, 1.0, 4, 4)
    for k in (1.0, 2.0):
        heat = Heat(h, Ma.Fourier(k), constraints=[
            Dirichlet("left", 0.0), Dirichlet("right", 1.0)])
        heat.solve(solver="pardiso")
    assert p.analyses == 2 and p.factorizations == 4
    S.free_shared()
    assert p._pattern is None and S._SHARED["pardiso"] is p


@pardiso
def test_pardiso_reuse_and_type():
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.to_scipy()[free][:, free].tocsr()
    b = np.ones(A.shape[0])
    p = Pardiso()
    x = p(A, b)
    assert p.analyses == 1 and p._pattern[0] == -2   # symmetric detected
    assert allc(A @ x, b)
    # new values, same pattern: no new analysis
    x2 = p(2 * A, b)
    assert p.analyses == 1 and allc(x2, x / 2)
    # non-symmetric matrix: general type, new analysis
    N = (A + sp.diags(np.linspace(0, 1, A.shape[0] - 1), 1)).tocsr()
    xn = p(N, b)
    assert p.analyses == 2 and p._pattern[0] == 11 and allc(N @ xn, b)
    # forced general type on a symmetric matrix
    q = Pardiso(symmetric=False)
    assert allc(q(A, b), x) and q._pattern[0] == 11
    # symmetric with a missing diagonal entry: general type
    S = sp.csr_matrix(np.array([[0.0, 1.0], [1.0, 0.0]]))
    S.eliminate_zeros()
    assert allc(q(S, [1.0, 2.0]), [2.0, 1.0])
    assert allc(Pardiso()(S, [1.0, 2.0]), [2.0, 1.0])
    p.free()
    q.free()
    assert p._pattern is None


def test_reduced_csr_as_sliced():
    """K on the free dofs straight from the blocks (Pattern.reduced) is
    to_scipy()[free][:, free]: structure and values; non-symmetric
    blocks; Pardiso's symmetry detection on it."""
    from fempy.solvers import _CSRPlan, _reduced_csr
    d, u, K, r, fixed = elastic()
    rng = np.random.default_rng(0)
    free = K.active & (rng.random(K.shape[0]) > 0.3)
    N = Matrix(K.data + 0.01 * jnp.asarray(
        rng.random(K.data.shape)), K.pattern)
    for M, sym in ((K, True), (N, False)):
        A = _reduced_csr(M, free)
        B = M.to_scipy()[free][:, free].tocsr()
        B.sort_indices()
        assert np.array_equal(A.indptr, B.indptr)
        assert np.array_equal(A.indices, B.indices)
        assert np.array_equal(A.data, B.data)
        assert _CSRPlan(A).symmetric(A) == sym
    assert _reduced_csr(K, free) is not None    # (cached)


def test_superlu_keeps_factorization():
    """SuperLU: the same matrix is a solve only, a matrix equal up to
    rounding is refined with the kept factorization, a changed one is
    factorized; transposed solves, columns, _near()."""
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.to_scipy()[free][:, free].tocsr()
    N = (A + sp.diags(np.linspace(0, 1, A.shape[0] - 1), 1)).tocsr()
    b = np.ones(A.shape[0])
    f = SuperLU()
    x = f(N, b)
    assert f.factorizations == 1 and allc(N @ x, b)
    assert allc(N.T @ f(N, b, transpose=True), b)
    B = np.column_stack([b, np.arange(b.size, dtype=float)])
    assert allc(N @ f(N, B), B) and f.factorizations == 1
    N1 = N * (1 + 4e-16)
    N1.data[::7] *= 1 + 1e-15
    x1 = f(N1, b)
    assert f.factorizations == 1
    assert np.linalg.norm(N1 @ x1 - b) < 1e-12 * np.linalg.norm(b)
    x2 = f._near(1.001 * N, b)                       # refined, no new one
    assert f.factorizations == 1 and allc(1.001 * N @ x2, b)
    f(2 * N, b)
    assert f.factorizations == 2
    f.free()
    assert allc(N @ f(N, b), b) and f.factorizations == 3


@pardiso
def test_pardiso_same_readonly_matrix():
    """The matrix of the factorization given again, read-only throughout
    (a kept reduced K, solvers._solve_host): a solve only, no comparison
    of the values; a writeable one changed in place: compared,
    refactorized; the transpose solve from the kept factorization too."""
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.to_scipy()[free][:, free].tocsr()
    A = (A + sp.diags(np.linspace(0, 1, A.shape[0] - 1), 1)).tocsr()
    A.sort_indices()
    A = frozen(A)
    b = np.ones(A.shape[0])
    p = Pardiso()
    x = p(A, b)
    p._factor = p._factor * 0.0         # (a comparison would now fail)
    assert allc(p(A, b), x) and p.factorizations == 1
    assert allc(A.T @ p(A, b, transpose=True), b)
    W = A.copy()                        # writeable: values compared
    q = Pardiso()
    q(W, b)
    W.data *= 2.0
    assert allc(q(W, b), x / 2) and q.factorizations == 2


@pytest.mark.parametrize("solver", [pytest.param(Pardiso, marks=pardiso),
                                    pytest.param(CuDSS, marks=cudss)])
def test_solve_only_needs_fixed_values(solver, monkeypatch):
    """The matrix of the factorization given again with values read-only
    throughout: a solve only (no preparation, no comparison); values
    read-only in a view of a writeable array, changed through that
    array: compared, and factorized again."""
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A0 = K.to_scipy()[free][:, free].tocsr()
    A0.sort_indices()
    b = np.ones(A0.shape[0])
    x = sp.linalg.spsolve(A0.tocsc(), b)
    root = A0.data.copy()
    view = root[:]
    view.flags.writeable = False
    A = sp.csr_matrix((view, A0.indices, A0.indptr), shape=A0.shape)
    f = solver()
    assert allc(f(A, b), x)
    root *= 2.0
    assert allc(f(A, b), x / 2) and f.factorizations == 2
    R = frozen(A0)
    g = solver()
    assert allc(g(R, b), x)
    monkeypatch.setattr(g, "_prepare", lambda A: pytest.fail("prepared"))
    assert allc(g(R, b), x) and allc(g(R, 2 * b), 2 * x)
    assert g.factorizations == 1
    f.free()
    g.free()


def test_symmetry_and_scaling_in_one_pass():
    """_CSRPlan.symmetric(scaled=True): the symmetry of the equilibrated
    test and, for a symmetric matrix, the equilibrated upper triangle as
    _equilibrated gives it (to rounding); an asymmetry of rounding is
    symmetric, one of 1e-9 of the scaled entries in a single entry is
    not; a zero diagonal entry: the test without the scaled values."""
    from fempy.solvers import _CSRPlan, _equilibrated, _upper
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.to_scipy()[free][:, free].tocsr()
    A.sort_indices()
    rng = np.random.default_rng(5)
    A.data *= 1 + 1e-15 * rng.standard_normal(A.nnz)
    plan = _CSRPlan(A)
    sym, hint = plan.symmetric(A, scaled=True)
    assert sym and hint is not None and plan.symmetric(A)
    M, _ = _upper(plan, A, True, hint)
    Ms, sc = _equilibrated(M, plan.layout(True), hint)
    Mr, scr = _equilibrated(sp.triu(A).tocsr())
    assert allc(Ms.toarray(), Mr.toarray(), rtol=1e-14, atol=0)
    assert allc(sc, scr, rtol=1e-15, atol=0)
    assert allc(np.diag(Ms.toarray()), 1.0, rtol=1e-15, atol=0)
    i, j = 3, A.indices[A.indptr[3] + 1]            # (an off-diagonal)
    k = A.indptr[i] + np.flatnonzero(A.indices[A.indptr[i]:
                                               A.indptr[i + 1]] == j)[0]
    B = A.copy()
    B.data[k] += 1e-9 * np.sqrt(abs(A[i, i] * A[j, j]))
    assert plan.symmetric(B, scaled=True) == (False, None)
    assert not plan.symmetric(B)
    Z = A.copy()
    Z.data[plan.diag[0]] = 0.0                     # (a zero pivot)
    assert plan.symmetric(Z, scaled=True) == (True, None)


def test_sampled_comparisons():
    """Large arrays are compared on a sample first: equal ones equal, a
    difference outside the sample found by the full comparison; the
    closeness of the values of a matrix likewise, with the rows given
    or found."""
    from fempy.solvers import _SAMPLE, _close_eq, _equal_array, _sample
    n = 40 * _SAMPLE
    s = _sample(n)
    k = s.step // 2                 # (not in the sample)
    a = np.random.default_rng(6).random(n) + 1.0
    b = a.copy()
    assert _equal_array(a, b)
    b[k] += 1.0
    assert not _equal_array(a, b)
    b[k], b[0] = a[k], a[0] + 1.0
    assert not _equal_array(a, b)
    M = sp.diags(a).tocsr()
    sc = 1 / np.sqrt(a)
    rows = np.arange(n, dtype=np.int32)
    F = a * (1 + 1e-14)
    assert _close_eq(F, M, sc) and _close_eq(F, M, sc, rows=rows)
    F[k] *= 1 + 1e-8
    assert not _close_eq(F, M, sc) and not _close_eq(F, M, sc, rows=rows)


@pardiso
def test_pardiso_reuses_nearly_equal_matrix():
    """A matrix equal to the factorized one up to rounding (e.g. a time
    step off by an ulp) is solved with the kept factorization, refined
    with the new matrix; a real change factorizes again."""
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.to_scipy()[free][:, free].tocsr()
    b = np.ones(A.shape[0])
    p = Pardiso()
    p(A, b)
    A1 = A * (1 + 4e-16)
    A1.data[::7] *= 1 + 1e-15
    x = p(A1, b)
    assert p.factorizations == 1 and p.analyses == 1
    assert np.linalg.norm(A1 @ x - b) < 1e-12 * np.linalg.norm(b)
    assert allc(p(A1, b, transpose=True), x)     # (symmetric)
    p(1.001 * A, b)
    assert p.factorizations == 2
    p.free()


@pytest.mark.parametrize("solver", [
    pytest.param(Pardiso, marks=pardiso), SuperLU,
    pytest.param(CuDSS, marks=cudss)])
def test_near_factorizes_a_farther_matrix(solver):
    """_near() refines with the kept factorization while that takes a few
    steps; a matrix that would need ~10 (contraction ~0.1: the kept
    factorization that of the previous parameters of a differentiated
    run) is factorized, and the next solves with it are direct."""
    n = 60
    A = sp.diags([-np.ones(n - 1), 3 * np.ones(n), -np.ones(n - 1)],
                 [-1, 0, 1]).tocsr()
    b = np.linspace(1.0, 2.0, n)
    f = solver()
    f(A, b)
    A0 = (A + 1e-6 * sp.eye(n)).tocsr()             # near: refined
    assert allc(A0 @ f._near(A0, b), b) and f.factorizations == 1
    A1 = (A + 0.1 * sp.eye(n)).tocsr()              # farther
    x1 = f._near(A1, b)
    assert f.factorizations == 2
    assert np.linalg.norm(A1 @ x1 - b) < 1e-10 * np.linalg.norm(b)
    assert allc(A1 @ f._near(A1, b), b) and f.factorizations == 2


@pytest.mark.parametrize("solver", [
    pytest.param(Pardiso, marks=pardiso), SuperLU,
    pytest.param(CuDSS, marks=cudss)])
def test_near_the_factorized_matrix_is_direct(solver, monkeypatch):
    """_near() with the factorized matrix itself (a linear problem at a
    constant step, its tangents) solves directly: no refinement (no
    residual), no new factorization; Pardiso: also of a symmetric matrix
    (its upper triangle factorized). CuDSS: equal to rounding (the GPU's
    solves are not bitwise reproducible), N^T factorized once."""
    import fempy.solvers as fs
    n = 60
    A = sp.diags([-np.ones(n - 1), 3 * np.ones(n), -np.ones(n - 1)],
                 [-1, 0, 1]).tocsr()
    N = (A + sp.diags(np.linspace(0, 1, n - 1), 1)).tocsr()
    B = np.column_stack([np.linspace(1.0, 2.0, n), np.ones(n)])
    for M in (A, N):
        f = solver()
        x = f(M, B[:, 0])

        def refined(*a, **k):
            raise AssertionError("refined")
        with monkeypatch.context() as m:
            m.setattr(fs, "_refined", refined)
            same = np.array_equal if solver is not CuDSS else \
                (lambda a, b: np.allclose(a, b, rtol=1e-14, atol=0))
            assert same(f._near(M.copy(), B[:, 0]), x)
            assert allc(M @ f._near(M.copy(), B), B)
            assert allc(M.T @ f._near(M.copy(), B, transpose=True), B)
        # (CuDSS: the transpose of the unsymmetric N factorized apart)
        assert f.factorizations == (2 if solver is CuDSS and M is N else 1)



@cudss
def test_cudss_reuse_types_and_columns():
    """CuDSS: the analysis kept for the same pattern and type, the
    factorization for the same matrix; blocks of right-hand sides wider
    than the solver's (chunked); the transpose of an unsymmetric matrix
    (A^T factorized apart, once per A); spd=True: Cholesky, LDL^T after
    a failed one (a saddle point, its zero diagonal stored), kept for
    that pattern."""
    n = 80
    A = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)],
                 [-1, 0, 1]).tocsr()
    U = (A + sp.diags(0.3 * np.ones(n - 2), 2)).tocsr()
    b = np.linspace(1.0, 2.0, n)
    B = np.column_stack([b, np.ones(n), b ** 2])
    f = CuDSS()
    x = f(A, b)                                     # (a 1-column solver)
    assert allc(A @ x, b) and (f.analyses, f.factorizations) == (1, 1)
    assert allc(A @ f(A, B), B) and f.factorizations == 1
    assert allc(2 * A @ f(2 * A, B), B)
    assert (f.analyses, f.factorizations) == (1, 2)
    X = f(U, B)
    assert allc(U @ X, B) and f._key[0] == "general"
    assert allc(U.T @ f(U, B, transpose=True), B)
    assert allc(U.T @ f(U, b, transpose=True), b)
    assert f.factorizations == 4                    # U, U^T once
    assert allc(2 * U.T @ f(2 * U, b, transpose=True), b)
    assert f.factorizations == 6
    f.free()
    S = sp.bmat([[A, np.ones((n, 1))], [np.ones((1, n)), None]]).tolil()
    S[n, n] = 1.0
    S = S.tocsr()
    S.data[S.indptr[n] + np.flatnonzero(S.indices[S.indptr[n]:] == n)] = 0
    g = CuDSS(spd=True)
    assert allc(A @ g(A, b), b) and g._key[0] == "spd" and g.fallbacks == 0
    bs = np.r_[b, 1.0]
    assert allc(S @ g(S, bs), bs) and g._key[0] == "symmetric"
    assert g.fallbacks == 1
    S2 = S.copy()
    S2.data *= 2
    assert allc(S2 @ g(S2, bs), bs) and g.fallbacks == 1   # (kept)
    g.free()


@cudss
def test_cudss_kept_structures_and_shared():
    """CuDSS(keep=2): alternating patterns analysed and factorized once
    each (keep=1: again at each switch); out of memory in a new analysis:
    the kept ones released, retried; solver="cudss": one CuDSS shared by
    the solve calls (its analysis and factorization kept), released by
    free_shared() (the object kept: analysed again on use)."""
    import fempy.solvers as S
    n = 60
    A = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)],
                 [-1, 0, 1]).tocsr()
    W = (A + sp.diags([0.2 * np.ones(n - 3)] * 2, [-3, 3])).tocsr()
    U = (A + sp.diags([0.1 * np.ones(n - 5)] * 2, [-5, 5])).tocsr()
    b = np.linspace(1.0, 2.0, n)
    for keep, analyses in ((2, 2), (1, 4)):
        f = CuDSS(keep=keep)
        for _ in range(2):
            assert allc(A @ f(A, b), b) and allc(W @ f(W, b), b)
        assert f.analyses == analyses and f.factorizations == analyses
        f.free()
        assert f._ds is None and f._pool == []
    f = CuDSS(keep=3)
    f(A, b), f(W, b)
    new, failed = f._new, []

    def oom(*a):
        if not failed:
            failed.append(1)
            raise MemoryError("out of memory")
        return new(*a)
    f._new = oom
    assert allc(U @ f(U, b), b) and failed and f._pool == []
    f.free()
    with pytest.raises(ValueError):
        CuDSS(keep=0)
    S.free_shared()
    d, u, K, r, fixed = elastic()
    h = S._SHARED.get("cudss")
    n0 = (h.analyses, h.factorizations) if h is not None else (0, 0)
    du = solve(K, r, fixed, solver="cudss")
    h = S._SHARED["cudss"]
    assert allc(solve(K, r, fixed, solver="cudss"), du)
    assert S._SHARED["cudss"] is h and (h.analyses - n0[0],
                                        h.factorizations - n0[1]) == (1, 1)
    S.free_shared()                     # (released, the object kept)
    assert S._SHARED["cudss"] is h and h._ds is None
    assert allc(solve(K, r, fixed, solver="cudss"), du)
    assert h.analyses - n0[0] == 2
    S.free_shared()


@pardiso
def test_pardiso_refine():
    """refine: PARDISO's iterative refinement steps (0: only after
    perturbed pivots; n: up to n at every solve)."""
    d, u, K, r, fixed = elastic()
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.to_scipy()[free][:, free].tocsr()
    b = np.ones(A.shape[0])
    for refine, steps in ((0, 0), (2, 2)):
        p = Pardiso(refine=refine)
        x = p(A, b)
        assert np.linalg.norm(A @ x - b) < 1e-12 * np.linalg.norm(b)
        assert p._s.iparm[7] == refine and p._s.iparm[6] == steps
        p.free()


@pardiso
def test_pardiso_scale_free():
    """A transient Darcy matrix in physical units (entries ~1e-16): the
    symmetric indefinite mode perturbed its pivots (O(1) errors) before
    the matrix was scaled; the kept factorization too (the same
    matrix)."""
    from fempy import Flow, Material
    from fempy import materials as M
    d = shapes.rectangle(0.02, 0.1, 1, 20, "quad8")
    m = Flow(d, Material(storage=6.6e-11, flow=M.Darcy(5.6e-17)))
    K = m.system(m.zero(), m.initial_state(), m.zero())[1]
    A = (K.to_scipy() + m.damping().to_scipy() / 900.0).tocsr()
    top = np.isclose(np.asarray(d.coors)[:, 1], 0.1)
    A = A[~top][:, ~top].tocsr()
    assert abs(A).max() < 1e-15
    b = np.ones(A.shape[0])
    ref = sp.linalg.spsolve(A.tocsc(), b)
    p = Pardiso()
    for _ in range(2):
        x = p(A, b)
        assert np.abs(x - ref).max() < 1e-12 * np.abs(ref).max()
    assert p.factorizations == 1
    assert np.abs(p._near(A * (1 + 1e-9), b) - ref).max() \
        < 1e-8 * np.abs(ref).max()
    p.free()


def mixed_units():
    """A symmetric indefinite saddle point [[K, B], [B^T, -C]] (a u-p
    block matrix) with the u rows in ~1e10 and the p rows in ~1e-16 (Pa
    and Darcy in m^2 / (Pa s)): D A0 D, D = 1e5 (u), 1e-8 (p); its
    solution from the well scaled A0."""
    n, m = 40, 15
    r = np.random.default_rng(3)
    K = sp.diags([-np.ones(n - 1), 2.5 * np.ones(n), -np.ones(n - 1)],
                 [-1, 0, 1])
    B = sp.random(n, m, density=0.2, random_state=4) + \
        sp.eye(n, m) * 0.5
    C = sp.diags(0.3 + r.random(m))
    A0 = sp.bmat([[K, B], [B.T, -C]]).tocsr()
    D = sp.diags(np.r_[np.full(n, 1e5), np.full(m, 1e-8)])
    A = (D @ A0 @ D).tocsr()
    x0 = r.standard_normal(n + m)
    x = x0 / D.diagonal()
    return A, A @ x, x


@pytest.mark.parametrize("solver", [
    pytest.param(lambda: Pardiso(symmetric=True), marks=pardiso),
    pytest.param(lambda: Pardiso(symmetric=False), marks=pardiso),
    SuperLU, pytest.param(lambda: CuDSS(symmetric=True), marks=cudss),
    pytest.param(lambda: CuDSS(symmetric=False), marks=cudss)])
def test_equilibrated_mixed_units(solver):
    """Rows of 1e10 next to rows of 1e-16: equilibrated (unit diagonal)
    before the factorization, the solution to rounding; the kept
    factorization and the transpose too."""
    A, b, x = mixed_units()
    f = solver()
    for _ in range(2):
        y = f(A, b)
        np.testing.assert_allclose(y, x, rtol=1e-9,
                                   atol=1e-9 * np.abs(x).max())
    np.testing.assert_allclose(f(A, A.T @ x, transpose=True), x,
                               rtol=1e-9, atol=1e-9 * np.abs(x).max())
    assert f.factorizations == 1


@pardiso
def test_pardiso_unsymmetric_small_blocks():
    """An unsymmetric coupling in rows of small units (K_pu != K_up^T,
    entries ~1e-3 next to ~1e10): symmetric for a test relative to max|A|
    (PARDISO then used the upper triangle: steps 100x wrong), not for the
    equilibrated test."""
    from fempy.solvers import _CSRPlan, _is_symmetric
    A, _, x = mixed_units()
    n = 40
    L = A.tolil()
    L[n:, :n] = 2.0 * L[n:, :n]                 # (K_pu = 2 K_up^T)
    A = L.tocsr()
    A.sort_indices()
    b = A @ x
    assert not _CSRPlan(A).symmetric(A) and not _is_symmetric(A)
    np.testing.assert_allclose(Pardiso()(A, b), x, rtol=1e-8,
                               atol=1e-8 * np.abs(x).max())

@pardiso
def test_pardiso_singular():
    A = sp.csr_matrix(([1.0], ([0], [0])), shape=(3, 3))
    with pytest.raises(ValueError, match="empty rows"):
        Pardiso()(A, np.ones(3))


def test_newton_info():
    """newton's 'info' gets the iterations of the solve (plain and
    differentiated)."""
    d = shapes.rectangle(1, 1, 4, 4, "quad4")
    kern = weak(lambda v, gv, u, gu, x, k: (1 + k * u ** 2) * gu @ gv - v)
    u0 = nField(d, 0.0)
    fixed = dofs(u0, d.boundary.nodes)

    def system(u, k):
        return residual(d, kern, u, k), tangent(d, kern, u, k)
    info = {}
    newton(system, u0, fixed, args=(1.0,), info=info)
    assert 2 <= info["iterations"] <= 8
    lin = {}
    newton(system, u0, fixed, args=(0.0,), info=lin)     # (linear)
    assert lin["iterations"] <= 2
    traced = {}
    jax.jacfwd(lambda k: newton(system, u0, fixed, args=(k,),
                                info=traced).data)(1.0)
    assert traced["iterations"] == info["iterations"]


def test_newton_least():
    """least: the fewest linear solves, also from a start that passes the
    test (info's 'met'), to a better solution; none without it."""
    from fempy import Dirichlet, Heat
    from fempy import materials as Ma
    d = shapes.rectangle(1.0, 1.0, 4, 4)
    heat = Heat(d, Ma.Fourier(1.0), constraints=[
        Dirichlet("left", 0.0), Dirichlet("right", 1.0)])
    u = heat.solve()
    x = np.asarray(d.coors)[:, 0]
    free = (x > 0) & (x < 1)
    near = u._new(u.data + 1e-9 * free * np.cos(40 * x))
    for least, solves in ((0, 0), (1, 1), (2, 2)):
        info = {}
        v = heat.solve(near, tol=1e-6, info=info, least=least)
        assert info["met"] is True and info["iterations"] == solves
        err = float(abs(v.data - x).max())
        assert err < 1e-13 if least else 1e-10 < err < 2e-9
    info = {}
    heat.solve(tol=1e-6, info=info, least=1)
    assert info["met"] is False and info["iterations"] == 1


def test_newton_linear():
    """linear=True (an affine system): one evaluation and one solve, the
    residual after it r + K du (not evaluated): the same solution, its
    reactions and info's residual those of an evaluation; with a
    Dirichlet change (the lift) too. A nonlinear system with linear=True
    is not iterated (r + K du = 0: one Newton step taken; affinity is
    the caller's promise)."""
    from fempy.constraints import Dirichlet
    d = shapes.rectangle(1, 1, 4, 4, "quad4")
    kern = weak(lambda v, gv, u, gu, x, k: (1 + k * u ** 2) * gu @ gv - v)
    u0 = nField(d, 0.0)
    calls = []

    def system(u, k):
        calls.append(1)
        return residual(d, kern, u, k), tangent(d, kern, u, k)
    for lift in (0.0, 0.3):
        bc = Dirichlet("left", lift)
        fixed = dofs(u0, d.boundary.nodes)
        ref = newton(system, u0, fixed, args=(0.0,), constraints=[bc],
                     jit=False)
        r_ref = bc.reaction
        calls.clear()
        info = {}
        u = newton(system, u0, fixed, args=(0.0,), constraints=[bc],
                   jit=False, linear=True, info=info)
        assert len(calls) == 1 and info["iterations"] == 1
        assert allc(u.data, ref.data, atol=1e-12)
        assert allc(bc.reaction, r_ref, atol=1e-12)
        assert allc(info["residual"].data, system(u, 0.0)[0].data,
                    atol=1e-12)
    fixed = dofs(u0, d.boundary.nodes)
    calls.clear()
    one = newton(system, u0, fixed, args=(30.0,), jit=False, linear=True)
    assert len(calls) == 1
    full = newton(system, u0, fixed, args=(30.0,), jit=False)
    assert not allc(one.data, full.data, atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_newton_solvers(solver):
    """Nonlinear problem: -div((1 + u^2) grad u) = 1, u = 0 on boundary."""
    d = shapes.rectangle(1, 1, 6, 6, "quad4")
    kern = weak(lambda v, gv, u, gu, x: (1 + u ** 2) * gu @ gv - v)
    u0 = nField(d, 0.0)
    fixed = dofs(u0, d.boundary.nodes)

    def system(u):
        return residual(d, kern, u), tangent(d, kern, u)

    u = newton(system, u0, fixed, solver=solver)
    ref = newton(system, u0, fixed, solver="scipy")
    assert allc(u.data, ref.data, atol=1e-12) and u.data.max() > 0.05


@pardiso
def test_newton_reuses_analysis():
    d = shapes.rectangle(1, 1, 6, 6, "quad4")
    kern = energy(lambda u, gu, x: 0.5 * (1 + u ** 2) * gu @ gu - u)
    u0 = nField(d, 0.0)
    fixed = dofs(u0, d.boundary.nodes)
    p = Pardiso()
    u = newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
               u0, fixed, solver=p)
    assert p.analyses == 1 and p._pattern[0] == -2
    assert u.data.max() > 0.05
    p.free()


# ### AMG and zero-energy modes


def _unsupported_K(d, etype=None):
    k = d.ndime
    u = nField(d, [0.0] * k)
    return tangent(d, energy(psi), u), u


@pytest.mark.parametrize("d", [
    shapes.rectangle(2, 1, 3, 2, "quad8"),
    shapes.rectangle(2, 1, 3, 2, "tria3"),
    shapes.box(1, 2, 1, 2, etype="hexa20"),
    shapes.box(1, 1, 1, 2, etype="tetr4")], ids=lambda d: d.etype.name)
def test_rigid_modes(d):
    """Elasticity: K annihilates the rigid modes, which are all of its
    zero-energy modes (fully integrated elements)."""
    K, u = _unsupported_K(d)
    B = _rigid_modes(d.coors, d.ndime)
    nmode = 3 if d.ndime == 2 else 6
    assert B.shape == (K.shape[0], nmode)
    assert np.linalg.matrix_rank(B) == nmode
    A = K.to_scipy().toarray()
    assert allc(A @ B, 0, atol=1e-10 * abs(A).max())
    ev = np.linalg.eigvalsh(A)
    assert (ev < 1e-10 * ev.max()).sum() == nmode


def test_rigid_modes_hourglass():
    """Reduced integration: zero-energy modes beyond the rigid ones."""
    d = shapes.rectangle(1, 1, 1, 1, "quad4r")
    K, u = _unsupported_K(d)
    ev = np.linalg.eigvalsh(K.to_scipy().toarray())
    assert (ev < 1e-10 * ev.max()).sum() == 3 + 2      # 2 hourglass modes


def test_rigid_modes_other_k():
    x = np.random.default_rng(0).random((5, 2))
    assert allc(_rigid_modes(x, 1), 1)                  # scalar: constant
    B = _rigid_modes(x, 3)                              # k != ndime
    assert B.shape == (15, 3) and allc(B.reshape(5, 3, 3), np.eye(3))


def test_masked():
    """Fixed dofs -> identity rows/columns, on BSR blocks, from a scipy
    matrix or a block Matrix (masked on the device)."""
    from fempy.solvers import _masked
    rng = np.random.default_rng(0)
    d, u, K, *_ = elastic()
    for t in range(4):
        free = rng.random(K.shape[0]) > 0.4
        free[:2 * (t == 0)] = False                     # a whole node
        A = K.to_scipy().toarray()
        out = ~free
        A[out] = 0
        A[:, out] = 0
        A[out, out] = 1
        for M in (K, K.to_scipy()):
            B = _masked(M, free, 2)
            assert B.blocksize == (2, 2) and B.has_sorted_indices
            assert np.array_equal(B.toarray(), A)
    M = sp.block_diag([K.to_scipy(), sp.csr_matrix((2, 2))])  # no blocks
    free = np.r_[np.ones(K.shape[0], bool), False, True]
    A = M.toarray()
    A[-2, -2] = 1
    assert np.array_equal(_masked(M, free, 2).toarray(), A)


@amg
@pytest.mark.parametrize("problem", [elastic, convection])
def test_amg(problem):
    d, u, K, r, fixed = problem()
    ref = solve(K, r, fixed, solver="scipy")
    a = AMG()
    du = solve(K, r, fixed, solver=a)
    assert allc(du.data, ref.data, atol=1e-8 * abs(ref.data).max())
    assert 0 < a.iterations < 50
    # prescribed values, flat arrays (no geometry: translations only)
    du2 = solve(K, np.ravel(r.data), fixed, du_fixed=0.1, solver="amg")
    ref2 = solve(K, np.ravel(r.data), fixed, du_fixed=0.1, solver="scipy")
    assert allc(du2, ref2, atol=1e-8 * abs(ref2).max())


@amg
def test_amg_nullspace_matters():
    """3D elasticity: the rigid rotations cut the CG iterations (vs
    translations only)."""
    d = shapes.box(nx=6)
    u = nField(d, [0.0, 0.0, 0.0])
    K = tangent(d, energy(psi), u)
    r = -load(d.boundary["right"], [0.0, 0.0, -1.0])
    fixed = dofs(u, "left")
    auto = AMG()
    plain = AMG(nullspace=_rigid_modes(np.zeros((d.nnode, 1)), 3))
    x1 = solve(K, r, fixed, solver=auto)
    x2 = solve(K, r, fixed, solver=plain)
    assert allc(x1.data, x2.data, atol=1e-8 * abs(x1.data).max())
    assert auto.setup.levels[0].B.shape[1] == 6
    assert auto.iterations < plain.iterations


@amg
def test_newton_amg():
    d = shapes.rectangle(1, 1, 6, 6, "quad4")
    kern = weak(lambda v, gv, u, gu, x: (1 + u ** 2) * gu @ gv - v)
    u0 = nField(d, 0.0)
    fixed = dofs(u0, d.boundary.nodes)

    def system(u):
        return residual(d, kern, u), tangent(d, kern, u)

    u = newton(system, u0, fixed, solver="amg")
    ref = newton(system, u0, fixed, solver="scipy")
    assert allc(u.data, ref.data, atol=1e-9)


# ### JAX Krylov solver (CG / BiCGSTAB)

@pytest.mark.parametrize("precond", ["jacobi", pytest.param("amg",
                                                            marks=amg)])
@pytest.mark.parametrize("problem", [elastic, convection])
def test_cg(problem, precond):
    d, u, K, r, fixed = problem()
    ref = solve(K, r, fixed, solver="scipy")
    c = CG(precond=precond)
    du = solve(K, r, fixed, solver=c)
    assert isinstance(du.data, jax.Array)               # stays on device
    assert allc(du.data, ref.data, atol=1e-10 * abs(ref.data).max())
    assert 0 < c.iterations < K.shape[0]
    # explicit method agrees; flat arrays and prescribed values
    sym = problem is elastic
    du2 = solve(K, np.ravel(r.data), fixed, du_fixed=0.1,
                solver=CG(symmetric=sym, precond=precond))
    ref2 = solve(K, np.ravel(r.data), fixed, du_fixed=0.1, solver="scipy")
    assert allc(du2, ref2, atol=1e-10 * abs(ref2).max())


def test_cg_maxiter_warning():
    d, u, K, r, fixed = elastic()
    with pytest.warns(RuntimeWarning, match="no convergence"):
        solve(K, r, fixed, solver=CG(maxiter=3))


def test_cg_jit_and_grad():
    """Traced K: jit needs 'symmetric'; jax.grad through the solution."""
    d, u, K, r, fixed = elastic()
    with pytest.raises(ValueError, match="symmetric"):
        jax.jit(lambda K: solve(K, r, fixed, solver="cg").data)(K)
    c = CG(symmetric=True)
    du = jax.jit(lambda K: solve(K, r, fixed, solver=c).data)(K)
    assert allc(du, solve(K, r, fixed, solver="scipy").data, atol=1e-10)

    def compliance(s):          # c(s) = -r.du with (s K) du = -r: c0 / s
        du = solve(s * K, r, fixed, solver=c)
        return -jnp.vdot(r.data, du.data)

    c1 = compliance(1.0)
    for s in (1.0, 2.5):
        assert allc(jax.grad(compliance)(s), -c1 / s ** 2, rtol=1e-8)
    # non-symmetric: the adjoint uses K^T (vs finite differences)
    d, u, K, r, fixed = convection()
    w = np.random.default_rng(2).random(K.shape[0])

    def g(s):
        return jnp.vdot(w, solve(K + s * K.T, r, fixed,
                                 solver=CG(symmetric=False)).data)

    h = 1e-6
    fd = (g(h) - g(-h)) / (2 * h)
    assert allc(jax.grad(g)(0.0), fd, rtol=1e-5)


@amg
@pytest.mark.parametrize("problem", [elastic, convection])
def test_cg_amg_fewer_iterations(problem):
    d, u, K, r, fixed = problem()
    j, a = CG(precond="jacobi"), CG(precond="amg")
    solve(K, r, fixed, solver=j)
    solve(K, r, fixed, solver=a)
    assert a.setups == 1 and j.setups == 0
    assert a.iterations < j.iterations / 2


@amg
def test_cg_amg_slender_3d():
    """A slender 3D cantilever: few iterations, as PARDISO / scipy."""
    d = shapes.box(lx=8, nx=24, ny=3, nz=3)
    u = nField(d, [0.0, 0.0, 0.0])
    K = tangent(d, energy(psi), u)
    r = -load(d.boundary["right"], [0.0, 0.0, -1.0])
    fixed = dofs(u, "left")
    c = CG(precond="amg")
    du = solve(K, r, fixed, solver=c)
    ref = solve(K, r, fixed, solver="scipy")
    assert allc(du.data, ref.data, atol=1e-8 * abs(ref.data).max())
    assert c.setups == 1 and c.iterations < 40


@amg
def test_cg_amg_reuse_and_rebuild():
    d, u, K, r, fixed = elastic()
    ref = solve(K, r, fixed, solver="scipy")
    c = CG(precond="amg")
    for s in (1.0, 2.0, 3.0):               # same pattern: one setup
        du = solve(s * K, r, fixed, solver=c)
        assert allc(du.data * s, ref.data, atol=1e-10 * abs(ref.data).max())
    assert c.setups == 1
    solve(K, r, fixed[:-2], solver=c)       # other free dofs: new setup
    assert c.setups == 2
    c = CG(precond="amg", rebuild=0.0)      # any growth: rebuild next
    for _ in range(3):
        solve(K, r, fixed, solver=c)
    assert c.setups == 2
    c.free()
    solve(K, r, fixed, solver=c)
    assert c.setups == 3


@amg
def test_cg_amg_traced():
    """Under jit the hierarchy is set up from the traced K (not kept); a
    kept one is used; pyamg's own setup needs a concrete K."""
    d, u, K, r, fixed = elastic()
    ref = solve(K, r, fixed, solver="scipy").data
    c = CG(symmetric=True, precond="amg")
    f = jax.jit(lambda K: solve(K, r, fixed, solver=c).data)
    assert allc(f(K), ref, atol=1e-10) and c.setups == 0
    solve(K, r, fixed, solver=c)                # set up eagerly
    assert allc(jax.jit(lambda K: solve(K, r, fixed, solver=c).data)(K),
                ref, atol=1e-10) and c.setups == 1
    host = CG(symmetric=True, precond="amg", diagonal_dominance=False)
    with pytest.raises(ValueError, match="concrete K"):
        jax.jit(lambda K: solve(K, r, fixed, solver=host).data)(K)


def _mass(u, gu, x):
    return 0.5 * jnp.sum(u * u)


def _shifted(problem):
    """The problem's K, a mass matrix M of its pattern, r, fixed and a
    family K + c M whose members need different iteration counts."""
    d, u, K, r, fixed = problem()
    return K, tangent(d, energy(_mass), u), r, fixed, \
        np.array([0.0, 30.0, 300.0, 3000.0])


def _free_residual(A, x, b, fixed):
    """|A x + b| / |b| on the free dofs (solve: A x = -b there)."""
    free = np.setdiff1d(np.arange(A.shape[0]), fixed)
    return np.linalg.norm((A @ x + b)[free], axis=0) / \
        np.linalg.norm(b[free], axis=0)


@pytest.mark.parametrize("precond", ["jacobi", pytest.param("amg",
                                                            marks=amg)])
@pytest.mark.parametrize("problem", [elastic, convection])
def test_cg_vmap(problem, precond):
    """CG / BiCGSTAB under jax.jit(jax.vmap) over a batch of K's (one
    while_loop for all: members that converged wait, frozen, for the
    slowest), two load columns each: every member as its own solve (the
    true residual within the tolerance, see _checked; the solution
    SciPy's); AMG set up from each traced K, none kept."""
    K, M, r, fixed, cs = _shifted(problem)
    sym = problem is elastic
    R = np.ravel(r.data)
    R = np.stack([R, -2.0 * R + np.random.default_rng(1).random(R.size)],
                 axis=1)
    its = []
    for c in cs:
        one = CG(symmetric=sym, precond=precond)
        solve(K + c * M, R, fixed, solver=one)
        its.append(one.iterations)
    assert len(set(its)) > 1                    # (not in lockstep)
    sv = CG(symmetric=sym, precond=precond)
    X = jax.jit(jax.vmap(lambda c: solve(K + c * M, R, fixed,
                                         solver=sv)))(jnp.asarray(cs))
    assert X.shape == (len(cs),) + R.shape and sv.setups == 0
    for c, x in zip(cs, np.asarray(X)):
        A = (K + c * M).to_scipy()
        assert (_free_residual(A, x, R, fixed) < 1e-9).all()
        assert allc(x[fixed], 0.0)
        ref = solve(K + c * M, R, fixed, solver="scipy")
        assert allc(x, ref, rtol=0, atol=1e-6 * abs(ref).max())


def test_checked_true_residual():
    """_checked: a Krylov method whose result is off (a recursive
    residual that drifted from the true one, mimicked here by an error
    of 1e-6 in column 0) solved again for the correction until the true
    residual is within the tolerance; column 1, converged at the first
    pass, not iterated again; the iterations added up, at most
    maxiter."""
    from fempy.solvers import _checked, _pcg
    rng = np.random.default_rng(0)
    n = 30
    Q = rng.standard_normal((n, n))
    A = jnp.asarray(Q @ Q.T + n * np.eye(n))
    b = jnp.asarray(rng.standard_normal((n, 2)))
    tol = 1e-10

    def op(x):
        return A @ x

    def ident(x):
        return x

    def drifting(A_, M_, b_, tol_, maxiter):
        x, its = _pcg(A_, M_, b_, tol_, maxiter)
        return x.at[:, 0].multiply(1 + 1e-6), its

    def rel(x):
        return np.linalg.norm(b - A @ x, axis=0) / np.linalg.norm(b, axis=0)

    x1, its1 = drifting(op, ident, b, tol, 100)
    assert rel(x1)[0] > 1e-8 and rel(x1)[1] < tol     # (one pass: off)
    x, its = _checked(drifting)(op, ident, b, tol, 100)
    assert (rel(x) < tol).all()
    assert its[1] == its1[1] and its[0] > its1[0]
    _, its = _checked(drifting)(op, ident, b, tol, 5)
    assert int(its.max()) <= 5


@amg
def test_cg_vmap_kept_amg():
    """A hierarchy set up eagerly (the base K) preconditions every member
    of a vmapped batch of K's of its pattern: no setup under the vmap,
    each member solved."""
    K, M, r, fixed, cs = _shifted(elastic)
    sv = CG(symmetric=True, precond="amg")
    solve(K, r, fixed, solver=sv)
    assert sv.setups == 1
    X = jax.jit(jax.vmap(lambda c: solve(K + c * M, r, fixed,
                                         solver=sv).data))(jnp.asarray(cs))
    assert sv.setups == 1
    R = np.ravel(r.data)
    for c, x in zip(cs, np.asarray(X)):
        A = (K + c * M).to_scipy()
        assert _free_residual(A, np.ravel(x), R, fixed) < 1e-9


@pytest.mark.parametrize("problem", [elastic, convection])
def test_cg_vmap_derivatives(problem):
    """jax.vmap of jax.grad (the adjoint: K^T for a non-symmetric K) and
    of jax.jacfwd through CG over a batch of K + c M: dg/dc = w . dx,
    A dx = -M x on the free dofs (SciPy)."""
    K, M, r, fixed, cs = _shifted(problem)
    sv = CG(symmetric=problem is elastic)
    w = np.random.default_rng(4).random(K.shape[0])

    def g(c):
        return jnp.vdot(w, jnp.ravel(solve(K + c * M, r, fixed,
                                           solver=sv).data))

    rev = jax.jit(jax.vmap(jax.grad(g)))(jnp.asarray(cs))
    fwd = jax.jit(jax.vmap(jax.jacfwd(g)))(jnp.asarray(cs))
    Ms = M.to_scipy()
    for c, a, b in zip(cs, np.asarray(rev), np.asarray(fwd)):
        x = np.ravel(solve(K + c * M, r, fixed, solver="scipy").data)
        dx = solve(K + c * M, Ms @ x, fixed, solver="scipy")
        ref = w @ dx
        assert allc(a, ref, rtol=1e-7) and allc(b, ref, rtol=1e-7)


def _solver(name, sym):
    """A fresh solver for the gradient tests."""
    return {"cg": lambda: CG(symmetric=sym),
            "cg-amg": lambda: CG(symmetric=sym, precond="amg"),
            "Pardiso": lambda: Pardiso(),
            "AMG": lambda: AMG(),
            "callable": lambda: (lambda A, b: sp.linalg.spsolve(A.tocsc(),
                                                                b))}.get(
        name, lambda: name)()


@pytest.mark.parametrize("name", [
    "scipy", "cg", "callable",
    pytest.param("pardiso", marks=pardiso),
    pytest.param("Pardiso", marks=pardiso),
    pytest.param("amg", marks=amg), pytest.param("AMG", marks=amg),
    pytest.param("cg-amg", marks=amg)])
@pytest.mark.parametrize("problem", [elastic, convection])
def test_grad_through_solve(problem, name):
    """jax.grad, jax.jacfwd (eager and jitted) and jax.jvp through solve
    with any solver, with respect to K, the load and du_fixed, vs finite
    differences (of direct solves: those of the iterative ones are too
    noisy)."""
    d, u, K, r, fixed = problem()
    sym = problem is elastic
    w = np.random.default_rng(1).random(K.shape[0])

    def objective(solver):
        def g(s, t, v):         # K + s K^T keeps K symmetric if it is
            du = solve(K + s * K.T, r * t, fixed, du_fixed=v, solver=solver)
            return jnp.vdot(w, du.data)
        return g

    x = (0.1, 1.0, 0.01)
    h = 1e-6
    g = objective("scipy")
    fd = [(g(*(x[:i] + (x[i] + h,) + x[i + 1:]))
           - g(*(x[:i] + (x[i] - h,) + x[i + 1:]))) / (2 * h)
          for i in range(3)]
    g = objective(_solver(name, sym))
    for grad in (jax.grad(g, (0, 1, 2)), jax.jit(jax.grad(g, (0, 1, 2))),
                 jax.jacfwd(g, (0, 1, 2)),
                 jax.jit(jax.jacfwd(g, (0, 1, 2)))):
        assert allc(grad(*x), fd, rtol=1e-6)
    assert allc(jax.jvp(g, x, (1.0, 0.0, 0.0))[1], fd[0], rtol=1e-6)


def test_grad_blocks():
    """The gradient with respect to the blocks of K: -lambda x^T on the
    pattern, lambda = K^-T xbar on the free dofs; several loads."""
    d, u, K, r, fixed = convection()
    rng = np.random.default_rng(4)
    B = rng.random((K.shape[0], 2))
    W = rng.random((K.shape[0], 2))
    gK, gB = jax.grad(lambda a, B: jnp.vdot(W, solve(
        Matrix(a, K.pattern), B, fixed, solver="scipy")), (0, 1))(K.data, B)
    free = np.setdiff1d(np.arange(K.shape[0]), fixed)
    A = K.todense()[np.ix_(free, free)]
    X = np.zeros_like(B)
    X[free] = np.linalg.solve(A, -B[free])
    L = np.zeros_like(B)
    L[free] = np.linalg.solve(A.T, W[free])
    p = K.pattern
    ref = -np.einsum("eim,ejm->eij", L.reshape(p.nnode, 1, 2)[p.rows],
                     X.reshape(p.nnode, 1, 2)[p.indices])
    assert allc(gK, ref, atol=1e-12) and allc(gB, -L, atol=1e-12)


@pardiso
@pytest.mark.parametrize("problem", [elastic, convection])
def test_grad_reuses_factorization(problem):
    """The tangent / adjoint solves reuse the forward PARDISO
    factorization (a transposed solve if K is not symmetric; a solve of
    another matrix factorizes it): two solves with one solver in one
    gradient, jax.jacfwd (one solve for all the directions); repeated
    solves of the same matrix factorize once; newton's tangent refines
    with its last factorization."""
    d, u, K, r, fixed = problem()
    p = Pardiso()

    def g(s):
        return jnp.sum(solve(s * K, r, fixed, solver=p).data) + \
            jnp.sum(solve(s * s * K + 0.5 * K.T, r, fixed, solver=p).data)
    h = 1e-6
    fd = (g(1.0 + h) - g(1.0 - h)) / (2 * h)
    n = p.factorizations
    assert allc(jax.grad(g)(1.0), fd, rtol=1e-6)
    assert p.factorizations - n == 3    # both forward, the first adjoint
    assert p.analyses == 1
    p.free()
    n = p.factorizations
    jax.jacfwd(lambda s: solve(s * K, r, fixed, solver=p).data)(1.0)
    assert p.factorizations - n == 1
    for _ in range(3):              # the same matrix again: kept
        solve(K, r, fixed, solver=p)
    assert p.factorizations - n == 1
    # newton: the tangent at the solution by refinement
    p.free()
    n = p.factorizations

    def system(u, s):               # linear: K(u*) = the last step's K
        Ku = ((s * K) @ u.data.reshape(-1)).reshape(u.shape)
        return u._new(Ku + r.data), s * K
    jax.jacfwd(lambda s: newton(system, u, fixed, solver=p,
                                args=(s,)).data)(2.0)
    assert p.factorizations - n == 1


@amg
def test_newton_cg_amg_one_setup():
    d = shapes.rectangle(1, 1, 8, 8, "quad4")
    kern = weak(lambda v, gv, u, gu, x: (1 + u ** 2) * gu @ gv - 5 * v)
    u0 = nField(d, 0.0)
    fixed = dofs(u0, d.boundary.nodes)

    def system(u):
        return residual(d, kern, u), tangent(d, kern, u)

    c = CG(precond="amg")
    u = newton(system, u0, fixed, solver=c)
    ref = newton(system, u0, fixed, solver="scipy")
    assert allc(u.data, ref.data, atol=1e-9)
    assert c.setups == 1
    assert allc(newton(system, u0, fixed, solver="cg-amg").data, ref.data,
                atol=1e-9)
    with pytest.raises(ValueError, match="precond"):
        CG(precond="auto")


def _nonlinear_poisson():
    d = shapes.rectangle(1, 1, 8, 8, "quad4")
    kern = weak(lambda v, gv, u, gu, x: (1 + u ** 2) * gu @ gv - 5 * v)
    u0 = nField(d, 0.0)

    def system(u):
        return residual(d, kern, u), tangent(d, kern, u)
    return system, u0, dofs(u0, d.boundary.nodes)


class _Counting(CG):
    def _solve(self, *args, **kwargs):
        x = super()._solve(*args, **kwargs)
        self.total = getattr(self, "total", 0) + self.iterations
        self.tols = getattr(self, "tols", []) + [self.tol]
        return x


@pytest.mark.parametrize("precond", ["jacobi", pytest.param("amg",
                                                            marks=amg)])
def test_newton_inexact(precond):
    """Eisenstat-Walker tolerances: same solution, fewer iterations."""
    system, u0, fixed = _nonlinear_poisson()
    ref = newton(system, u0, fixed, solver="scipy")
    exact, loose = _Counting(precond=precond), _Counting(precond=precond)
    u1 = newton(system, u0, fixed, solver=exact)
    u2 = newton(system, u0, fixed, solver=loose, inexact=True)
    assert allc(u1.data, ref.data, atol=1e-9)
    assert allc(u2.data, ref.data, atol=1e-9)
    assert loose.total < exact.total
    assert loose.tols[0] == 0.1 and min(loose.tols) < 1e-3
    assert loose.tol == 1e-10                   # restored
    # direct solvers ignore it
    assert allc(newton(system, u0, fixed, solver="scipy",
                       inexact=True).data, ref.data, atol=1e-9)


def test_cg_tol_not_static():
    """A new tolerance does not recompile the Krylov solver."""
    from fempy.solvers import _krylov
    d, u, K, r, fixed = elastic()
    solve(K, r, fixed, solver=CG(tol=1e-4))
    n = _krylov._cache_size()
    solve(K, r, fixed, solver=CG(tol=1e-7))
    assert _krylov._cache_size() == n


def test_newton_step_halving(capsys):
    """A step into a state with a NaN residual is halved."""
    system, u0, fixed = _nonlinear_poisson()
    ref = newton(system, u0, fixed, solver="scipy")
    first = u0 + solve(*system(u0)[::-1], fixed)    # full first step
    top, over = float(ref.data.max()), float(first.data.max())
    assert over > top                           # overshoots

    def guarded(u):
        r, K = system(u)
        bad = jnp.max(u.data) > (top + over) / 2
        return r._new(jnp.where(bad, jnp.nan, r.data)), K

    u = newton(guarded, u0, fixed, solver="scipy", verbose=True)
    assert allc(u.data, ref.data, atol=1e-9)
    assert "step halved to 0.5" in capsys.readouterr().out

    def broken(u):
        r, K = system(u)
        return r._new(jnp.where(jnp.max(u.data) > 0, jnp.nan, r.data)), K
    with pytest.raises(RuntimeError, match="not finite"):
        newton(broken, u0, fixed, solver="scipy")


@pytest.mark.parametrize("local", [False, True])
def test_newton_not_finite(local):
    """A residual or a force scale that is not finite never passes the
    test (inf <= tol inf passed: the start returned): at the start it is
    an error. Finite entries whose squares overflow (|r| ~ 1e160) are
    measured: the solution as at the scale 1."""
    system, u0, fixed = _nonlinear_poisson()
    ref = newton(system, u0, fixed, solver="scipy")

    def scaled(c, a=1.0, r_inf=False):  # (r, K, the force scale) times c
        def f(u):
            r, K = system(u)
            rd = jnp.full(r.data.shape, jnp.inf) if r_inf else c * r.data
            return r._new(rd), c * K, jnp.full(r.data.shape, a * c)
        return f
    info = {}
    u = newton(scaled(1e160), u0, fixed, solver="scipy", local=local,
               info=info)
    assert allc(u.data, ref.data, atol=1e-9) and info["iterations"] > 1
    for f in (scaled(1.0, a=np.inf), scaled(1.0, r_inf=True)):
        with pytest.raises(ConvergenceError, match="not finite at the "
                           "start"):
            newton(f, u0, fixed, solver="scipy", local=local)

    def plain(u):                       # (no force scale: |r| <= tol r0)
        r, K = system(u)
        return r._new(jnp.full(r.data.shape, jnp.inf)), K
    with pytest.raises(ConvergenceError, match="not finite at the start"):
        newton(plain, u0, fixed, solver="scipy")


@amg
def test_cg_amg_failed_solve_drops_hierarchy():
    d, u, K, r, fixed = elastic()
    c = CG(precond="amg", maxiter=2)
    with pytest.warns(RuntimeWarning, match="no convergence"):
        solve(K, r, fixed, solver=c)
    assert c._H is None and c._its0 is None


# ### Boundary terms (Robin, springs) in newton: matrices of other patterns
@pytest.mark.parametrize("solver", ["scipy", "cg"])
def test_robin_convection(solver):
    """-k lap T = 0, T(0) = T0, -k dT/dn = h (T - Tinf) on the right."""
    from fempy.constraints import Dirichlet
    L, H, k, h, T0, Tinf = 2.0, 0.5, 3.0, 4.0, 10.0, 1.0
    d = shapes.rectangle(L, H, 6, 2, "quad8")
    b = d.boundary["right"]
    cond = energy(lambda u, gu, x: 0.5 * k * gu @ gu)
    conv = energy(lambda u, gu, x: 0.5 * h * (u - Tinf) ** 2)

    def system(u):
        return (residual(d, cond, u) + residual(b, conv, u),
                tangent(d, cond, u) + tangent(b, conv, u))

    left = Dirichlet("left", value=T0)
    T = newton(system, nField(d, 0.0), constraints=[left], solver=solver)
    x = np.asarray(d.coors)[:, 0]
    assert allc(T.data, T0 + (Tinf - T0) * h * x / (k + h * L), atol=1e-9)
    # the reaction (heat supplied through the left edge to hold T0)
    # equals the heat convected away on the right
    q = h * (np.asarray(T["right"]).mean() - Tinf) * H
    assert np.isclose(left.reaction.sum(), q)


def test_nonlinear_spring():
    """Bar pulled by delta at the left, nonlinear spring at the right."""
    from fempy.constraints import Dirichlet
    L, H, mu, ks, k3, delta = 2.0, 0.5, 1.5, 0.8, 50.0, 0.1
    d = shapes.rectangle(L, H, 4, 2, "quad4")
    b = d.boundary["right"]
    bar = energy(lambda u, gu, x: mu * T.ddot(T.sym(gu), T.sym(gu)))
    spring = energy(lambda u, gu, x: 0.5 * ks * u[0] ** 2
                    + 0.25 * k3 * u[0] ** 4)

    def system(u):
        return (residual(d, bar, u) + residual(b, spring, u),
                tangent(d, bar, u) + tangent(b, spring, u))

    x = np.asarray(d.coors)
    corner = np.flatnonzero(np.all(x == 0, axis=1))
    u = newton(system, nField(d, [0.0, 0.0]),
               constraints=[Dirichlet("left", value=delta, comps=0),
                            Dirichlet(corner, comps=1)])
    # tip: (2 mu H / L) (ut - delta) + H (ks ut + k3 ut^3) = 0
    kb = 2 * mu / L
    roots = np.roots([k3, 0.0, ks + kb, -kb * delta])
    ut = roots[np.isreal(roots)].real[0]
    assert allc(np.asarray(u["right"])[:, 0], ut, atol=1e-10)
    assert allc(np.asarray(u.data)[:, 0], delta + (ut - delta) * x[:, 0] / L,
                atol=1e-10)


def nonlinear():
    """-div((a + c u^2) grad u) = 5 on the unit square, u = g on the
    boundary: system(u, a, c), the fixed dofs, u with the values g."""
    d = shapes.rectangle(1, 1, 8, 8, "quad4")
    kern = weak(lambda v, gv, u, gu, x, a, c: (a + c * u ** 2) * gu @ gv
                - 5 * v)

    def system(u, a, c):
        return residual(d, kern, u, a, c), tangent(d, kern, u, a, c)
    u0 = nField(d, 0.0)
    fixed = dofs(u0, d.boundary.nodes)

    def start(g):
        return u0._new(jnp.zeros(u0.shape).at[fixed].set(g))
    return d, system, fixed, start


@pytest.mark.parametrize("solver", [
    "scipy", pytest.param("pardiso", marks=pardiso),
    pytest.param("cudss", marks=cudss),
    pytest.param("amg", marks=amg), "cg", pytest.param("cg-amg", marks=amg)])
def test_derivatives_through_newton(solver):
    """jax.grad, jax.jacfwd, jax.jvp of an objective of the solution of
    newton with respect to its args and the prescribed values in u, vs
    finite differences of converged solutions."""
    d, system, fixed, start = nonlinear()
    w = np.random.default_rng(0).random(d.nnode)

    def J(x, solver):
        u = newton(system, start(x[2]), fixed, solver=solver,
                   args=(x[0], x[1]))
        return jnp.vdot(w, u.data)

    x = jnp.array([1.0, 2.0, 0.1])
    h = 1e-6
    fd = np.array([(J(x + h * e, "scipy") - J(x - h * e, "scipy")) / (2 * h)
                   for e in np.eye(3)])
    assert allc(jax.grad(J)(x, solver), fd, rtol=1e-7)
    assert allc(jax.jacfwd(J)(x, solver), fd, rtol=1e-7)
    assert allc(jax.jvp(lambda x: J(x, solver), (x,),
                        (jnp.array([0.0, 1.0, 0.0]),))[1], fd[1], rtol=1e-7)


def test_newton_args():
    """args without derivatives: the same as binding them; a field
    parameter (one per element) gets its gradient, which sums to that
    of the constant."""
    from fempy.fields import eField
    d, system, fixed, start = nonlinear()
    u = newton(system, start(0.1), fixed, args=(1.0, 2.0))
    ref = newton(lambda u: system(u, 1.0, 2.0), start(0.1), fixed)
    assert allc(u.data, ref.data)
    w = np.random.default_rng(0).random(d.nnode)

    def J(a):
        return jnp.vdot(w, newton(system, start(0.1), fixed,
                                  args=(a, 2.0)).data)
    ge = jax.grad(J)(eField(d, jnp.ones(d.nelem)))
    assert ge.data.shape == (d.nelem,)
    assert allc(ge.data.sum(), jax.grad(J)(1.0), rtol=1e-10)


def test_newton_derivatives_no_cycles():
    """jax.jvp, jax.grad and a second order through newton leave no
    reference cycles of its custom_jvp: the state, the mesh and the
    solver (its factorization) of a differentiated newton are freed on
    return, not at a full garbage collection (which came too seldom:
    memory grew by each Jacobian of a Study worker)."""
    import gc
    d, system, fixed, start = nonlinear()

    def J(a):
        return jnp.sum(newton(system, start(0.1), fixed,
                              args=(a, 2.0)).data)
    gc.collect()
    gc.disable()
    try:
        jax.jvp(J, (1.0,), (1.0,))
        jax.grad(J)(1.0)
        jax.grad(jax.grad(J))(1.0)
        gc.set_debug(gc.DEBUG_SAVEALL)
        gc.collect()
        left = [o for o in gc.garbage
                if "_newton_ad.<locals>" in getattr(o, "__qualname__", "")]
    finally:
        gc.set_debug(0)
        gc.garbage.clear()
        gc.enable()
    assert not left


def test_newton_derivatives_constraints():
    """Dirichlet values are not those of u (no derivative there); ties
    (Periodic) and a Lagrange constraint with respect to args; jax.jit:
    an error."""
    from fempy.constraints import Dirichlet, Lagrange, Periodic
    d, system, fixed, start = nonlinear()
    w = np.random.default_rng(1).random(d.nnode)
    top = dofs(start(0.0), "top")
    rest = np.setdiff1d(fixed, top)

    def J(u0, a, cons, fixed=rest):
        return jnp.vdot(w, newton(system, u0, fixed, constraints=cons,
                                  args=(a, 2.0)).data)
    g = jax.grad(J)(start(0.1), 1.0, [Dirichlet("top", 0.2)])
    assert allc(np.asarray(g.data)[top], 0.0)
    assert np.abs(np.asarray(g.data)[rest]).max() > 0
    # ties: u periodic in x, fixed at the bottom and the top
    bt = np.r_[dofs(start(0.0), "bottom"), top]
    tie = [Periodic("left", "right")]
    h = 1e-6
    fd = (J(start(0.0), 1.0 + h, tie, bt) - J(start(0.0), 1.0 - h, tie, bt)) \
        / (2 * h)
    for solver in ("scipy", "cg"):
        def Js(a):
            return jnp.vdot(w, newton(system, start(0.0), bt,
                                      constraints=tie, solver=solver,
                                      args=(a, 2.0)).data)
        assert allc(jax.grad(Js)(1.0), fd, rtol=1e-7)
        assert allc(jax.jacfwd(Js)(1.0), fd, rtol=1e-7)
    # a mean value (Lagrange) with the boundary fixed but the top
    vol = Lagrange(lambda u: u.integrate() - 0.1)
    fd = (J(start(0.0), 1.0 + h, [vol]) - J(start(0.0), 1.0 - h, [vol])) \
        / (2 * h)
    assert allc(jax.grad(J, 1)(start(0.0), 1.0, [vol]), fd, rtol=1e-6)
    assert allc(jax.jacfwd(J, 1)(start(0.0), 1.0, [vol]), fd, rtol=1e-6)
    with pytest.raises(ValueError, match="jax.jit"):
        jax.jit(lambda a: newton(system, start(0.0), fixed,
                                 args=(a, 2.0)).data)(1.0)


@pytest.mark.parametrize("solver", [
    "scipy", pytest.param("pardiso", marks=pardiso),
    pytest.param("cudss", marks=cudss),
    pytest.param("amg", marks=amg), "cg", pytest.param("cg-amg", marks=amg)])
def test_newton_derivatives_dirichlet_values(solver):
    """Traced Dirichlet values (a scalar, an array, f(x) closing over the
    parameter): jax.grad, jax.jacfwd, jax.jvp, the second derivative and
    the uncompiled rule vs finite differences of converged solutions;
    the derivative is that of the same values given in u at the fixed
    dofs."""
    from fempy.constraints import Dirichlet
    d, system, fixed, start = nonlinear()
    w = np.random.default_rng(2).random(d.nnode)
    top = dofs(start(0.0), "top")
    rest = np.setdiff1d(fixed, top)
    xt = np.asarray(d.coors)[top, 0]
    forms = {"scalar": lambda g: g,
             "array": lambda g: g * (1.0 + xt),
             "callable": lambda g: lambda x: g * (1.0 + x[:, 0])}

    def J(g, form, solver=solver, jit=True):
        u = newton(system, start(0.1), rest, solver=solver, jit=jit,
                   constraints=[Dirichlet("top", forms[form](g))],
                   args=(1.0, 2.0))
        return jnp.vdot(w, u.data)

    def Ju(g):                  # the same values in u at fixed dofs
        u0 = start(0.1)
        u0 = u0._new(u0.data.at[top].set(g * (1.0 + xt)))
        return jnp.vdot(w, newton(system, u0, fixed, args=(1.0, 2.0)).data)
    g, h = 0.3, 1e-6
    fd = (J(g + h, "array", "scipy") - J(g - h, "array", "scipy")) / (2 * h)
    ref = jax.grad(Ju)(g)
    assert allc(ref, fd, rtol=1e-7)
    for form in ("array", "callable"):
        assert allc(J(g, form), J(g, "array", "scipy"), rtol=1e-10)
        assert allc(jax.grad(J)(g, form), ref, rtol=1e-8)
        assert allc(jax.jacfwd(J)(g, form), ref, rtol=1e-8)
        assert allc(jax.jvp(lambda g: J(g, form), (g,), (1.0,))[1], ref,
                    rtol=1e-8)
    gs = jax.grad(J)(g, "scalar")
    fs = (J(g + h, "scalar", "scipy") - J(g - h, "scalar", "scipy")) / (2 * h)
    assert allc(gs, fs, rtol=1e-7) and abs(gs) > 0
    if solver == "scipy":
        assert allc(jax.grad(J)(g, "array", jit=False), ref, rtol=1e-8)
        h2 = jax.grad(jax.grad(J))(g, "array")
        fd2 = (jax.grad(J)(g + 1e-4, "array") -
               jax.grad(J)(g - 1e-4, "array")) / 2e-4
        assert allc(h2, fd2, rtol=1e-5) and abs(h2) > 0


def test_newton_derivatives_tied_fixed_values():
    """Fixed values on tied nodes (u periodic in x, the top prescribed:
    its corners set the representative's value): their derivative, as
    Dirichlet values and as values in u at fixed dofs, vs finite
    differences (was: none through the corners)."""
    from fempy.constraints import Dirichlet, Periodic
    d, system, fixed, start = nonlinear()
    w = np.random.default_rng(1).random(d.nnode)
    top, bot = dofs(start(0.0), "top"), dofs(start(0.0), "bottom")
    tie = [Periodic("left", "right")]

    def Jd(g, solver="scipy"):
        u = newton(system, start(0.0), bot, solver=solver, args=(1.0, 2.0),
                   constraints=tie + [Dirichlet("top", g)])
        return jnp.vdot(w, u.data)

    def Ju(g, solver="scipy"):
        u0 = start(0.0)
        u0 = u0._new(u0.data.at[top].set(g))
        u = newton(system, u0, np.r_[top, bot], solver=solver,
                   args=(1.0, 2.0), constraints=tie)
        return jnp.vdot(w, u.data)
    g, h = 0.3, 1e-6
    fd = (Jd(g + h) - Jd(g - h)) / (2 * h)
    for J in (Jd, Ju):
        for solver in ("scipy", "cg"):
            assert allc(jax.grad(J)(g, solver), fd, rtol=1e-7)
            assert allc(jax.jacfwd(J)(g, solver), fd, rtol=1e-7)


_CANTILEVER = []


def _stretched(s):
    """The elastic cantilever (2 x 1) stretched in x by s, bulged in y."""
    if not _CANTILEVER:
        _CANTILEVER.append(shapes.rectangle(2, 1, 8, 4, "quad4"))
    d0 = _CANTILEVER[0]
    x0 = np.asarray(d0.coors)
    dx = jnp.stack([(s - 1) * x0[:, 0], 0.1 * (s - 1) * jnp.sin(
        np.pi * x0[:, 0] / 2) * x0[:, 1]], 1)
    return d0.move(dx)


@pytest.mark.parametrize("solver", [
    "scipy", pytest.param("pardiso", marks=pardiso),
    pytest.param("cudss", marks=cudss),
    pytest.param("amg", marks=amg), "cg", pytest.param("cg-amg", marks=amg)])
def test_coordinate_derivatives(solver):
    """Derivatives with respect to the node coordinates (a moved mesh):
    through solve (also jitted) and through newton, the mesh passed in
    args or captured by system (closure conversion), the objective also
    using the geometry of the result; vs finite differences."""
    kern = energy(lambda u, gu, x: T.ddot(T.sym(gu), T.sym(gu))
                  + 0.25 * T.ddot(T.sym(gu), T.sym(gu)) ** 2)
    fixed = dofs(nField(_stretched(1.0), [0.0, 0.0]), "left")

    def make():
        if solver == "cg":
            return CG(symmetric=True)
        if solver == "cg-amg":
            return CG(symmetric=True, precond="amg")
        return solver

    def compliance(s):
        d = _stretched(s)
        u = nField(d, [0.0, 0.0])
        f = load(d.boundary["right"], [0.0, -1.0])
        du = solve(tangent(d, kern, u), residual(d, kern, u) - f, fixed,
                   solver=make())
        return jnp.vdot(f.data, du.data)

    def nonlinear(s, closure):
        d = _stretched(s)

        def system(u, d=d):
            f = load(d.boundary["right"], [0.0, -1.0])
            return residual(d, kern, u) - f, tangent(d, kern, u)
        u0 = nField(d, [0.0, 0.0])
        u = newton(system, u0, fixed, solver=make()) if closure else \
            newton(lambda u, d: system(u, d), u0, fixed, solver=make(),
                   args=(d,))
        return jnp.sum(u.data[:, 1] * u.domain.coors[:, 0])

    h = 1e-6
    for J in (compliance, lambda s: nonlinear(s, False),
              lambda s: nonlinear(s, True)):
        fd = (J(1.0 + h) - J(1.0 - h)) / (2 * h)
        assert allc(jax.grad(J)(1.0), fd, rtol=1e-6)
        assert allc(jax.jacfwd(J)(1.0), fd, rtol=1e-6)
    if solver in ("scipy", "cg"):
        fd = (compliance(1.0 + h) - compliance(1.0 - h)) / (2 * h)
        assert allc(jax.jit(jax.grad(compliance))(1.0), fd, rtol=1e-6)


@pardiso
def test_pardiso_unsymmetric_after_perturbed_pivots():
    """A singular K bordered by constraints (Minimal: a saddle point):
    the symmetric indefinite factorization perturbs pivots (~1e-9 in C
    by jacfwd through newton); PARDISO then factorizes it as unsymmetric
    (fallbacks), the pattern kept so (the tangent solves: no second
    fallback); an SPD matrix stays symmetric; symmetric=True as given."""
    from fempy.constraints import Macro, Minimal
    from fempy.tests.test_generalized_holes import system
    d = shapes.rectangle(2, 1, 8, 4)
    E = Macro(strain=np.zeros((2, 2)))
    c = Minimal(d.boundary, E)

    def C(solver):
        def stress(eps):
            E.strain = eps
            _, out = newton(system(d), nField(d, [0.0, 0.0]), (),
                            constraints=[c], solver=solver,
                            return_macro=True)
            return out[E][1]
        return np.asarray(jax.jacfwd(stress)(np.zeros((2, 2))))
    C0 = C("scipy")
    f, g = Pardiso(), Pardiso(symmetric=True)
    Cf = C(f)
    assert f.fallbacks == 1
    assert allc(Cf, C0, rtol=1e-12, atol=1e-12)      # (LU round-off)
    err = np.abs(C(g) - C0).max() / np.abs(C0).max()
    assert g.fallbacks == 0 and err > 1e-11    # (the perturbed pivots)
    d, u, K, r, fixed = elastic()
    h = Pardiso()
    solve(K, r, fixed, solver=h)
    assert h.fallbacks == 0 and h._pattern[0] == -2


def test_bordered_structure_symmetric_and_kept():
    """The bordered matrices of newton (Lagrange rows of Generalized;
    periodic ties with a flux-controlled Macro): one structure object
    for all steps and strains (a single ordering), structurally
    symmetric (LDL^T for the symmetric saddle point), whatever cancels
    in T^T K T or K D; the solutions those of the dense system."""
    from fempy.constraints import Generalized, Macro, Periodic
    from fempy.solvers import _same_array
    from fempy.tests.test_generalized_holes import C1, system

    class Rec(SuperLU):
        def __call__(self, A, b, transpose=False):
            seen.append(A)
            x = super().__call__(A, b, transpose)
            Ad = A.toarray()
            assert allc(x, np.linalg.solve(Ad.T if transpose else Ad, b))
            return x

    d = shapes.rectangle(2, 1, 8, 4)
    x = np.asarray(d.coors)
    corner = np.flatnonzero(np.all(x == 0.0, axis=1))
    nan = np.nan
    for case in ("generalized", "periodic"):
        if case == "generalized":
            E = Macro(strain=np.zeros((2, 2)))
            cs, fixed = [Generalized(d.boundary, E, C=C1, ell=0.3)], ()
        else:
            E = Macro(strain=[[0.0, nan], [nan, 0.0]],
                      stress=[[nan, 0.0], [0.0, nan]])
            cs = [Periodic("left", "right", macro=E),
                  Periodic("bottom", "top", macro=E)]
            fixed = np.r_[2 * corner, 2 * corner + 1]
        seen = []
        f = Rec()
        for eps in ([[0.01, 0.003], [0.003, -0.002]],
                    [[0.004, -0.001], [-0.001, 0.006]]):
            E.strain = np.where(np.isnan(E.strain), nan, eps) \
                if case == "periodic" else np.asarray(eps)
            newton(system(d), nField(d, [0.0, 0.0]), fixed,
                   constraints=cs, solver=f)
        assert len(seen) >= 2, case
        A = seen[0]
        for B in seen[1:]:          # (the cached arrays, or views)
            assert B.indptr is A.indptr
            assert _same_array(B.indices, A.indices.base)
        Ab = A.copy()
        Ab.data[:] = 1.0
        assert (Ab != Ab.T).nnz == 0, case
        assert np.all(Ab.diagonal() == 1)           # (zeros stored)
        assert A.nnz < 0.5 * A.shape[0] ** 2       # (sparse borders)


def test_host_solves_serialized():
    """The host solvers' calls and the AD callbacks hold one lock: XLA
    runs callbacks on its threads, also while Python goes on, and the
    shared solvers keep state (a tangent solve interleaved with a forward
    one gave wrong derivatives through newton, or a PARDISO deadlock)."""
    import fempy.solvers as S
    for cls, names in ((Pardiso, ("__call__", "_solve_kept", "_near", "free")),
                       (SuperLU, ("__call__", "_solve_kept", "_near", "free")),
                       (AMG, ("_solve", "_again", "free"))):
        for n in names:
            assert hasattr(getattr(cls, n), "__wrapped__"), (cls, n)
    d, u, K, r, fixed = elastic()
    held = []

    def f(A, b):                    # a user's solver, called back
        held.append(S._HOST_LOCK._is_owned())
        return sp.linalg.spsolve(A.tocsc(), b)

    def compliance(s):
        return -jnp.vdot(r.data, solve(s * K, r, fixed, solver=f).data)
    c1 = compliance(1.0)
    assert allc(jax.grad(compliance)(2.0), -c1 / 4.0, rtol=1e-8)
    assert len(held) > 1 and all(held[1:])  # (first: the eager solve)


@pytest.mark.parametrize("name", [pytest.param("pardiso", marks=pardiso),
                                  "scipy"])
def test_near_refines_only_an_own_factorization(name, monkeypatch):
    """The tangent solves of newton's derivatives refine with the kept
    factorization only if their solve made it: in a loop over the cells
    of an ensemble (another cell's factorization: it would stall) none,
    the matrix factorized; a nonlinear run differentiated (the last
    iterate's factorization) still refines, the derivatives as a
    factorization's."""
    import fempy.solvers as fs
    from fempy import Analysis, Dirichlet, Load
    from fempy import materials as M
    from fempy.homogenization import apparent
    from fempy.tests.test_stack import cells
    calls = []
    refined = fs._refined

    def spy(*a, **k):
        calls.append(1)
        return refined(*a, **k)
    monkeypatch.setattr(fs, "_refined", spy)
    fs.free_shared()
    apparent(cells("periodic", 4), batch=False, solver=name)
    assert not calls

    def plastic(sy, solver=name):
        d = shapes.rectangle(4.0, 1.0, 20, 5)   # (near the limit load
        an = Analysis(d, M.Plastic(M.isotropic(200.0, 0.3), M.Mises(sy)),
                      constraints=[Dirichlet("left")],      # sy / 16)
                      loads=[Load("right", [0.0, -0.06],
                                  amplitude=lambda t: t / 3.0)],
                      solver=solver)
        for t in (1.0, 2.0, 3.0):
            an.step(t)
        return an.u.data
    du = jax.jvp(plastic, (1.0,), (1.0,))[1]
    assert calls                            # (its own: refined)
    h = 1e-6
    fd = (plastic(1.0 + h) - plastic(1.0 - h)) / (2 * h)
    assert np.abs(du - fd).max() < 1e-5 * np.abs(fd).max()
    fs.free_shared()


@pytest.mark.parametrize("name", [pytest.param("pardiso", marks=pardiso),
                                  "scipy"])
def test_tangents_solved_with_the_runs_solver(name):
    """newton's derivative rule, compiled once for the solvers of equal
    settings, solves the tangents of a run with the run's solver (an
    Analysis makes its own): the first run's solver does not factorize in
    a later run (it did: twice the memory, a factorization per step
    more), both runs do the same work, with the same derivatives."""
    from fempy import Analysis, Dirichlet, Load
    from fempy import materials as M
    d = shapes.rectangle(4.0, 1.0, 20, 5)       # (one domain: one rule)
    ans = []

    def plastic(sy):
        an = Analysis(d, M.Plastic(M.isotropic(200.0, 0.3), M.Mises(sy)),
                      constraints=[Dirichlet("left")],
                      loads=[Load("right", [0.0, -0.06],
                                  amplitude=lambda t: t / 3.0)],
                      solver=name)
        ans.append(an)
        for t in (1.0, 2.0, 3.0):
            an.step(t)
        return an.u.data
    du1 = jax.jvp(plastic, (1.0,), (1.0,))[1]
    s1 = ans[0].options["solver"]
    n1 = s1.factorizations
    du2 = jax.jvp(plastic, (1.0,), (1.0,))[1]
    s2 = ans[1].options["solver"]
    assert s2 is not s1 and type(s2) is type(s1)
    assert s1.factorizations == n1 and s2.factorizations == n1
    assert np.abs(du2 - du1).max() <= 1e-12 * np.abs(du1).max()


@pytest.mark.parametrize("name", [pytest.param("pardiso", marks=pardiso),
                                  "scipy"])
def test_application_derivative_frees_its_runs_solvers(name):
    """After a derivative computed in full by an Application, the solvers
    of its runs keep no factorization (those shared per name aside): the
    cache of host solves held the last run's, beside which the next run
    factorized."""
    import fempy.solvers as S
    from fempy import Analysis
    from fempy import materials as M
    from fempy.assembly import Pattern
    from fempy.tests.test_application import Bar, C

    class Bar2(Bar):
        def build(self, p):
            return Analysis(self.domain,
                            M.Plastic(C, M.Mises(p["sy"]), H=p["H"]),
                            constraints=self.constraints(), solver=name)

    def factored(f):
        return (f._factor if isinstance(f, Pardiso) else f._lu) is not None
    app = Bar2()
    pattern = Pattern.of(app.domain)
    for mode in ("forward", "reverse", "forward"):
        app.grad("peak", mode=mode, sy=260.0)
        shared = {id(f) for f in S._SHARED.values()}    # (kept: by design)
        hosts = [h for h in S._HOSTS if h.pattern is pattern]
        assert hosts
        assert not any(factored(h.f) for h in hosts if id(h.f) not in shared)
        assert not any(h.pattern is pattern for h in S._HOST.values()
                       if id(h.f) not in shared)


@pytest.mark.parametrize("name", [pytest.param("pardiso", marks=pardiso),
                                  "scipy"])
def test_free_shared_releases_kept_solvers(name):
    """free_shared() releases the shared solvers and those of the members
    of batches; the objects stay: the compiled derivative rules (cached
    per structure, their callbacks bound to the solvers of their first
    trace) and new calls go on using the same ones."""
    import fempy.solvers as S
    from fempy.homogenization import apparent
    from fempy.tests.test_stack import cells

    def factored(f):
        return (f._factor if isinstance(f, Pardiso) else f._lu) is not None
    apparent(cells("periodic", 3), batch=False, solver=name)
    shared = S._SHARED[name]
    assert factored(shared)
    S.free_shared()
    assert S._SHARED[name] is shared and not factored(shared)
    n = shared.factorizations
    apparent(cells("periodic", 3, E_inc=12.0), batch=False, solver=name)
    assert shared.factorizations == n + 3       # (the rule's: this one)
    apparent(cells("periodic", 3, E_inc=13.0), solver=name)    # (a batch)
    pool = [f for h in S._HOSTS for f in h.__dict__.get("_pool", ())]
    assert any(factored(f) for f in pool)
    S.free_shared()
    assert not any(factored(f) for f in pool + [shared])


KEPT = [pytest.param("pardiso", marks=pardiso), "scipy",
        pytest.param("cudss", marks=cudss)]


@pytest.mark.parametrize("solver", KEPT)
@pytest.mark.parametrize("problem", [elastic, convection])
def test_kept_solver(problem, solver):
    """_kept_solver in compiled code: K factorized once, each solve a
    solve only (lax.scan over right-hand sides), as solve() with
    prescribed values; its derivatives in K and R (forward and reverse,
    by the same factorization) as solve()'s; release frees it."""
    import fempy.solvers as S
    d, u, K, r, fixed = problem()
    R = np.ravel(r.data)
    Rs = np.stack([R * (1 + i) for i in range(4)])[:, :, None]

    def kept(s, Rs, duf):
        sol, token, lin = S._kept_solver(K.replace(data=s * K.data), fixed,
                                         solver)

        def body(c, R):
            return c, sol(R, duf)[:, 0]
        return jax.lax.scan(body, 0.0, Rs)[1], token

    run = jax.jit(kept)
    X, token = run(1.0, Rs, 0.1)
    lin = S._host_linear_for(solver, K, None, None)
    g = lin._kept[int(token)][0]
    assert g.factorizations == 1                # (four solves)
    for i in range(4):
        ref = solve(K, r * (1 + i), fixed, du_fixed=0.1, solver="scipy")
        assert allc(X[i], np.ravel(ref.data),
                    atol=1e-10 * abs(ref.data).max())
    lin.release(token)
    assert int(token) not in lin._kept
    w = jnp.linspace(0.5, 1.5, R.size)

    def f_kept(s, R):
        return kept(s, R[None, :, None], 0.1)[0][0] @ w

    def f_ref(s, R):
        return solve(K.replace(data=s * K.data), R, fixed, du_fixed=0.1,
                     solver="scipy") @ w
    a = jax.jvp(jax.jit(f_kept), (1.3, jnp.asarray(R)),
                (0.7, jnp.asarray(R) * 0.2))
    b = jax.jvp(f_ref, (1.3, jnp.asarray(R)), (0.7, jnp.asarray(R) * 0.2))
    assert allc(a, b, rtol=1e-9)
    ga = jax.grad(jax.jit(f_kept), argnums=(0, 1))(1.3, jnp.asarray(R))
    gb = jax.grad(f_ref, argnums=(0, 1))(1.3, jnp.asarray(R))
    assert allc(ga[0], gb[0], rtol=1e-9)
    assert allc(ga[1], gb[1], rtol=1e-9, atol=1e-12 * abs(gb[1]).max())


@pytest.mark.parametrize("solver", KEPT)
@pytest.mark.parametrize("problem", [elastic, convection])
def test_kept_solver_batch(problem, solver, monkeypatch):
    """_kept_solver under jax.vmap (a batch of K's, e.g. the points of a
    batched compiled run): a factorization per member, kept beyond
    _POOL_MAX while the batch's own; the solves of all members in one
    callback (PARDISO, SuperLU on worker threads; cuDSS a uniform batch
    for symmetric K, one for the 17 members); as solve() member by
    member, derivatives too; release frees them."""
    import fempy.solvers as S
    monkeypatch.setattr(S, "_POOL_MAX", 4)
    d, u, K, r, fixed = problem()
    R = np.ravel(r.data)
    Rs = np.stack([R * (1 + i) for i in range(3)])[:, :, None]
    s = jnp.linspace(0.8, 1.6, 17)

    def kept(s, Rs):
        sol, token, lin = S._kept_solver(K.replace(data=s * K.data), fixed,
                                         solver)

        def body(c, R):
            return c, sol(R, 0.1)[:, 0]
        return jax.lax.scan(body, 0.0, Rs)[1], token

    X, tokens = jax.jit(jax.vmap(kept, in_axes=(0, None)))(s, Rs)
    lin = S._host_linear_for(solver, K, None, None)
    got = [lin._kept[int(t)][0] for t in tokens]        # (all 17 kept)
    uniform = [g for g in got if isinstance(g, S._KeptMember)]
    if solver == "cudss" and problem is elastic:
        assert len(uniform) == 17 and len({id(g.batch) for g in got}) == 1
        assert sorted(got[0].batch.g._ubs) == [(0, 17)]
    else:
        assert not uniform and all(g.factorizations == 1 for g in got)
    for j in (0, 8, 16):
        for i in range(3):
            ref = solve(K.replace(data=s[j] * K.data), r * (1 + i), fixed,
                        du_fixed=0.1, solver="scipy")
            assert allc(X[j, i], np.ravel(ref.data),
                        atol=1e-10 * abs(ref.data).max())
    lin.release(tokens)
    assert not any(int(t) in lin._kept for t in tokens)
    if uniform:
        assert not uniform[0].batch.g.__dict__.get("_ubs")
    w = jnp.linspace(0.5, 1.5, R.size)

    def f_kept(s, R):
        X = jax.vmap(kept, in_axes=(0, None))(s, R[None, :, None])[0]
        return jnp.sum(X[:, 0] @ w)

    def f_ref(s, R):
        return sum(solve(K.replace(data=si * K.data), R, fixed,
                         du_fixed=0.1, solver="scipy") @ w for si in s)
    s3 = s[:3]
    ga = jax.grad(jax.jit(f_kept), argnums=(0, 1))(s3, jnp.asarray(R))
    gb = jax.grad(f_ref, argnums=(0, 1))(s3, jnp.asarray(R))
    assert allc(ga[0], gb[0], rtol=1e-9)
    assert allc(ga[1], gb[1], rtol=1e-9, atol=1e-12 * abs(gb[1]).max())
    S.free_shared()         # (the traced runs' factorizations kept)


@pardiso
def test_mkl_rt_searched_once(monkeypatch):
    """An mkl_rt the linker does not know (the mkl wheel in a venv):
    pypardiso searches the directory tree for it at its first solver
    only, the library it loaded then given to the next ones
    (PYPARDISO_MKL_RT)."""
    import ctypes.util
    import glob
    import os
    import pypardiso.pardiso_wrapper as W
    from fempy import solvers as S
    lib = S.Pardiso()._s.libmkl._name
    searches = []

    def search(pattern, **kw):
        searches.append(pattern)
        return [lib] if "mkl_rt" in pattern else []
    monkeypatch.delenv("PYPARDISO_MKL_RT", raising=False)
    monkeypatch.setattr(S, "_MKL_RT", None)
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: None)
    monkeypatch.setattr(W, "find_library", lambda name: None)
    monkeypatch.setattr(glob, "glob", search)
    for _ in range(3):
        S.Pardiso()
    assert len(searches) == 1 and os.environ["PYPARDISO_MKL_RT"] == lib


# ### Singular systems
def unsupported(constraints=(), load=(0.0, -1.0)):
    """A plane stress beam, its supports and a load at its right end."""
    from fempy import Dirichlet, Load, Mechanics
    from fempy import materials as M
    d = shapes.rectangle(10.0, 1.0, nx=10, ny=2, etype="quad8")
    return Mechanics(d, M.Elastic(M.isotropic(200e3, 0.3)), plane="stress",
                     constraints=[Dirichlet(*c) for c in constraints],
                     loads=[Load("right", list(load),
                                 amplitude=lambda t: t)])


@pytest.mark.parametrize("solver", ["scipy", pytest.param(
    "pardiso", marks=pardiso)])
def test_singular_solve_warns(solver):
    """A singular matrix with an unbalanced load (a heat flux into a body
    without a fixed temperature): a warning, the solution being finite
    nonsense; balanced, the solution (one of many) satisfies the system:
    no warning."""
    import warnings

    from fempy import Heat, Load
    from fempy import materials as M
    d = shapes.rectangle(1.0, 0.1, nx=4, ny=1)
    for flux, warns in (([Load("right", 1.0)], True),
                        ([Load("right", 1.0), Load("left", -1.0)], False)):
        heat = Heat(d, M.Fourier(2.0), loads=flux)
        T = heat.zero()
        r, K = heat.system(T, heat.initial_state(), heat.external())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            dT = solve(K, r, solver=solver)
        singular = [x for x in w if "matrix is singular" in str(x.message)]
        assert len(singular) == warns, (flux, [str(x.message) for x in w])
        if warns:
            assert singular[0].filename == __file__    # (the caller's line)
        else:
            assert allc((K @ dT).data, -r.data, atol=1e-10)


def test_singular_newton(monkeypatch):
    """Without supports: Model.solve fails at once with a hint (one solve:
    the model is elastic), by newton iterations (linear=False) with
    another; an Analysis step of the one-solve way fails at once (no step
    cuts),
    a compiled run of steps too (its solves NaN, with a warning: stepped
    again eagerly), and advance stops on it. A balanced load on rollers
    along it and a clamped beam: no warning."""
    import warnings

    import fempy.analysis
    from fempy import Analysis
    from fempy.solvers import ConvergenceError
    # (the test aid that solves the step again by newton iterations: those
    # fail on a singular system, as the first line here)
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    with pytest.raises(ConvergenceError, match="matrix is singular"):
        unsupported().solve(t=1.0)
    with pytest.raises(ConvergenceError, match="tangent was singular"):
        unsupported().solve(t=1.0, linear=False)
    an = Analysis(unsupported())
    with pytest.raises(ConvergenceError, match="matrix is singular"):
        an.step(1.0)
    assert an.t == 0.0 and an.cuts == 0
    an = Analysis(unsupported())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(ConvergenceError, match="matrix is singular"):
            an.run([1.0, 2.0])                      # (compiled steps)
    assert an.t == 0.0
    assert [x.filename for x in w if "matrix is singular" in
            str(x.message)] == [__file__]           # (the caller's line)
    an = Analysis(unsupported())
    an.advance(2.0, 1.0, on_failure="stop")
    assert an.ended == "failed" and an.failed == 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        u = unsupported([("left", 0.0, 0)], (1.0, 0.0)).solve(t=1.0)
        assert allc(u["right"][:, 0], 1.0 / 200e3 * 10.0)
        an = Analysis(unsupported([("left",)]))
        an.run([1.0, 2.0])
        an.step(3.0)


def test_singular_warning_thread(monkeypatch):
    """The warning of a singular solve called back from a compiled run of
    steps is given at the caller's line even if XLA calls back on a
    thread of its own (here a pool's: no frame of the caller's code)."""
    import warnings
    from concurrent.futures import ThreadPoolExecutor

    import fempy._scan
    import fempy.analysis
    import fempy.solvers as S
    from fempy import Analysis
    from fempy.solvers import ConvergenceError
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    monkeypatch.setattr(fempy._scan, "_RUNS", {})   # (callbacks traced anew)
    again = S._HostLinear.again

    def elsewhere(self, *args, **kw):
        with ThreadPoolExecutor(1) as pool:
            return pool.submit(again, self, *args, **kw).result()
    monkeypatch.setattr(S._HostLinear, "again", elsewhere)
    an = Analysis(unsupported())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        with pytest.raises(ConvergenceError, match="matrix is singular"):
            an.run([1.0, 2.0])                      # (compiled steps)
    assert [x.filename for x in w if "matrix is singular" in
            str(x.message)] == [__file__]           # (the caller's line)
    assert S._DEFER == [0, False]

def test_singular_checked_once_per_reduction(monkeypatch):
    """A check that passed is kept for K and the free dofs and tie that
    reduced it: solves again with du_fixed (a reduced matrix built anew)
    and the steps of a periodic cell (a tie built anew) are not checked
    again; the same K without its supports is, and warns."""
    import fempy.analysis
    import fempy.solvers as S
    from fempy import Analysis, Dirichlet, Load, Mechanics, Periodic
    from fempy import materials as M
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    calls = []
    check = S._relative_residual
    monkeypatch.setattr(S, "_relative_residual",
                        lambda *a: calls.append(a) or check(*a))
    m = unsupported([("left",)])
    u = m.zero()
    r, K = m.system(u, m.initial_state(), m.external(1.0))
    fixed = dofs(u, "left")
    for v in (1e-3, 2e-3, 3e-3):
        solve(K, r, fixed, np.full(fixed.size, v))
    assert len(calls) == 1
    with pytest.warns(RuntimeWarning, match="matrix is singular"):
        solve(K, r)
    calls.clear()
    d = shapes.rectangle(1.0, 1.0, nx=4, ny=4, etype="quad8")
    an = Analysis(Mechanics(
        d, M.Elastic(M.isotropic(200e3, 0.3)), plane="strain",
        constraints=[Periodic("left", "right"), Dirichlet("bottom")],
        loads=[Load("top", [0.3, -1.0], amplitude=lambda t: t)]))
    for t in (1.0, 2.0, 3.0):
        an.step(t)
    assert len(calls) == 1
