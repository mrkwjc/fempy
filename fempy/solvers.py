"""
Linear solvers and Newton's method.

The module offers two ways of solving:

- :func:`solve` solves a linear system ``K du = -r`` with the values of some
  degrees of freedom prescribed.
- :func:`newton` solves a nonlinear system ``r(u) = 0`` by Newton's method,
  together with the constraints of :mod:`fempy.constraints`.

Models and analyses solve by them (:meth:`Model.solve
<fempy.model.Model.solve>`, :class:`~fempy.analysis.Analysis`). Their option
``solver`` chooses one of the linear solvers below. :func:`dofs` gives the
degrees of freedom of a group of nodes.

The degrees of freedom are numbered node by node, as in :mod:`fempy.assembly`.
The component ``i`` of the node ``n`` of a field with ``k`` components is ``n *
k + i``. The rows of the matrix without entries are treated as fixed. These are
the rows of the nodes that no element of the assembled domain uses.

A linear solver is given by its name, or as an object, which takes its options:

==========  ===================  ======  ==================================
name        object               device  method
==========  ===================  ======  ==================================
"auto"      --                   CPU     "pardiso" if pypardiso is
                                         installed, else "scipy"
"pardiso"   :class:`Pardiso`     CPU     Intel MKL PARDISO, direct,
                                         multithreaded
"scipy"     :class:`SuperLU`     CPU     SciPy's SuperLU, direct, single
                                         threaded
"cudss"     :class:`CuDSS`       GPU     NVIDIA cuDSS, direct
"amg"       :class:`AMG`         CPU     algebraic multigrid (pyamg)
                                         preconditioning CG or GMRES
"cg"        :class:`CG`          any     CG or BiCGSTAB in JAX, block
                                         Jacobi preconditioner
"cg-amg"    ``CG(precond=        any     CG or BiCGSTAB in JAX, algebraic
            "amg")``                     multigrid preconditioner
==========  ===================  ======  ==================================

A function ``f(A, b) -> x``, with ``A`` a SciPy CSR matrix of the free degrees
of freedom, is a solver too.

The direct solvers are the most robust. PARDISO is the default if pypardiso is
installed, and SuperLU otherwise. The default solves on the CPU, also when JAX
computes on a GPU. The option ``solver="cudss"`` solves on the GPU. cuDSS
factorizes and solves large 3D problems several times faster than PARDISO on a
multicore CPU. Its gain is largest when it solves with a kept factorization.
The iterative solvers need memory and time about linear in the size of the
problem, and the direct ones need more. The iterative ones are thus faster than
PARDISO for large 3D problems, from a few hundred thousand degrees of freedom.
"cg-amg" is faster from smaller problems than AMG.

A direct solver given by its name is kept, one per name. Its symbolic analysis
and its last factorization thus serve the next solves, also those of separate
calls. :func:`free_shared` releases it.

"cg" keeps the matrix, the right-hand side and the solution on the device of
JAX, such as the GPU. Its iterations, however, grow with the mesh and with
ill-conditioning, as for slender or nearly incompressible bodies. With
"cg-amg", their number is about constant. The setup of the multigrid, done on
the device, is kept over the Newton iterations, after which a solve takes far
fewer iterations than with "cg". The times measured on one machine, and the
sizes at which the solvers overtake each other there, are given on the theory
page "Linear solvers" of the documentation.

Several right-hand sides are solved together (see :func:`solve`):

- The direct solvers factorize once.
- AMG is set up once.
- CG runs a block iteration, with the products ``K @ X`` of all the columns at
  once.

The costly part, the factorization or the setup, is thus done once, and the
passes of CG over the matrix are shared by the columns. :func:`newton` solves
its bordered systems (Lagrange multipliers, Macro unknowns) in this way.

The solution of :func:`solve` is differentiable with any solver, in the reverse
and the forward mode (:func:`jax.grad`, :func:`jax.vjp`, :func:`jax.jvp`,
:func:`jax.jacfwd`, also inside :func:`jax.jit`). It is differentiable with
respect to the matrix, the right-hand sides and the prescribed values. A
tangent or an adjoint is one more solve with ``K`` or ``K^T`` by the same
solver. All the directions of :func:`jax.jacfwd` are solved at once. The
solvers reuse their work as follows:

- PARDISO, SuperLU and cuDSS reuse their factorization. cuDSS factorizes
  ``K^T`` for the adjoint of an unsymmetric ``K``.
- AMG reuses its hierarchy if ``K`` is symmetric.
- CG reuses its preconditioner. For the transpose of an unsymmetric ``K``, it
  uses block Jacobi.

The solvers on the host (PARDISO, SuperLU, cuDSS, AMG and functions) then run
as callbacks of JAX. "cg-amg" sets its hierarchy up from the traced ``K``,
without keeping it. A solver given by its name is then kept, one per name, with
its last factorization. The tangent solves thus refine with it rather than
factorize again. :func:`free_shared` releases these solvers.

Derivatives with respect to the node coordinates (shape sensitivities) follow
from a moved mesh (:meth:`Domain.move <fempy.domain.Domain.move>`) in the
assembly of ``K`` and ``r``. The derivatives of :func:`newton` are described in
its Notes.

The direct solvers keep their last factorization. The same matrix again, or a
matrix equal to it up to round-off, is solved without a new factorization.
PARDISO also keeps its symbolic analysis while the sparsity pattern does not
change. This analysis is the fill-reducing ordering and the structure of the
factors, a large part of the first solve. :func:`newton` keeps one solver over
its iterations, and an :class:`~fempy.analysis.Analysis` keeps one over its
steps. A linear problem at a constant step is thus factorized once.
"""

import functools
import itertools
import os
import sys
import threading
import warnings
import weakref

import jax
import jax.numpy as jnp
import numpy as np
from jax.custom_derivatives import SymbolicZero

from fempy import _amg, _linalg
from fempy._jax import einsum
from fempy.assembly import Matrix, _slot_product
from fempy.fields import nField


class ConvergenceError(RuntimeError):
    """
    Error of an iterative solution that did not converge.

    The error is raised in the following cases:

    - By :func:`newton`, when its iterations do not converge, when its residual
      is not finite after the step halvings or, with ``linear``, when the
      matrix of its step is singular.
    - By an :class:`~fempy.analysis.Analysis`, when a step does not converge
      after its step cuts.
    - By the staggered iterations of a
      :class:`~fempy.coupling.CoupledAnalysis`.
    - By :func:`~fempy.homogenization.self_consistent`.

    It often marks a result rather than an error, such as a limit load or a
    failure of the material. The runs of :mod:`fempy.application` record it as
    such.
    """


__all__ = ["solve", "newton", "dofs", "free_shared", "Pardiso", "SuperLU",
           "CuDSS", "AMG", "CG", "ConvergenceError"]


def dofs(u, key=None, comps=None):
    """
    Return the degrees of freedom of a field on a group of nodes.

    The degrees of freedom are numbered node by node. The component ``i`` of
    the node ``n`` of a field with ``k`` components is ``n * k + i``.

    Parameters
    ----------
    u : nField
        Field whose degrees of freedom are returned.
    key : str or array_like, optional
        Nodes, given as the name of a node group, the ids of the nodes or a
        mask of them (see :meth:`Domain.ngroup <fempy.domain.Domain.ngroup>`).
        By default, all the nodes.
    comps : int or array_like of int, optional
        Components. By default, all of them.

    Returns
    -------
    array
        Degrees of freedom, sorted and without repetitions.

    Raises
    ------
    KeyError
        If the group is not known.
    ValueError
        If a component is not an integer or is out of range.

    Examples
    --------
    The vertical components of the left nodes, 0 and 1, of a displacement field
    are returned first, and then all their components:

    >>> from fempy import nField, shapes
    >>> from fempy.solvers import dofs
    >>> d = shapes.rectangle(2.0, 1.0, nx=2, ny=1)
    >>> u = nField(d, [0.0, 0.0])
    >>> dofs(u, "left", comps=1)
    array([1, 3])
    >>> dofs(u, "left")
    array([0, 1, 2, 3])
    """
    k = int(np.prod(u.vshape))
    nodes = np.arange(u.shape[0]) if key is None else np.asarray(
        u.domain.ngroup(key))
    comps = np.arange(k) if comps is None else np.atleast_1d(comps)
    if comps.size and not np.issubdtype(comps.dtype, np.integer):
        raise ValueError(f"components {comps} are not integers")
    if comps.size and (comps.min() < 0 or comps.max() >= k):
        raise ValueError(f"components {comps} out of range for k={k}")
    return np.unique((nodes[:, None] * k + comps.astype(int)).ravel())


def _is_symmetric(A, rtol=1e-12):
    """A (CSR) equals its transpose up to rtol, compared equilibrated (a
    block matrix of mixed units: its small coupling blocks count)."""
    if A.nnz == 0:
        return True
    import scipy.sparse as sp
    As, _ = _equilibrated(sp.csr_matrix(A))
    D = (As - As.T).tocsr()
    return D.nnz == 0 or abs(D.data).max() <= rtol * abs(As.data).max()


def _close(a, b, rtol=1e-12):
    """Arrays of the same shape equal up to rtol entry by entry (round-off,
    e.g. a time step off by an ulp; a global relative test would miss a
    changed block of small entries)."""
    if a.shape != b.shape:
        return False
    s = _sample(a.size)
    if s is not None and not np.all(np.abs(a[s] - b[s]) <= rtol
                                    * np.abs(a[s])):
        return False
    return a.size == 0 or bool(np.all(np.abs(a - b) <= rtol * np.abs(a)))


# Entries compared first by the comparisons of large arrays (_sample): two
# different ones, e.g. the values of the matrices of two Newton
# iterations, differ there, which ends the comparison at once.
_SAMPLE = 4096


def _sample(size):
    """A slice of about _SAMPLE evenly spread entries of a flat array of
    'size' entries, or None if it is not much larger."""
    if size <= 16 * _SAMPLE:
        return None
    return slice(None, None, size // _SAMPLE)


def _kept(a):
    """a to be kept for later comparisons: itself if read-only through
    and through (it cannot change, see _fixed), else a copy."""
    return a if _fixed(a) else a.copy()


def _fixed(a):
    """a cannot change: it and the array it views are read-only."""
    return not a.flags.writeable and not _root(a).flags.writeable


def _refined(apply, At, B, tol, maxiter, w=None):
    """(X, ok): iterative refinement X += apply(B - At X) from X =
    apply(B) (apply: a kept factorization of a nearby matrix) until a step
    no longer halves the residual or it is at round-off level; ok: the
    residual below tol |B|; norms of the rows weighted by w (the
    equilibration: rows of mixed units count alike)."""
    def norm(R):
        return np.linalg.norm(R if w is None else w[:, None] * R)
    X = apply(B)
    nb = max(norm(B), 1e-300)
    target, done = tol * nb, 1e-13 * nb
    R = B - At @ X
    res = norm(R)
    for _ in range(maxiter):
        if res <= done:                     # as good as a direct solve
            break
        X1 = X + apply(R)
        R1 = B - At @ X1
        res1 = norm(R1)
        if res1 > 0.5 * res:                # no more progress
            break
        X, R, res = X1, R1, res1
    return X, res <= target


def _equal_array(a, b):
    """a and b are equal (the same array or a view of it: at once; flat
    arrays that differ in a sample of entries, see _sample: at once)."""
    if _same_array(a, b):
        return True
    if a.shape != b.shape:
        return False
    s = _sample(a.size) if a.ndim == 1 else None
    if s is not None and not np.array_equal(a[s], b[s]):
        return False
    return np.array_equal(a, b)


def _same_array(a, b):
    """a is b, or a and b are whole views of one read-only array, which
    cannot change (SciPy's constructors view 'indices' again: prune)."""
    if a is b:
        return True
    return _same_memory(a, b) and _root(a) is _root(b) and \
        not _root(a).flags.writeable


def _same_memory(a, b):
    """a and b view the same memory in the same way."""
    return a.shape == b.shape and a.dtype == b.dtype and \
        a.strides == b.strides and \
        a.__array_interface__["data"][0] == b.__array_interface__["data"][0]


def _root(a):
    """The array that a views, through all its bases (a if none)."""
    while isinstance(a.base, np.ndarray):
        a = a.base
    return a


def _csr(A):
    """A as a CSR matrix of floats, sharing its arrays where it can; a
    known order of the indices kept (scipy checks it again otherwise)."""
    import scipy.sparse as sp
    B = sp.csr_matrix(A, dtype=float)
    if getattr(A, "_has_sorted_indices", False) and \
            getattr(A, "format", None) == "csr" and \
            _same_memory(B.indices, A.indices) and \
            _same_memory(B.indptr, A.indptr):
        B.has_sorted_indices = True
    return B


def _symmetry(f, plan, A):
    """Whether A (CSR, sorted, of the structure 'plan') is symmetric
    (_CSRPlan.symmetric), kept by the solver f while A's values stay; its
    scaled upper triangle, if found on the way, as f._hint (for _upper
    and _equilibrated)."""
    known = getattr(f, "_sym_of", None)
    if known is not None and known[0] is plan and \
            _equal_array(known[1], A.data):
        return known[2]
    sym, f._hint = plan.symmetric(A, scaled=True)
    f._sym_of = (plan, _kept(A.data), sym)
    return sym


def _upper(plan, A, sym, hint=None):
    """(M, sym): the matrix given to a direct solver, A's upper triangle
    if symmetric (its values read-only: kept as they are, _kept; those of
    hint, _symmetry, if given), else A (also when a diagonal entry is
    missing: symmetric modes need all)."""
    import scipy.sparse as sp
    if sym and plan.tri is not None:
        if hint is not None:
            data = hint[0]
        else:
            data = A.data[plan.tri]
            data.flags.writeable = False
        M = sp.csr_matrix((data, plan.tri_indices, plan.tri_indptr),
                          shape=A.shape)
        M.has_sorted_indices = True
        return M, True
    return A, False


class _CSRPlan:
    """
    Index maps of a square CSR structure (sorted indices) for Pardiso:
    'perm', the position of entry (j, i) for each (i, j) (None: not
    structurally symmetric), the upper triangle 'tri' (positions) with
    its indptr / indices (None: a diagonal entry missing), 'empty': a
    row without entries.
    """

    def __init__(self, A):
        import scipy.sparse as sp
        n = A.shape[0]
        # (read-only structures, e.g. those of _tied_map: the same
        # objects again are the same structure, no comparison)
        self._src = (A.indptr, A.indices) if not (
            A.indptr.flags.writeable or A.indices.flags.writeable) \
            else None
        self.indptr, self.indices = A.indptr.copy(), A.indices.copy()
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(A.indptr))
        cols = A.indices
        # the transpose's positions by a CSR -> CSC pass, O(nnz): equal
        # structure = structurally symmetric, its values the positions
        P = sp.csr_matrix((np.arange(A.indices.size, dtype=np.int64),
                           A.indices, A.indptr), shape=A.shape)
        P = P.T.tocsr()             # (sorted indices)
        self.perm = P.data if np.array_equal(P.indptr, A.indptr) and \
            np.array_equal(P.indices, A.indices) else None
        del P
        tri = np.flatnonzero(cols >= rows)
        ptr = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows[tri], minlength=n), out=ptr[1:])
        ok = np.diff(ptr).all() and np.array_equal(
            cols[tri][ptr[:-1]], np.arange(n))
        self.tri = tri if ok else None
        # the upper triangle and the mirror of each of its entries
        self.mirror = None if self.perm is None else (tri, self.perm[tri])
        # (the diagonal's positions, the rows / columns of the upper
        # triangle: the equilibrated symmetry test without a copy)
        on = np.flatnonzero(rows == cols)
        self.diag = on if on.size == n and np.array_equal(
            rows[on], np.arange(n)) else None
        self.rows = rows            # (the row of each entry: _equilibrated)
        self.tri_rc = (rows[tri], cols[tri])
        self.tri_indptr = ptr.astype(A.indptr.dtype)
        self.tri_indices = A.indices[tri]
        # (read-only: the solvers keep them as they are, see _kept)
        for a in (self.tri_indptr, self.tri_indices):
            a.flags.writeable = False
        self.empty = not np.diff(A.indptr).all()

    def layout(self, upper):
        """(rows, diag) of a matrix of this structure (upper: of its upper
        triangle 'tri') for _equilibrated: the row of each entry and the
        positions of the diagonal (None: a row without one)."""
        if upper:       # (tri: every row starts at its diagonal)
            return self.tri_rc[0], self.tri_indptr[:-1]
        return self.rows, self.diag

    def fits(self, A):
        src = self._src
        if src is not None and _same_array(A.indptr, src[0]) and \
                _same_array(A.indices, src[1]):
            return True
        return np.array_equal(self.indptr, A.indptr) and \
            np.array_equal(self.indices, A.indices)

    def symmetric(self, A, rtol=1e-12, scaled=False):
        """A equals its transpose up to rtol, compared equilibrated
        (_is_symmetric). scaled: (sym, upper), upper = (u, v, s) if found
        on the way (A symmetric, its diagonal nonzero): the values u of
        A's upper triangle 'tri' (read-only), v those of S U S and the
        scaling s (_equilibrated), else None."""
        def out(sym, upper=None):
            return (sym, upper) if scaled else sym
        if self.perm is None:
            return out(_is_symmetric(A))
        if A.data.size == 0:
            return out(True)
        if self.diag is None:
            As, _ = _equilibrated(A)
            d = As.data
            up, lo = self.mirror
            return out(bool(np.abs(d[up] - d[lo]).max()
                            <= rtol * np.abs(d).max()))
        d = A.data
        a = np.abs(d[self.diag])
        unit = bool(np.all(a > 0))
        if not unit:                # (zero pivots of a saddle point: the
            a = np.where(a > 0, a, _row_max(d, A.indptr))   # row's max)
            if not np.all(a > 0):
                return out(_is_symmetric(A))
        sc = 1.0 / np.sqrt(a)
        up, lo = self.mirror
        r, c = self.tri_rc
        du = d[up]
        w = sc[r]
        w *= sc[c]                  # (the weights of S A S)
        x = d[lo]
        np.subtract(du, x, out=x)
        np.abs(x, out=x)
        x *= w
        lhs = x.max()
        del x
        # the scaled diagonal is in the upper triangle: with a unit one,
        # the largest scaled entry is at least ~1, and lhs alone decides
        if unit and lhs <= rtol * np.max(a * (sc * sc)):
            sym = True
        else:
            sym = bool(lhs <= rtol * np.max(np.abs(du) * w))
        if not (scaled and sym and unit and self.tri is not None):
            return out(sym)
        du.flags.writeable = False
        w *= du
        return out(True, (du, w, sc))


_PLANS = []                     # the last _CSRPlans (_plan_for)
_PLANS_SIZE = 4
_PLANS_LOCK = threading.Lock()


def _plan_for(A):
    """The _CSRPlan of A's structure, shared by the solver objects (a new
    one per newton call: the plan of the same mesh kept; locked: the
    kept solves of a batch factorize on worker threads)."""
    with _PLANS_LOCK:
        for i, p in enumerate(_PLANS):
            if p.fits(A):
                _PLANS.insert(0, _PLANS.pop(i))
                return p
        p = _CSRPlan(A)
        _PLANS.insert(0, p)
        del _PLANS[_PLANS_SIZE:]
        return p


def _close_eq(F, M, sc, rtol=1e-12, rows=None):
    """The values of M (CSR) equal to F (those of the factorized matrix,
    the same structure) up to rtol of the equilibrated matrix (sc: its
    scaling, _equilibrated; unit diagonal): round-off of sums that cancel
    (a GPU's assembly is not bitwise reproducible) is close, a changed
    block of small entries (other units) is not. Only decides to try
    refinement with the kept factorization, which checks its residual.
    rows: the row of each entry, if known (_CSRPlan.layout); a sample of
    the entries first (_sample): a new matrix is not close at once."""
    d = M.data
    if F.shape != d.shape:
        return False
    if sc is None:
        return _close(F, d, rtol)
    s = _sample(d.size)
    if s is not None:
        rs = rows[s] if rows is not None else np.searchsorted(
            M.indptr, np.arange(d.size)[s], side="right") - 1
        if not np.all(np.abs(F[s] - d[s]) * (sc[rs] * sc[M.indices[s]])
                      <= rtol):
            return False
    if rows is None:
        rows = np.repeat(np.arange(M.shape[0], dtype=np.int32),
                         np.diff(M.indptr))
    return bool(np.all(np.abs(F - d) * (sc[rows] * sc[M.indices])
                       <= rtol))


def _row_max(data, indptr):
    """max |data| of each CSR row (0: empty)."""
    out = np.zeros(indptr.size - 1)
    ne = np.flatnonzero(np.diff(indptr))
    if ne.size:
        out[ne] = np.maximum.reduceat(np.abs(data), indptr[ne])
    return out


def _equilibrated(M, layout=None, hint=None):
    """(S M S, s): M (CSR, square; or its upper triangle) scaled by s_i =
    1 / sqrt(|m_ii|) on both sides (rows without a diagonal by their
    largest entry): unit diagonal, symmetric if M is; M x = b is then
    x = s * y, (S M S) y = s * b (A^T x = b the same way). s None: M has
    no entries. layout: (rows, diag) of M if known (_CSRPlan.layout),
    else found here; hint: (u, v, s) of _CSRPlan.symmetric, the result if
    u are M's values."""
    import scipy.sparse as sp
    n = M.shape[0]
    if M.nnz == 0:
        return M, None
    if hint is not None and _same_memory(M.data, hint[0]):
        Ms = sp.csr_matrix((hint[1], M.indices, M.indptr), shape=M.shape)
        Ms.has_sorted_indices = M.has_sorted_indices
        return Ms, hint[2]
    rows, diag = (None, None) if layout is None else layout
    if rows is None:
        rows = np.repeat(np.arange(n, dtype=np.int32), np.diff(M.indptr))
    if diag is not None:
        d = np.abs(M.data[diag])
    else:
        on = rows == M.indices
        d = np.zeros(n)
        d[rows[on]] = np.abs(M.data[on])
    if not np.all(d > 0):           # (no diagonal: the row's largest)
        d = np.where(d > 0, d, _row_max(M.data, M.indptr))
    sc = 1.0 / np.sqrt(np.where(d > 0, d, 1.0))
    Ms = sp.csr_matrix((M.data * sc[rows] * sc[M.indices], M.indices,
                        M.indptr), shape=M.shape)
    Ms.has_sorted_indices = M.has_sorted_indices
    return Ms, sc


# The host solvers keep state between calls (PARDISO's handle, phase and
# factorization, SuperLU's, AMG's hierarchy) and are shared per name by
# the derivative paths (_SHARED). XLA runs host callbacks on its own
# threads, also while Python goes on (asynchronous dispatch: an eager
# newton in a jvp rule), and two that do not depend on each other at the
# same time: a tangent solve could interleave with a forward one (wrong
# derivatives, or a deadlock in PARDISO). Their calls are serialized.
_HOST_LOCK = threading.RLock()


def _serialized(method):
    """The method under _HOST_LOCK."""
    @functools.wraps(method)
    def locked(*args, **kwargs):
        with _HOST_LOCK:
            return method(*args, **kwargs)
    return locked


def _locked_call(fn, *args, **kwargs):
    with _HOST_LOCK:
        return fn(*args, **kwargs)


class Pardiso:
    """
    Direct solver PARDISO of Intel MKL, on the CPU.

    A solver ``f`` solves by its call:

    - ``f(A, b)`` is the solution of ``A x = b``, with ``A`` a SciPy sparse
      matrix and ``b`` a vector ``(n,)`` or ``m`` columns ``(n, m)``. All the
      columns are solved with one factorization.
    - ``f(A, b, transpose=True)`` is the solution of ``A^T x = b``.

    The solver is given to :func:`solve`, :func:`newton` or an analysis as
    their ``solver``. In this way, its options are set and its factorization is
    kept over the calls. It needs pypardiso
    (``pip install "fempy[pardiso]"``).

    Parameters
    ----------
    symmetric : bool, optional
        Whether the matrices are factorized as symmetric. By default, the
        symmetry is detected at each call. With True, only the upper triangle
        of a matrix is used.
    refine : int, default 0
        Number of the steps of PARDISO's iterative refinement at each solve
        (its ``iparm[7]``). With 0, steps are taken only after perturbed pivots
        (two, as MKL does). With ``n > 0``, up to ``n`` steps are taken at
        every solve. MKL's default, 2, takes about three times as long as a
        solve.

    Attributes
    ----------
    symmetric : bool or None
        As given.
    refine : int
        As given.
    analyses : int
        Number of the symbolic analyses done.
    factorizations : int
        Number of the factorizations done.
    fallbacks : int
        Number of the symmetric factorizations done again as unsymmetric ones
        (see Notes).

    Raises
    ------
    ImportError
        If pypardiso is not installed.

    See Also
    --------
    SuperLU : Direct solver of SciPy.
    CuDSS : Direct solver on the GPU.

    Notes
    -----
    The solver keeps its last factorization. The same matrix again is solved
    with it. A matrix equal to it up to round-off, such as that of a time step
    that differs by an ulp, is solved by refinement with it. The symbolic
    analysis is kept while the matrix type and the sparsity pattern stay the
    same. This analysis is the fill-reducing ordering and the structure of the
    factors, a large part of the first solve. The memory is released by
    :meth:`free` and when the solver is deleted.

    A symmetric matrix is factorized as symmetric indefinite (Bunch-Kaufman),
    which takes about half the work of LU. PARDISO perturbs its small pivots by
    about 1e-8 (its ``iparm[9]``). This is exact enough for a stiffness matrix.
    It is not exact enough for a singular block bordered by constraints, that
    is, for a saddle point, such as that of Lagrange multipliers. The solutions
    of such a system lose about 1e-9 relative, which refinement does not
    recover. After perturbed pivots (its ``iparm[13]``), the matrix is
    therefore factorized again as unsymmetric (LU, with perturbations of about
    1e-13). So are the next matrices of the same structure. With
    ``symmetric=True``, there is no such fallback.

    The matrices are scaled to a unit diagonal before the factorization, since
    the perturbation of the pivots acts on their absolute sizes. For example, a
    matrix of Darcy flow in SI units has entries of about 1e-16.

    Examples
    --------
    A system of three equations is solved:

    >>> import numpy as np
    >>> import scipy.sparse as sp
    >>> from fempy.solvers import Pardiso
    >>> A = sp.csr_matrix([[2.0, -1.0, 0.0],
    ...                    [-1.0, 2.0, -1.0],
    ...                    [0.0, -1.0, 2.0]])
    >>> f = Pardiso()
    >>> f(A, np.array([1.0, 0.0, 1.0]))
    array([1., 1., 1.])

    The inverse, times 4, is solved as three columns, by the same
    factorization:

    >>> f(A, 4 * np.eye(3))
    array([[3., 2., 1.],
           [2., 4., 2.],
           [1., 2., 3.]])
    >>> f.factorizations
    1
    """

    def __init__(self, symmetric=None, refine=0):
        from pypardiso import PyPardisoSolver
        _mkl_rt()
        self.symmetric = symmetric
        self.refine = int(refine)
        self._s = PyPardisoSolver()
        _mkl_rt_found(self._s)
        self._pattern = None    # (mtype, indptr, indices) of the analysis
        self._factor = None     # the values of the factorized matrix
        self.analyses = 0       # number of symbolic analyses done
        self.factorizations = 0
        self.fallbacks = 0      # symmetric -> unsymmetric (perturbed)
        self._unsym = None      # the _CSRPlan of a pattern made so
        self._layout = None     # (rows, diag) of the last M (_prepare)
        self._hint = None       # its scaled values, if found (_symmetry)

    @_serialized
    def __call__(self, A, b, transpose=False):
        last = getattr(self, "_last", None)
        if last is not None and last[0] is A and last[1] is A.data and \
                _fixed(A.data) and self._factor is not None:
            # the matrix of the factorization itself, read-only (a kept
            # reduced K: _solve_host): a solve only, no comparisons
            M, mtype = last[2], last[3]
            shape = np.shape(b)
            b = np.asfortranarray(np.asarray(b, dtype=float).reshape(
                shape[0], -1))
            return self._solve(M, b, mtype, transpose, 33).reshape(shape)
        given = A
        A = _csr(A)
        if A.shape[0] == 0:
            return np.zeros(np.shape(b))
        A, M, mtype = self._prepare(A)
        s = self._s
        p = self._pattern
        scaled = False          # (self._eq is M's)
        if p is None or p[0] != mtype or not (
                _equal_array(p[1], M.indptr)
                and _equal_array(p[2], M.indices)):
            s.free_memory(everything=True)
            s.set_matrix_type(mtype)
            s.set_iparm(1, 0)   # MKL defaults (CSR, iparm[11] = 0)
            s.set_phase(11)
            self._call(M, np.zeros((M.shape[0], 1)))
            s.set_iparm(8, self.refine)     # (the defaults filled in)
            self._pattern = (mtype, _kept(M.indptr), _kept(M.indices))
            self._factor = None
            self.analyses += 1
            scaled = True
        shape = np.shape(b)     # (n,) or several columns (n, m)
        b = np.asfortranarray(np.asarray(b, dtype=float).reshape(
            shape[0], -1))
        if self._factor is not None and _equal_array(self._factor,
                                                     M.data):
            phase = 33          # the same matrix: solve only
        elif self._factor is not None and _close_eq(
                self._factor, M, getattr(self, "_eq", (None, None))[1],
                rows=self._layout[0]):
            # the same up to round-off (e.g. a time step dt = t1 - t0 off
            # by an ulp): the kept factorization, refined with A
            X, ok = self._refine(A.T.tocsr() if transpose else A, b,
                                 transpose, 1e-10, 10)
            if ok:
                return X.reshape(shape)
            phase = 23
        else:
            phase = 23          # numerical factorization + solve
        if phase == 23:
            self._factor = _kept(M.data)
            self.factorizations += 1
        self._last = (given, getattr(given, "data", None), M, mtype) \
            if phase in (23, 33) else None
        x = self._solve(M, b, mtype, transpose, phase,
                        reuse=phase == 33 or scaled)
        if phase == 23 and mtype == -2 and self.symmetric is None and \
                s.get_iparm(14) > 0:    # perturbed pivots: LU instead
            self._unsym, self._last = self._plan, None
            self.fallbacks += 1
            return self(given, b, transpose).reshape(shape)
        return x.reshape(shape)

    def _prepare(self, A):
        """(A, M, mtype): A (CSR) with sorted indices, the matrix M given
        to PARDISO (A's upper triangle when symmetric) and its type."""
        A.sort_indices()
        plan = self._plan_of(A)
        sym = self.symmetric
        self._hint = None
        if sym is None:                 # (kept while A stays the same)
            sym = _symmetry(self, plan, A)
            if sym and self._unsym is plan:     # (perturbed pivots)
                sym = False
        M, sym = _upper(plan, A, sym, self._hint)
        self._layout = plan.layout(sym)
        if plan.empty:
            raise ValueError("pardiso: matrix has empty rows (singular)")
        return A, M, -2 if sym else 11

    def _solve(self, M, B, mtype, transpose, phase, reuse=None):
        """PARDISO's phase 23 (factorization and solve) or 33 (the kept
        factorization's solve) on M X = B (transpose: M^T X = B); reuse:
        the scaling kept (by default in phase 33: the factorized
        matrix's)."""
        s = self._s
        s.set_phase(phase)
        s.set_iparm(12, 2 if transpose and mtype == 11 else 0)
        try:
            return self._call(M, B, phase == 33 if reuse is None else reuse)
        finally:
            s.set_iparm(12, 0)

    def _call(self, M, b, reuse=False):
        """PARDISO on M x = b equilibrated (see _equilibrated): its pivot
        perturbation acts on absolute sizes (the symmetric indefinite
        mode solved an FE matrix with entries ~1e-16, e.g. Darcy in m^2 /
        (Pa s), with O(1) errors; a coupled block matrix mixes rows of
        1e10 and 1e-16)."""
        eq = getattr(self, "_eq", None)
        if reuse and eq is not None:    # (the factorized matrix's)
            Ms, sc = eq
        else:
            Ms, sc = self._eq = _equilibrated(M, self._layout, self._hint)
        if sc is None:
            return self._s._call_pardiso(M, b)
        y = self._s._call_pardiso(Ms, np.asfortranarray(sc[:, None] * b))
        return sc[:, None] * y

    def _plan_of(self, A):
        """The _CSRPlan of A's structure (kept while it stays; shared by
        the solvers: _plan_for)."""
        p = getattr(self, "_plan", None)
        if p is None or not p.fits(A):
            p = self._plan = _plan_for(A)
        return p

    @_serialized
    def _solve_kept(self, b, transpose=False):
        """Solve with the kept factorization of the last matrix solved
        (a solve only, no comparisons: the caller knows it is the
        matrix, see _HostLinear.factorize)."""
        _, _, M, mtype = self._last
        shape = np.shape(b)
        b = np.asfortranarray(np.asarray(b, dtype=float).reshape(
            shape[0], -1))
        return self._solve(M, b, mtype, transpose, 33).reshape(shape)

    @_serialized
    def _near(self, A, b, transpose=False, tol=1e-10, maxiter=3):
        """
        Solve A x = b (transpose: A^T x = b) by iterative refinement with
        the kept factorization of a nearby matrix of the same size (e.g.
        the last Newton step's tangent for the tangent at the solution):
        x += M^-1 (b - A x) until a step no longer halves the residual
        (round-off level) with the residual below tol |b|; a new
        factorization if there is none or the refinement stalls above it
        or needs more than maxiter steps (a farther matrix, e.g. that of
        the previous parameters of a run differentiated again: ~10 steps
        at a contraction ~0.1 at every time step of the run, where one
        factorization makes the next solves direct). Returns x.
        """
        A = _csr(A)
        p = self._pattern
        if self._factor is None or p is None or \
                p[1].size != A.shape[0] + 1:
            return self(A, b, transpose)
        shape = np.shape(b)
        B = np.asfortranarray(np.asarray(b, dtype=float).reshape(
            shape[0], -1))
        A, M, mtype = self._prepare(A)
        if p[0] == mtype and _equal_array(p[1], M.indptr) and \
                _equal_array(p[2], M.indices) and \
                _equal_array(self._factor, M.data):
            # the factorized matrix (a linear problem at a constant step):
            # a direct solve, no refinement
            return self._solve(M, B, mtype, transpose, 33).reshape(shape)
        X, ok = self._refine(A.T.tocsr() if transpose else A, B,
                             transpose, tol, maxiter)
        if ok:
            return X.reshape(shape)
        return self(A, b, transpose)        # too far: factorize A

    def _refine(self, At, B, transpose, tol, maxiter):
        """(X, ok): X solving At X = B (columns, At the matrix as
        applied) by refinement with the kept factorization; ok: the
        residual below tol |B|."""
        import scipy.sparse as sp
        p = self._pattern
        M = sp.csr_matrix((self._factor, p[2], p[1]), shape=At.shape)

        def apply(R):                       # M^-1 R (or M^-T R)
            return self._solve(M, np.asfortranarray(R), p[0], transpose,
                               33)
        eq = getattr(self, "_eq", None)
        w = None if eq is None else eq[1]  # (the rows of S A S)
        return _refined(apply, At, B, tol, maxiter, w)

    @_serialized
    def free(self):
        """
        Release the memory of PARDISO.

        The next call analyses and factorizes the matrix again.
        """
        self._factor = None
        if self._pattern is not None:
            self._s.free_memory(everything=True)
            self._pattern = None

    def __del__(self):
        try:        # (no other user: unlocked, GC may run in any thread)
            Pardiso.free.__wrapped__(self)
        except Exception:
            pass


def _rigid_modes(coors, k):
    """
    Zero-energy modes (ndof, m) of k values per node at 'coors'
    (nnode, ndime), dofs node-major: k translations (constants) plus, for
    k == ndime in 2D/3D, the infinitesimal rotations about the centroid
    (1 in 2D, 3 in 3D).
    """
    x = np.asarray(coors, dtype=float)
    nnode, ndime = x.shape
    modes = [np.eye(k)[None].repeat(nnode, 0)]         # (nnode, k, k)
    if k == ndime and ndime in (2, 3):
        x = x - x.mean(0)
        planes = [(0, 1)] if ndime == 2 else [(0, 1), (1, 2), (2, 0)]
        rot = np.zeros((nnode, k, len(planes)))
        for m, (i, j) in enumerate(planes):            # rotation in i-j
            rot[:, i, m] = -x[:, j]
            rot[:, j, m] = x[:, i]
        modes.append(rot)
    return np.concatenate(modes, axis=2).reshape(nnode * k, -1)


def _masked(A, free, k):
    """
    BSR matrix (k x k blocks) of A over all dofs with the dofs not 'free'
    replaced by identity rows and columns; blocks coupling a node with
    no free dof to another node are dropped. A is a sparse matrix or a
    block Matrix (masked on its device, then copied to the host).
    """
    import scipy.sparse as sp
    ptr, cols, data = _mask_blocks(A, free, k)
    return sp.bsr_matrix((np.asarray(data), cols, ptr),
                         shape=(free.size, free.size))


def _mask_blocks(A, free, k):
    """
    _masked as block CSR (ptr, cols, data): host index arrays, the
    blocks (nnz, k, k) on the device of a block Matrix A (NumPy for a
    sparse matrix).
    """
    import scipy.sparse as sp
    if hasattr(A, "pattern"):
        p = A.pattern
        data, xp, rows, cols = A.data, jnp, p.rows, p.indices
    else:
        A = sp.bsr_matrix(A, blocksize=(k, k))
        A.sort_indices()
        data, xp, cols = A.data, np, A.indices
        rows = np.repeat(np.arange(A.shape[0] // k),
                         np.diff(A.indptr))
    nb = A.shape[0] // k
    ok = free.reshape(nb, k)
    on = rows == cols
    live = ok.any(1)
    keep = on | (live[rows] & live[cols])
    if not keep.all():
        keep = np.flatnonzero(keep)
        data, rows, cols, on = data[keep], rows[keep], cols[keep], on[keep]
    m = xp.asarray(ok, data.dtype)
    r, c = xp.asarray(rows), xp.asarray(cols)
    eye = xp.eye(k, dtype=data.dtype)
    data = (data * m[r, :, None] * m[c, None, :]   # identity on the fixed
            + xp.asarray(on, data.dtype)[:, None, None]
            * (1 - m)[r, :, None] * eye)
    lack = ~ok.all(1)                           # fixed, no diagonal block
    lack[rows[on]] = False
    if lack.any():
        add = np.flatnonzero(lack)
        rows, cols = np.r_[rows, add], np.r_[cols, add]
        data = xp.concatenate([data, (1 - m[add, :, None]) * eye])
        order = np.lexsort((cols, rows))
        rows, cols, data = rows[order], cols[order], data[order]
    ptr = np.searchsorted(rows, np.arange(nb + 1)).astype(np.int64)
    return ptr, cols.astype(np.int32), data


class AMG:
    """
    Algebraic multigrid of pyamg, preconditioning CG or GMRES, on the CPU.

    AMG is an iterative solver for large problems. Its memory and time grow
    about linearly with the size of the problem. Smoothed aggregation
    preconditions CG for symmetric matrices and GMRES for others. The solver is
    given to :func:`solve`, :func:`newton` or an analysis as their ``solver``,
    to set its options. The name ``solver="amg"`` stands for ``AMG()``. The
    solver needs pyamg (``pip install "fempy[amg]"``).

    Parameters
    ----------
    nullspace : "auto" or array_like, default "auto"
        Near-nullspace modes, an array ``(ndof, m)`` over all the degrees of
        freedom. With "auto", they are built from the domain of the right-hand
        side (see Notes).
    tol : float, default 1e-10
        Residual at which the iterations stop, relative to the right-hand side.
    maxiter : int, default 500
        Largest number of iterations.
    symmetric : bool, optional
        Whether CG (True) or GMRES (False) is used. By default, the symmetry is
        detected.
    **options
        Options of ``pyamg.smoothed_aggregation_solver``.

    Attributes
    ----------
    nullspace : str or array
        As given.
    tol : float
        As given.
    maxiter : int
        As given.
    symmetric : bool or None
        As given.
    options : dict
        As given.
    iterations : int or None
        Number of the iterations of the last solve, the largest over its
        right-hand sides.
    setup : pyamg.multilevel.MultilevelSolver or None
        Hierarchy of the last solve.

    Raises
    ------
    ImportError
        If pyamg is not installed.

    Warns
    -----
    RuntimeWarning
        When a solve reaches ``maxiter`` iterations.

    See Also
    --------
    CG : Krylov iterations in JAX, also preconditioned by multigrid.

    Notes
    -----
    The hierarchy is set up again for each matrix. Under differentiation, the
    tangent solves with a symmetric matrix use the hierarchy of its solve.

    The near-nullspace of the operator consists of the modes of zero energy of
    the problem without supports. Smoothed aggregation needs it to interpolate.
    By default, it is a constant for each component. For a vector field with as
    many components as the space has dimensions, that is, for displacements,
    the rigid rotations are added. A right-hand side given as a flat array,
    without a domain, has the constants only. Wrong extra modes cost only time
    of the setup, while missing ones cost iterations.

    Examples
    --------
    Steady heat conduction in a square between T = 0 and T = 1 on its left and
    right sides is solved. The temperature is ``T = x``:

    >>> import numpy as np
    >>> from fempy import Heat, shapes
    >>> from fempy import materials as M
    >>> from fempy.solvers import AMG, dofs, solve
    >>> d = shapes.rectangle(1.0, 1.0, nx=16, ny=16)
    >>> heat = Heat(d, M.Fourier(1.0))
    >>> T = heat.zero()
    >>> r, K = heat.system(T, heat.initial_state(), 0.0)
    >>> left, right = dofs(T, "left"), dofs(T, "right")
    >>> dT = solve(K, r, np.r_[left, right],
    ...            np.r_[0.0 * left, 1.0 + 0.0 * right], solver=AMG())
    >>> bool(abs(dT[:] - d.x[:, 0]).max() < 1e-8)
    True
    """

    def __init__(self, nullspace="auto", tol=1e-10, maxiter=500,
                 symmetric=None, **options):
        if not _have_pyamg():
            raise ImportError("AMG needs pyamg (pip install pyamg)")
        self.nullspace = nullspace
        self.tol = tol
        self.maxiter = maxiter
        self.symmetric = symmetric
        self.options = options
        self.iterations = None
        self.setup = None
        self._sym = None

    @_serialized
    def _solve(self, A, b, free, k, coors):
        """
        Solve A x = b on the dofs 'free' (x = 0 elsewhere) with A a CSR
        matrix over all dofs; the others become identity rows, which
        keeps the k x k node blocks.
        """
        import pyamg
        A = _masked(A, free, k)
        b = np.asarray(b, dtype=float)
        rhs = b.reshape(b.shape[0], -1) * free[:, None]
        B = _nullspace(self.nullspace, A.shape[0], k, coors)
        sym = self.symmetric
        if sym is None:
            sym = _is_symmetric(A)
        if k == 1:
            A = A.tocsr()
        opts = dict(symmetry="symmetric" if sym else "nonsymmetric")
        opts.update(self.options)
        self.setup = pyamg.smoothed_aggregation_solver(A, B=B, **opts)
        self._sym = sym
        return self._iterate(rhs, free, b.shape[1:])

    def _iterate(self, rhs, free, tail=()):
        """The solutions (on 'free') for the columns rhs (n, m) with the
        hierarchy 'setup'."""
        ml, sym = self.setup, self._sym
        maxiter = min(self.maxiter, rhs.shape[0])
        xs, self.iterations = [], 0
        for col in rhs.T:               # one hierarchy for all of them
            res = []
            xs.append(ml.solve(col, tol=self.tol, maxiter=maxiter,
                               accel="cg" if sym else "gmres",
                               residuals=res))
            its = len(res) - 1
            self.iterations = max(self.iterations, its)
            if its >= maxiter:
                warnings.warn(f"AMG: no convergence in {maxiter} "
                              f"iterations (relative residual "
                              f"{res[-1] / max(res[0], 1e-300):.1e})",
                              RuntimeWarning, stacklevel=3)
        x = np.stack(xs, 1)[free]
        return x.reshape((-1,) + tuple(tail))

    @_serialized
    def _again(self, rhs, free, transpose):
        """The reduced solve (see _HostLinear.reduced) with the kept
        hierarchy (of K: also K^T if symmetric), else None."""
        if self.setup is None or (transpose and not self._sym):
            return None
        X = np.zeros(rhs.shape)
        X[free] = self._iterate(rhs * free[:, None], free, rhs.shape[1:])
        return X

    @_serialized
    def free(self):
        """Drop the hierarchy of the last solve."""
        self.setup = None


def _dot(a, b):
    """Column-wise dot products of (n, m) blocks, (m,)."""
    return jnp.sum(a * b, axis=0)


def _div(a, b, active):
    """a / b where 'active' and b != 0, else 0 (frozen columns)."""
    ok = active & (b != 0)
    return jnp.where(ok, a / jnp.where(ok, b, 1), 0)


def _pcg(A, M, b, tol, maxiter):
    """
    Preconditioned CG for the columns of b (n, m) at once, all on the
    device; (x, iterations per column). A converged column is frozen.
    """
    stop = tol * jnp.linalg.norm(b, axis=0)

    def body(st):
        x, r, p, rz, i, its = st
        active = jnp.linalg.norm(r, axis=0) > stop
        Ap = A(p)
        a = _div(rz, _dot(p, Ap), active)
        x, r = x + a * p, r - a * Ap
        z = M(r)
        rz2 = _dot(r, z)
        p = jnp.where(active, z + _div(rz2, rz, active) * p, p)
        return (x, r, p, jnp.where(active, rz2, rz), i + 1,
                its + active)

    def cond(st):
        return jnp.any(jnp.linalg.norm(st[1], axis=0) > stop) & \
            (st[4] < maxiter)

    z = M(b)
    its = jnp.zeros(b.shape[1], jnp.int32)
    x, _, _, _, _, its = jax.lax.while_loop(
        cond, body, (jnp.zeros_like(b), b, z, _dot(b, z), 0, its))
    return x, its


def _bicgstab(A, M, b, tol, maxiter):
    """
    Right-preconditioned BiCGSTAB (as in pyamg) for the columns of b
    (n, m); (x, iterations per column).
    """
    stop = tol * jnp.linalg.norm(b, axis=0)

    def body(st):
        x, r, p, rho, i, its = st
        active = jnp.linalg.norm(r, axis=0) > stop
        Mp = M(p)
        AMp = A(Mp)
        alpha = _div(rho, _dot(b, AMp), active)    # shadow residual r* = b
        s = r - alpha * AMp
        Ms = M(s)
        AMs = A(Ms)
        omega = _div(_dot(AMs, s), _dot(AMs, AMs), active)
        x = x + alpha * Mp + omega * Ms
        r = jnp.where(active, s - omega * AMs, r)
        rho2 = _dot(b, r)
        beta = _div(rho2, rho, active) * _div(alpha, omega, active)
        p = jnp.where(active, r + beta * (p - omega * AMp), p)
        return (x, r, p, jnp.where(active, rho2, rho), i + 1,
                its + active)

    def cond(st):
        return jnp.any(jnp.linalg.norm(st[1], axis=0) > stop) & \
            (st[4] < maxiter)

    its = jnp.zeros(b.shape[1], jnp.int32)
    x, _, _, _, _, its = jax.lax.while_loop(
        cond, body, (jnp.zeros_like(b), b, b, _dot(b, b), 0, its))
    return x, its


_PASSES = 4         # Krylov passes at most: the first and corrections


def _checked(method):
    """
    'method' (_pcg, _bicgstab) checked by the true residual b - A x:
    the loop's recursive residual drifts from it when the preconditioner
    is not bitwise the same in its two uses (the float32 AMG V-cycle as
    XLA fuses it: BiCGSTAB stopped at ~1e-7 of b), so a column above the
    tolerance is solved again for its correction from x; at most
    _PASSES passes and maxiter iterations in all.
    """
    def solve(A, M, b, tol, maxiter):
        stop = tol * jnp.linalg.norm(b, axis=0)

        def cond(st):
            _, r, its, k = st
            return jnp.any(jnp.linalg.norm(r, axis=0) > stop) & \
                (k < _PASSES) & (jnp.max(its) < maxiter)

        def body(st):
            x, r, its, k = st
            nr = jnp.linalg.norm(r, axis=0)
            on = nr > stop          # (else tol 1: the column frozen)
            dx, n = method(A, M, r, _div(stop, nr, on) + (1.0 - on),
                           maxiter - jnp.max(its))
            x = x + dx
            return x, b - A(x), its + n, k + 1

        its = jnp.zeros(b.shape[1], jnp.int32)
        x, _, its, _ = jax.lax.while_loop(
            cond, body, (jnp.zeros_like(b), b, its, 0))
        return x, its
    return solve


def _tie_maps(tie, k):
    """(Tf, Tt): x = T x_red and T^T y for 'tie' = (rep, A), on flat
    vectors (n,) or blocks (n, m)."""
    rep, Am = tie
    nnode = rep.shape[0]

    def Tf(x):
        X = x.reshape((-1, k) + x.shape[1:])[rep]
        return einsum("nij,nj...->ni...", Am, X,
                      barrier=True).reshape(x.shape)

    def Tt(y):
        Y = einsum("nji,nj...->ni...", Am, y.reshape((-1, k) + y.shape[1:]),
                   barrier=True)
        return jax.ops.segment_sum(Y, rep, nnode).reshape(y.shape)
    return Tf, Tt


def _operator(K, free, tie, repeated=False):
    """
    (A, Di): the product with K on the dofs 'free' (float mask (n,), identity
    rows elsewhere; with 'tie' = (rep, A) T^T K T) and its inverse
    diagonal blocks (nnode, k, k), in the dtype of K. 'repeated' (a
    Krylov loop): by the blocks copied slot-major once (Matrix._slots),
    faster for many products.
    """
    k = K.k
    if repeated:
        B, C = K._slots()

        def mul(x):
            return _slot_product(B, C, x)
    else:
        def mul(x):
            return K @ x
    m = free.reshape(-1, k)
    eye = jnp.eye(k, dtype=K.dtype)
    if tie is None:
        def Tf(x):
            return x

        Tt = Tf
    else:
        rep, Am = tie
        Am = Am.astype(K.dtype)
        nnode = rep.shape[0]
        Tf, Tt = _tie_maps((rep, Am), k)

    def A(x):                           # x (n,) or (n, m)
        f = free.reshape(free.shape + (1,) * (x.ndim - 1))
        return f * Tt(mul(Tf(f * x))) + (1 - f) * x
    D = K.diagonal()
    if tie is not None:
        D = jax.ops.segment_sum(
            einsum("nki,nkl,nlj->nij", Am, D, Am), rep, nnode)
    D = D * m[:, :, None] * m[:, None, :] + eye * (1 - m)[:, :, None]
    return A, _linalg.inv(D)            # (k <= 3: closed form)


def _bmul(Di, x):
    """Block-diagonal product: Di (n, k, k) times x (n*k,) or (n*k, m); on
    a GPU a single column as a vector, by broadcast products (as in
    fempy.assembly._slot_product)."""
    k = Di.shape[-1]
    if jax.default_backend() != "cpu" and x.ndim == 2 and x.shape[1] == 1:
        X = jax.lax.optimization_barrier(x.reshape(-1, k))
        return jnp.sum(Di * X[:, None, :], axis=-1).reshape(x.shape)
    X = x.reshape((-1, k) + x.shape[1:])
    return einsum("nij,nj...->ni...", Di, X, barrier=True).reshape(x.shape)


def _ell_mv(E, x):
    """
    Product of a block ELL matrix E = (V (n, w, r, c), C (n, w)) with x
    (N*c,) or (N*c, m).
    """
    V, C = E
    c = V.shape[-1]
    X = x.reshape((-1, c) + x.shape[1:])[C]
    return einsum("nwij,nwj...->ni...", V, X).reshape((-1,) + x.shape[1:])


def _block_ell(M, bs, dtype):
    """Block ELL (rows padded with zero blocks) of a scipy matrix."""
    import scipy.sparse as sp
    M = sp.bsr_matrix(M, blocksize=bs)
    M.sort_indices()
    nb = M.shape[0] // bs[0]
    cnt = np.diff(M.indptr)
    w = max(int(cnt.max(initial=0)), 1)
    rows = np.repeat(np.arange(nb), cnt)
    pos = np.arange(M.indices.size) - M.indptr[rows]
    V = np.zeros((nb, w) + tuple(bs))
    C = np.zeros((nb, w), np.int32)
    V[rows, pos] = M.data
    C[rows, pos] = M.indices
    return jnp.asarray(V, dtype), jnp.asarray(C)


def _block_diag_inv(M, k):
    """Inverse diagonal k x k blocks of a scipy matrix, (n, k, k)."""
    import scipy.sparse as sp
    M = sp.bsr_matrix(M, blocksize=(k, k))
    M.sort_indices()
    nb = M.shape[0] // k
    rows = np.repeat(np.arange(nb), np.diff(M.indptr))
    on = M.indices == rows
    D = np.zeros((nb, k, k))
    D[rows[on]] = M.data[on]
    return np.linalg.inv(D)


_SAFE = _amg._SAFE          # margin on the largest eigenvalue estimates


def _lmax(A, Di, x, its):
    """Power-iteration estimate of the largest eigenvalue of Di A."""
    def step(x):
        y = _bmul(Di, A(x))
        return y / jnp.linalg.norm(y)
    x = jax.lax.fori_loop(0, its, lambda _, x: step(x),
                          x / jnp.linalg.norm(x))
    return jnp.linalg.norm(_bmul(Di, A(x)))


def _amg_hierarchy(A, k, B, sym, options, dtype):
    """
    Smoothed-aggregation hierarchy of the CSR matrix A (pyamg, on the
    host; CG with options the device setup, fempy._amg, does not take)
    as device arrays for _vcycle: per level the block ELL
    prolongation P and restriction R and, below the finest (whose
    operator is K itself, refreshed on every solve), the operator A, its
    inverse diagonal blocks Di and the largest eigenvalue of Di A; the
    dense inverse of the coarsest operator (in double precision).
    """
    import pyamg
    import scipy.sparse as sp
    A = sp.bsr_matrix(A, blocksize=(k, k)) if k > 1 else sp.csr_matrix(A)
    opts = dict(symmetry="symmetric" if sym else "nonsymmetric")
    opts.update(options)
    ml = pyamg.smoothed_aggregation_solver(A, B=B, **opts)
    m = B.shape[1]
    levels = []
    for i, L in enumerate(ml.levels[:-1]):
        ki = k if i == 0 else m
        lev = dict(P=_block_ell(L.P, (ki, m), dtype),
                   R=_block_ell(L.R, (m, ki), dtype))
        if i > 0:
            Ai = sp.csr_matrix(L.A)
            Di = _block_diag_inv(Ai, ki)
            x = np.random.default_rng(0).random(Ai.shape[0])
            for _ in range(30):                 # power iteration
                y = np.einsum("nij,nj->ni", Di,
                              (Ai @ x).reshape(-1, ki)).reshape(-1)
                lam = np.linalg.norm(y) / np.linalg.norm(x)
                x = y
            lev.update(A=_block_ell(Ai, (ki, ki), dtype),
                       Di=jnp.asarray(Di, dtype),
                       lmax=jnp.asarray(_SAFE * float(lam), dtype))
        levels.append(lev)
    Ac = sp.csr_matrix(ml.levels[-1].A).toarray()
    return dict(levels=levels, coarse=jnp.asarray(np.linalg.pinv(Ac)))


def _chebyshev(A, Di, lmax, x, b, degree=2):
    """
    Chebyshev smoothing of A x = b preconditioned by Di, targeting the
    upper part [lmax / 30, lmax] of the spectrum of Di A.
    """
    lmin = lmax / 30
    theta, delta = (lmax + lmin) / 2, (lmax - lmin) / 2
    sigma = theta / delta
    rho = 1 / sigma
    d = _bmul(Di, b - A(x)) / theta
    for _ in range(degree):
        x = x + d
        rho2 = 1 / (2 * sigma - rho)
        d = rho2 * rho * d + 2 * rho2 / delta * _bmul(Di, b - A(x))
        rho = rho2
    return x + d


def _vcycle(H, ops, b):
    """V-cycle of _amg_hierarchy H; ops: (A, Di, lmax) of the levels."""
    levels = H["levels"]

    def cycle(i, b):
        if i == len(levels):
            c = H["coarse"]
            return (c @ b.astype(c.dtype)).astype(b.dtype)
        A, Di, lmax = ops[i]
        x = _chebyshev(A, Di, lmax, jnp.zeros_like(b), b)
        rc = _ell_mv(levels[i]["R"], b - A(x))
        x = x + _ell_mv(levels[i]["P"], cycle(i + 1, rc))
        return _chebyshev(A, Di, lmax, x, b)
    return cycle(0, b)


@functools.partial(jax.jit, static_argnames=("maxiter", "symmetric"))
def _krylov(K, b, free, tol, maxiter, symmetric, tie=None, H=None):
    """
    Solve K x = b on the dofs 'free' (float mask; x = 0 elsewhere) for
    b (n,) or the columns of b (n, m) at once; (x, iterations per
    column). Preconditioner: block Jacobi, or with H
    (_amg_hierarchy) an AMG V-cycle in single precision whose finest
    level is the current K. With 'tie' = (rep, A) (constraints._Reduction)
    the system is T^T K T, x = T x_red. Converged by the true residual
    (_checked). Differentiable (lax.custom_linear_solve): the adjoint
    is a solve with K^T (the same preconditioner for symmetric K, else
    block Jacobi).
    """
    shape = b.shape
    b = b.reshape(shape[0], -1)
    if tie is not None:
        Tf, Tt = _tie_maps(tie, K.k)
    A, Di = _operator(K, free, tie, repeated=True)
    if H is None:
        def M(x):
            return _bmul(Di, x)
    else:
        lo = jnp.float32
        A0, _ = _operator(Matrix(K.data.astype(lo), K.pattern),
                          free.astype(lo), tie, repeated=True)
        Di0 = Di.astype(lo)
        ops = [(A0, Di0, None)]
        if H["levels"]:
            x0 = jax.random.uniform(jax.random.key(0), shape[:1], lo)
            ops[0] = (A0, Di0, _SAFE * _lmax(A0, Di0, x0, 20))
        ops += [(functools.partial(_ell_mv, lev["A"]), lev["Di"],
                 lev["lmax"]) for lev in H["levels"][1:]]

        def M(x):
            return _vcycle(H, ops, x.astype(lo)).astype(x.dtype)
    method = _checked(_pcg if symmetric else _bicgstab)

    def solve(_, rhs):
        return method(A, M, rhs, tol, maxiter)

    def transpose_solve(_, rhs):
        At, Dt = _operator(K.T, free, tie, repeated=True)
        return method(At, lambda x: _bmul(Dt, x), rhs, tol, maxiter)

    rhs = free[:, None] * (b if tie is None else Tt(b))
    x, its = jax.lax.custom_linear_solve(
        A, rhs, solve, None if symmetric else transpose_solve,
        symmetric=symmetric, has_aux=True)
    return (x if tie is None else Tf(x)).reshape(shape), its


def _have_pyamg():
    from importlib.util import find_spec
    return find_spec("pyamg") is not None


def _concrete(x):
    """x as a NumPy array: its value without derivatives (eagerly), or
    None if traced (inside jax.jit)."""
    if x is None:
        return None
    if _traced(x):
        x = jax.lax.stop_gradient(x)
        if _traced(x):
            return None
    return np.asarray(x)


def _nullspace(spec, n, k, coors):
    """Near-nullspace modes (n, m): 'auto' (rigid modes; the coordinates
    without derivatives, translations only if traced) or given."""
    if isinstance(spec, str) and spec == "auto":
        coors = _concrete(coors)
        if coors is None:               # no geometry: translations only
            coors = np.zeros((n // k, 1))
        return _rigid_modes(coors, k)
    return np.asarray(spec, dtype=float).reshape(n, -1)


class CG:
    """
    Conjugate gradients in JAX, on the device of JAX.

    CG is a preconditioned Krylov solver. It uses CG for symmetric matrices and
    BiCGSTAB for others. The matrix, the right-hand side and the solution stay
    on the device, such as the GPU. The solver is given to :func:`solve`,
    :func:`newton` or an analysis as their ``solver``, to set its options. The
    name ``solver="cg"`` stands for ``CG()``, and ``solver="cg-amg"`` for
    ``CG(precond="amg")``.

    Parameters
    ----------
    tol : float, default 1e-10
        Residual at which the iterations stop, relative to the right-hand side.
    maxiter : int, optional
        Largest number of iterations. By default, it is the number of the
        degrees of freedom, and at most 500 with ``precond="amg"``.
    symmetric : bool, optional
        Whether CG (True) or BiCGSTAB (False) is used. By default, the symmetry
        is detected. This needs a concrete matrix, so inside :func:`jax.jit` or
        :func:`jax.grad` it is to be given.
    precond : {"jacobi", "amg"}, default "jacobi"
        Preconditioner, one of the following (see Notes):

        - "jacobi": block Jacobi, that is, the inverses of the diagonal blocks
          of the nodes.
        - "amg": a V-cycle of algebraic multigrid. It needs pyamg (``pip
          install "fempy[amg]"``).
    nullspace : "auto" or array_like, default "auto"
        Near-nullspace modes of the multigrid, as of :class:`AMG`.
    rebuild : float, default 2.0
        Threshold at which the multigrid hierarchy is set up again (see Notes).
    **options
        Options of the multigrid, as of ``pyamg.smoothed_aggregation_solver``
        (see Notes).

    Attributes
    ----------
    tol : float
        As given.
    maxiter : int or None
        As given.
    symmetric : bool or None
        As given.
    precond : str
        As given.
    nullspace : str or array
        As given.
    rebuild : float
        As given.
    options : dict
        Options of the multigrid. By default, ``improve_candidates=None``.
    iterations : int or None
        Number of the iterations of the last solve outside the transformations
        of JAX, the largest over its right-hand sides.
    setups : int
        Number of the multigrid setups done.

    Raises
    ------
    ValueError
        If ``precond`` is not known.
    ImportError
        If ``precond="amg"`` and pyamg is not installed.

    Warns
    -----
    RuntimeWarning
        When a solve reaches ``maxiter`` iterations.

    See Also
    --------
    AMG : Algebraic multigrid of pyamg, on the CPU.

    Notes
    -----
    Block Jacobi is cheap, but the iterations grow with the mesh and with
    ill-conditioning, such as that of slender or nearly incompressible bodies.
    With multigrid, their number is about constant, but its setup costs about
    as much as a few solves with block Jacobi. Multigrid thus pays off over
    Newton iterations, where the hierarchy is kept, over several solves or for
    slender bodies.

    The hierarchy is smoothed aggregation, set up on the device in single
    precision. pyamg only aggregates the nodes, and numba, if installed, speeds
    this part up on the host. The cycle runs on the device with Chebyshev
    smoothing. The device setup takes the options ``max_coarse``,
    ``max_levels`` and ``smooth=("jacobi", {"omega": omega})``. Other options
    use pyamg's own setup, on the host.

    The hierarchy is kept while the sparsity pattern, the free degrees of
    freedom and the ties stay the same. Only its finest level follows the
    matrix, for example over Newton iterations. The hierarchy is set up again
    for the next solve in two cases: when the iterations per decade of the
    residual exceed ``rebuild`` times those right after its setup, or when a
    solve fails. Inside :func:`jax.jit` or :func:`jax.grad`, it is set up from
    the traced matrix and not kept, unless a kept one fits.

    The solution is differentiable. The adjoint solve with ``K^T`` uses the
    same preconditioner for a symmetric matrix, and block Jacobi otherwise.

    Examples
    --------
    The square of the example of :class:`AMG`, between T = 0 and T = 1, is
    solved again. The temperature is ``T = x``:

    >>> import numpy as np
    >>> from fempy import Heat, shapes
    >>> from fempy import materials as M
    >>> from fempy.solvers import CG, dofs, solve
    >>> d = shapes.rectangle(1.0, 1.0, nx=16, ny=16)
    >>> heat = Heat(d, M.Fourier(1.0))
    >>> T = heat.zero()
    >>> r, K = heat.system(T, heat.initial_state(), 0.0)
    >>> left, right = dofs(T, "left"), dofs(T, "right")
    >>> dT = solve(K, r, np.r_[left, right],
    ...            np.r_[0.0 * left, 1.0 + 0.0 * right], solver=CG())
    >>> bool(abs(dT[:] - d.x[:, 0]).max() < 1e-8)
    True
    """

    def __init__(self, tol=1e-10, maxiter=None, symmetric=None,
                 precond="jacobi", nullspace="auto", rebuild=2.0,
                 **options):
        if precond not in ("amg", "jacobi"):
            raise ValueError(f"unknown precond {precond!r}: use 'jacobi' "
                             "or 'amg'")
        if precond == "amg" and not _have_pyamg():
            raise ImportError("CG(precond='amg') needs pyamg "
                              "(pip install pyamg)")
        self.tol = tol
        self.maxiter = maxiter
        self.symmetric = symmetric
        self.precond = precond
        self.nullspace = nullspace
        self.rebuild = rebuild
        # the smoothing of the candidates (Gauss-Seidel) costs ~1/3 of
        # the setup and does not cut the iterations here
        self.options = dict(improve_candidates=None) | options
        self.iterations = None
        self.setups = 0
        self.free()

    def _hierarchy(self, K, free, tie, coors, sym):
        """The AMG hierarchy for K (kept or set up), or None: Jacobi."""
        if self.precond == "jacobi":
            return None
        key = (K.pattern, K.k, free.tobytes(), tie)
        if self._H is not None and self._same(self._key, key):
            return self._H              # (a change of symmetry alone keeps it)
        opts = _amg.options(self.options)
        if isinstance(K.data, jax.core.Tracer):
            # jax.jit / jax.grad: set up on the device from the traced K
            # (a preconditioner: no gradient through it), not kept
            if opts is None or tie is not None:
                raise ValueError("CG: this AMG setup needs a concrete K "
                                 "(pyamg options or ties: solve once "
                                 "outside jax.jit / jax.grad, or "
                                 "precond='jacobi')")
            ptr, cols, data = _mask_blocks(K, free, K.k)
            return _amg.numerics(self._plan_of(ptr, cols, K, key, coors,
                                               sym, opts),
                                 jax.lax.stop_gradient(data), jnp.float32)
        A = K
        if tie is not None:
            T = tie.T
            A = T.T @ K.to_scipy() @ T
        if opts is None:                # pyamg's own setup, on the host
            B = _nullspace(self.nullspace, K.shape[0], K.k, coors)
            self._H = _amg_hierarchy(_masked(A, free, K.k), K.k, B, sym,
                                     self.options, jnp.float32)
        else:                           # on the device, the plan kept
            ptr, cols, data = _mask_blocks(A, free, K.k)
            self._H = _amg.numerics(self._plan_of(ptr, cols, K, key, coors,
                                                  sym, opts),
                                    data, jnp.float32)
        self._key = key
        self._its0 = None
        self.setups += 1
        return self._H

    def _solve(self, K, b, free, tie=None, coors=None, H=None):
        sym = self.symmetric
        if sym is None:
            try:
                sym = bool(K.is_symmetric())
            except jax.errors.ConcretizationTypeError:
                raise ValueError("CG: pass symmetric=True/False when K is "
                                 "traced (jax.jit, jax.grad)") from None
        free = np.asarray(free, bool)
        if H is None:                   # (given: set up outside a jit)
            H = self._hierarchy(K, free, tie, coors, bool(sym))
        maxiter = self.maxiter
        if maxiter is None:             # AMG: a failure ends early
            maxiter = K.shape[0] if H is None else min(K.shape[0], 500)
        x, its = _krylov(K, b, jnp.asarray(free, K.dtype),
                         jnp.asarray(self.tol, K.dtype), int(maxiter),
                         bool(sym),
                         None if tie is None else tie.jax, H)
        try:
            self.iterations = int(jnp.max(its))     # the slowest column
        except jax.errors.ConcretizationTypeError:
            return x
        if H is not None:               # iterations per decade of residual
            rate = self.iterations / max(-np.log10(self.tol), 1.0)
            if self.iterations >= maxiter:
                self._H = None              # failed: set up again next time
            elif self._its0 is None:
                self._its0 = rate
            elif rate > self.rebuild * max(self._its0, 0.5):
                self._H = None
        if self.iterations >= maxiter:
            warnings.warn(f"CG: no convergence in {maxiter} iterations",
                          RuntimeWarning, stacklevel=3)
        return x

    def _plan_of(self, ptr, cols, K, key, coors, sym, opts):
        """The AMG plan (fempy._amg) of the masked pattern (ptr, cols),
        kept while the key of _hierarchy and the symmetry stay."""
        if self._plan is None or not self._same(self._plan[0], key) \
                or self._plan[1] != sym:
            B = _nullspace(self.nullspace, K.shape[0], K.k, coors)
            with jax.ensure_compile_time_eval():    # concrete under jit
                self._plan = (key, sym, _amg.plan(ptr, cols, B, sym,
                                                  **opts))
        return self._plan[2]

    @staticmethod
    def _same(old, key):
        """The same pattern, free dofs and ties (keys of _hierarchy)."""
        return old is not None and old[0] is key[0] and \
            old[1:3] == key[1:3] and old[3] is key[3]

    def free(self):
        """
        Drop the kept multigrid hierarchy.

        The next solve with ``precond="amg"`` sets it up again.
        """
        self._H = self._key = self._its0 = self._plan = None


_PARDISO = None
_MKL_RT = None


def _mkl_rt():
    """PYPARDISO_MKL_RT set to the mkl_rt that pypardiso finds (once:
    it looks it up for each solver, an ldconfig run of ~5 ms; one the
    linker does not know: _mkl_rt_found)."""
    global _MKL_RT
    if _MKL_RT is None:
        from ctypes.util import find_library
        _MKL_RT = os.environ.get("PYPARDISO_MKL_RT") or \
            find_library("mkl_rt") or find_library("mkl_rt.1") or ""
        if _MKL_RT:
            os.environ.setdefault("PYPARDISO_MKL_RT", _MKL_RT)


def _mkl_rt_found(solver):
    """
    PYPARDISO_MKL_RT set to the mkl_rt that pypardiso's solver loaded
    (once), where the linker does not know it (the mkl wheel in a venv:
    pypardiso then searches sys.prefix/lib*/** for it at each solver,
    0.15-2 s on a network file system: per point of a study, measured
    on a cluster node 0.44 s of a batched FWD run's 0.48 s a point).
    """
    global _MKL_RT
    if _MKL_RT or os.environ.get("PYPARDISO_MKL_RT"):
        return
    name = getattr(getattr(solver, "libmkl", None), "_name", None)
    if name:
        _MKL_RT = name
        os.environ["PYPARDISO_MKL_RT"] = name


def _have_pardiso():
    global _PARDISO
    if _PARDISO is None:
        try:
            Pardiso().free()
            _PARDISO = True
        except (ImportError, OSError):
            _PARDISO = False
    return _PARDISO


class SuperLU:
    """
    Direct solver SuperLU of SciPy, on the CPU.

    A solver ``f`` solves by its call, as :class:`Pardiso` does:

    - ``f(A, b)`` is the solution of ``A x = b``, with ``A`` a SciPy sparse
      matrix and ``b`` a vector ``(n,)`` or ``m`` columns ``(n, m)``. All the
      columns are solved with one factorization.
    - ``f(A, b, transpose=True)`` is the solution of ``A^T x = b``.

    The solver uses :func:`scipy.sparse.linalg.splu`, single-threaded. It is
    the default when pypardiso is not installed.

    Attributes
    ----------
    factorizations : int
        Number of the factorizations done.

    See Also
    --------
    Pardiso : Direct solver of MKL, multithreaded.

    Notes
    -----
    The solver keeps its last factorization. The same matrix again is solved
    with it. A matrix equal to it up to round-off, such as that of a time step
    that differs by an ulp, is solved by refinement with it. :meth:`free` drops
    the factorization. The matrices are scaled to a unit diagonal before the
    factorization.

    Examples
    --------
    A system of three equations and its transposed system are solved:

    >>> import numpy as np
    >>> import scipy.sparse as sp
    >>> from fempy.solvers import SuperLU
    >>> A = sp.csr_matrix([[2.0, -1.0, 0.0],
    ...                    [0.0, 2.0, -1.0],
    ...                    [0.0, 0.0, 2.0]])
    >>> f = SuperLU()
    >>> f(A, np.array([1.0, 1.0, 2.0]))
    array([1., 1., 1.])
    >>> f(A, np.array([2.0, 1.0, 1.0]), transpose=True)
    array([1., 1., 1.])
    """

    def __init__(self):
        self._lu = None
        self._A = None          # the factorized matrix (CSR)
        self.factorizations = 0

    def _same_pattern(self, A):
        F = self._A
        return F is not None and F.shape == A.shape and \
            np.array_equal(F.indptr, A.indptr) and \
            np.array_equal(F.indices, A.indices)

    def _apply(self, transpose):
        trans, sc = "T" if transpose else "N", self._sc
        return lambda R: sc[:, None] * self._lu.solve(
            sc[:, None] * np.asarray(R, dtype=float), trans)

    def _factorize(self, A):
        import scipy.sparse.linalg as spla
        As, sc = _equilibrated(A)
        self._sc = np.ones(A.shape[0]) if sc is None else sc
        self._lu = spla.splu(As.tocsc())
        self._A = A.copy()
        self.factorizations += 1

    @_serialized
    def __call__(self, A, b, transpose=False):
        import scipy.sparse as sp
        A = sp.csr_matrix(A, dtype=float)
        A.sort_indices()
        if A.shape[0] == 0:
            return np.zeros(np.shape(b))
        shape = np.shape(b)
        B = np.asarray(b, dtype=float).reshape(shape[0], -1)
        if self._same_pattern(A):
            if np.array_equal(self._A.data, A.data):
                return self._apply(transpose)(B).reshape(shape)
            if _close_eq(self._A.data, A, self._sc):
                X, ok = _refined(self._apply(transpose),
                                 A.T.tocsr() if transpose else A, B,
                                 1e-10, 10, self._sc)
                if ok:
                    return X.reshape(shape)
        self._factorize(A)
        return self._apply(transpose)(B).reshape(shape)

    @_serialized
    def _solve_kept(self, b, transpose=False):
        """As Pardiso._solve_kept: a solve with the kept factorization."""
        shape = np.shape(b)
        B = np.asarray(b, dtype=float).reshape(shape[0], -1)
        return self._apply(transpose)(B).reshape(shape)

    @_serialized
    def _near(self, A, b, transpose=False, tol=1e-10, maxiter=3):
        """As Pardiso._near: refinement with the kept factorization of a
        nearby matrix of the same size, a new one if it stalls or needs
        more than maxiter steps."""
        import scipy.sparse as sp
        A = sp.csr_matrix(A, dtype=float)
        if self._lu is None or self._A.shape != A.shape:
            return self(A, b, transpose)
        A.sort_indices()
        shape = np.shape(b)
        B = np.asarray(b, dtype=float).reshape(shape[0], -1)
        if self._same_pattern(A) and np.array_equal(self._A.data, A.data):
            return self._apply(transpose)(B).reshape(shape)  # (direct)
        X, ok = _refined(self._apply(transpose),
                         A.T.tocsr() if transpose else A, B, tol, maxiter,
                         self._sc)
        return X.reshape(shape) if ok else self(A, b, transpose)

    @_serialized
    def free(self):
        """
        Drop the factorization.

        The next call factorizes the matrix again.
        """
        self._lu = self._A = None


@functools.cache
def _cudss_threading_lib():
    """The path of cuDSS's OpenMP threading layer (its CPU reordering
    multithreaded) from the nvidia-cudss wheel; None if not found or the
    environment names one (CUDSS_THREADING_LIB, read by cuDSS). Once per
    process (a glob of the wheels' directories)."""
    import glob
    import importlib.util
    import os
    if os.environ.get("CUDSS_THREADING_LIB"):
        return None
    spec = importlib.util.find_spec("nvidia")
    for root in [] if spec is None else list(spec.submodule_search_locations
                                             or []):
        found = sorted(glob.glob(os.path.join(
            root, "cu*", "lib", "libcudss_mtlayer_gomp.so*")))
        if found:
            return found[-1]
    return None


def _cudss_thread():
    """nvmath's cuDSS wrappers keep a thread-local buffer made only in
    the thread that imported them; JAX runs the host callbacks on its own
    threads: made here for the calling thread. And a CUDA context current
    in it: JAX on the GPU makes its own current in its threads, JAX on
    the CPU none (cuDSS's calls: CUDA_ERROR_INVALID_CONTEXT); then the
    primary context of the device of the solves (nvmath's default, 0)."""
    from nvmath.sparse._internal import cudss_config_ifc, cudss_data_ifc
    for m in (cudss_config_ifc, cudss_data_ifc):
        if not hasattr(m._tls, "size_written"):
            m._tls.size_written = np.empty((1,), dtype=np.uint64)
    from cuda.bindings import driver, runtime
    ctx = driver.cuCtxGetCurrent()[1]       # (None before cuInit)
    if ctx is None or not int(ctx):
        err, = runtime.cudaSetDevice(0)
        if int(err) != 0:
            raise RuntimeError(f"CUDA cudaSetDevice: {err.name}")


class CuDSS:
    """
    Direct solver cuDSS of NVIDIA, on the GPU.

    A solver ``f`` solves by its call, as :class:`Pardiso` does:

    - ``f(A, b)`` is the solution of ``A x = b``, with ``A`` a SciPy sparse
      matrix and ``b`` a vector ``(n,)`` or ``m`` columns ``(n, m)``. All the
      columns are solved with one factorization.
    - ``f(A, b, transpose=True)`` is the solution of ``A^T x = b``.

    The matrix and the right-hand sides go from the host to the GPU, and the
    solution comes back. This takes a small part of the time of a
    factorization. The solver needs nvmath-python 1.1 or newer with cuDSS 1.x
    (``pip install "fempy[cudss-cu12]"`` or ``"fempy[cudss-cu13]"``, after the
    CUDA of JAX).

    Parameters
    ----------
    symmetric : bool, optional
        Whether the matrices are factorized as symmetric. By default, the
        symmetry is detected at each call.
    spd : bool, default False
        Whether a symmetric matrix is factorized as positive definite, by
        Cholesky, which is faster. If that fails, the matrix is factorized as
        symmetric indefinite instead.
    keep : int, default 1
        Number of the structures, that is, of the matrix types and sparsity
        patterns, whose analyses and factorizations are kept (see Notes).

    Attributes
    ----------
    symmetric : bool or None
        As given.
    spd : bool
        As given.
    keep : int
        As given.
    analyses : int
        Number of the reorderings and symbolic analyses done.
    factorizations : int
        Number of the factorizations done.
    fallbacks : int
        Number of the Cholesky factorizations that failed and were done again
        as symmetric indefinite.

    Raises
    ------
    ImportError
        If nvmath-python is not installed.
    ValueError
        If ``keep`` is less than 1.

    See Also
    --------
    Pardiso : Direct solver of MKL, on the CPU.

    Notes
    -----
    A symmetric matrix is factorized as symmetric indefinite (LDL^T with
    pivoting). This also solves the saddle points of Lagrange multipliers and
    of singular blocks bordered by constraints. The reordering and the symbolic
    analysis are done on the CPU, multithreaded. They are kept while the matrix
    type and the sparsity pattern stay the same, and the factorization is kept
    while the matrix does. The same matrix again is solved with it, and a
    matrix equal to it up to round-off by refinement with it. The analysis is a
    large part of a first solve.

    With ``keep`` above 1, several structures are kept at once. Alternating
    matrices, such as the bordered system of :func:`newton` and the matrix of
    its tangent solves, are thus each analysed once. Each kept factorization
    holds its memory on the GPU, a large part of it for a large 3D problem. The
    memory is held until one of the following:

    - :meth:`free` is called.
    - The solver is deleted.
    - The GPU runs out of memory in a new analysis or factorization. The other
      kept factorizations are then released, and the new one is tried again.

    The solver of ``solver="cudss"`` is one ``CuDSS(keep=2)``. It is kept
    across the calls of :func:`solve` and :func:`newton` and their derivatives,
    so that repeated solves of one matrix are solves only. :func:`free_shared`
    releases its memory, for example before JAX needs it. A solver given as an
    object is the caller's, and its :meth:`free` releases it.

    The matrices are scaled to a unit diagonal before the factorization. cuDSS
    has no transposed solve. The transposed solve of an unsymmetric matrix
    therefore factorizes ``A^T`` apart, once per factorization of ``A``. JAX on
    the same GPU preallocates 75 % of its memory and leaves the rest to cuDSS.
    Large factors thus need ``XLA_PYTHON_CLIENT_PREALLOCATE=false`` or a
    smaller ``XLA_PYTHON_CLIENT_MEM_FRACTION``.

    Examples
    --------
    A solver is kept over two solutions of an elastic beam, at the load and at
    twice the load. The matrix is analysed and factorized once:

    >>> from fempy import Dirichlet, Load, Mechanics, shapes
    >>> from fempy import materials as M
    >>> from fempy.solvers import CuDSS
    >>> d = shapes.rectangle(10.0, 1.0, nx=20, ny=2, etype="quad8")
    >>> m = Mechanics(d, M.Elastic(M.isotropic(200e3, 0.3)),
    ...               plane="stress", constraints=[Dirichlet("left")],
    ...               loads=[Load("right", [0.0, -1.0],
    ...                           amplitude=lambda t: t)])
    >>> f = CuDSS()                                 # doctest: +SKIP
    >>> u1 = m.solve(t=1.0, solver=f)               # doctest: +SKIP
    >>> u2 = m.solve(u1, t=2.0, solver=f)           # doctest: +SKIP
    >>> f.analyses, f.factorizations                # doctest: +SKIP
    (1, 1)
    >>> f.free()                                    # doctest: +SKIP
    """

    _STATE = ("_ds", "_key", "_data", "_T", "_Ms", "_sc", "_sym")

    def __init__(self, symmetric=None, spd=False, keep=1):
        import importlib         # (an ImportError here, without nvmath)
        importlib.import_module("nvmath.sparse.advanced")
        if int(keep) < 1:
            raise ValueError(f"CuDSS: keep >= 1, got {keep!r}")
        self.symmetric = symmetric
        self.spd = bool(spd)
        self.keep = int(keep)
        self._ds = None         # the DirectSolver
        self._key = None        # (type, indptr, indices, width) of _ds
        self._data = None       # the values of the factorized matrix
        self._T = None          # [DirectSolver, key, data] of M^T
        self._Ms = self._sc = None
        self._pool = []         # the states of other structures (_STATE)
        self._noncholesky = None    # the _CSRPlan whose Cholesky failed
        self._sym = None        # the factorized general M is symmetric
        self._layout = None     # (rows, diag) of the last M (_prepare)
        self._hint = None       # its scaled values, if found (_symmetry)
        self.analyses = 0       # reorderings / symbolic analyses done
        self.factorizations = 0
        self.fallbacks = 0      # Cholesky -> LDL^T (spd=True)

    @staticmethod
    def _options(mtype):
        import logging

        import nvmath.sparse.advanced as nva
        T, V = nva.DirectSolverMatrixType, nva.DirectSolverMatrixViewType
        typ, view = {"general": (T.GENERAL, V.FULL),
                     "symmetric": (T.SYMMETRIC, V.UPPER),
                     "spd": (T.SPD, V.UPPER)}[mtype]
        logger = logging.getLogger("fempy.cudss")
        if logger.level == logging.NOTSET:  # (nvmath's notes: quiet)
            logger.setLevel(logging.ERROR)
        return nva.DirectSolverOptions(
            sparse_system_type=typ, sparse_system_view=view,
            multithreading_lib=_cudss_threading_lib(), logger=logger)

    def _prepare(self, A):
        """(A, M, mtype): A (CSR) with sorted indices, the matrix M given
        to cuDSS (A's upper triangle when symmetric) and its type."""
        A.sort_indices()
        plan = self._plan_of(A)
        sym = self.symmetric
        self._hint = None
        if sym is None:
            sym = _symmetry(self, plan, A)
        M, sym = _upper(plan, A, sym, self._hint)
        self._layout = plan.layout(sym)
        if sym:
            mtype = "spd" if self.spd and self._noncholesky is not plan \
                else "symmetric"
        else:
            mtype = "general"
        if plan.empty:
            raise ValueError("cudss: matrix has empty rows (singular)")
        return A, M, mtype

    _plan_of = Pardiso._plan_of

    def _new(self, Ms, mtype, width):
        """A planned DirectSolver of Ms (CSR on the host) for blocks of
        'width' right-hand sides."""
        import nvmath.sparse.advanced as nva
        B = np.zeros((Ms.shape[0], width), order="F")
        ds = nva.DirectSolver(Ms, B if width > 1 else B[:, 0],
                              options=self._options(mtype))
        ds.plan()
        self.analyses += 1
        return ds

    def _factorize(self, M, mtype, width):
        """Factorize M (equilibrated) on the GPU, the analysis kept for
        the same type and pattern. Returns the type used (Cholesky that
        failed: LDL^T)."""
        Ms, sc = _equilibrated(M, self._layout, self._hint)
        key = (mtype, _kept(M.indptr), _kept(M.indices))
        if not self._holds(mtype, M):
            self._switch(mtype, M)
        self._sc = np.ones(M.shape[0]) if sc is None else sc
        if self._ds is not None:
            self._ds.reset_operands(a=Ms)
            width = self._key[3]
        else:
            self._ds = self._retried(lambda: self._new(Ms, mtype, width))
        self._key = key + (width,)
        self._retried(self._ds.factorize)
        self.factorizations += 1
        self._data = _kept(M.data)
        self._Ms, self._sym = Ms, None
        if self._T is not None:
            self._T[2] = False          # (M^T factorized again on use)
        info = int(self._ds.factorization_info.info)
        if info != 0 and mtype == "spd":    # not positive definite
            self._noncholesky = self._plan
            self.fallbacks += 1
            self._free_state(self._state())     # (not kept)
            for a in self._STATE:
                setattr(self, a, None)
            return self._factorize(M, "symmetric", width)
        if info != 0:
            raise ValueError(f"cudss: factorization failed (info {info}: "
                             f"singular matrix?)")
        return mtype

    def _holds(self, mtype, M):
        """The current DirectSolver is planned for this type and
        pattern."""
        k = self._key
        return self._ds is not None and k[0] == mtype and \
            _equal_array(k[1], M.indptr) and _equal_array(k[2], M.indices)

    def _state(self):
        return tuple(getattr(self, a) for a in self._STATE)

    def _switch(self, mtype, M):
        """Make the kept state of this type and pattern the current one
        (none: an empty one), the current one kept (the last keep - 1 of
        them, the older released)."""
        cur = self._state() if self._ds is not None else None
        for a in self._STATE:
            setattr(self, a, None)
        for i, st in enumerate(self._pool):
            k = st[1]
            if k[0] == mtype and _equal_array(k[1], M.indptr) and \
                    _equal_array(k[2], M.indices):
                for a, v in zip(self._STATE, self._pool.pop(i)):
                    setattr(self, a, v)
                break
        if cur is not None:
            self._pool.insert(0, cur)
        while len(self._pool) > self.keep - 1:
            self._free_state(self._pool.pop())

    @staticmethod
    def _free_state(st):
        ds, T = st[0], st[3]
        if ds is not None:
            ds.free()
        if T is not None:
            T[0].free()

    def _retried(self, fn):
        """fn() again after the release of the kept states (their GPU
        memory) if it fails while some are kept (out of memory)."""
        try:
            return fn()
        except Exception:
            if not self._pool:
                raise
        while self._pool:
            self._free_state(self._pool.pop())
        return fn()

    def _symmetric(self):
        """The factorized matrix (general) is symmetric (its transpose
        solved with its own factorization), once per factorization."""
        if self._sym is None:
            self._sym = bool(self._plan.symmetric(self._Ms))
        return self._sym

    def _transposed(self):
        """The DirectSolver of M^T (unsymmetric), factorized for the
        current M."""
        import scipy.sparse as sp
        Mt = sp.csr_matrix(self._Ms.T)
        Mt.sort_indices()
        t, fresh = self._T, False
        if t is None or not (np.array_equal(t[1][0], Mt.indptr)
                             and np.array_equal(t[1][1], Mt.indices)):
            if t is not None:
                t[0].free()
            t = self._T = [self._retried(lambda: self._new(
                Mt, "general", self._key[3])), (Mt.indptr, Mt.indices),
                False]
            fresh = True                # (made with Mt's values)
        if not t[2]:                    # not factorized for this M
            if not fresh:
                t[0].reset_operands(a=Mt)
            self._retried(t[0].factorize)
            self.factorizations += 1
            t[2] = True
        return t[0]

    def _apply(self, transpose):
        """R -> M^-1 R (transpose: M^-T R), R (n, m), with the kept
        factorization; in blocks of the solver's width."""
        sc = self._sc
        ds = self._transposed() if transpose and \
            self._key[0] == "general" and not self._symmetric() \
            else self._ds
        w = self._key[3]

        def apply(R):
            R = sc[:, None] * np.asarray(R, dtype=float).reshape(
                R.shape[0], -1)
            X = np.empty(R.shape)
            for j in range(0, R.shape[1], w):
                C = np.zeros((R.shape[0], w), order="F")
                m = min(w, R.shape[1] - j)
                C[:, :m] = R[:, j:j + m]
                ds.reset_operands(b=C if w > 1 else C[:, 0])
                x = np.asarray(ds.solve()).reshape(R.shape[0], w)
                X[:, j:j + m] = x[:, :m]
            return sc[:, None] * X
        return apply

    def _same(self, M, mtype):
        k = self._key
        return k is not None and self._data is not None and \
            k[0] == mtype and _equal_array(k[1], M.indptr) and \
            _equal_array(k[2], M.indices)

    @_serialized
    def __call__(self, A, b, transpose=False):
        shape = np.shape(b)
        last = getattr(self, "_last", None)
        if last is not None and last[0] is A and \
                last[1] is getattr(A, "data", None) and \
                _fixed(A.data) and last[2] is self._ds and \
                last[3] is self._data:
            # the matrix of the factorization itself, read-only (a kept
            # reduced K: _solve_host): a solve only, no comparisons
            _cudss_thread()
            B = np.asarray(b, dtype=float).reshape(shape[0], -1)
            return self._apply(transpose)(B).reshape(shape)
        given = A
        A = _csr(A)
        if A.shape[0] == 0:
            return np.zeros(shape)
        _cudss_thread()
        A, M, mtype = self._prepare(A)
        B = np.asarray(b, dtype=float).reshape(shape[0], -1)
        if not self._holds(mtype, M) and self._pool:
            self._switch(mtype, M)          # (a kept one, if any)
        if self._same(M, mtype):
            if _equal_array(self._data, M.data):
                self._last = (given, getattr(given, "data", None),
                              self._ds, self._data)
                return self._apply(transpose)(B).reshape(shape)
            if _close_eq(self._data, M, self._sc, rows=self._layout[0]):
                X, ok = _refined(self._apply(transpose),
                                 A.T.tocsr() if transpose else A, B,
                                 1e-10, 10, self._sc)
                if ok:
                    return X.reshape(shape)
        self._factorize(M, mtype, B.shape[1])
        self._last = (given, getattr(given, "data", None), self._ds,
                      self._data)
        return self._apply(transpose)(B).reshape(shape)

    @_serialized
    def _solve_kept(self, b, transpose=False):
        """As Pardiso._solve_kept: a solve with the kept factorization."""
        _cudss_thread()
        shape = np.shape(b)
        B = np.asarray(b, dtype=float).reshape(shape[0], -1)
        return self._apply(transpose)(B).reshape(shape)

    @_serialized
    def _near(self, A, b, transpose=False, tol=1e-10, maxiter=3):
        """As Pardiso._near: refinement with the kept factorization of a
        nearby matrix of the same size, a new one if it stalls or needs
        more than maxiter steps."""
        A = _csr(A)
        if self._data is None or self._key[1].size != A.shape[0] + 1:
            return self(A, b, transpose)
        _cudss_thread()
        A, M, mtype = self._prepare(A)
        shape = np.shape(b)
        B = np.asarray(b, dtype=float).reshape(shape[0], -1)
        if self._same(M, self._key[0]) and \
                _equal_array(self._data, M.data):
            return self._apply(transpose)(B).reshape(shape)  # (direct)
        X, ok = _refined(self._apply(transpose),
                         A.T.tocsr() if transpose else A, B, tol, maxiter,
                         self._sc)
        return X.reshape(shape) if ok else self(A, b, transpose)

    @_serialized
    def batch(self, As, Bs, transpose=False):
        """
        Solve many matrices of one sparsity pattern together.

        The matrices are solved as uniform batches of cuDSS. They are analysed
        once, and factorized and solved together on the GPU. An example is the
        cells of a batch of :func:`~fempy.homogenization.apparent`.

        Parameters
        ----------
        As : list
            Matrices, SciPy sparse matrices of one size.
        Bs : list of arrays
            Right-hand sides, one per matrix. Each is a vector ``(n,)`` or
            columns ``(n, m)``.
        transpose : bool, default False
            Whether the transposed systems ``A_i^T x = b_i`` are solved.

        Returns
        -------
        list of array
            Solutions, of the shapes of the right-hand sides.

        Notes
        -----
        Each matrix is prepared as in a call, that is, by its type, its upper
        triangle if symmetric, and the scaling. Matrices of different types or
        patterns are solved in turn instead, and so are the transposed systems
        of unsymmetric ones. A batch holds at most 40 million entries in all.
        It is halved while the GPU runs out of memory. The factorizations are
        kept, so the same values again are solves only.

        The batches pay off most for many small matrices, such as those of 2D
        cells, which one by one would not occupy the GPU. For large 3D cells,
        which occupy it alone, the gain is smaller.

        Examples
        --------
        Two matrices, one twice the other, are solved together:

        >>> import numpy as np
        >>> import scipy.sparse as sp
        >>> from fempy.solvers import CuDSS
        >>> A = sp.csr_matrix([[2.0, -1.0, 0.0],
        ...                    [-1.0, 2.0, -1.0],
        ...                    [0.0, -1.0, 2.0]])
        >>> b = np.array([1.0, 0.0, 1.0])
        >>> f = CuDSS()                             # doctest: +SKIP
        >>> f.batch([A, 2 * A], [b, b])             # doctest: +SKIP
        [array([1., 1., 1.]), array([0.5, 0.5, 0.5])]
        """
        import scipy.sparse as sp
        As = [sp.csr_matrix(A, dtype=float) for A in As]
        shapes = [np.shape(B) for B in Bs]
        if len(As) < 2 or As[0].shape[0] == 0:
            return [self(A, B, transpose) for A, B in zip(As, Bs)]
        _cudss_thread()
        prep = [self._prepare(A) for A in As]
        M0, mtype = prep[0][1], prep[0][2]
        if (transpose and mtype == "general") or any(
                t != mtype or M.shape != M0.shape or not (
                    _equal_array(M.indptr, M0.indptr) and
                    _equal_array(M.indices, M0.indices))
                for _, M, t in prep[1:]):
            return [self(A, B, transpose) for A, B in zip(As, Bs)]
        n = M0.shape[0]
        eq = [_equilibrated(M, self._layout) for _, M, _ in prep]
        vals = np.stack([Ms.data for Ms, _ in eq])
        scs = [np.ones(n) if sc is None else sc for _, sc in eq]
        return self._uniform_solve(M0, mtype, vals, scs, Bs, shapes)

    def _uniform_solve(self, M0, mtype, vals, scs, Bs, shapes):
        n = M0.shape[0]
        cols = [np.asarray(B, dtype=float).reshape(n, -1) for B in Bs]
        m = max(c.shape[1] for c in cols)
        R = np.zeros((len(cols), n, m))
        for i, (c, sc) in enumerate(zip(cols, scs)):
            R[i, :, :c.shape[1]] = sc[:, None] * c
        try:
            X = self._uniform(M0, mtype, vals, R)
        except ValueError:              # (Cholesky failed: LDL^T)
            if mtype != "spd":
                raise
            self._free_ub()
            self.fallbacks += 1
            X = self._uniform(M0, "symmetric", vals, R)
        return [(sc[:, None] * X[i, :, :c.shape[1]]).reshape(shape)
                for i, (c, sc, shape) in enumerate(zip(cols, scs, shapes))]

    def _uniform(self, M0, mtype, vals, R):
        """X (count, n, m) of the uniform batches (see batch): chunks of
        one size, the last padded, each a kept UniformBatch."""
        count = len(vals)
        lim = min(max(1, _UBATCH_NNZ // max(M0.nnz, 1)),
                  getattr(self, "_ub_cap", None) or count)
        while True:
            nch = -(-count // lim)
            size = -(-count // nch)
            try:
                out = np.empty(R.shape)
                for c in range(nch):
                    s = slice(c * size, min((c + 1) * size, count))
                    k = s.stop - s.start
                    v, r = vals[s], R[s]
                    if k < size:            # (padded: the last one again)
                        v = np.concatenate([v, np.repeat(v[-1:], size - k,
                                                         0)])
                        r = np.concatenate([r, np.zeros((size - k,)
                                                        + r.shape[1:])])
                    ub = self._ub_for(M0, mtype, c, size)
                    if not ub.same(v):
                        ub.factorize(v)
                        self.factorizations += k
                    out[s] = ub.solve(r)[:k]
                return out
            except Exception as e:      # (the GPU's memory: smaller)
                if not isinstance(e, MemoryError) and \
                        "ALLOC" not in str(e).upper():
                    raise
                self._free_ub()
                if lim == 1:
                    raise
                lim = self._ub_cap = max(1, lim // 2)

    def _ub_for(self, M0, mtype, c, size):
        """The kept UniformBatch of chunk c (size matrices) of this
        type and pattern; those of another one freed."""
        from fempy import _cudss_batch as U
        ubs = self.__dict__.setdefault("_ubs", {})
        ub = ubs.get((c, size))
        if ub is not None and not (ub.mtype == mtype and
                                   _equal_array(ub.indptr, M0.indptr) and
                                   _equal_array(ub.indices, M0.indices)):
            self._free_ub()
            ub = None
        if ub is None:
            if any(u.mtype != mtype or not _equal_array(u.indptr,
                                                         M0.indptr)
                   for u in ubs.values()):
                self._free_ub()
            ub = ubs[(c, size)] = U.UniformBatch(
                M0.indptr, M0.indices, size, mtype, _cudss_threading_lib())
            self.analyses += 1
        return ub

    def _free_ub(self):
        for ub in self.__dict__.pop("_ubs", {}).values():
            ub.free()

    def _release(self):
        _cudss_thread()
        self._free_ub()
        self._free_state(self._state())
        while self._pool:
            self._free_state(self._pool.pop())
        for a in self._STATE:
            setattr(self, a, None)

    @_serialized
    def free(self):
        """
        Release the memory on the GPU.

        The analyses and the factorizations of all the kept structures
        are dropped: the next call analyses and factorizes again.
        """
        self._release()

    def __del__(self):
        try:        # (no other user: unlocked, GC may run in any thread)
            self._release()
        except Exception:
            pass


_CUDSS = None


def _have_cudss():
    """nvmath-python with cuDSS and a GPU."""
    global _CUDSS
    if _CUDSS is None:
        try:
            import scipy.sparse as sp
            f = CuDSS()
            x = f(sp.identity(2, format="csr") * 2.0, np.ones(2))
            f.free()
            _CUDSS = bool(np.allclose(x, 0.5))
        except Exception:
            _CUDSS = False
    return _CUDSS


# ### Singular systems
# A direct solve of a singular matrix returns finite numbers whatever the
# right-hand side, and the force scale of newton's test grows with them
# (|K| |u|), so an unsupported body passed as solved. A solve whose
# residual is larger than _SINGULAR of its right-hand side (scaled to a
# unit diagonal) did not solve its system. Measured over fempy's tests
# and examples (2026-12-17): at most 5e-8 in the solves of solve(), of
# newton's first iterations and of kept factorizations (Taylor-Hood, a
# footing in the undrained limit), 0.1 to 3.5 for bodies without
# supports, and up to 400 in newton's later iterations at the collapse of
# a mechanism: there only the error of a newton that fails tells of it
# (no warning). A linear step of newton raises ConvergenceError (marked
# .singular: no step cuts); solve() warns, and so do the kept solves of
# compiled runs, whose NaN sends the run to eager steps. Not checked: the
# solves inside bordered systems (Minimal's singular K, by design), the
# iterative solvers (their own warnings) and solves traced by JAX.
_SINGULAR = 1e-4
_SINGULAR_WARNING = (
    "a linear system was not solved: its matrix is singular, so that the "
    "solution is not reliable (the supports do not prevent a rigid-body "
    "motion, or a mechanism?)")
_SINGULAR_STEP = (
    "newton: the linear system of the step was not solved: its matrix is "
    "singular (the supports do not prevent a rigid-body motion, or a "
    "mechanism?)")
_WATCH = threading.local()
# the compiled runs of steps in progress, and whether a solve of theirs
# was singular (_defer_singular)
_DEFER = [0, False]
_PASSED = weakref.WeakKeyDictionary()   # (K: its reduction that solved)
_MODULES = None                 # (fempy's module files, JAX)


def _singular_step():
    """The ConvergenceError of a linear step of newton whose matrix is
    singular, marked (.singular) since smaller steps do not help:
    Analysis.step and CoupledAnalysis.step raise it without cuts."""
    e = ConvergenceError(_SINGULAR_STEP)
    e.singular = True
    return e


def _warn_singular():
    """The warning of a singular system, at the first frame outside
    fempy's modules and JAX (the callbacks of compiled code): the
    caller's code. Its stack level is counted here: Python 3.12 and 3.13
    skip_file_prefixes leaves only the innermost frame, not all of them."""
    global _MODULES
    if _MODULES is None:
        here = os.path.dirname(os.path.abspath(__file__))
        _MODULES = tuple(os.path.join(here, f) for f in os.listdir(here)
                         if f.endswith(".py")) + (
            os.path.dirname(os.path.abspath(jax.__file__)) + os.sep,)
    frame, level = sys._getframe(1), 2
    while frame is not None and frame.f_code.co_filename.startswith(_MODULES):
        frame, level = frame.f_back, level + 1
    warnings.warn(_SINGULAR_WARNING, RuntimeWarning, stacklevel=level)


def _defer_singular():
    """The warning of a singular solve called back from compiled code:
    while a compiled run of steps is in progress (_running), recorded
    and given by _running once the run is done, since XLA may call back
    on a thread of its own, without the caller's frames; otherwise at
    once."""
    if _DEFER[0]:
        _DEFER[1] = True
    else:
        _warn_singular()


def _running(fn, *args):
    """fn(*args), a compiled run of steps (fempy._scan), its outputs
    ready; then the warning of a singular solve that it called back, if
    any (_defer_singular), in this thread: at the caller's frame."""
    _DEFER[0] += 1
    try:
        out = fn(*args)
        try:
            jax.block_until_ready(out)
        except Exception:               # (traced: e.g. under jax.jvp)
            pass
        return out
    finally:
        _DEFER[0] -= 1
        if _DEFER[1] and not _DEFER[0]:
            _DEFER[1] = False
            _warn_singular()


def _relative_residual(A, X, B, transpose=False, sc=None):
    """The largest relative residual |S (A x - b)| / |S b| of the
    columns of B (n, m) and their solutions X (transpose: of A^T x = b),
    S the scaling of _equilibrated (unit diagonal: rows of very
    different sizes, e.g. displacements and Darcy flow in SI units,
    weigh alike; sc: its diagonal if known, see _scaling_of); 0 for zero
    columns."""
    B = np.asarray(B, dtype=float)
    if B.size == 0:
        return 0.0
    B = B.reshape(B.shape[0], -1)
    X = np.asarray(X, dtype=float).reshape(B.shape)
    A = A.tocsr()
    if sc is None:
        d = np.abs(A.diagonal())
        if not d.all():                 # (rows of no diagonal: Lagrange)
            d = np.where(d > 0, d, _row_max(A.data, A.indptr))
        sc = 1.0 / np.sqrt(np.where(d > 0, d, 1.0))
    R = sc[:, None] * ((A.T @ X if transpose else A @ X) - B)
    B = sc[:, None] * B
    nb, nr = np.linalg.norm(B, axis=0), np.linalg.norm(R, axis=0)
    ok = nb > 0
    return float((nr[ok] / nb[ok]).max()) if ok.any() else 0.0


def _singular_solve(A, X, B, transpose=False, owner=None, sc=None):
    """Whether X does not solve A X = B (see _SINGULAR). A matrix that
    has solved a nonzero right-hand side once is not checked again: a
    constant matrix solved at every step would cost another product per
    solve, a large part of a solve with its kept factorization (an
    exception missed: a singular matrix solving a balanced load first
    and an unbalanced one later). That is recorded for owner = (K,
    reduction) if given (_solve_host): the Matrix of all the dofs, the
    same object at each step for a constant stiffness while its reduced
    matrix A is built anew (with du_fixed or ties), and the free dofs
    and tie that reduced it; else for A (an attribute)."""
    if owner is None:
        if getattr(A, "_fempy_solves", False):
            return False
    elif _same_reduction(_PASSED.get(owner[0]), owner[1]):
        return False
    if _relative_residual(A, X, B, transpose, sc) > _SINGULAR:
        return True
    if np.any(np.asarray(B)):
        if owner is not None:
            _PASSED[owner[0]] = owner[1]
        else:
            try:
                A._fempy_solves = True
            except AttributeError:      # (no attributes: checked each time)
                pass
    return False


def _same_reduction(a, b):
    """Whether the reductions a and b, (free, T) (T the tie's CSR matrix
    or None), are the same: newton builds its tie anew at each step, so
    the T are compared by value."""
    if a is None:
        return False
    (fa, Ta), (fb, Tb) = a, b
    if not np.array_equal(fa, fb):
        return False
    if Ta is None or Tb is None or Ta is Tb:
        return Ta is Tb
    return Ta.shape == Tb.shape and all(
        np.array_equal(getattr(Ta, x), getattr(Tb, x))
        for x in ("indptr", "indices", "data"))


class _watch:
    """Whether one of the direct solves made inside (_host_solve,
    _host_reduced; in this thread) was of a singular matrix (.singular,
    see _singular_solve); .owner: the matrix of all the dofs and its
    reduction while _solve_host solves it."""

    def __enter__(self):
        self.singular, self.owner = False, None
        self._outer = getattr(_WATCH, "box", None)
        _WATCH.box = self
        return self

    def __exit__(self, *exc):
        _WATCH.box = self._outer


def _watched(A, X, B, transpose=False, f=None):
    """Check a solve (by the solver f, if known) for the watch of the
    thread, if any."""
    box = getattr(_WATCH, "box", None)
    if box is not None and not box.singular:
        box.singular = _singular_solve(A, X, B, transpose, box.owner,
                                       _scaling_of(f, A.shape[0]))


def _scaling_of(f, n):
    """The scaling (_equilibrated) of the last matrix that the direct
    solver f factorized, if of size n, else None: that of the matrix it
    solved, or of one equal to it up to the refinement (the residual
    weighed by it differs negligibly, see _SINGULAR)."""
    if isinstance(f, Pardiso):
        sc = getattr(f, "_eq", (None, None))[1]
    elif isinstance(f, (SuperLU, CuDSS)):
        sc = getattr(f, "_sc", None)
    else:
        return None
    return sc if sc is not None and sc.shape == (n,) else None


def _host_solve(f, A, B, transpose=False):
    """f(A, B) (transpose: the solution of A^T X = B) for the columns B
    (n, m): at once for the solvers that take several, else column by
    column (user callables)."""
    if isinstance(f, (Pardiso, SuperLU, CuDSS)):
        X = f(A, B, transpose=transpose)
    else:
        At = A.T.tocsr() if transpose else A
        X = np.column_stack([np.asarray(f(At, c)).reshape(-1)
                             for c in B.T]).reshape(B.shape)
    _watched(A, X, B, transpose, f)
    return X


def _solver_key(solver):
    """A hashable key of a solver for the caches of compiled functions (the
    derivative rule, the host solves): its name, or its type and settings
    for fempy's solver objects (an Analysis makes its own: equal settings,
    one compilation), the object itself for user callables."""
    if isinstance(solver, str):
        return solver

    def value(v):
        return v if v is None or isinstance(v, (str, bool, int, float)) \
            else ("id", id(v))
    if isinstance(solver, Pardiso):
        return ("Pardiso", value(solver.symmetric))
    if isinstance(solver, SuperLU):
        return ("SuperLU",)
    if isinstance(solver, CuDSS):
        return ("CuDSS", value(solver.symmetric), solver.spd)
    if isinstance(solver, (CG, AMG)):
        attrs = ("tol", "maxiter", "symmetric", "precond", "nullspace",
                 "rebuild")
        return (type(solver).__name__,) + tuple(
            value(getattr(solver, a, None)) for a in attrs) + tuple(
            (k, value(v)) for k, v in sorted(solver.options.items()))
    return ("id", id(solver))


def _amg_solver(solver):
    """The solver uses the coordinates (the rigid modes of AMG's
    near-nullspace): AMG or CG(precond="amg"), also by name."""
    if isinstance(solver, str):
        return solver in ("amg", "cg-amg")
    return isinstance(solver, AMG) or \
        isinstance(solver, CG) and solver.precond == "amg"


def _linear_solver(solver):
    """(callable, owned) for 'solver'; owned: a solver made here."""
    if isinstance(solver, (AMG, CG)) or callable(solver):
        return solver, False
    if solver == "auto":
        solver = "pardiso" if _have_pardiso() else "scipy"
    if solver == "pardiso":
        return Pardiso(), True
    if solver == "scipy":
        return SuperLU(), True
    if solver == "cudss":       # (one kept: its analyses, see CuDSS)
        f = _SHARED.get("cudss")
        if f is None:
            f = _SHARED["cudss"] = CuDSS(keep=2)
        return f, False
    if solver == "amg":
        return AMG(), True
    if solver == "cg":
        return CG(), True
    if solver == "cg-amg":
        return CG(precond="amg"), True
    raise ValueError(f"unknown solver {solver!r}: use 'auto', 'pardiso', "
                     "'scipy', 'cudss', 'amg', 'cg', 'cg-amg' or a "
                     "callable f(A, b) -> x")


def solve(K, r, fixed=(), du_fixed=None, solver="auto"):
    """
    Solve a linear system with prescribed values.

    The system ``K du = -r`` is solved for ``du``, with ``du`` given at the
    degrees of freedom ``fixed``. A typical system is the step of Newton's
    method from a residual ``r`` and its tangent ``K``.

    Parameters
    ----------
    K : Matrix
        Matrix of the system, such as a tangent of :meth:`Model.system
        <fempy.model.Model.system>` or of :func:`fempy.assembly.tangent`.
    r : nField, array or list
        Right-hand side, with the sign of a residual. It is one of the
        following:

        - An nField.
        - A flat array of the size of ``K``.
        - An array ``(ndof, m)`` of ``m`` right-hand sides as columns.
        - A list of nFields and flat arrays.
    fixed : array_like of int, optional
        Prescribed degrees of freedom (see :func:`dofs`). By default, none.
    du_fixed : float or array_like, optional
        Values of ``du`` at ``fixed``. By default, they are zero. They are
        given as one of the following:

        - One value for all.
        - One value per degree of freedom ``(nfixed,)``, the same for all the
          right-hand sides.
        - An array ``(nfixed, m)``, a column per right-hand side.
    solver : str or object, default "auto"
        Linear solver (see :mod:`fempy.solvers`).

    Returns
    -------
    nField, array or list
        Solution ``du``, of the kind of ``r``: an nField, a flat array, an
        array of columns or a list.

    Raises
    ------
    ValueError
        If the solver is not known, or if ``du_fixed`` does not fit ``fixed``.

    Warns
    -----
    RuntimeWarning
        If the matrix is singular and the right-hand side is not balanced, so
        that the solution is meaningless (see Notes).

    See Also
    --------
    newton : Solve nonlinear systems, with constraints.

    Notes
    -----
    Several right-hand sides are solved together. The direct solvers (PARDISO,
    SuperLU, cuDSS) factorize once, AMG is set up once, and CG runs a block
    iteration. The rows of ``K`` without entries are fixed at zero.

    The solution is differentiable with respect to ``K``, ``r`` and
    ``du_fixed`` (see :mod:`fempy.solvers`).

    A singular matrix is solved too, for example when the fixed degrees of
    freedom do not keep a body from moving as a rigid body. If the right-hand
    side is balanced, the solution is one of many. Otherwise, it is
    meaningless, and a :class:`RuntimeWarning` says so. The residual of a
    direct solve is checked, on the system scaled to a unit diagonal. A
    residual above 1e-4 of the right-hand side means a singular matrix, since
    in a valid system it is round-off. A matrix is checked until it has solved
    a nonzero right-hand side, so that the solves with its kept factorization
    cost no more. Solves traced by JAX are not checked, and the iterative
    solvers warn when they do not converge.

    Examples
    --------
    Steady heat conduction in a bar between T = 0 and T = 1 at its ends is
    solved. From ``T = 0``, the solution is the temperature itself, ``T = x``:

    >>> import numpy as np
    >>> from fempy import Heat, shapes
    >>> from fempy import materials as M
    >>> from fempy.solvers import dofs, solve
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> heat = Heat(d, M.Fourier(1.0))
    >>> T = heat.zero()
    >>> r, K = heat.system(T, heat.initial_state(), 0.0)
    >>> fixed = np.r_[dofs(T, "left"), dofs(T, "right")]
    >>> dT = solve(K, r, fixed, [0.0, 0.0, 1.0, 1.0])
    >>> print(np.round(dT["bottom"], 6))
    [0.  0.1 0.2 0.3 0.4 0.5 0.6 0.7 0.8 0.9 1. ]

    Two right-hand sides, with the right end at 1 and at 2, are solved by one
    factorization:

    >>> dT1, dT2 = solve(K, [r, r], fixed, [[0.0, 0.0], [0.0, 0.0],
    ...                                     [1.0, 2.0], [1.0, 2.0]])
    >>> print(np.round(dT2["bottom"], 6))
    [0.  0.2 0.4 0.6 0.8 1.  1.2 1.4 1.6 1.8 2. ]
    """
    with _watch() as w:
        du = _solve(K, r, fixed, du_fixed, solver)
    if w.singular:
        _warn_singular()
    return du


def _solve(K, r, fixed=(), du_fixed=None, solver="auto", tie=None):
    """solve, also with the tie of newton's constraints (eliminated: no
    du_fixed then)."""
    if tie is not None and du_fixed is not None:
        raise ValueError("du_fixed with constraints")
    f, owned = _eager_solver(solver)
    jaxside = isinstance(f, CG)
    traced = _traced(K, r, du_fixed)
    R, coors, unpack = _columns(K, r, jnp if jaxside or traced else np)
    coors = _concrete(coors)            # (the AMG near-nullspace only)
    if traced and not jaxside:      # host solver in jax.jit / jax.grad
        return unpack(_solve_traced(K, R, fixed, du_fixed,
                                    _host_linear_for(solver, K, tie,
                                                     coors)))
    try:
        if jaxside:
            return unpack(_solve_jax(K, R, fixed, du_fixed, f, tie, coors))
        return unpack(_solve_host(K, R, fixed, du_fixed, f, tie, coors))
    finally:
        if owned:
            f.free()


def _clean():
    """No JAX transformation active (plain eager code)."""
    try:
        from jax._src.core import trace_state_clean
    except ImportError:                 # (private API): assume one
        return False
    return trace_state_clean()


def _traced(*xs):
    """Any JAX tracer among the leaves of xs (jax.jit, jax.grad; none
    without a transformation active)."""
    if _clean():
        return False
    return any(isinstance(x, jax.core.Tracer)
               for x in jax.tree_util.tree_leaves(xs))


def _columns(K, r, xp):
    """
    (R (ndof, m), coors, unpack): the right-hand side(s) 'r' of solve as
    columns (xp: np or jnp), the node coordinates (AMG) and the map of
    the solution columns to the type of 'r'.
    """
    n = K.shape[0]
    many = isinstance(r, (list, tuple))
    if not many and not isinstance(r, nField) and np.ndim(r) == 2 \
            and np.shape(r)[0] == n and np.size(r) != n:
        return xp.asarray(r, dtype=float), None, lambda D: D
    items = list(r) if many else [r]
    fields = [isinstance(x, nField) for x in items]
    R = xp.stack([xp.reshape(xp.asarray(x.data if fld else x,
                                        dtype=float), -1)
                  for x, fld in zip(items, fields)], 1)
    coors = next((x.domain.coors for x, fld in zip(items, fields) if fld),
                 None)

    def unpack(D):
        out = [x._new(D[:, i].reshape(x.shape)) if fld else D[:, i]
               for i, (x, fld) in enumerate(zip(items, fields))]
        return out if many else out[0]
    return R, coors, unpack


def _fixed_values(du_fixed, xp):
    """du_fixed as (nfixed, 1) or (nfixed, m) (or a scalar)."""
    v = xp.asarray(du_fixed, dtype=float)
    return v[:, None] if v.ndim == 1 else v


def _host_free(K, fixed):
    """The free dofs of solve(): not 'fixed', with entries in K."""
    free = K.active.copy()
    free[np.asarray(fixed, dtype=np.intp)] = False
    return free


def _host_linear_batch(f, As, rhss, free, k, tie, transpose=False):
    """[_host_linear(f, A, rhs, ...)] of matrices As (_Blocks) of one
    pattern with f.batch (CuDSS: uniform batches); transpose: of the
    reduced matrices' transposes (as _host_reduced)."""
    T = None if tie is None else tie.T
    reds = [r if T is None else T.T @ r for r in rhss]
    Xs = f.batch([A.reduced(free, tie) for A in As],
                 [r[free] for r in reds], transpose)
    out = []
    for X, r in zip(Xs, reds):
        Z = np.zeros(r.shape)
        Z[free] = X
        out.append(Z if T is None else T @ Z)
    return out


def _host_linear(f, A, rhs, free, k, coors, tie):
    """
    The solution X (n, m) of A X = rhs on the free dofs (of T^T A T,
    X = T X_red, with a tie), zero elsewhere; A a CSR matrix over all
    dofs or _Blocks, f a host solver.
    """
    if tie is None:
        return _host_reduced(f, A, rhs, free, k, coors, None)
    return tie.T @ _host_reduced(f, A, tie.T.T @ rhs, free, k, coors, tie)


def _host_reduced(f, A, rhs, free, k, coors, tie, transpose=False,
                  near=False):
    """
    X (n, m), zero off the free dofs: the solution of the reduced system
    (T^T A T with a tie, else A; transpose: its transpose) on the free
    dofs for rhs (n, m) given in the reduced space; near: PARDISO by
    refinement with its kept factorization (Pardiso._near). A: a CSR
    matrix over all dofs or _Blocks (the reduced matrix from its data).
    """
    X = np.zeros(rhs.shape)
    if isinstance(f, AMG):
        if isinstance(A, _Blocks):
            A = A.full()
        if tie is not None:
            A = (tie.T.T @ A @ tie.T).tocsr()
        X[free] = f._solve(A.T.tocsr() if transpose else A, rhs, free, k,
                           coors)
        return X
    if isinstance(A, _Blocks):
        Af = A.reduced(free, tie)
    else:
        if tie is not None:
            A = (tie.T.T @ A @ tie.T).tocsr()
        Af = A[free][:, free].tocsr()
    if near and isinstance(f, (Pardiso, SuperLU, CuDSS)):
        X[free] = f._near(Af, rhs[free], transpose)
        _watched(Af, X[free], rhs[free], transpose, f)
    else:
        X[free] = _host_solve(f, Af, rhs[free], transpose)
    return X


def _solve_host(K, R, fixed, du_fixed, f, tie=None, coors=None):
    """solve() with a SciPy-side solver, columns R (n, m) on the host."""
    fixed = np.asarray(fixed, dtype=np.intp)
    du = np.zeros(R.shape)
    if du_fixed is not None:
        du[fixed] = _fixed_values(du_fixed, np)
    free = _host_free(K, fixed)
    if not free.any():
        return du
    box = getattr(_WATCH, "box", None)
    if box is not None:     # (a passing check recorded for K: _singular_solve)
        outer = box.owner
        box.owner = (K, (free, None if tie is None else tie.T))
    try:
        if du_fixed is None and tie is None and not isinstance(f, AMG):
            # the free part of K straight from its blocks (no full CSR);
            # kept for the same K (a constant stiffness: the same object
            # each step)
            hit = _REDUCED[0]
            if hit is not None and hit[0] is K and \
                    np.array_equal(hit[1], free):
                A = hit[2]
            else:
                A = _reduced_csr(K, free)       # (read-only: the direct
                _REDUCED[0] = (K, free, A)      # solvers' same object)
            du[free] = _host_solve(f, A, -R[free])
            return du
        if du_fixed is None:
            return du + _host_linear(f, _Blocks(K.pattern, K.data, K.shape,
                                                K.k), -R, free, K.k, coors,
                                     tie)
        A = K.to_scipy()
        return du + _host_linear(f, A, -R - A @ du, free, K.k, coors, tie)
    finally:
        if box is not None:
            box.owner = outer


def _reduced_csr(K, free):
    """K on the dofs 'free' as a SciPy CSR matrix (sorted indices), its
    arrays read-only (_fixed: the direct solvers know it again as the
    same matrix)."""
    import scipy.sparse as sp
    indptr, indices, sel = K.pattern.reduced(K.k, free)
    data = np.asarray(K.data, dtype=float).reshape(-1)[sel]
    data.flags.writeable = False
    n = indptr.size - 1
    A = sp.csr_matrix((data, indices, indptr), shape=(n, n))
    A.has_sorted_indices = True
    return A


def _tied_map(pattern, k, tie, free):
    """
    (indptr, indices, W): the structure of T^T A T on the dofs 'free'
    (numbered in order) for matrices A on the block pattern (k dofs per
    node) and the values W @ data.reshape(-1) of their block data (W
    sparse: the weights T_ia T_jb of each scalar entry). The structure is
    symbolic (entries that cancel kept: symmetric for a symmetric A, the
    same for every A); read-only arrays. Cached on the pattern (the last
    few k, T, free).
    """
    import hashlib

    import scipy.sparse as sp
    T = tie.T
    h = hashlib.blake2b(digest_size=16)
    for a in (T.indptr, T.indices, T.data, np.packbits(free)):
        h.update(np.ascontiguousarray(a).tobytes())
    key = (k, T.shape, h.digest())
    cache = pattern.__dict__.setdefault("_tied", {})
    hit = cache.pop(key, None)
    if hit is None:
        a = np.arange(k)
        R = (pattern.rows[:, None, None].astype(np.int64) * k
             + a[None, :, None])
        C = (pattern.indices[:, None, None].astype(np.int64) * k
             + a[None, None, :])
        R, C = (x.reshape(-1) for x in np.broadcast_arrays(R, C))
        cnt = np.diff(T.indptr)

        def expand(idx, rows):
            """Each entry idx times the entries of rows 'rows' of T:
            (positions in idx, columns, values)."""
            c = cnt[rows]
            i = np.repeat(np.arange(idx.size), c)
            off = np.arange(i.size) - np.repeat(np.cumsum(c) - c, c)
            pos = T.indptr[rows[i]] + off
            return i, T.indices[pos], T.data[pos]
        e = np.arange(R.size)
        i, P, W = expand(e, R)
        e, C = e[i], C[i]
        del R, i
        j, Q, W2 = expand(e, C)
        e, P, W = e[j], P[j], W[j] * W2
        del C, j, W2
        keep = free[P] & free[Q]
        new = np.cumsum(free) - 1
        nf = int(free.sum())
        P, Q = new[P[keep]], new[Q[keep]]
        e, W = e[keep], W[keep]
        u, inv = np.unique(P * nf + Q, return_inverse=True)
        indptr = np.zeros(nf + 1, dtype=np.int64)
        np.cumsum(np.bincount(u // nf, minlength=nf), out=indptr[1:])
        dt = np.int32 if u.size < 2 ** 31 else np.int64
        indptr, indices = indptr.astype(dt), (u % nf).astype(dt)
        Wm = sp.csr_matrix((W, (inv.reshape(-1), e)),
                           shape=(u.size, pattern.rows.size * k * k))
        indptr.flags.writeable = indices.flags.writeable = False
        hit = (indptr, indices, Wm)
    cache[key] = hit
    while len(cache) > 4:
        cache.pop(next(iter(cache)))
    return hit


class _Blocks:
    """A matrix as its block pattern and data (nnzb, k, k), for the host
    solves: the reduced matrix on the free dofs (T^T A T with a tie)
    straight from the data (cached index maps), the full CSR only if
    asked (AMG, a prescribed du)."""

    def __init__(self, pattern, data, shape, k):
        self.pattern, self.data, self.shape, self.k = (pattern, data,
                                                       shape, k)

    def full(self):
        import scipy.sparse as sp
        p = self.pattern
        return sp.bsr_array((np.asarray(self.data), p.indices, p.indptr),
                            shape=self.shape).tocsr()

    def parts(self, free, tie=None):
        """(indptr, indices, values) of reduced(); the structure cached
        (the same objects for the same free, tie)."""
        data = np.asarray(self.data, dtype=float).reshape(-1)
        if tie is None:
            indptr, indices, sel = self.pattern.reduced(self.k, free)
            return indptr, indices, data[sel]
        indptr, indices, W = _tied_map(self.pattern, self.k, tie, free)
        return indptr, indices, W @ data

    def reduced(self, free, tie=None):
        """The CSR matrix on the dofs 'free' (numbered in order), of
        T^T A T with a tie; sorted indices."""
        import scipy.sparse as sp
        indptr, indices, values = self.parts(free, tie)
        n = indptr.size - 1
        A = sp.csr_matrix((values, indices, indptr), shape=(n, n))
        A.has_sorted_indices = True
        return A


_REDUCED = [None]               # (K, free, its reduced CSR): _solve_host
_TOKENS = itertools.count()     # forward solves of _HostLinear
_RUNS = {}                      # newton call's token -> its solver (weak)
_RUNS_MAX = 1 << 16
_HOST = {}                      # cached _HostLinear (see _host_linear_for)
_HOSTS = weakref.WeakSet()      # all of them (compiled rules keep theirs)
_HOST_SIZE = 8


def _run_solver_set(token, f):
    """Record f as the solver of the newton call 'token' (weakly: it
    stays the run's, e.g. its Analysis's)."""
    try:
        _RUNS[token] = weakref.ref(f)
    except TypeError:                   # (not weakly referable)
        return
    if len(_RUNS) > _RUNS_MAX:
        # the older half, by a copy of the keys (other threads add)
        for t in list(_RUNS)[:len(_RUNS) - _RUNS_MAX // 2]:
            _RUNS.pop(t, None)


def _run_solver(token):
    """The solver of the newton call 'token', if it is still alive."""
    ref = _RUNS.get(token)
    return None if ref is None else ref()


def release_kept(tokens):
    """Free the kept factorizations 'tokens' (_HostLinear.factorize;
    unique over all the host solvers) in the solvers that hold them: a
    compiled function traced for several shapes may have several."""
    for h in list(_HOSTS):
        h.release(tokens)


_SHARED = {}                    # a solver per name for the AD paths


def free_shared():
    """
    Release the memory of the solvers kept by fempy.

    The following solvers and factorizations are emptied:

    - The solvers kept per name, such as "auto", "pardiso", "scipy" and
      "amg". The direct ones serve the solves by name. All of them serve the
      derivatives through :func:`solve` and :func:`newton`. There is one of
      each, with the factorization or the hierarchy of the last solve. The
      next solve or tangent solve reuses it.
    - The shared "cudss" solver, kept across all the calls. Its analyses,
      factorizations and batches are in the memory of the GPU.
    - The factorizations kept by compiled steps and by the members of batches.

    The objects stay, since compiled functions call them, and their next solve
    analyses and factorizes again. A solver given as an object is the caller's,
    and its own ``free()`` releases it. On Linux, the memory freed is then
    returned to the system.
    """
    seen = set()

    def release(f):
        if id(f) not in seen:
            seen.add(id(f))
            f.free()
    for f in list(_SHARED.values()):
        release(f)
    for h in list(_HOSTS):
        for f in h.__dict__.get("_pool", ()):
            release(f)
        h.release(list(h.__dict__.get("_kept", ())))
    _trim_heap()


_MALLOC_TRIM = None


def _trim_heap():
    """
    Return the memory freed in the heap to the system (glibc: Linux). The
    host solvers called back from JAX allocate their factorizations in
    the arenas of JAX's threads, which glibc does not trim by itself: the
    memory freed stayed resident and grew with each derivative (1.5 GiB
    per gradient of a plastic run of 185k dofs with PARDISO). About 1 ms.
    """
    global _MALLOC_TRIM
    if _MALLOC_TRIM is None:
        try:
            import ctypes
            _MALLOC_TRIM = ctypes.CDLL("libc.so.6").malloc_trim
        except (OSError, AttributeError):   # (not glibc)
            _MALLOC_TRIM = False
    if _MALLOC_TRIM:
        _MALLOC_TRIM(0)


def _shared_solver(solver):
    """The solver object for 'solver' shared by derivatives through solve
    and newton and their tangent solves (which reuse its last
    factorization, Pardiso._near): one per name (see free_shared), the
    object itself otherwise."""
    if not isinstance(solver, str):
        return solver
    f, owned = _linear_solver(solver)
    if not owned or isinstance(f, CG):
        return solver
    return _SHARED.setdefault(solver, f)


def _eager_solver(solver):
    """
    (callable, owned) for 'solver' in an eager solve. A direct solver
    named by a string (PARDISO, SuperLU) is the one kept per name, the
    same as for the derivatives. Its analysis and its last factorization
    thus serve the next solves. Other solvers are made for the solve, as
    by _linear_solver.
    """
    if isinstance(solver, str):
        kept = _SHARED.get(solver)
        if isinstance(kept, (Pardiso, SuperLU)):
            return kept, False
    f, owned = _linear_solver(solver)
    if owned and isinstance(solver, str) and isinstance(f, (Pardiso,
                                                            SuperLU)):
        return _SHARED.setdefault(solver, f), False
    return f, owned


def _host_linear_for(solver, K, tie, coors):
    """
    The _HostLinear of 'solver' (a name or a solver object) for the
    pattern of K, the tie and (AMG) the coordinates, cached (a few, the
    last used): the same callbacks for repeated solves, so JAX does not
    compile them again.
    """
    import hashlib
    f, owned = _linear_solver(solver)
    if isinstance(solver, str) and owned and not isinstance(f, CG):
        f, owned = _shared_solver(solver), False    # kept: see free_shared
    key = [_solver_key(solver), K.pattern, K.k]
    if tie is not None:
        key.append(hashlib.blake2b(np.ascontiguousarray(tie.rep).tobytes()
                                   + np.ascontiguousarray(tie.A).tobytes(),
                                   digest_size=16).digest())
    if _amg_solver(f) and coors is not None:
        key.append(hashlib.blake2b(np.ascontiguousarray(coors).tobytes(),
                                   digest_size=16).digest())
    key = tuple(key)
    hit = _HOST.pop(key, None)
    if hit is None or hit.f is not (solver if not isinstance(solver, str)
                                    else f):
        hit = _HostLinear(f, owned, K, tie, coors)
    _HOST[key] = hit                    # the last used at the end
    while len(_HOST) > _HOST_SIZE:
        _HOST.pop(next(iter(_HOST)))
    return hit


_UBATCH_NNZ = 40_000_000        # cuDSS uniform batches: entries in all
_POOL_MAX = 64                  # members of a batch with own solvers
_POOL_DOFS = 2_000_000          # (and at most these dofs in all)
_THREADS = None                 # kept solves of a batch: worker threads


def _unlocked(obj, name):
    """obj.name without _HOST_LOCK: for a solver of one caller's own (a
    kept factorization's) called from worker threads while the callback
    that started them holds the lock."""
    fn = getattr(type(obj), name)
    return functools.partial(getattr(fn, "__wrapped__", fn), obj)


def _workers():
    """The thread pool of the kept solves of a batch (their PARDISO or
    SuperLU calls release the GIL): as many threads as CPUs the process
    may run on, at most 16."""
    global _THREADS
    if _THREADS is None:
        import concurrent.futures
        import os
        n = len(os.sched_getaffinity(0)) if hasattr(
            os, "sched_getaffinity") else os.cpu_count() or 1
        _THREADS = concurrent.futures.ThreadPoolExecutor(
            max(1, min(16, n)), thread_name_prefix="fempy-kept")
    return _THREADS


def _each(fn, items):
    """[fn(x) for x in items], on the worker threads if more than one."""
    if len(items) < 2:
        return [fn(x) for x in items]
    return list(_workers().map(fn, items))


class _KeptBatch:
    """
    The kept factorizations of a batch of matrices of one pattern (the
    reduced K's of the members of a jax.vmap) as cuDSS uniform batches
    (CuDSS.batch's chunks, kept by the solver g): solve(cols) for a
    member's index, solve_all for several at once (one GPU call per
    chunk). A member is freed by release(i), the batch with the last.
    """

    def __init__(self, f, As):
        g = self.g = CuDSS(f.symmetric, f.spd)
        _cudss_thread()
        prep = [g._prepare(A) for A in As]
        M0, mtype = prep[0][1], prep[0][2]
        if any(t != mtype or M.shape != M0.shape or not (
                _equal_array(M.indptr, M0.indptr) and
                _equal_array(M.indices, M0.indices)) for _, M, t in prep):
            raise ValueError("cudss: a batch of different patterns")
        eq = [_equilibrated(M) for _, M, _ in prep]
        n = self.n = M0.shape[0]
        self.mtype = mtype
        self.scs = np.stack([np.ones(n) if sc is None else sc
                             for _, sc in eq])
        vals = np.stack([Ms.data for Ms, _ in eq])
        R = np.zeros((len(As), n, 1))
        try:
            g._uniform(M0, mtype, vals, R)
        except ValueError:              # (Cholesky failed: LDL^T)
            if mtype != "spd":
                raise
            g._free_ub()
            g.fallbacks += 1
            g._uniform(M0, "symmetric", vals, R)
        self.count = len(As)
        self.live = set(range(self.count))

    def solve_all(self, idx, cols, transpose=False):
        """[A_i^-1 c_i] of the members idx and their columns cols (n,
        m_i); transposed the same (symmetric types only: see
        _HostLinear.factorize)."""
        _cudss_thread()
        m = max(c.shape[1] for c in cols)
        R = np.zeros((self.count, self.n, m))
        for i, c in zip(idx, cols):
            R[i, :, :c.shape[1]] = self.scs[i][:, None] * c
        X = np.empty(R.shape)
        for (c, size), ub in sorted(self.g._ubs.items()):
            s = slice(c * size, min((c + 1) * size, self.count))
            k = s.stop - s.start
            r = R[s] if k == size else np.concatenate(
                [R[s], np.zeros((size - k,) + R.shape[1:])])
            X[s] = ub.solve(r)[:k]
        return [self.scs[i][:, None] * X[i, :, :c.shape[1]]
                for i, c in zip(idx, cols)]

    def release(self, i):
        self.live.discard(i)
        if not self.live:
            self.g.free()


class _KeptMember:
    """Member i of a _KeptBatch, as a kept solver (_solve_kept, free)."""

    def __init__(self, batch, i):
        self.batch, self.i = batch, i

    def _solve_kept(self, b, transpose=False):
        return self.batch.solve_all([self.i], [b], transpose)[0]

    def free(self):
        self.batch.release(self.i)


def _fresh(f):
    """A new solver of f's kind and options (one factorization each:
    PARDISO, SuperLU), None for others."""
    if isinstance(f, Pardiso):
        return Pardiso(f.symmetric, f.refine)
    if isinstance(f, SuperLU):
        return SuperLU()
    return None


class _HostLinear:
    """
    The linear core of solve() (and of the tangents of newton) with a
    host solver for traced K and loads (jax.jit, jax.grad, jax.jvp),
    called back from JAX: X = S(K) B, S the solve on the free dofs
    (_host_linear), S(K)^T = S(K^T).

    apply() is a jax.custom_jvp: dX = S(K) (dB - dK X), its solve by
    tangent(), a lax.custom_linear_solve in the reduced space (product
    _operator, the solves called back), so reverse mode is its
    transpose (psi = S(K^T) X*, B* = psi, K* = -psi X^T, the adjoints *)
    and forward mode (jax.jacfwd) solves all the directions at once. The
    tangent solve reuses the forward one: PARDISO its factorization (of
    the same matrix; a transposed solve for the adjoint of a
    non-symmetric K), pyamg its hierarchy (symmetric K, the forward solve
    named by a token). Refinement with the factorization of a nearby
    matrix (Pardiso._near: e.g. the last Newton iterate's for the tangent
    at the solution) only with one this solve owns: made by its newton
    call (the primal: state["owner"]) or its forward solve (the token);
    another problem's, e.g. the previous cell's in a loop over an
    ensemble, is not refined with (it stalls), the matrix factorized
    (an equal one still a solve only). A solver made by solve() ('owned') is freed after
    each callback, except a forward one kept for its tangent.

    Batches (jax.vmap: a K per member, e.g. batched cells): one callback
    for all, one solve per K with its right-hand sides as columns; the
    members of PARDISO and SuperLU have solvers of their own (_member:
    the factorization kept from the forward solve to the tangent one,
    the same values found again), within _POOL_MAX members and
    _POOL_DOFS dofs in all, else the shared one.
    """

    def __init__(self, f, owned, K, tie, coors):
        self.f, self.owned, self.tie, self.coors = f, owned, tie, coors
        _HOSTS.add(self)
        self.used = 0                   # the callbacks made (_scan.released)
        self.pattern, self.k = K.pattern, K.k
        self.shape = K.shape
        self._cbs = {}

    def _cb(self, fn, free, **kw):
        """The callback fn(..., free=free, **kw), one object per
        arguments (JAX caches compiled callbacks by identity)."""
        key = (fn.__name__, free.tobytes(), tuple(sorted(kw.items())))
        cb = self._cbs.get(key)
        if cb is None:
            cb = self._cbs[key] = functools.partial(_locked_call, fn,
                                                    free=free, **kw)
        return cb

    def _member(self, i, count):
        """The solver of member i of a batch of 'count' K's (see the
        class docstring)."""
        f = self.f
        if count == 1 or self.owned or count > _POOL_MAX or \
                count * self.shape[0] > _POOL_DOFS or \
                not isinstance(f, (Pardiso, SuperLU)):
            return f
        pool = self.__dict__.setdefault("_pool", [])
        while len(pool) < count:
            pool.append(_fresh(f))
        return pool[i]

    def _scipy(self, data):
        """The matrix of the block data (_Blocks: reduced on use)."""
        return _Blocks(self.pattern, data, self.shape, self.k)

    def __call__(self, data, B, free, keep=False):
        """X = S(K) B (NumPy), K of the blocks 'data'; keep: also a token
        of this solve, whose factorization is kept for the tangent.
        Batches (jax.vmap): 'data' (..., nnzb, k, k), B (..., n, m)."""
        self.used += 1
        data, B = np.asarray(data), np.asarray(B)
        if data.ndim > 3 or B.ndim > 2:
            return self._batch(data, B, free, keep)
        return self._one(data, B, free, keep, self.f)

    def _batch(self, data, B, free, keep):
        """__call__ of a batch: one solve per K (its own solver, see
        _member), its right-hand sides as columns."""
        lead = np.broadcast_shapes(B.shape[:-2], data.shape[:-3])
        n, m = B.shape[-2:]
        B = np.broadcast_to(B, lead + (n, m))
        dl = (1,) * (len(lead) - data.ndim + 3) + data.shape[:-3]
        data = data.reshape(dl + data.shape[-3:])
        count = int(np.prod(dl))
        X = np.empty(lead + (n, m), dtype=B.dtype)
        tokens = np.empty(lead, dtype=np.int32)
        if self._uniform(count):
            self._batched(data, B, dl, n, m, free, X)
            tokens[...] = 0
            return (X, tokens) if keep else X
        for c, i in enumerate(np.ndindex(dl)):
            sel = tuple(slice(None) if d == 1 else j for j, d in zip(i, dl))
            R = B[sel]
            cols = np.moveaxis(R.reshape(-1, n, m), 0, 1).reshape(n, -1)
            out = self._one(data[i], cols, free, keep,
                            self._member(c, count))
            Xi, tok = out if keep else (out, 0)
            X[sel] = np.moveaxis(Xi.reshape(n, -1, m), 1, 0).reshape(
                R.shape)
            tokens[sel] = tok
        return (X, tokens) if keep else X

    def _uniform(self, count):
        """A batch of 'count' K's to the solver's own batches (CuDSS:
        uniform batches)."""
        return count > 1 and isinstance(self.f, CuDSS)

    def _batched(self, data, B, dl, n, m, free, X, transpose=False):
        """X[sel] of each K (data[i]) and its right-hand sides (B[sel]),
        by the solver's batch (see _batch)."""
        sels, As, rhss = [], [], []
        for i in np.ndindex(dl):
            sel = tuple(slice(None) if d == 1 else j for j, d in zip(i, dl))
            R = B[sel]
            sels.append((sel, R.shape))
            As.append(self._scipy(data[i]))
            rhss.append(np.moveaxis(R.reshape(-1, n, m), 0, 1).reshape(n, -1))
        Xs = _host_linear_batch(self.f, As, rhss, free, self.k, self.tie,
                                transpose)
        for (sel, shape), Xi in zip(sels, Xs):
            X[sel] = np.moveaxis(Xi.reshape(n, -1, m), 1, 0).reshape(shape)

    def _one(self, data, B, free, keep, f):
        token = next(_TOKENS) % (1 << 31)
        if hasattr(f, "_again"):
            f._kept = token if keep else None
        if keep:                        # (its factorization: this solve's)
            f._owner = token
        try:
            X = _host_linear(f, self._scipy(data), B, free, self.k,
                             self.coors, self.tie).astype(B.dtype)
        finally:
            if self.owned and not keep and f is self.f:
                f.free()
        return (X, np.int32(token)) if keep else X

    def reduced(self, data, rhs, token, free, transpose=False):
        """
        The reduced solve (NumPy) of K (transpose: K^T) for rhs (n, m),
        or batches of them (..., n, m) (jax.vmap, e.g. jax.jacfwd, also
        nested: one solve for all if K is the same, else one per K, its
        right-hand sides as columns); 'data' and 'token' may carry batch
        axes. The forward factorization 'token' is reused if still kept.
        """
        self.used += 1
        data, rhs = np.asarray(data), np.asarray(rhs)
        token = int(np.asarray(token).reshape(-1)[0])
        lead = np.broadcast_shapes(rhs.shape[:-2], data.shape[:-3])
        n, m = rhs.shape[-2:]
        rhs = np.broadcast_to(rhs, lead + (n, m))
        D = data.reshape((-1,) + data.shape[-3:])
        if all(np.array_equal(D[0], x) for x in D[1:]):   # one K: at once
            cols = np.moveaxis(rhs.reshape(-1, n, m), 0, 1).reshape(n, -1)
            X = self._reduced(D[0], cols, token, free, transpose)
            return np.moveaxis(X.reshape(n, -1, m), 1, 0).reshape(
                lead + (n, m)).astype(rhs.dtype)
        # a K per batch (e.g. batched cells): one solve per K, the
        # right-hand sides that share it (its axes of size 1) as columns
        dl = (1,) * (len(lead) - data.ndim + 3) + data.shape[:-3]
        data = data.reshape(dl + data.shape[-3:])
        X = np.empty(lead + (n, m))
        count = int(np.prod(dl))
        if self._uniform(count):
            self._batched(data, rhs, dl, n, m, free, X, transpose)
            return X.astype(rhs.dtype)
        for c, i in enumerate(np.ndindex(dl)):
            sel = tuple(slice(None) if d == 1 else j for j, d in zip(i, dl))
            R = rhs[sel]
            cols = np.moveaxis(R.reshape(-1, n, m), 0, 1).reshape(n, -1)
            Xi = self._reduced(data[i], cols, token, free, transpose,
                               self._member(c, count))
            X[sel] = np.moveaxis(Xi.reshape(n, -1, m), 1, 0).reshape(
                R.shape)
        return X.astype(rhs.dtype)

    def _reduced(self, data, rhs, token, free, transpose, f=None):
        f = self._of_run(token) if f is None else f
        try:
            X = None
            if getattr(f, "_kept", None) == token:      # (AMG)
                X = f._again(rhs, free, transpose)
            if X is None:               # (PARDISO: its factorization if
                if hasattr(f, "_kept"):  # the matrix is the same)
                    f._kept = None
                X = _host_reduced(f, self._scipy(data), rhs, free, self.k,
                                  self.coors, self.tie, transpose,
                                  near=getattr(f, "_owner", None) == token)
            return X
        finally:
            if self.owned and f is self.f:
                if hasattr(f, "_kept"):
                    f._kept = None
                f.free()

    def _of_run(self, token):
        """The solver of the tangent solves of the newton call 'token':
        its run's, if it is one like self.f. The derivative rule is
        compiled once for the solvers of equal settings, while an
        Analysis makes its own solver: with self.f, that of the rule's
        first trace, a later run's tangents were factorized again beside
        its own factorization (twice the memory, a factorization per
        step more), instead of being solved with it."""
        g = _run_solver(token)
        if g is None or g is self.f or type(g) is not type(self.f) or \
                _solver_key(g) != _solver_key(self.f):
            return self.f
        return g

    def tangent(self, data, C, free, token=-1):
        """S(K) C in JAX, linear in C and transposable (reverse mode):
        lax.custom_linear_solve of the reduced system, the solves called
        back (reusing the forward solve 'token')."""
        p = self.pattern
        tie = None if self.tie is None else self.tie.jax
        freef = jnp.asarray(free, data.dtype)
        A, _ = _operator(Matrix(data, p), freef, tie)
        if tie is not None:
            Tf, Tt = _tie_maps(tie, self.k)
        else:
            def Tf(x):
                return x
            Tt = Tf
        token = jnp.asarray(token, jnp.int32)

        def call(transpose):
            def solve(_, b):
                return jax.pure_callback(
                    self._cb(self.reduced, free, transpose=transpose),
                    jax.ShapeDtypeStruct(b.shape, b.dtype), data, b, token,
                    vmap_method="expand_dims")
            return solve
        x = jax.lax.custom_linear_solve(A, freef[:, None] * Tt(C),
                                        call(False), call(True))
        return Tf(x)

    def apply(self, K, B, free):
        """X = S(K) B in JAX, differentiable in K.data and B (forward and
        reverse mode)."""
        p, out = self.pattern, jax.ShapeDtypeStruct(B.shape, B.dtype)

        @jax.custom_jvp
        def lin(data, B):
            return jax.pure_callback(self._cb(self.__call__, free), out,
                                     data, B, vmap_method="expand_dims")

        def rule(primals, tangents):
            (data, B), (ddata, dB) = primals, tangents
            X, token = jax.pure_callback(
                self._cb(self.__call__, free, keep=True),
                (out, jax.ShapeDtypeStruct((), np.int32)), data, B,
                vmap_method="expand_dims")
            C = None
            if not isinstance(dB, SymbolicZero):
                C = dB
            if not isinstance(ddata, SymbolicZero):
                dKX = Matrix(ddata, p) @ X
                C = -dKX if C is None else C - dKX
            if C is None:
                return X, SymbolicZero(jax.core.get_aval(X).to_tangent_aval())
            return X, self.tangent(data, C, free, token)

        lin.defjvp(rule, symbolic_zeros=True)
        return lin(K.data, B)

    # ### Kept factorizations: a constant matrix solved many times in
    # compiled code (the compiled steps of an Analysis, fempy._scan)
    def factorize(self, data, free):
        """
        Factorize K of the blocks 'data' (the reduced matrix on the free
        dofs) with a solver of its own: a token (int32) for again(),
        kept until release(), free_shared() or more than _POOL_MAX kept
        (_POOL_DOFS dofs in all; the oldest freed). Batches (jax.vmap):
        'data' (..., nnzb, k, k), a token per member: PARDISO and
        SuperLU a solver each (factorized on worker threads), cuDSS
        the batch's uniform batches (_KeptBatch: symmetric matrices;
        a solver each if not); the batch's own not freed for the limits.
        """
        data = np.asarray(data)
        lead = data.shape[:-3]
        flat = data.reshape((-1,) + data.shape[-3:])
        As = [self._scipy(d).reduced(free, self.tie) for d in flat]
        f = self.f
        solvers = None
        if len(As) > 1 and isinstance(f, CuDSS) and As[0].shape[0]:
            try:
                b = _KeptBatch(f, As)
            except ValueError:
                b = None
            if b is not None and b.mtype != "general":
                solvers = [_KeptMember(b, i) for i in range(len(As))]
            elif b is not None:
                b.g.free()      # (no transposed uniform solves)
        if solvers is None:
            def one(A):
                g = CuDSS(f.symmetric, f.spd) if isinstance(f, CuDSS) \
                    else _fresh(f)
                _unlocked(g, "__call__")(A, np.zeros((A.shape[0], 1)))
                return g
            solvers = _each(one, As) if isinstance(f, (Pardiso, SuperLU)) \
                else [one(A) for A in As]
        kept = self.__dict__.setdefault("_kept", {})
        tokens = []
        for g, A in zip(solvers, As):
            token = next(_TOKENS) % (1 << 31)
            kept[token] = (g, A.shape[0], A)
            tokens.append(token)
        mine = len(tokens)
        while len(kept) > max(_POOL_MAX, mine) or len(kept) > mine and sum(
                n for _, n, _ in kept.values()) > _POOL_DOFS:
            kept.pop(next(iter(kept)))[0].free()
        return np.asarray(tokens, dtype=np.int32).reshape(lead)

    def again(self, token, rhs, free, transpose=False):
        """
        The reduced solve (as reduced(): rhs (n, m) in the reduced
        space, zero off the free dofs) with the kept factorization
        'token' (factorize), no matrix given or compared. Batches
        (jax.vmap): token (...) and rhs (..., n, m), broadcast; the
        right-hand sides of one token as columns of one solve, the
        members of one cuDSS batch (_KeptBatch) in one call, the others
        on worker threads.
        """
        token, rhs = np.asarray(token), np.asarray(rhs)
        lead = np.broadcast_shapes(rhs.shape[:-2], token.shape)
        n, m = rhs.shape[-2:]
        rhs = np.broadcast_to(rhs, lead + (n, m))
        tl = (1,) * (len(lead) - token.ndim) + token.shape
        token = token.reshape(tl)
        kept = self.__dict__.get("_kept", {})
        sels, solvers, cols, mats = [], [], [], []
        for i in np.ndindex(tl):
            sel = tuple(slice(None) if d == 1 else j for j, d in zip(i, tl))
            sels.append(sel)
            solvers.append(kept[int(token[i])][0])
            mats.append(kept[int(token[i])][2])
            R = rhs[sel]
            cols.append(np.moveaxis(R.reshape(-1, n, m), 0, 1).reshape(
                n, -1)[free])
        out = [None] * len(sels)
        batches, rest = {}, []
        for k, g in enumerate(solvers):
            if isinstance(g, _KeptMember):
                batches.setdefault(id(g.batch), []).append(k)
            else:
                rest.append(k)
        for ks in batches.values():
            b = solvers[ks[0]].batch
            for k, x in zip(ks, b.solve_all([solvers[k].i for k in ks],
                                            [cols[k] for k in ks],
                                            transpose)):
                out[k] = x
        host = [k for k in rest if isinstance(solvers[k], (Pardiso,
                                                            SuperLU))]
        for k, x in zip(host, _each(
                lambda k: _unlocked(solvers[k], "_solve_kept")(
                    cols[k], transpose),
                host)):
            out[k] = x
        for k in rest:                  # (cuDSS's own: in turn)
            if out[k] is None:
                out[k] = solvers[k]._solve_kept(cols[k], transpose)
        bad = [_singular_solve(A, x, c, transpose)
               for A, x, c in zip(mats, out, cols)]
        if any(bad):
            # (no solution: NaN, which sends a compiled run of steps back
            # to eager ones, where newton raises; fempy._scan)
            _defer_singular()
            for k in np.flatnonzero(bad):
                out[k] = np.full_like(out[k], np.nan)
        X = np.zeros(lead + (n, m))
        for sel, x in zip(sels, out):
            Xi = np.zeros((n, x.shape[1]))
            Xi[free] = x
            shape = rhs[sel].shape
            X[sel] = np.moveaxis(Xi.reshape(n, -1, m), 1, 0).reshape(shape)
        return X.astype(rhs.dtype)

    def release(self, tokens):
        """Free the kept factorizations 'tokens' (factorize)."""
        kept = self.__dict__.get("_kept", {})
        for t in np.ravel(np.asarray(tokens)):
            got = kept.pop(int(t), None)
            if got is not None:
                got[0].free()

    def kept(self, K, free):
        """
        (solve, token): K factorized once (factorize, called back with
        K's values) and solve(B) = S(K) B for columns B (n, m), each a
        callback with B only (again): for a constant matrix solved many
        times in compiled code (lax.scan). Differentiable in K.data and
        B as tangent() (lax.custom_linear_solve: the derivative solves by
        the same factorization).
        """
        data = K.data
        token = jax.pure_callback(
            self._cb(self.factorize, free),
            jax.ShapeDtypeStruct(data.shape[:-3], np.int32),
            jax.lax.stop_gradient(data), vmap_method="expand_dims")
        tie = None if self.tie is None else self.tie.jax
        freef = jnp.asarray(free, data.dtype)
        A, _ = _operator(Matrix(data, self.pattern), freef, tie)
        if tie is not None:
            Tf, Tt = _tie_maps(tie, self.k)
        else:
            def Tf(x):
                return x
            Tt = Tf

        def call(transpose):
            def solve(_, b):
                return jax.pure_callback(
                    self._cb(self.again, free, transpose=transpose),
                    jax.ShapeDtypeStruct(b.shape, b.dtype), token, b,
                    vmap_method="expand_dims")
            return solve

        def solve(B):
            x = jax.lax.custom_linear_solve(A, freef[:, None] * Tt(B),
                                            call(False), call(True))
            return Tf(x)
        return solve, token


def _kept_solver(K, fixed, solver, tie=None, coors=None):
    """
    (solve, token, lin) of K for compiled code: solve(R, du_fixed=None)
    -> du (n, m) as solve(K, R, fixed, du_fixed) for columns R (n, m),
    K factorized once (_HostLinear.kept; lin.release(token) frees it),
    or None if the solver keeps no factorization this way (AMG, CG, a
    user callable: their solve() then).
    """
    f, _ = _linear_solver(solver)
    if not isinstance(f, (Pardiso, SuperLU, CuDSS)):
        return None
    lin = _host_linear_for(solver, K, tie, coors)
    fixed = np.asarray(fixed, dtype=np.intp)
    free = _host_free(K, fixed)
    kept, token = lin.kept(K, free)

    def solve(R, du_fixed=None):
        du = jnp.zeros(R.shape, K.dtype)
        if du_fixed is not None:
            du = du.at[fixed].set(jnp.broadcast_to(
                _fixed_values(du_fixed, jnp), (fixed.size, R.shape[1])))
        if free.any():
            du = du + kept(-R - K @ du)
        return du
    return solve, token, lin


def _solve_traced(K, R, fixed, du_fixed, lin):
    """solve() with a host solver for traced K, R or du_fixed: the
    fixed values in JAX, the solve on the free dofs by 'lin'
    (_HostLinear), columns R (n, m)."""
    fixed = np.asarray(fixed, dtype=np.intp)
    du = jnp.zeros(R.shape, K.dtype)
    if du_fixed is not None:
        du = du.at[fixed].set(jnp.broadcast_to(
            _fixed_values(du_fixed, jnp), (fixed.size, R.shape[1])))
    free = _host_free(K, fixed)
    if free.any():
        du = du + lin.apply(K, -R - K @ du, free)
    return du


def _solve_jax(K, R, fixed, du_fixed, f, tie=None, coors=None):
    """solve() with a JAX solver, columns R (n, m) on the device."""
    fixed = np.asarray(fixed, dtype=np.intp)
    free = K.active.copy()
    free[fixed] = False
    du = jnp.zeros(R.shape, K.dtype)
    if du_fixed is not None:
        du = du.at[fixed].set(jnp.broadcast_to(
            _fixed_values(du_fixed, jnp), (fixed.size, R.shape[1])))
        R = R + K @ du
    if free.any():
        du = du + f._solve(K, -R, free, tie, coors)
    return du


def newton(system, u, fixed=(), tol=1e-10, maxiter=20, jit=True,
           solver="auto", constraints=(), verbose=False, inexact=False,
           args=None, return_macro=False, linesearch=False, local=False,
           info=None, linear=False, least=0):
    """
    Solve a nonlinear system by Newton's method.

    The system ``r(u) = 0`` is solved from the start ``u``, together with the
    ``constraints``. The degrees of freedom ``fixed`` are kept at their values
    in ``u``. Each iteration solves ``K du = -r`` by :func:`solve`, with the
    residual ``r`` and its tangent ``K`` given by ``system``.

    Parameters
    ----------
    system : callable
        Function ``system(u, *args)`` that returns the residual and the tangent
        at ``u``, ``(r, K)``. These are an nField and a
        :class:`~fempy.assembly.Matrix`, such as those of :meth:`Model.system
        <fempy.model.Model.system>`. The function may also return ``(r, K,
        a)``, with ``a`` the force scale of ``r`` (see Notes).
    u : nField
        Start, with the values of the fixed degrees of freedom.
    fixed : array_like of int, optional
        Degrees of freedom kept at their values in ``u`` (see :func:`dofs`). By
        default, none besides those of the constraints.
    tol : float, default 1e-10
        Tolerance of the convergence test (see Notes).
    maxiter : int, default 20
        Largest number of iterations. The first solve, which brings in new
        prescribed values, is not counted.
    jit : bool, default True
        Whether ``system`` is compiled by :func:`jax.jit`. Without it,
        ``system`` is called as it is, for example when JAX cannot trace it.
    solver : str or object, default "auto"
        Linear solver (see :mod:`fempy.solvers`). A direct solver given by
        its name is the one kept per name. PARDISO thus keeps its symbolic
        analysis over the iterations and for the next calls.
    constraints : sequence, optional
        Constraints of :mod:`fempy.constraints` (see Notes).
    verbose : bool, default False
        Whether the norm of the residual is printed at each iteration, and the
        step halvings too.
    inexact : bool, default False
        Whether the tolerance of each solve of an iterative solver (CG, AMG)
        follows the convergence of Newton's method (Eisenstat-Walker). The
        tolerance is then loose far from the solution and tight near it.
        Nonlinear problems thus take fewer Krylov iterations in all. With large
        steps, however, the loose solves may cost extra Newton iterations, and
        with "cg-amg" extra setups of the multigrid.
    args : tuple, optional
        Further arguments of ``system``: numbers, fields or any pytree. The
        solution is differentiable with respect to them.
    return_macro : bool, default False
        Whether the results of the :class:`~fempy.constraints.Macro`
        constraints are returned too.
    linesearch : bool, default False
        Whether a step that does not reduce the norm of the residual is halved.
        The reduction required is 1e-4 of the fraction of the step (the Armijo
        condition). The step is halved up to 10 times. If no fraction
        satisfies the condition, the largest step with a finite residual,
        normally the full one, is taken.
        This prevents the cycling of Newton's method on sharp nonlinearities,
        such as a phase change or retention curves. It is not for Lagrange
        constraints.
    local : bool, default False
        Whether convergence is required at each degree of freedom, relative to
        its own force scale, rather than in the norm. It needs a system that
        returns the force scale. This test is stricter where the forces in a
        part of the domain are much smaller than elsewhere, since the norm is
        dominated by the largest ones.
    info : dict, optional
        Dict that receives the following entries:

        - "iterations": the number of the linear solves. A linear system takes
          one, also when the first solve brings in the prescribed values.
        - "residual": the residual ``r`` at the solution, outside the
          transformations of JAX.
        - "met": whether the start passed the test already, outside the
          transformations of JAX.
    linear : bool, default False
        Whether the system is affine in ``u``, that is, whether its tangent is
        constant, as in linear elasticity or in plasticity by IMPL-EX. After a
        solve, the residual is then updated as ``r + K du`` rather than
        evaluated, so that a step takes one evaluation and one solve. A
        solution that fails the test is evaluated. It is not for Lagrange
        constraints or Macro unknowns.
    least : int, default 0
        Fewest linear solves, also from a start that passes the test (outside
        the transformations of JAX). The solution is then better than the test
        asks for, as needed, for example, in the sweeps of a
        :class:`~fempy.coupling.CoupledAnalysis`.

    Returns
    -------
    nField or tuple
        Solution. With ``return_macro``, the results of the Macro constraints
        are returned too, as ``(u, {macro: (grad, flux)})``.

    Raises
    ------
    ConvergenceError
        If the iterations do not converge in ``maxiter``, if the residual is
        not finite at the start or after 10 step halvings or, with ``linear``,
        if the matrix of the step is singular (see Notes).
    ValueError
        If ``linesearch`` is given with Lagrange constraints, if the gradient
        of a Lagrange constraint vanishes at ``u``, or if the solution is
        differentiated inside :func:`jax.jit`.

    See Also
    --------
    solve : Solve the linear systems.
    fempy.model.Model.solve : Solve a model, by newton.

    Notes
    -----
    The iterations converge when the norm of the residual at the free degrees
    of freedom is below ``tol * max(1, r0)``, with ``r0`` its norm at the
    start. The same holds for the residual of the Lagrange constraints. A
    system may also return the force scale ``a``, that is, the sums of the
    absolute values of the contributions of its terms to each degree of
    freedom. It then converges when ``|r| <= tol |a|`` instead, with ``a`` the
    largest over the iterations. This test is independent of the units and of
    the size of the step, and an :class:`~fempy.analysis.Analysis` solves its
    steps by it. Where all the terms vanish, the residual is also accepted at
    the round-off of ``K u``, that is, at ``100 eps |K| |u|`` per degree of
    freedom, capped by its value at the first iterate tested. A residual or a
    force scale that is not finite never passes the test. A step to a state
    whose residual is not finite, such as one with ``log J`` of an inverted
    element, is halved, up to 10 times.

    The constraints are the following:

    - :class:`~fempy.constraints.Dirichlet` values, merged with ``fixed``.
      Their change from ``u``, and that of the macro gradient of a Macro, is
      brought in by a first, linear step. A start thus does not concentrate it
      next to the fixed nodes.
    - Ties (:class:`~fempy.constraints.Tie`,
      :class:`~fempy.constraints.Periodic`,
      :class:`~fempy.constraints.Affine`), eliminated after ``u`` is projected
      onto them.
    - :class:`~fempy.constraints.Lagrange` multipliers.
    - :class:`~fempy.constraints.Macro` unknowns.
    - :class:`~fempy.constraints.Global` unknowns of the system, among its
      ``args`` and with equations of their own, such as those of generalized
      plane strain.
    - A :class:`~fempy.constraints.MacroEnergy`, an energy coupled to a Macro.

    Composite constraints, with a method ``parts()``, are replaced by their
    parts. After the solution, the constraints hold their results:

    - Each Dirichlet holds its ``reaction``.
    - Each tie holds its pair forces ``lam``.
    - Each Lagrange constraint holds its multipliers ``lam``.
    - Each Macro holds its ``grad`` and ``flux``.
    - Each Global holds its ``z`` and ``resultant``.

    Under differentiation, these are traced values inside the function that is
    differentiated, and plain ones after it.

    The solution is differentiable (:func:`jax.grad`, :func:`jax.vjp`,
    :func:`jax.jvp`, :func:`jax.jacfwd` and higher orders, outside
    :func:`jax.jit`) with respect to the following:

    - The ``args``, among them the given components of the ``z`` of a Global.
    - The values of ``u`` at the fixed degrees of freedom, also on tied
      nodes.
    - The controlled values of the Macro constraints, that is, their ``grad``
      or ``flux`` set to traced values.

    The derivatives follow from the implicit function theorem at the solution.
    They take one linear solve with the tangent of newton, by the same solver,
    with all the directions of the forward mode at once. With Lagrange or Macro
    unknowns, this is the bordered system, solved by its Schur complement with
    ``K`` on the free degrees of freedom. ``K`` may be singular by modes that
    the constraints fix, such as the rigid motions of a cell under
    :class:`~fempy.constraints.Minimal` conditions. The direct solvers then
    give the derivatives to round-off, and the iterative ones to about 8
    digits.

    Traced values captured by ``system`` count as ``args``. Examples are
    material parameters or a mesh moved by a design parameter (``d.move(dx)``,
    for shape derivatives). Traced Dirichlet values and the traced parameters
    of a MacroEnergy count as ``args`` too. The derivatives with respect to the
    coordinates leave out the geometry of the ties, that is, their pairing and
    the macro offsets ``H (x_s - x_m)``. They also leave out the default volume
    of the cell of a Macro, and the operators of the average, of the rigid
    motions and of the springs of :class:`~fempy.constraints.Minimal` and
    :class:`~fempy.constraints.Generalized`. This is right while the boundary
    of the cell does not move. With a nonlinear Lagrange constraint, the term ``lam . d2g/du2``
    is in the derivatives only if its ``hessian`` is given (see
    :meth:`Lagrange.integral <fempy.constraints.Lagrange.integral>`).

    A singular tangent is found by the residual of the linear solves (see
    :func:`solve`). Such a tangent is that of a body that is not supported
    against a rigid-body motion, or of a mechanism. The iterations then usually
    end in a :class:`ConvergenceError`, whose message tells of it. With
    ``linear``, the one solve of a step decides, and a singular one raises the
    :class:`ConvergenceError` at once. The solves inside the bordered systems
    of Lagrange and Macro unknowns are not checked, since the stiffness matrix
    of Minimal conditions is singular by design.

    Examples
    --------
    A bar in plane stress, perfectly plastic, is pulled beyond its yield
    stress, to a strain of 0.002. Its reaction is the yield stress times the
    cross-section, ``250 * 0.1 = 25``:

    >>> import jax
    >>> from fempy import Dirichlet, Mechanics, shapes
    >>> from fempy import materials as M
    >>> from fempy.solvers import newton
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> def bar(sy):
    ...     law = M.Plastic(M.isotropic(200e3, 0.0), M.Mises(sy))
    ...     m = Mechanics(d, law, plane="stress")
    ...     pull = Dirichlet("right", 0.002, comps=0)
    ...     supports = [Dirichlet("left", comps=0),
    ...                 Dirichlet("bottom", comps=1)]
    ...     return m, m.initial_state(), pull, supports + [pull]
    >>> m, state, pull, constraints = bar(250.0)
    >>> info = {}
    >>> u = newton(lambda u: m.system(u, state, 0.0), m.zero(),
    ...            constraints=constraints, info=info)
    >>> round(float(pull.reaction.sum()), 6), info["iterations"]
    (25.0, 5)

    The derivative of the reaction with respect to the yield stress is the
    cross-section, 0.1:

    >>> def reaction(sy):
    ...     m, state, pull, constraints = bar(sy)
    ...     newton(lambda u: m.system(u, state, 0.0), m.zero(),
    ...            constraints=constraints)
    ...     return pull.reaction.sum()
    >>> round(float(jax.grad(reaction)(250.0)), 6)
    0.1
    """
    from fempy.constraints import Dirichlet, MacroEnergy, _expand, \
        _find_macros, _hold
    constraints = _expand(constraints)
    args = tuple(args) if args is not None else ()
    found = _find_macros(constraints)
    ens = [c for c in constraints if isinstance(c, MacroEnergy)]
    # traced values captured by 'system' (e.g. a moved mesh, material
    # parameters) become explicit arguments, differentiated as args
    consts = []
    if not _clean():            # under a transformation only
        try:
            converted, consts = jax.closure_convert(system, u, *args)
        except Exception:       # not traceable (jit=False, host code)
            consts = []
    if consts:
        nargs = len(args)

        def system(u, *a, _f=converted):
            return _f(u, *a[:nargs], *a[nargs:])
        args = args + tuple(consts)
    # the Dirichlet values on u's domain (traced: a parameter, or f(x) of
    # traced coordinates)
    dirs = [c for c in constraints if isinstance(c, Dirichlet)]
    dvals = [c.resolve(u)[2] for c in dirs]
    live = None
    if _traced(u, args, [m._given_traced() for m in found], dvals,
               [e.params for e in ens]):
        u, results, out, live = _newton_ad(system, u, fixed, tol, maxiter, jit,
                                     solver, constraints, verbose,
                                     inexact, args, found, return_macro,
                                     linesearch, local, info, dirs, dvals,
                                     linear, ens)
    else:
        state = {}
        u, results = _newton(system, u, fixed, tol, maxiter, jit, solver,
                             constraints, verbose, inexact, state=state,
                             args=args, linesearch=linesearch, local=local,
                             linear=linear, least=least)
        if info is not None:
            info["iterations"] = state["iterations"]
            info["met"] = state["met"]
            info["residual"] = state["residual"]
        out = {obj: (a["grad"], a["flux"]) for obj, a in results
               if "flux" in a}
    _hold(results, live)
    return (u, out) if return_macro else u


class _macro_values:
    """Context: concrete controlled values (per Macro of 'found', None:
    from its attributes) for a solve inside _newton_ad; also of
    Dirichlet constraints (their values)."""

    def __init__(self, found, values):
        self.items = [(m, v) for m, v in zip(found, values) if v is not None]

    def __enter__(self):
        for m, v in self.items:
            m._override = np.asarray(v, dtype=float)
        return self

    def __exit__(self, *exc):
        for m, _ in self.items:
            m._override = None


class _param_values:
    """Context: concrete params (per MacroEnergy of 'ens', None: its
    own) for a solve inside _newton_ad."""

    def __init__(self, ens, values):
        self.items = [(e, v) for e, v in zip(ens, values) if v is not None]

    def __enter__(self):
        for e, v in self.items:
            e._override = tuple(v)
        return self

    def __exit__(self, *exc):
        for e, _ in self.items:
            e._override = None


def _eval_context():
    """JAX's evaluation context (concrete values computed directly, not
    through the transformations around); a private JAX function: none if
    it has changed."""
    try:
        from jax._src.core import eval_context
    except ImportError:
        import contextlib
        return contextlib.nullcontext()
    return eval_context()


def _zero_tangent(a):
    """A zero tangent of the primal 'a': of its dtype if it is a floating
    one (a float32 parameter needs a float32 tangent in jax.jvp, also
    under jax_enable_x64), else of the default float."""
    a = jnp.asarray(a)
    return jnp.zeros(a.shape, a.dtype if jnp.issubdtype(a.dtype, jnp.inexact)
                     else float)


def _newton_ad(system, u0, fixed, tol, maxiter, jit, solver, constraints,
               verbose, inexact, args, found, return_macro, linesearch=False,
               local=False, info=None, dirs=(), dvals=(), linear=False,
               ens=()):
    """
    newton for traced u, args or macro values (jax.grad, jax.jvp, ...):
    a jax.custom_jvp of the state (u, z, lam) (u the field, z the macro
    components, lam the Lagrange multipliers), the primal by _newton on
    concrete values, the tangent from F(u, z, lam; p) = 0,

        F_u = T^T (r + B^T lam),  F_z = D^T (r + B^T lam) + Bz^T lam - L,
        F_lam = g(u) + Bz z,

    (free components; r with dE/du of the MacroEnergy terms 'ens', F_z
    with their dE/dz; p: args, the fixed values of u, the controlled
    macro values, read from the Macro attributes, the Dirichlet values
    'dvals' of 'dirs', traced on u0's domain, the params of 'ens') by
    _border_tangent. The
    rule calls the custom_jvp again for the state, so higher orders
    work. (u, results, {Macro: (grad, flux)}, live), grad and flux from
    the state (traced); live: the results from it, when read
    (constraints._Live).
    """
    from fempy.constraints import _Live

    for m in found:
        m._check_controls()
    vals = [m._controls(jnp) if m._given_traced() else None
            for m in found]
    # the custom_jvp sees the values of u only, not its domain (a pytree
    # of arrays too: no derivatives with respect to the mesh here)
    base = jax.tree_util.tree_map(jax.lax.stop_gradient, u0)  # concrete
    coors = base.domain.coors                   # (eagerly) mesh
    holder = {"coors": None if _traced(coors) else np.asarray(coors)}
    # the traced Dirichlet values (others: None) and their dofs
    dvals = [v if _traced(v) else None for v in dvals]
    ddofs = [np.ravel(c.resolve(base)[1]) for c in dirs]
    # the traced params of the MacroEnergy terms (others: None)
    pv = [e.params if _traced(e.params) else None for e in ens]

    def field(x):
        return base._new(x)

    def run(x0, args, vals, dv, pv):
        u0 = field(x0)
        if _traced(x0, args, vals, dv, pv):
            raise ValueError(
                "newton: differentiable outside jax.jit only (jax.grad, "
                "jax.jvp, jax.jacfwd of a function calling newton)")

        state = {}
        # concrete values: evaluated outside the transformations (under
        # jax.vmap / jacfwd every compiled call of the solve went through
        # the batching rule's Python path)
        with _macro_values(found, vals), _macro_values(dirs, dv), \
                _param_values(ens, pv), _eval_context():
            u, results = _newton(system, u0, fixed, tol, maxiter, jit,
                                 _shared_solver(solver), constraints,
                                 verbose, inexact, state=state, args=args,
                                 linesearch=linesearch, local=local,
                                 linear=linear)
        ktan["K"] = state.pop("K", None)
        holder.update(results=results, **state)
        if info is not None:
            info["iterations"] = state["iterations"]
        return (jnp.asarray(u.data), jnp.asarray(state["z"], dtype=float),
                jnp.asarray(state["lam"], dtype=float))

    me = {}                     # nwt for its rule (see below)
    # K of an affine system's forward solve (linear): the rule's tangent,
    # not evaluated again. Not in the holder: _Spec keeps that one (the
    # compiled rule's cache), K would stay with it
    ktan = {}

    @jax.custom_jvp
    def nwt(u0, args, vals, dv, pv):
        return run(u0, args, vals, dv, pv)

    def rule(primals, tangents):
        x0, args, vals, dv, pv = primals
        dx0, dargs, dvals, ddv, dpv = tangents
        x, z, lam = me["nwt"](x0, args, vals, dv, pv)  # (outer derivatives)
        u, st = field(x), holder

        def zeros(t, p):
            return _zero_tangent(p) if isinstance(t, SymbolicZero) else t
        sz = (lambda t: isinstance(t, SymbolicZero))
        zero_u0 = sz(dx0)
        dvals = [None if v is None else zeros(t, v)
                 for t, v in zip(dvals, vals)]
        du0 = None if zero_u0 else dx0
        # the params of the energies (concrete where not traced) and their
        # tangents
        ps = tuple(e.params if p is None else p for e, p in zip(ens, pv))
        dps = tuple(jax.tree_util.tree_map(_zero_tangent, p)
            if t is None else jax.tree_util.tree_map(zeros, t, p, is_leaf=sz)
            for p, t in zip(ps, dpv))
        given = [(i, t) for i, t, v in zip(ddofs, ddv, dv)
                 if v is not None and not sz(t)]
        if given:           # the Dirichlet values: given at their dofs
            du0 = jnp.zeros(x.size, x.dtype) if du0 is None else \
                jnp.ravel(du0)
            for i, t in given:          # (a scatter of unique indices:
                m = np.zeros(x.size, bool)          # transposable)
                m[i] = True
                du0 = jnp.where(m, jnp.zeros(x.size, x.dtype).at[i].set(
                    jnp.ravel(t), unique_indices=True), du0)
            du0 = du0.reshape(x.shape)
            st = dict(st, user=np.union1d(
                st["user"], np.concatenate([i for i, _ in given])))
        # the forward solve's K for concrete primals (traced ones, an
        # outer derivative: K from the rule, differentiable in them)
        Kf = None if _traced(x0, args, vals, dv, pv) else ktan.get("K")
        if jit:                         # one compiled rule per structure
            # only the nonzero tangents of args go in (the mask: static),
            # the zeros made inside: one eager zeros_like per leaf of the
            # model was most of a rule's cost
            leaves = jax.tree_util.tree_leaves(dargs, is_leaf=sz)
            mask = tuple(not sz(t) for t in leaves)
            given = [t for t, m in zip(leaves, mask) if m]
            H = _rule_hierarchy(system, u, z, lam, args, st, solver, ps)
            du, dz, dlam = _RULE(_Spec(system, st, solver), mask, u, z, lam,
                                 args, given, du0, dvals, H, ps, dps,
                                 jnp.int32(st.get("owner", -1)), Kf)
        else:
            dargs = jax.tree_util.tree_map(zeros, dargs, args, is_leaf=sz)
            du, dz, dlam = _border_tangent(system, u, z, lam, args, dargs,
                                           du0, vals, dvals, st, solver,
                                           jit, ps=ps, dps=dps,
                                           owner=st.get("owner", -1), K=Kf)
        return (x, z, lam), (du, dz, dlam)

    nwt.defjvp(rule, symbolic_zeros=True)
    # the rule reaches nwt through 'me', emptied after the call (the rule
    # runs within it): no cycle nwt -> rule -> nwt, which kept the state,
    # the mesh and the solver (its factorization) of each differentiated
    # newton until a full garbage collection
    me["nwt"] = nwt
    try:
        x, z, lam = nwt(u0.data, args, vals, dvals, pv)
    finally:
        me.clear()
    u = u0._new(x)              # on the caller's domain (its derivatives)
    results = list(holder["results"])
    gl = tuple(holder.get("gl", ()))
    if gl:                      # (traced: after the concrete ones)
        from fempy.constraints import _globals_set
        nzm = holder["nzm"]
        rs = _at(_global_resultants, jit)(system, gl, field(x),
                                          _globals_set(gl, args, z[nzm:]))
        o = 0
        for g in gl:
            results.append((g, {"z": z[nzm + o:nzm + o + g.ncomp],
                                "resultant": rs[o:o + g.ncomp]}))
            o += g.ncomp
    ps, got = tuple(e.params for e in ens), []

    def state_out():            # (once: for return_macro and the live)
        if not got:
            got.append(
                _STATE_OUT(_Spec(system, holder, solver), field(x), z, lam,
                           args, ps) if jit else
                _state_out(system, field(x), z, lam, args, holder, ps))
        return got[0]
    out = state_out()[1] if return_macro else {}
    held = list(holder["results"])      # (the Globals': traced already)

    def compute():
        return _live_results(held, base, lam, holder, *state_out())
    return u, results, out, _Live(compute)


def _lag_functions(lags, u):
    """(g, hess): g(x) the constrained components of the Lagrange
    constraints at the field data x, flat; hess(x, lam) the sum of
    their 'hessian' terms (a Matrix) or None."""
    rows = [c._rows() for c in lags]
    sizes = [int(np.prod(c._shape(u))) if r is None else len(r)
             for c, r in zip(lags, rows)]

    def g(x):
        v = [jnp.ravel(jnp.asarray(c.g(u._new(x)))) for c in lags]
        v = [a if r is None else a[r] for a, r in zip(v, rows)]
        return jnp.concatenate(v) if v else jnp.zeros(0)
    if not any(c.hessian is not None for c in lags):
        return g, None

    def hess(x, lam):
        H = None
        for c, r, part in zip(lags, rows, jnp.split(
                lam, np.cumsum(sizes)[:-1])):
            if c.hessian is None:
                continue
            shape = c._shape(u)
            W = jnp.zeros(int(np.prod(shape)), lam.dtype)
            W = (W.at[r].set(part) if r is not None else part).reshape(
                shape)
            h = c.hessian(u._new(x), W)
            H = h if H is None else H + h
        return H
    return g, hess


def _phi(system, lags, u, args, lam):
    """r + B^T lam at the newton state (flat)."""
    r = system(u, *args)[0].data.reshape(-1)
    if lags:
        g, _ = _lag_functions(lags, u)
        r = r + jax.vjp(lambda y: g(y.reshape(u.shape)),
                        u.data.reshape(-1))[1](lam)[0]
    return r


def _dphi(system, lags, u, args, lam, du, dargs):
    """The tangent of r + B^T lam for (du, dargs), lam fixed."""
    return jax.jvp(lambda x, a: _phi(system, lags, u._new(x), a, lam),
                   (u.data, args), (du.reshape(u.shape), dargs))[1]


def _tangent_K(system, lags, u, args, lam):
    """K at the newton state (with the 'hessian' terms of lags)."""
    K = system(u, *args)[1]
    if lags:
        _, hess = _lag_functions(lags, u)
        if hess is not None:
            K = K + hess(u.data, lam)
    return K


def _constraint_B(lags, u, du):
    """(B, B du): the gradient of the constraints and its product."""
    g, _ = _lag_functions(lags, u)
    x = u.data.reshape(-1)

    def gf(y):
        return g(y.reshape(u.shape))
    return jax.jacrev(gf)(x), jax.jvp(gf, (x,), (du,))[1]


_JITTED = {f: jax.jit(f, static_argnums=(0, 1) if f is not _constraint_B
                      else (0,))
           for f in (_phi, _dphi, _tangent_K, _constraint_B)}


def _global_parts(system, gl, u, args, zg):
    """
    The Global unknowns' parts of newton's bordered system at (u, zg),
    'gl' a tuple of Globals: (R, scale, resultant) of their rows (all
    components) and, for the free ones (f), K_uz (n, f) = dr/dz (a jvp
    per component), K_zu (f, n) = dR/du and K_zz (f, f) = dR/dz (a vjp
    per row).
    """
    from fempy.constraints import _globals_rows, _globals_set
    free = np.concatenate([np.asarray(g.free, bool) for g in gl])
    fi = np.flatnonzero(free)
    x0 = jnp.ravel(u.data)

    def field(x):
        return u._new(x.reshape(u.shape))

    def res(z):
        return jnp.ravel(system(u, *_globals_set(gl, args, z))[0].data)

    def rows(x, z):
        R, sc, rs = _globals_rows(gl, field(x), _globals_set(gl, args, z))
        return R, (sc, rs)
    E = jnp.eye(zg.size, dtype=zg.dtype)[fi]
    R, back, (sc, rs) = jax.vjp(rows, x0, zg, has_aux=True)
    if fi.size == 0:
        n = x0.size
        return R, sc, rs, jnp.zeros((n, 0)), jnp.zeros((0, n)), \
            jnp.zeros((0, 0))
    Kuz = jax.vmap(lambda e: jax.jvp(res, (zg,), (e,))[1])(E).T
    Kzu, Kzz = jax.vmap(back)(E)
    return R, sc, rs, Kuz, Kzu, Kzz[:, fi]


def _global_rows_jvp(system, gl, u, args, du, dargs):
    """The tangent of the Globals' rows R at (u, args) along (du,
    dargs) (args with z set)."""
    from fempy.constraints import _globals_rows
    return jax.jvp(lambda x, a: _globals_rows(gl, u._new(x), a)[0],
                   (u.data, args), (du.reshape(u.shape), dargs))[1]


def _global_resultants(system, gl, u, args):
    """The resultants of the Globals' rows at (u, args)."""
    from fempy.constraints import _globals_rows
    return _globals_rows(gl, u, args)[2]


for _f in (_global_parts, _global_rows_jvp, _global_resultants):
    _JITTED[_f] = jax.jit(_f, static_argnums=(0, 1))


def _energy_terms(es, u, z, ps):
    """(r, fz, mag) of the MacroEnergy terms 'es' ((energy, offset)
    pairs) at the field u, the macro components z and the params ps:
    r = dE/du (flat), fz = dE/dz (nz,), mag the force scale of r."""
    from fempy.assembly import energy, functional, residual

    def H(e, o, z):
        b = jnp.asarray(e.macro._basis, z.dtype)
        return jnp.tensordot(z[o:o + b.shape[0]], b, 1)

    def total(z):
        return sum(functional(e.domain, e.psi, u, H(e, o, z), *p)
                   for (e, o), p in zip(es, ps))
    r = mag = 0.0
    for (e, o), p in zip(es, ps):
        ri, mi = residual(e.domain, energy(e.psi), u, H(e, o, z), *p,
                          magnitude=True)
        r, mag = r + jnp.ravel(ri.data), mag + jnp.ravel(mi)
    return r, jax.grad(total)(z), mag


def _energy_parts(es, u, z, ps):
    """
    The MacroEnergy terms of newton's bordered system at (u, z):
    (r, K, fz, K_uz, K_zz, mag): r = dE/du (flat), K = d2E/du2 (a
    Matrix), fz = dE/dz, K_uz = d2E/du dz (n, nz), K_zz = d2E/dz2 (nz,
    nz) (a jvp per component), mag the force scale of r.
    """
    from fempy.assembly import energy, tangent
    r, fz, mag = _energy_terms(es, u, z, ps)

    def rf(z):
        return _energy_terms(es, u, z, ps)[:2]
    E = jnp.eye(z.size, dtype=z.dtype)
    Kuz, Kzz = jax.vmap(lambda e: jax.jvp(rf, (z,), (e,))[1])(E)
    K = None
    for (e, o), p in zip(es, ps):
        b = jnp.asarray(e.macro._basis, z.dtype)
        Ki = tangent(e.domain, energy(e.psi), u,
                     jnp.tensordot(z[o:o + b.shape[0]], b, 1), *p)
        K = Ki if K is None else K + Ki
    return r, K, fz, Kuz.T, Kzz, mag


def _energy_jvp(es, u, z, ps, du, dz, dps):
    """The tangent (dr, dfz) of the MacroEnergy terms along (du, dz,
    dps)."""
    def f(x, z, ps):
        return _energy_terms(es, u._new(x.reshape(u.shape)), z, ps)[:2]
    return jax.jvp(f, (jnp.ravel(u.data), z, ps),
                   (jnp.ravel(du), dz, dps))[1]


for _f in (_energy_terms, _energy_parts, _energy_jvp):
    _JITTED[_f] = jax.jit(_f, static_argnums=(0,))


def _at(f, jit):
    """f, compiled once per system and constraints if 'jit'."""
    return _JITTED[f] if jit else f


class _Spec:
    """
    The static part of newton's derivative rule (system, constraints,
    solver, the state of _newton: dof sets, tie, macros, coordinates),
    hashed by a fingerprint of its contents: the compiled rule (_RULE) is
    reused while the structure of the problem stays the same.
    """

    def __init__(self, system, st, solver):
        import hashlib

        from fempy.constraints import _macro_key
        self.system, self.st, self.solver = system, st, solver
        h = hashlib.blake2b(digest_size=16)

        def add(a):
            a = np.ascontiguousarray(a)
            h.update(str((a.dtype, a.shape)).encode())
            h.update(a.tobytes())
        for key in ("fixed", "user", "Dall", "Bz"):
            add(st[key])
        Z = st["Z"]
        add(Z.free)
        for m in Z.macros:
            add(m._fixed)
            add(m._mult)
            add(np.array([Z.offset[id(m)], m._V]))
        tie = st["tie"]
        if tie is not None:
            for a in (tie.rep, tie.A, tie.fixed, tie._rfix, tie.D):
                add(a)
        if st["coors"] is not None and _amg_solver(solver):
            add(st["coors"])        # (the AMG near-nullspace only: other
            # solvers keep one rule when the coordinates are parameters)
        h.update(repr(st.get("sym")).encode())
        # the constraints by value (a cell built again: its own Macro,
        # Lagrange and MacroEnergy objects, equal ones) and the Macro
        # each drives by its place in Z.macros
        place = {id(m): i for i, m in enumerate(Z.macros)}

        def at(m):
            return None if m is None else place.get(id(m), id(m))
        self._key = (id(system),
                     tuple((c._key(), at(c.macro)) for c in st["lags"]),
                     tuple(g._key() for g in st.get("gl", ())),
                     tuple((e._key(), at(e.macro), o)
                           for e, o in st.get("es", ())),
                     _solver_key(solver),
                     tuple(_macro_key(m) for m in Z.macros), h.digest())

    def __hash__(self):
        return hash(self._key)

    def __eq__(self, other):
        return isinstance(other, _Spec) and self._key == other._key


def _rule_core(spec, mask, u, z, lam, args, given, du0, dvals, H, ps=(),
               dps=(), owner=-1, K=None):
    leaves, treedef = jax.tree_util.tree_flatten(args)
    given = iter(given)
    dargs = jax.tree_util.tree_unflatten(treedef, [
        next(given) if m else _zero_tangent(a)
        for a, m in zip(leaves, mask)])
    return _border_tangent(spec.system, u, z, lam, args, dargs, du0, None,
                           dvals, spec.st, spec.solver, True, H, ps, dps,
                           owner=owner, K=K)


def _rule_solver(solver, st):
    """The solver of the derivative rule: CG with the symmetry detected
    at the solution (K is traced in the compiled rule)."""
    f, owned = _linear_solver(solver)
    if isinstance(f, CG) and f.symmetric is None and \
            st.get("sym") is not None:
        import copy
        f = copy.copy(f)
        f.symmetric = st["sym"]
    return f, owned


def _rule_hierarchy(system, u, z, lam, args, st, solver, ps=()):
    """The AMG hierarchy of CG(precond="amg") at the solution, set up
    eagerly for the compiled rule from the value of K (also under an
    outer derivative); None otherwise (inside jax.jit: set up inside,
    traced)."""
    f, _ = _rule_solver(solver, st)
    if not isinstance(f, CG) or f.precond != "amg":
        return None
    K = _JITTED[_tangent_K](system, tuple(st["lags"]), u, args, lam)
    if st.get("es"):
        K = K + _JITTED[_energy_parts](st["es"], u, z[:st["Z"].nz], ps)[1]
    K = Matrix(jax.lax.stop_gradient(K.data), K.pattern)  # (a
    if _traced(K.data):             # preconditioner: no derivatives)
        return None
    free = np.asarray(_host_free(K, st["fixed"]), bool)
    sym = bool(K.is_symmetric()) if f.symmetric is None else f.symmetric
    return f._hierarchy(K, free, st["tie"], st["coors"], bool(sym))


_RULE = jax.jit(_rule_core, static_argnums=(0, 1))


def _state_out_core(spec, u, z, lam, args, ps=()):
    r, out = _state_out(spec.system, u, z, lam, args, spec.st, ps)
    return r, [out[m] for m in spec.st["Z"].macros]


def _STATE_OUT(spec, u, z, lam, args, ps=()):
    """_state_out compiled once per structure."""
    r, vals = _STATE_OUT_JIT(spec, u, z, lam, args, ps)
    return r, dict(zip(spec.st["Z"].macros, vals))


_STATE_OUT_JIT = jax.jit(_state_out_core, static_argnums=(0,))


def _border_tangent(system, u, z, lam, args, dargs, du0, vals, dvals, st,
                    solver, jit, H=None, ps=(), dps=(), together=False,
                    owner=-1, K=None):
    """
    The tangent (du, dz, dlam) of the newton state at (u, z, lam) for
    the tangents of args, of u at its fixed dofs (du0, None: zero), of
    the given macro values and of the params of the MacroEnergy terms
    (ps, dps); st: the state of _newton (fixed dofs, tie, macros, ...);
    K: the tangent at the solution if known (an affine system's, from its
    forward solve), else evaluated. Bordered system by its Schur
    complement: y = S(K) C (a transposable solve, _HostLinear.tangent or
    CG) for the field. together: the
    columns of the border and the right-hand side in one solve (one
    factorization; the tangents then not transposable: not for a
    derivative rule, e.g. batched apparent tensors).
    """
    from fempy.constraints import _globals_get, _globals_set
    Z, tie, lags = st["Z"], st["tie"], st["lags"]
    n = int(np.prod(u.shape))
    dtype = u.data.dtype
    zfree = Z.free
    # the Global unknowns z[nzm:]: set in args at the solution; their
    # given components' tangents from dargs, the free ones' (the start)
    # zeroed
    gl, nzm = tuple(st.get("gl", ())), st.get("nzm", Z.nz)
    if gl:
        gfree = np.concatenate([np.asarray(g.free, bool) for g in gl])
        gi = np.flatnonzero(gfree)
        args = _globals_set(gl, args, z[nzm:])
        dzg = jnp.where(gfree, 0.0, _globals_get(gl, dargs))
        dargs = _globals_set(gl, dargs, dzg)
    else:
        gi = np.zeros(0, np.intp)
    nyf = gi.size
    Dall = jnp.asarray(st["Dall"], dtype)
    Bz = jnp.asarray(st["Bz"], dtype)
    Df, Dx = Dall[:, zfree], Dall[:, ~zfree]
    Bzf, Bzx = Bz[:, zfree], Bz[:, ~zfree]
    nzf, m = int(zfree.sum()), Bz.shape[0]
    # the given macro values: fixed components move z, free ones the load
    dzx = jnp.zeros(Z.nz, dtype)
    dload = jnp.zeros(Z.nz, dtype)
    for mc, dv in zip(Z.macros, dvals):
        if dv is None:
            continue
        o = Z.offset[id(mc)]
        sl = slice(o, o + mc.ncomp)
        dzx = dzx.at[sl].set(jnp.where(mc._fixed, dv, 0.0))
        dload = dload.at[sl].set(jnp.where(mc._fixed, 0.0,
                                           mc._mult * mc._V * dv))
    du_p = Dx @ dzx[~zfree]
    if du0 is not None:             # the given values at the fixed dofs
        mask = np.zeros(n, bool)
        mask[st["user"]] = True
        if tie is not None:         # those of representatives, then T
            k = tie.k
            rep = np.repeat(tie.rep, k) * k + np.tile(np.arange(k),
                                                      tie.nnode)
            mask &= rep == np.arange(n)
            mask[tie._rfix] = False     # (values from the fixed dofs of
            Tf, _ = _tie_maps(tie.jax, k)       # their tied nodes)
            d0 = du0.reshape(-1)
            row, src, wt = tie._rmap
            dr = jnp.zeros(tie._rfix.size, dtype).at[row].add(wt * d0[src])
            du_p = du_p + Tf(jnp.where(mask, d0, 0.0).at[tie._rfix].set(
                dr, unique_indices=True))
        else:
            du_p = du_p + jnp.where(mask, du0.reshape(-1), 0.0)

    lags = tuple(lags)
    dphi = _at(_dphi, jit)(system, lags, u, args, lam, du_p, dargs)
    if K is None:
        K = _at(_tangent_K, jit)(system, lags, u, args, lam)
    es = st.get("es", ())
    if es:                  # the energies: their terms in dphi, K, F_z
        zm = z[:Z.nz]
        _, KE, _, Kuz, Kzz, _ = _at(_energy_parts, jit)(es, u, zm, ps)
        drE, dfzE = _at(_energy_jvp, jit)(es, u, zm, ps, du_p, dzx, dps)
        dphi, K = dphi + drE, K + KE
        Kuzf, Kzzf = Kuz[:, zfree], Kzz[np.ix_(zfree, zfree)]
    else:
        dfzE = jnp.zeros(Z.nz, dtype)
        Kuzf, Kzzf = jnp.zeros((n, nzf), dtype), jnp.zeros((nzf, nzf), dtype)
    if nyf:
        parts = _at(_global_parts, jit)(system, gl, u, args, z[nzm:])
        Kuy, Kyu, Kyy = parts[3:]
        dR = _at(_global_rows_jvp, jit)(system, gl, u, args, du_p, dargs)
    else:
        Kuy, Kyu, Kyy = (jnp.zeros((n, 0), dtype), jnp.zeros((0, n), dtype),
                         jnp.zeros((0, 0), dtype))
        dR = jnp.zeros(0, dtype)
    free = _host_free(K, st["fixed"])
    f, owned = _rule_solver(solver, st)
    coors = st["coors"]

    def S(C, token=-1):             # T (T^T K T)^-1 T^T C, the tangent
        if isinstance(f, CG):
            return f._solve(K, C, free, tie, coors, H)
        return _host_linear_for(solver, K, tie, coors).tangent(
            K.data, C, free, token)

    def Sp(C):                      # the same for the primal columns P:
        if isinstance(f, CG):       # (columns, token of a kept solve)
            return f._solve(K, C, free, tie, coors, H), -1
        lin = _host_linear_for(solver, K, tie, coors)
        if _traced(K.data, C):      # an outer derivative: differentiable
            return lin.apply(K, C, free), -1
        X, token = lin(K.data, np.asarray(C), free, keep=True)
        return jnp.asarray(X), token  # (one factorization for both)
    rho1 = -dphi
    if nzf + nyf + m == 0:
        du_s = S(rho1[:, None], owner)[:, 0]
        w = jnp.zeros(0, dtype)
    else:
        if m:
            B, dg = _at(_constraint_B, jit)(lags, u, du_p)
            dg = dg + Bzx @ dzx[~zfree]
        else:
            B, dg = jnp.zeros((0, n), dtype), jnp.zeros(0, dtype)
        rho2 = -(Df.T @ dphi + dfzE[zfree] - dload[zfree])
        rho3 = -dg
        rhoy = -dR[gi]
        KDf = K @ Df + Kuzf if nzf else jnp.zeros((n, 0), dtype)
        P = jnp.concatenate([KDf, Kuy, B.T], 1)
        # apart: y0 is linear in the tangents, Y not (reverse mode)
        if together and not isinstance(f, CG):
            X, _ = Sp(jnp.concatenate([P, rho1[:, None]], 1))
            Y, y0 = X[:, :-1], X[:, -1]
        else:
            Y, token = Sp(P)
            y0 = S(rho1[:, None], token)[:, 0]

        def Q(y):
            Ky = K @ y
            return jnp.concatenate([Df.T @ Ky + Kuzf.T @ y, Kyu @ y, B @ y],
                                   0)
        S0 = jnp.block([
            [Df.T @ KDf + Kuzf.T @ Df + Kzzf, Df.T @ Kuy,
             Df.T @ B.T + Bzf.T],
            [Kyu @ Df, Kyy, jnp.zeros((nyf, m), dtype)],
            [B @ Df + Bzf, jnp.zeros((m, nyf), dtype),
             jnp.zeros((m, m), dtype)]])
        w = jnp.linalg.solve(S0 - Q(Y), jnp.concatenate([rho2, rhoy, rho3])
                             - Q(y0))
        du_s = y0 - Y @ w + Df @ w[:nzf]
    dz = dzx.at[np.flatnonzero(zfree)].set(w[:nzf])
    if gl:
        dz = jnp.concatenate([dz, dzg.at[gi].set(w[nzf:nzf + nyf],
                                                 unique_indices=True)])
    return (du_p + du_s).reshape(u.shape), dz, w[nzf + nyf:]


def _state_out(system, u, z, lam, args, st, ps=()):
    """(r, {Macro: (grad, flux)}) from the newton state (JAX,
    differentiable): r the residual with the forces B^T lam of the
    Lagrange constraints (and dE/du of the MacroEnergy terms, their
    params 'ps'), flat: the reactions; flux from them, D^T r + Bz^T lam
    (+ dE/dz)."""
    Z, lags = st["Z"], st["lags"]
    dtype = u.data.dtype
    jit = st.get("jit", True)
    if st.get("gl"):            # (the Globals: at the solution)
        from fempy.constraints import _globals_set
        args = _globals_set(tuple(st["gl"]), args, z[st["nzm"]:])
    r = _at(_phi, jit)(system, tuple(lags), u, args, lam)
    fz = jnp.asarray(st["Bz"], dtype).T @ lam
    if st.get("es"):
        rE, fzE, _ = _at(_energy_terms, jit)(st["es"], u, z[:Z.nz], ps)
        r, fz = r + rE, fz + fzE
    fz = fz + jnp.asarray(st["Dall"], dtype).T @ r
    out = {}
    for mc in Z.macros:
        o = Z.offset[id(mc)]
        sl = slice(o, o + mc.ncomp)
        basis = jnp.asarray(mc._basis, dtype)
        out[mc] = (jnp.tensordot(z[sl], basis, 1),
                   jnp.tensordot(fz[sl] / (mc._mult * mc._V), basis, 1))
    return r, out


def _live_results(results, u, lam, st, r, macros):
    """The results of a solve (as _results) traced: per (constraint,
    attributes) of 'results' a dict; r, macros: _state_out."""
    from fempy.constraints import Dirichlet, Global, Lagrange, Macro
    ties = [c for c, _ in results
            if not isinstance(c, (Dirichlet, Global, Lagrange, Macro))]
    forces = dict(zip(map(id, ties), st["tie"].forces(r))) if ties else {}
    sizes = [int(np.prod(c._shape(u))) if c._rows() is None
             else len(c._rows()) for c in st["lags"]]
    parts = {id(c): p for c, p in zip(st["lags"], jnp.split(
        lam, np.cumsum(sizes)[:-1]) if sizes else [])}
    out = []
    for c, _ in results:
        if isinstance(c, Dirichlet):
            got = {"reaction": r[c._resolve(u, values=False)[1]]}
        elif isinstance(c, Lagrange):
            got = {"lam": c._shaped(parts[id(c)], u)}
        elif isinstance(c, Macro):
            got = dict(zip(("grad", "flux"), macros[c]))
        else:
            got = {"lam": forces.get(id(c))}
        out.append(got)
    return out


_MAX_HALVINGS = 10


def _norm(v):
    """The 2-norm of v that does not overflow where its entries are
    finite (np.linalg.norm squares them: inf from |v| ~ 1e154)."""
    with np.errstate(over="ignore"):    # (handled)
        n = np.linalg.norm(v)
    if np.isinf(n) and np.all(np.isfinite(v)):
        m = np.max(np.abs(v))
        n = m * np.linalg.norm(v / m)
    return n


def _forcing(eta, res, res_prev, floor, gamma=0.9, alpha=2.0, eta0=0.1,
             eta_max=0.1):
    """
    Eisenstat-Walker (choice 2) relative tolerance of the next linear
    solve; 'eta' the previous one (None: first step), 'floor' the lowest
    useful value (no oversolving below the Newton tolerance).
    """
    if eta is None:
        e = eta0
    else:
        e = gamma * (res / res_prev) ** alpha
        safe = gamma * eta ** alpha
        if safe > 0.1:
            e = max(e, safe)
    return max(min(e, eta_max), floor)


@jax.jit
def _abs_product(K, x):
    """|K| |x| (x flat): the scale of the round-off of K x."""
    return K.replace(data=jnp.abs(K.data)) @ jnp.abs(jnp.ravel(x))


_SETUP = ("constraints", "gl", "gfree", "ngf", "ens", "ps", "dirs", "user",
          "u", "fixed", "lags", "ties", "Z", "nzm", "es", "z", "zfree",
          "tie", "lift", "u_new", "Dall", "D", "gfns", "hfns", "sizes",
          "Bz", "lam", "border")


def _newton_setup(u, fixed, constraints, args, jit):
    """
    The static part of a newton call, before any evaluation of the
    system (a dict, keys _SETUP): the constraints expanded, the Globals
    (gl, their free components gfree, ngf of them), the MacroEnergy
    terms (ens, their params ps, es: with their offsets in z), the
    Dirichlet constraints (dirs) and the fixed dofs whose values come
    from u (user), u with the Dirichlet values and projected onto the
    ties, the fixed dofs (with the ties' and Dirichlet's), the Lagrange
    constraints (lags: gfns, hfns, the sizes of their rows, Bz, the
    starting multipliers lam), the ties (ties, the reduction tie), the
    macro components (Z, nzm of them; z: with the Globals', zfree), the
    lifting (lift: the jump of the prescribed values from the given u,
    None: none; u_new: the start with it, u the given one projected),
    Dall = d u / d z (D: of the free components) and whether the system
    is bordered.
    """
    from fempy.constraints import (Dirichlet, Global, Lagrange, Macro,
                                   MacroEnergy, _apply_dirichlet, _expand,
                                   _globals_get, _Macros, _Reduction)
    constraints = _expand(constraints)
    # global unknowns of the system: z[nzm:] (after the macro components)
    gl = tuple(c for c in constraints if isinstance(c, Global))
    gfree = np.concatenate([np.asarray(g.free, bool) for g in gl]) \
        if gl else np.zeros(0, bool)
    ngf = int(gfree.sum())
    # energies coupled to the macro components (MacroEnergy): their terms
    # added to the system's, their parts 'ep' (fz, K_uz, K_zz)
    ens = [c for c in constraints if isinstance(c, MacroEnergy)]
    ps = tuple(e._params() for e in ens)
    dirs = [c for c in constraints if isinstance(c, Dirichlet)]
    user = np.asarray(fixed, dtype=np.intp)
    if dirs:                        # their values are not those of u
        user = np.setdiff1d(user, np.concatenate(
            [np.ravel(c.resolve(u)[1]) for c in dirs]))
    u_old = u
    u, fixed = _apply_dirichlet(dirs, u, fixed)
    lags = [c for c in constraints if isinstance(c, Lagrange)]
    ties = [c for c in constraints if not isinstance(
        c, (Lagrange, Macro, MacroEnergy, Dirichlet, Global))]
    Z = _Macros(constraints, u)
    nzm = Z.nz
    es = tuple((e, Z.offset[id(e.macro)]) for e in ens)
    z = np.r_[Z.z, np.asarray(_globals_get(gl, args), float)] if gl \
        else Z.z.copy()
    zfree = np.r_[Z.free, gfree]
    ndof = int(np.prod(u.shape))
    tie = None
    start = u_old
    if ties:
        tie = _Reduction(ties, u, fixed, Z)
        start = tie.project(u_old, Z.z_old, keep=True)
        u, fixed = tie.project(u, z[:nzm]), tie.fixed
    # lifting: newton starts from the given u (the previous solution, with
    # the previous Dirichlet values and macro gradient) and brings in the
    # change of the prescribed values, the jump 'lift' to the constrained
    # start u, by the linear first step: K du = -(r + K lift) (and
    # B du = -(g + B lift)), not by evaluating the system at the jump
    lift = np.asarray(u.data - start.data, dtype=float).reshape(-1)
    u_new = None
    if np.any(lift):
        u_new, u = u, start
    else:
        lift = None
    Dall = tie.D if tie is not None else np.zeros((ndof, Z.nz))
    D = Dall[:, Z.free]
    gfns = [c._fn(jit) for c in lags]
    hfns = [None if c.hessian is None else
            (jax.jit(c.hessian) if jit else c.hessian) for c in lags]
    sizes = [int(np.prod(c._shape(u))) if c._rows() is None
             else len(c._rows()) for c in lags]
    Bz = np.concatenate([c._bz(n, Z) for c, n in zip(lags, sizes)]) \
        if lags else np.zeros((0, Z.nz))
    lam = np.concatenate(
        [np.zeros(n) if c.lam is None else _flat_lam(c, n)
         for c, n in zip(lags, sizes)]) if lags else np.zeros(0)
    border = bool(lags) or D.shape[1] > 0 or ngf > 0
    out = dict(locals())
    return {k: out[k] for k in _SETUP}


def _newton(system, u, fixed, tol, maxiter, jit, solver, constraints,
            verbose, inexact=False, state=None, args=(), linesearch=False,
            local=False, linear=False, least=0):
    """
    newton without side effects: (u, [(object, {attribute: value})]) with
    the multipliers and macro results to store; 'state' (a dict) gets
    the final fixed dofs 'fixed', the tie 'tie' and the fixed dofs whose
    values come from u 'user' (for _newton_ad).
    """
    from fempy.constraints import _globals_set
    jitted = jax.jit(system) if jit and not getattr(
        system, "_jitted", False) else system  # (cached; or jits itself)
    S = _newton_setup(u, fixed, constraints, args, jit)
    (constraints, gl, gfree, ngf, ens, ps, dirs, user, u, fixed, lags,
     ties, Z, nzm, es, z, zfree, tie, lift, u_new, Dall, D, gfns, hfns,
     sizes, Bz, lam, border) = (S[k] for k in _SETUP)
    gp = None                       # (their parts at the last evaluation)
    ep = None

    def fn(u):
        nonlocal gp, ep
        if not gl:
            out = jitted(u, *args)
        else:
            a = _globals_set(gl, args, jnp.asarray(z[nzm:]))
            out = jitted(u, *a)
            gp = [np.asarray(x) for x in _at(_global_parts, jit)(
                system, gl, u, a, jnp.asarray(z[nzm:]))]
        if not ens:
            return out
        r, K, *sc = out
        rE, KE, *rest = _at(_energy_parts, jit)(es, u, jnp.asarray(
            z[:nzm], dtype=float), ps)
        ep = [np.asarray(x, dtype=float) for x in rest]
        r = r._new(r.data + rE.reshape(r.shape))
        if sc:
            sc = [np.asarray(sc[0], dtype=float).reshape(-1) + ep[3]]
        return (r, K + KE, *sc)
    lin, owned = _eager_solver(solver)
    nfact = getattr(lin, "factorizations", None)
    free = r0 = g0 = None
    gres = 0.0
    inexact = inexact and isinstance(lin, (CG, AMG))
    base_tol = lin.tol if inexact else None
    eta = res_prev = step = None
    singular = 0                    # (plain solves of a singular matrix)
    if linesearch and lags:
        raise ValueError("newton: linesearch is not for Lagrange "
                         "constraints")
    ls_ref = None                   # the residual norm before the step
    amax = None                     # the force scale of the residual
    floor0 = None                   # its round-off floor at the start

    wscale = None                   # local: the tolerance of each dof

    def weighted(v, ws=None):       # (local: each dof by its tolerance:
        ws = wscale if ws is None else ws   # rows of mixed units alike)
        if ws is not None:
            v = v / np.where(ws > 0, ws, 1.0)
        return _norm(v)

    def grows():                    # the free rows of the Globals
        return gp[0][gfree] if gl else np.zeros(0)

    def efz():                      # dE/dz of the MacroEnergy terms
        return ep[0] if ens else 0.0

    def rvec(r):                    # (as rf below, without multipliers)
        rv = np.asarray(r.data, dtype=float).reshape(-1)
        ru = tie.T.T @ rv if tie is not None else rv
        fz = Dall.T @ rv + efz()
        return np.r_[ru[free], (fz - Z.load)[Z.free], grows()]

    def scale_of(sc):               # the force scale at the free dofs
        av = np.abs(np.asarray(sc[0], dtype=float).reshape(-1))
        au = abs(tie.T).T @ av if tie is not None else av
        az = np.abs(Dall).T @ av + np.abs(Z.load) + np.abs(efz())
        return np.r_[au[free], az[Z.free],
                     gp[1][gfree] if gl else np.zeros(0)]

    def worse(r, sc, alpha):        # the line search's test of a trial
        if not np.all(np.isfinite(rvec(r))):
            return True             # (not finite: never accepted)
        if wscale is None:
            return _norm(rvec(r)) > (1 - 1e-4 * alpha) * ls_ref
        ws = wscale if not sc else np.maximum(wscale, tol * scale_of(sc))
        return weighted(rvec(r), ws) > (1 - 1e-4 * alpha) * weighted(
            rf_prev, ws)            # (both on the trial's scale too)
    r = K = None                    # (linear: kept from the evaluation)
    try:
        extra = int(lift is not None)
        for it in range(maxiter + 1 + extra):
            updated = linear and step is not None and not border \
                and not ens         # (dE/dz evaluated)
            if updated:
                r = r._new(r.data + (K @ step[1]).data)  # (affine: exact)
            else:
                r, K, *sc = fn(u)
            lifting = extra and it == 0
            alpha = 1.0             # step halving where the residual is
            while step is not None and not bool(       # not finite (e.g.
                    jnp.all(jnp.isfinite(r.data))):    # inverted elements)
                alpha /= 2
                if alpha < 2.0 ** -_MAX_HALVINGS:
                    raise ConvergenceError(
                        f"newton: residual not finite after "
                        f"{_MAX_HALVINGS} step halvings (iteration {it})"
                        + _singular_hint(singular))
                u0, du, z0, dz, lam0, lam1 = step
                u = u0 + alpha * du
                z = z0 + alpha * dz
                lam = lam0 + alpha * (lam1 - lam0)
                if verbose:
                    print(f"newton {it}: step halved to {alpha:g}")
                r, K, *sc = fn(u)
            alpha_ok = alpha            # (the largest step with a finite r)
            while ls_ref is not None and alpha > 2.0 ** -_MAX_HALVINGS \
                    and worse(r, sc, alpha):
                alpha /= 2                  # (line search)
                u0, du, z0, dz, lam0, lam1 = step
                u = u0 + alpha * du
                z = z0 + alpha * dz
                if verbose:
                    print(f"newton {it}: line search, step {alpha:g}")
                r, K, *sc = fn(u)
                if alpha <= 2.0 ** -_MAX_HALVINGS and worse(r, sc, alpha):
                    # no decrease along du (a kink at u0, e.g. |eps| at
                    # zero strain): the full step (the largest with a
                    # finite residual), newton goes on from it
                    u, z = u0 + alpha_ok * du, z0 + alpha_ok * dz
                    if verbose:
                        print(f"newton {it}: line search failed, "
                              "full step")
                    r, K, *sc = fn(u)
                    break
            for c, hf, part in zip(lags, hfns, np.split(
                    lam, np.cumsum(sizes)[:-1]) if lags else []):
                if hf is not None and np.any(part):
                    K = K + hf(u, jnp.asarray(c._weights(part, u)))
            if free is None:
                free = np.ones(K.shape[0], bool)
                free[np.asarray(fixed, dtype=np.intp)] = False
                free &= K.active
            rv = np.asarray(r.data, dtype=float).reshape(-1)
            if sc:                  # the force scale (running maximum)
                scale = scale_of(sc)
                amax = scale if amax is None else np.maximum(amax, scale)
            B = g = None
            if lags:
                hB = [c._eval(f, u) for c, f in zip(lags, gfns)]
                B = jnp.concatenate([b for _, b in hB])
                g = np.asarray(jnp.concatenate([h for h, _ in hB])) + \
                    Bz @ z[:nzm]
                rv = rv + np.asarray(B).T @ lam
                gres = float(_norm(g))
                _check_gradients(np.asarray(B), Bz, tie, free, Z.free, lags,
                                 sizes)
                g0 = gres if g0 is None else g0
            fz = Dall.T @ rv + Bz.T @ lam + efz()   # reactions on z
            hfz = efz()                 # (dE/dz, linearized when lifting)
            ru = tie.T.T @ rv if tie is not None else rv
            hg = grows()
            rf = np.r_[ru[free], (fz - Z.load)[Z.free], hg]
            res = _norm(rf)
            if lifting:
                g0 = None
            else:
                r0 = res if r0 is None else r0
            if verbose:
                print(f"newton {it}{' (lift)' if lifting else ''}: "
                      f"|r| = {res:.3e}" +
                      (f"  |g| = {gres:.3e}" if lags else ""))
            # a residual or a force scale that is not finite never passes
            # (inf <= tol inf, e.g. staggered sweeps that diverge to
            # overflow); at the start it ends the solution: no step to
            # halve
            finite = bool(np.isfinite(res) and np.isfinite(gres) and (
                amax is None or np.all(np.isfinite(amax))))
            if not finite and it == 0:
                raise ConvergenceError(
                    f"newton: residual not finite at the start (|r| = "
                    f"{res:.3e}" + (f", |g| = {gres:.3e})" if lags else ")"))
            if lifting or not finite:
                done = False
            elif amax is None:
                done = res <= tol * max(1.0, r0)
            else:
                # relative to the force scale, or round-off: 100 eps |K||u|
                # (all terms ~ 0, e.g. a steady state without flow), at
                # most that of the start: a floor risen with u is no
                # solution (a singular K at a limit load: |u| ~ 1e12, the
                # round-off swamps the loads). 'local': or at most tol
                # times the largest force, which no more swamps the loads
                # (a start u = 0 has no round-off: the dofs whose terms all
                # vanish, e.g. the flow in a closed body, never passed)
                def roundoff():
                    nonlocal floor0
                    kv = np.asarray(_abs_product(K, u.data), dtype=float)
                    ku = abs(tie.T).T @ kv if tie is not None else kv
                    kz = np.abs(Dall).T @ kv
                    fl = 100 * np.finfo(float).eps * np.r_[
                        ku[free], kz[Z.free],
                        gp[1][gfree] if gl else np.zeros(0)]
                    floor0 = fl if floor0 is None else floor0
                    cap = np.maximum(floor0, tol * np.max(
                        amax, initial=0.0)) if local else floor0
                    return np.minimum(fl, cap)
                if floor0 is None:
                    roundoff()
                if local:
                    if linesearch:      # (its measure: r / the tolerance)
                        wscale = np.maximum(tol * amax, roundoff())
                        done = bool(np.all(np.abs(rf) <= wscale))
                    else:
                        done = bool(np.all(np.abs(rf) <= tol * amax)) or \
                            bool(np.all(np.abs(rf) <= np.maximum(
                                tol * amax, roundoff())))
                else:
                    done = res <= tol * _norm(amax) or \
                        res <= _norm(roundoff())
            if updated and not done:    # (evaluated at u: its scale)
                linear = False
                continue
            met = not lifting and done and (
                not lags or gres <= tol * max(1.0, g0))
            if it == 0:
                met0 = bool(met)        # (the start passes the test)
            if met and it >= least:
                if state is not None:
                    state["met"] = met0
                    sym = None              # (CG in the rule: K traced)
                    if isinstance(lin, CG) and lin.symmetric is None:
                        sym = bool(K.is_symmetric())
                    state.update(fixed=fixed, tie=tie, user=user, Z=Z,
                                 z=z.copy(), lam=np.array(lam, float),
                                 Dall=Dall, Bz=Bz, lags=lags, jit=jit,
                                 sym=sym, iterations=it,
                                 residual=r, gl=gl, nzm=nzm, es=es, ps=ps)
                    if linear and not (lags or ens or gl or border):
                        # an affine system (still linear: its residual
                        # test passed): K of its evaluation is the tangent
                        # at the solution, for the derivative rule
                        state["K"] = K
                    # this call's token: its solver for the tangent
                    # solves (_run_solver), and the solver's factorization
                    # owned by this solve if made here: its tangent solves
                    # may refine with it (not with another problem's, e.g.
                    # the previous cell's)
                    state["owner"] = token = next(_TOKENS) % (1 << 31)
                    _run_solver_set(token, lin)
                    if nfact is not None and \
                            getattr(lin, "factorizations", None) != nfact:
                        lin._owner = token
                if gl and gp is None:   # (none free: the resultants)
                    a = _globals_set(gl, args, jnp.asarray(z[nzm:]))
                    gp = [np.asarray(x) for x in _at(_global_parts, jit)(
                        system, gl, u, a, jnp.asarray(z[nzm:]))]
                out = _results(constraints, ties, lags, dirs, tie, rv,
                               lam, sizes, Z, z[:nzm], fz, u)
                o = nzm
                for g in gl:
                    sl = slice(o - nzm, o - nzm + g.ncomp)
                    out.append((g, {"z": z[o:o + g.ncomp].copy(),
                                    "resultant": gp[2][sl].copy()}))
                    o += g.ncomp
                return u, out
            if it < maxiter + extra:
                if lifting:         # the jump of the prescribed values
                    r = r._new(r.data + jnp.reshape(
                        K @ jnp.asarray(lift, r.data.dtype), r.shape))
                    if lags:
                        g = g + np.asarray(B) @ lift
                    if ngf:
                        hg = hg + gp[4] @ lift
                    if ens:
                        hfz = hfz + ep[1].T @ lift
                    u = u_new       # (halvings keep the new values)
                elif inexact:
                    target = tol * (max(1.0, r0) if amax is None
                                    else _norm(amax))
                    eta = _forcing(eta, res, res_prev, max(
                        base_tol, 0.5 * target / max(res, 1e-300)))
                    lin.tol = eta
                    res_prev = res
                dz = np.zeros_like(z)
                lam0 = lam
                if border:
                    du, dzf, lam = _solve_border(
                        K, r, fixed, lin, tie, D, B, Bz[:, Z.free], g,
                        D.T @ np.asarray(r.data, float).reshape(-1)
                        + (hfz[Z.free] if ens else 0.0) - Z.load[Z.free],
                        (gp[3], gp[4], gp[5], hg) if ngf else None,
                        (ep[1][:, Z.free], ep[2][np.ix_(Z.free, Z.free)])
                        if ens else None)
                    dz[zfree] = dzf
                else:
                    with _watch() as w:
                        du = _solve(K, r, fixed, solver=lin, tie=tie)
                    if w.singular:
                        singular += 1
                        if linear:      # (no newton test catches it)
                            raise _singular_step()
                step = (u, du, z.copy(), dz, lam0, lam)
                # (no search from a state that passes the test, 'least':
                # its residual is round-off, no step reduces it)
                ls_ref = _norm(rf) if linesearch and not \
                    lifting and not met else None
                rf_prev = rf
                u = u + du
                z = z + dz
    finally:
        if inexact:
            lin.tol = base_tol
        if owned:
            lin.free()
    raise ConvergenceError(f"newton: no convergence in {maxiter} "
                           f"iterations (|r| = {res:.3e}" +
                           (f", |g| = {gres:.3e})" if lags else ")") +
                           _singular_hint(singular))


def _singular_hint(count):
    """The note of a ConvergenceError of newton whose tangent was singular
    in 'count' iterations."""
    if not count:
        return ""
    return (f"; the tangent was singular in {count} iteration"
            f"{'s' if count > 1 else ''} (a mechanism, or the supports do "
            "not prevent a rigid-body motion?)")


def _check_gradients(B, Bz, tie, free, zfree, lags, sizes):
    """
    Error if a constraint has no gradient on the unknowns (free dofs and
    macro components): the linearization B du = -g cannot be solved
    (e.g. g = int u^2 - c at u = 0, a stationary point of g).
    """
    Bu = B if tie is None else np.asarray((tie.T.T @ B.T).T)
    rn = np.sqrt((Bu[:, free] ** 2).sum(1) + (Bz[:, zfree] ** 2).sum(1))
    bad = rn <= 1e-12 * rn.max(initial=0)
    if bad.any():
        i = int(np.flatnonzero(bad)[0])
        c = int(np.searchsorted(np.cumsum(sizes), i, side="right"))
        raise ValueError(
            f"the gradient of {lags[c]} (component {i - sum(sizes[:c])}) "
            "vanishes at the current u: a stationary point of the "
            "constraint (e.g. int u^2 at u = 0), or it does not depend on "
            "the free dofs; start from another u")


def _flat_lam(c, n):
    """Stored multipliers of Lagrange 'c' as the flat (n,) unknowns."""
    from fempy.constraints import Macro
    lam = np.asarray(c.lam, dtype=float)
    t = c.macro
    if isinstance(t, Macro):        # tensor -> components (times mult)
        first = t._basis.reshape(t.ncomp, -1).argmax(1)
        return lam.reshape(-1)[first] * t._mult
    return lam.reshape(n)


def _results(constraints, ties, lags, dirs, tie, rv, lam, sizes, Z, z, fz,
             u):
    """[(object, {attribute: value})] of a converged newton."""
    out = {}
    for c in dirs:
        out[id(c)] = (c, {"reaction": rv[c.resolve(u)[1]]})
    if tie is not None:
        for t, f in zip(ties, tie.forces(rv)):
            out[id(t)] = (t, {"lam": f})
    parts = np.split(lam, np.cumsum(sizes)[:-1]) if lags else []
    for c, p in zip(lags, parts):
        out[id(c)] = (c, {"lam": c._shaped(p, u)})
    Z.z = z
    res = [out[id(c)] for c in constraints if id(c) in out]
    for m, grad, flux, zm in Z.results(fz):
        res.append((m, {"grad": grad, "flux": flux, "_z": zm}))
    return res


def _border_rows(pattern, k, D, Kuz, Ey, Fy, Bn, P, Q, tie, free):
    """
    The free dofs (sorted) with entries in the border columns P (n, nb)
    or rows Q (nb, n) of _solve_border (in the reduced space with a tie):
    symbolic, the same for every K on the pattern (K D nonzero next to
    the nodes D moves, through the pattern), with any other nonzero of P,
    Q (none expected) added.
    """
    n = P.shape[0]
    mask = np.zeros(n, bool)
    if D.shape[1]:
        moved = np.zeros(pattern.nnode, bool)
        moved[np.flatnonzero((D != 0).any(1)) // k] = True
        near = np.zeros(pattern.nnode, bool)
        near[pattern.rows[moved[pattern.indices]]] = True
        near[pattern.indices[moved[pattern.rows]]] = True
        mask |= np.repeat(near, k)
        mask |= (Kuz != 0).any(1)
    mask |= (Ey != 0).any(1) | (Fy != 0).any(0) | (Bn != 0).any(0)
    if tie is not None:
        T = tie.T
        rows = np.repeat(mask, np.diff(T.indptr))
        mask = np.zeros(n, bool)
        mask[T.indices[rows]] = True
    mask |= (P != 0).any(1) | (Q != 0).any(0)
    return np.flatnonzero(mask & free)


_BORDERS = []                   # the last bordered structures (_bordered)
_BORDERS_SIZE = 4


def _bordered(indptr, indices, br, nb):
    """
    The CSR structure of [[A, P], [Q, S]]: A (nf, nf) given by its
    structure, P with the rows br (sorted) only, Q its mirror, S (nb, nb)
    full, diagonal included: symmetric for a symmetric A, the same for
    the same (indptr, indices) objects, br, nb (cached). (indptr,
    indices, positions of the entries of A, P (br.size, nb), Q (nb,
    br.size), S (nb, nb)); read-only arrays, sorted indices.
    """
    import hashlib
    key = (nb, hashlib.blake2b(np.ascontiguousarray(br).tobytes(),
                               digest_size=16).digest())
    for i, e in enumerate(_BORDERS):
        if e[0] is indptr and e[1] is indices and e[2] == key:
            _BORDERS.insert(0, _BORDERS.pop(i))
            return e[3]
    nf, m = indptr.size - 1, br.size
    cnt = np.diff(indptr).astype(np.int64)
    extra = np.zeros(nf, np.int64)
    extra[br] = nb
    ptr = np.zeros(nf + nb + 1, np.int64)
    np.cumsum(np.r_[cnt + extra, np.full(nb, m + nb)], out=ptr[1:])
    nnz = int(ptr[-1])
    dt = np.int32 if max(nnz, nf + nb) < 2 ** 31 else np.int64
    shift = (ptr[:nf] - indptr[:-1].astype(np.int64))
    posA = (np.arange(indices.size, dtype=np.int64)
            + np.repeat(shift, cnt)).astype(dt)
    cols = nf + np.arange(nb, dtype=np.int64)
    posP = ((ptr[br] + cnt[br])[:, None] + np.arange(nb)).astype(dt)
    posQ = (ptr[nf:-1][:, None] + np.arange(m)).astype(dt)
    posS = (ptr[nf:-1][:, None] + m + np.arange(nb)).astype(dt)
    idx = np.empty(nnz, dt)
    idx[posA] = indices
    idx[posP] = cols
    idx[posQ] = br
    idx[posS] = cols
    ptr = ptr.astype(dt)
    ptr.flags.writeable = idx.flags.writeable = False
    out = (ptr, idx, posA, posP, posQ, posS)
    _BORDERS.insert(0, (indptr, indices, key, out))
    del _BORDERS[_BORDERS_SIZE:]
    return out


def _solve_border(K, r, fixed, f, tie, D, B, Bz, g, hz, glob=None,
                  ez=None):
    """
    One Newton step with extra unknowns: macro components dz (u = T u_red
    + D z), global unknowns dy of the system (glob = (K_uy, K_yu, K_yy,
    h_y), see Global; None: none) and multipliers lam (constraints g + B
    du + Bz dz = 0):

        [T^T K T   T^T K_D   T^T K_uy  T^T B^T       ] [du_red]   [-T^T r]
        [K_D^T T   K_DD      D^T K_uy  D^T B^T + Bz^T] [dz    ] = [-hz   ]
        [K_yu T    K_yu D    K_yy      0             ] [dy    ]   [-h_y  ]
        [B T       B D + Bz  0         0             ] [lam   ]   [-g    ]

    K_D = K D + K_uz, K_DD = D^T K D + D^T K_uz + K_uz^T D + K_zz with
    the couplings of energies in u and z (ez = (K_uz, K_zz), see
    MacroEnergy; None: none; K symmetric there, its terms in K, r and
    hz). hz = D^T r (+ dE/dz) - load. Bordered system for direct
    solvers, Schur complement for AMG / CG; (du nField, (dz, dy), lam).
    The bordered matrix has a cached symbolic structure (_bordered: the
    K block of _Blocks, the border rows next to the moved nodes, the
    multiplier block with its zero diagonal): structurally symmetric
    and the same every step, so one ordering, LDL^T if symmetric.
    """
    nz = D.shape[1]
    m = 0 if B is None else B.shape[0]
    rv = np.asarray(r.data, dtype=float).reshape(-1)
    n = rv.size
    Bn = np.zeros((0, n)) if B is None else np.asarray(B, dtype=float)
    gn = np.zeros(0) if g is None else np.asarray(g, dtype=float)
    if glob is None:
        Ey, Fy, Kyy, hy = (np.zeros((n, 0)), np.zeros((0, n)),
                           np.zeros((0, 0)), np.zeros(0))
    else:
        Ey, Fy, Kyy, hy = (np.asarray(x, dtype=float) for x in glob)
    ny = Ey.shape[1]
    h = np.r_[-hz, -hy, -gn]
    if ez is None:
        Kuz, Kzz = np.zeros((n, nz)), np.zeros((nz, nz))
    else:
        Kuz, Kzz = (np.asarray(x, dtype=float) for x in ez)

    def s0(KD, xp):
        """The block of the extra unknowns (KD = K D + K_uz)."""
        Dx = xp.asarray(D)
        return xp.block([
            [Dx.T @ KD + Kuz.T @ Dx + Kzz, Dx.T @ Ey, Dx.T @ Bn.T + Bz.T],
            [Fy @ Dx, Kyy, np.zeros((ny, m))],
            [Bn @ Dx + Bz, np.zeros((m, ny)), np.zeros((m, m))]])

    if isinstance(f, CG):
        free = K.active.copy()
        free[np.asarray(fixed, dtype=np.intp)] = False
        Dj = jnp.asarray(D)
        KD = K @ Dj + Kuz if nz else jnp.zeros((n, 0))
        KtD = K.T @ Dj + Kuz if nz else jnp.zeros((n, 0))
        Bj = jnp.asarray(Bn)
        P = jnp.concatenate([KD, jnp.asarray(Ey), Bj.T], 1)     # (n, nb)
        Q = jnp.concatenate([KtD.T, jnp.asarray(Fy), Bj], 0)    # (nb, n)
        S0 = s0(KD, jnp)
        X = f._solve(K, jnp.concatenate([-jnp.asarray(rv)[:, None], P], 1),
                     free, tie, r.domain.coors)      # all columns at once
        y0, Y = X[:, 0], X[:, 1:]
        w = jnp.linalg.solve(S0 - Q @ Y, jnp.asarray(h) - Q @ y0)
        du = y0 - Y @ w + Dj @ w[:nz]
        w = np.asarray(w)
        return r._new(du.reshape(r.shape)), w[:nz + ny], w[nz + ny:]

    import scipy.sparse as sp
    fix = np.zeros(n, bool)
    fix[np.asarray(fixed, dtype=np.intp)] = True
    free = ~(fix | ~K.active)
    pat, data = K.pattern, np.asarray(K.data, dtype=float)
    Ab = sp.bsr_array((data, pat.indices, pat.indptr), shape=K.shape)
    KD = Ab @ D + Kuz if nz else np.zeros((n, 0))       # (no CSR of K)
    KtD = Ab.T @ D + Kuz if nz else np.zeros((n, 0))
    P = np.column_stack([KD, Ey, Bn.T])
    Q = np.vstack([KtD.T, Fy, Bn])
    S0 = s0(KD, np)
    if tie is not None:
        T = tie.T
        rv = T.T @ rv
        P = np.asarray(T.T @ P)
        Q = np.asarray((T.T @ Q.T).T)
    du = np.zeros(n)
    if isinstance(f, AMG):
        A = K.to_scipy()
        if tie is not None:
            A = (T.T @ A @ T).tocsr()
        Qf = Q[:, free]
        X = f._solve(A, np.column_stack([-rv, P]), free, K.k,
                     r.domain.coors)
        y0, Y = X[:, 0], X[:, 1:]
        w = np.linalg.solve(S0 - Qf @ Y, h - Qf @ y0)
        du[free] = y0 - Y @ w
    else:
        # the bordered matrix on a cached symbolic structure (the K block
        # of _Blocks, sparse borders, S0 full): symmetric for a symmetric
        # K, the same every step (one ordering), values scattered only
        ip, ix, vals = _Blocks(pat, data, K.shape, K.k).parts(free, tie)
        nf, nb = ip.size - 1, P.shape[1]
        rows = _border_rows(pat, K.k, D, Kuz, Ey, Fy, Bn, P, Q, tie,
                            free)
        br = (np.cumsum(free) - 1)[rows]
        ptr, idx, pA, pP, pQ, pS = _bordered(ip, ix, br, nb)
        values = np.empty(idx.size)
        values[pA] = vals
        values[pP] = P[rows]
        values[pQ] = Q[:, rows]
        values[pS] = S0
        M = sp.csr_matrix((values, idx, ptr), shape=(nf + nb, nf + nb))
        M.has_sorted_indices = True
        x = f(M, np.r_[-rv[free], h])
        du[free], w = x[:nf], x[nf:]
    if tie is not None:
        du = T @ du
    du = du + D @ w[:nz]
    return r._new(du.reshape(r.shape)), w[:nz + ny], w[nz + ny:]
