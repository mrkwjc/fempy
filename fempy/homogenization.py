"""
Homogenization of cells: apparent tensors under any conditions.

A *cell* (a representative or a statistical volume element) is a model with
conditions on its boundary. The conditions drive one
:class:`~fempy.constraints.Macro`, the macroscopic gradient of the cell. They
are one of the following:

- :class:`~fempy.constraints.Affine` (kinematic, KUBC) conditions.
- :class:`~fempy.constraints.Periodic` conditions.
- :class:`~fempy.constraints.Minimal` (MKBC, SUBC) conditions.
- :class:`~fempy.constraints.Generalized` conditions.
- :class:`~fempy.constraints.Lagrange` conditions.

:func:`apparent` gives the *apparent* tensor of the cell. This is the
derivative of the flux of the Macro by its gradient, such as the stiffness of
an elastic cell or the conductivity of a heat cell. The apparent tensor depends
on the conditions and on the size of the cell. Only a representative cell gives
the effective tensor. The affine conditions give the stiffest tensor and the
minimal ones the softest. The periodic and the generalized conditions lie in
between.

A list of cells, such as an ensemble of random material fields, gives the stack
of their tensors. Their statistics are those of the array, such as its mean,
deviation or quantiles. :func:`self_consistent` makes the springs of
generalized conditions of the apparent tensor of the cells themselves. A study
of an ensemble with material parameters and its derivatives is an application
(:mod:`fempy.application`).
"""

import jax
import jax.numpy as jnp
import numpy as np

from fempy.constraints import Generalized, _find_macros, _in_plane
from fempy.solvers import ConvergenceError

__all__ = ["apparent", "self_consistent"]


def apparent(cells, u=None, state=None, t=0.0, batch=True, **options):
    """
    Return the apparent tensor of a cell.

    The apparent tensor is the derivative of the flux of the cell's Macro by
    its gradient, ``C_app = d flux / d grad``. It is, for example, the
    stiffness of an elastic cell or the conductivity of a heat cell.

    Parameters
    ----------
    cells : Model or list of Model
        Cell, a model with its conditions (see :meth:`Model.with_constraints
        <fempy.model.Model.with_constraints>`). The conditions drive one Macro:
        they are Affine, Periodic, Minimal, Generalized or Lagrange conditions.
        A Macro under stress or mixed control is switched to strain control for
        this and then restored. A list of cells gives the stack of their
        tensors.
    u : nField, optional
        Start of the solve. By default, the zero of the model.
    state : tuple, optional
        Material state. By default, the initial one.
    t : float, default 0.0
        Time of the solve.
    batch : bool, default True
        Whether a list of cells of one structure is solved as one batch (see
        Notes).
    **options
        Options of :func:`~fempy.solvers.newton`, such as ``solver`` or
        ``tol``. A cell under minimal conditions needs a direct solver, since
        its stiffness matrix is singular.

    Returns
    -------
    jax.Array
        Tensor, of the shape of the Macro twice. Its shape is as follows:

        - ``C[i, j, k, l] = d sigma_ij / d eps_kl`` for a symmetric strain. It
          is minor and major symmetric, and of a 2D cell it holds the in-plane
          components.
        - ``(ndime, ndime)`` for a scalar gradient.
        - ``(k, ndime, k, ndime)`` for a Macro with ``sym=False``.

        A list of cells gives ``(n, ...)``.

    Raises
    ------
    TypeError
        If a cell is not a model.
    ValueError
        If there are no cells, or if a cell has not one Macro among its
        constraints.

    See Also
    --------
    self_consistent : Generalized conditions made of the apparent tensor.
    fempy.constraints.Macro : Macroscopic gradient and flux.

    Notes
    -----
    The tensor is the derivative of the flux by :func:`jax.jacfwd` through
    :func:`~fempy.solvers.newton`, at the current gradient of the Macro. There
    is a direction per independent component of the Macro, and all of them take
    one solve. The tangent of a linear cell is its stiffness. That of a
    nonlinear one is taken at ``u``, ``state`` and the gradient of the Macro.
    The tensor is differentiable with respect to the material parameters of the
    cells, in the forward and the reverse mode, such as by an application.

    A list of cells of one structure is solved as one batch, from the default
    ``u`` and ``state``. One structure means one mesh and the same conditions,
    such as random material fields on one mesh. The tensors of the cells must
    also not depend on the state: every law has a constant tangent, and the
    conditions are affine (Periodic, Affine, Minimal or Generalized). The batch
    takes one compiled function for all the cells, with one call of the linear
    solver for all of them. Otherwise, or with ``batch=False``, the cells are
    solved in turn.

    Examples
    --------
    A periodic cell is made of two layers of the conductivities 1 and ``k2``.
    Along the layers, its conductivity is their mean, and across them the
    harmonic mean. These are 2 and 1.5 for ``k2 = 3``:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> import numpy as np
    >>> from fempy import Dirichlet, Heat, Macro, Periodic, eField, shapes
    >>> from fempy import materials as M
    >>> from fempy.homogenization import apparent
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> def cell(k2):
    ...     k = eField(d, jnp.where(d.xe[:, 1] < 0.5, 1.0, k2))
    ...     H = Macro(grad=np.zeros(2), sym=False)
    ...     return Heat(d, M.Fourier(k), constraints=[
    ...         Periodic("left", "right", macro=H),
    ...         Periodic("bottom", "top", macro=H), Dirichlet([0])])
    >>> print(np.round(apparent(cell(3.0)), 10) + 0.0)
    [[2.  0. ]
     [0.  1.5]]

    An ensemble of two cells is solved as one batch. The derivative by ``k2``
    is ``1 / 2`` along the layers and ``2 / (1 + k2)^2`` across them:

    >>> print(np.round(apparent([cell(3.0), cell(5.0)])[:, 1, 1], 6))
    [1.5      1.666667]
    >>> C = jax.jacfwd(lambda k2: apparent(cell(k2)))(3.0)
    >>> print(np.round(C, 10) + 0.0)
    [[0.5   0.   ]
     [0.    0.125]]
    """
    if isinstance(cells, (list, tuple)):
        if not cells:
            raise ValueError("apparent: no cells")
        if batch and len(cells) > 1 and u is None and state is None:
            C = _apparent_batch(cells, t, options)
            if C is not None:
                return C
        return jnp.stack([apparent(c, u, state, t, **options)
                          for c in cells])
    return _apparent(cells, u, state, t, options)


def _macro(cell):
    if not (hasattr(cell, "constraints") and hasattr(cell, "solve")):
        raise TypeError(f"apparent: a cell is a Model with its conditions "
                        f"(Model.with_constraints), got {type(cell)}")
    found = _find_macros(cell.constraints)
    if len(found) != 1:
        raise ValueError(f"apparent: a cell needs one Macro among its "
                         f"constraints, found {len(found)}")
    return found[0]


def _apparent(cell, u, state, t, options):
    E = _macro(cell)
    u = cell.zero() if u is None else u
    state = cell.initial_state() if state is None else state
    basis = jnp.asarray(E._basis)                   # (ncomp, *shape)
    h0 = jnp.asarray(E._components(E.grad, jnp))    # NaN -> 0
    saved = E._saved()
    nan = np.full(E.shape, np.nan)

    def flux(h):
        E.grad = jnp.tensordot(h, basis, 1)
        E.flux = nan
        _, out = cell.solve(u, state, t, return_macro=True, **options)
        return out[E][1]
    try:
        E._fixed = np.ones(E.ncomp, dtype=bool)
        dc = jax.jacfwd(flux)(h0)                   # (*shape, ncomp)
    finally:
        E._restore(saved)
    # d flux / d grad_kl: a component's derivative split over its
    # symmetric pair (minor symmetric)
    w = basis / jnp.asarray(E._mult).reshape((-1,) + (1,) * len(E.shape))
    return jnp.tensordot(dc, w, 1)


# ### Batched cells
def _state_free(cell):
    """Why the apparent tensor of the cell may depend on its state (the
    batch needs it not to), or None: every law "constant" (the tier of
    the cell without its multipliers and macro unknowns), the
    constraints affine (ties, Dirichlet, Macro, the averages and springs
    of Minimal and Generalized: their 'affine'), no out-of-plane
    unknowns."""
    from fempy import linearity
    from fempy.constraints import (Dirichlet, Lagrange, Macro, MacroEnergy,
                                   Tie, _expand)
    from fempy.model import _Static
    if getattr(cell, "generalized", False) and \
            any(cell.out_of_plane.free):
        return "out-of-plane unknowns"
    cons = _expand(cell.constraints)
    for c in cons:
        if isinstance(c, (Lagrange, MacroEnergy)):
            if not c.affine:
                return f"{type(c).__name__} not affine"
        elif not isinstance(c, (Dirichlet, Tie, Macro)):
            return f"the constraint {type(c).__name__}"
    kw = {k: v for k, v in cell._s.__dict__.items() if k != "_key"}
    kw["constraints"] = tuple(c for c in cons if not isinstance(
        c, (Lagrange, Macro, MacroEnergy)))
    level, why = linearity.tier(cell.replace(_s=_Static(**kw)))
    return None if level == "constant" else why


def _concrete_cell(cell):
    """The cell with its traced leaves replaced by their concrete values
    (the primal of a jvp: e.g. coordinates among the leaves an outer
    derivative traces), None if one has none (batched)."""
    leaves, treedef = jax.tree_util.tree_flatten(cell)
    out = []
    for v in leaves:
        if isinstance(v, jax.core.Tracer):
            v = v.to_concrete_value()
            if v is None:
                return None
        out.append(v)
    return jax.tree_util.tree_unflatten(treedef, out)


def _apparent_batch(cells, t, options):
    """apparent of cells of one structure as one batch (see apparent),
    None if they are not (then in turn)."""
    from fempy._stack import stack
    from fempy.model import _system
    from fempy.solvers import _newton_setup, _Spec
    if set(options) - {"solver", "verbose"}:     # (newton's iterations:
        return None                             # not used here)
    st = stack(cells)
    if st is None or _state_free(st.template) is not None:
        return None
    cell = _concrete_cell(st.template)      # (the setup: concrete)
    if cell is None:
        return None
    E = _macro(cell)
    saved = E._saved()
    try:                        # gradient control (the template's Macro;
        E._fixed = np.ones(E.ncomp, dtype=bool)     # state-free: at 0)
        E.grad, E.flux = np.zeros(E.shape), np.full(E.shape, np.nan)
        E._z = E._override = None
        m = cell.at_time(t)
        S = _newton_setup(cell.zero(), cell._s.fixed, cell.constraints,
                          (m, (), None), True)
        if S["gl"]:
            return None
        spec_st = dict(fixed=S["fixed"], tie=S["tie"], user=S["user"],
                       Z=S["Z"], z=S["z"], lam=S["lam"], Dall=S["Dall"],
                       Bz=S["Bz"], lags=S["lags"], jit=True, sym=None,
                       gl=(), nzm=S["nzm"], es=S["es"], ps=S["ps"],
                       coors=np.asarray(cell.domain.coors))
        spec = _Spec(_system, spec_st, options.get("solver", "auto"))
        return _APPARENT(spec, st.treedef, tuple(st.axes), float(t),
                         S["Z"].macros.index(E), st.leaves, S["u"].data,
                         jnp.asarray(S["z"], dtype=float),
                         jnp.asarray(S["lam"], dtype=float))
    finally:                    # (the controls read when traced: restored
        E._restore(saved)       # after)


def _apparent_core(spec, treedef, axes, t, k, leaves, x0, z0, lam0):
    """The apparent tensors of the batch (spec: the structure, the
    template's; k: the place of the cell's Macro): per cell the tangent
    of the newton state in each direction of the Macro's components
    (_border_tangent: state-free, at the template's start), the flux's
    tangent from it."""
    from fempy.solvers import _border_tangent, _state_out
    st = spec.st
    E = st["Z"].macros[k]
    basis = jnp.asarray(E._basis)
    w = basis / jnp.asarray(E._mult).reshape((-1,) + (1,) * len(E.shape))

    def one(lv):
        cell, _, _, pv = jax.tree_util.tree_unflatten(treedef, list(lv))
        m = cell.at_time(t)
        args = (m, m.initial_state(), m.external(t))
        ps = tuple(pv)
        dps = jax.tree_util.tree_map(jnp.zeros_like, ps)
        dargs = jax.tree_util.tree_map(
            lambda a: jnp.zeros_like(jnp.asarray(a, dtype=float)), args)
        u = cell.zero()._new(x0)

        def direction(e):
            dvals = [e if i == k else None
                     for i in range(len(st["Z"].macros))]
            du, dz, dlam = _border_tangent(
                spec.system, u, z0, lam0, args, dargs, None, None, dvals,
                st, spec.solver, True, None, ps, dps, together=True)

            def flux(x, z, lam):
                return _state_out(spec.system, u._new(x), z, lam, args, st,
                                  ps)[1][E][1]
            return jax.jvp(flux, (x0, z0, lam0), (du, dz, dlam))[1]
        dc = jax.vmap(direction, out_axes=-1)(jnp.eye(E.ncomp))
        return jnp.tensordot(dc, w, 1)
    return jax.vmap(one, in_axes=(list(axes),))(list(leaves))


_APPARENT = jax.jit(_apparent_core, static_argnums=(0, 1, 2, 3, 4))


# ### Self-consistent conditions
def _mean(C):
    return jnp.mean(C, axis=0)


def _generalized(cell):
    """The Generalized among the cell's constraints (one, with ell)."""
    _macro(cell)
    found = [c for c in cell.constraints if isinstance(c, Generalized)]
    if len(found) != 1:
        raise ValueError(f"self_consistent: a cell needs one Generalized "
                         f"among its constraints, found {len(found)}")
    if found[0].ell is None:
        raise ValueError("self_consistent: the Generalized needs C and "
                         "ell (D is made from C_s and ell), not D")
    return found[0]


class _Components:
    """The independent components c of a tensor C with the symmetries of
    an apparent one (the Macro's shape twice; minor symmetric with the
    Macro's, major symmetric): M_ab = b_a : C : b_b over the Macro's
    basis b, c its upper triangle; back by the dual basis b_a / mult_a
    (exact for such C)."""

    def __init__(self, E):
        self.shape = tuple(E.shape) * 2
        b = np.asarray(E._basis, dtype=float).reshape(E.ncomp, -1)
        w = b / np.asarray(E._mult, dtype=float)[:, None]
        m = E.ncomp
        iu = np.triu_indices(m)
        T = np.zeros((m, m, len(iu[0])))        # c -> M (symmetric)
        T[iu[0], iu[1], np.arange(len(iu[0]))] = 1.0
        T[iu[1], iu[0], np.arange(len(iu[0]))] = 1.0
        # (linear maps as matrices: transposable, reverse mode)
        self.R = np.einsum("ai,abk,bj->ijk", w, T, w).reshape(-1, T.shape[2])
        self.Q = np.einsum("ai,bj->abij", b, b)[iu].reshape(len(iu[0]), -1)

    @property
    def size(self):
        return self.Q.shape[0]

    def of(self, C):
        return self.Q @ jnp.ravel(C)

    def tensor(self, c):
        return jnp.reshape(self.R @ c, self.shape)


def _concrete(x):
    return not any(isinstance(v, jax.core.Tracer)
                   for v in jax.tree_util.tree_leaves(x))


def self_consistent(cells, reduce=None, tol=1e-10, maxiter=20,
                    method="newton", info=None, **options):
    """
    Solve for the self-consistent generalized conditions of cells.

    The springs of the generalized conditions of each cell are made of the
    apparent tensor of the cells themselves. Their stiffness is ``D =
    acoustic(C_s, n) / ell`` (see :func:`fempy.tensor.acoustic`), with ``C_s =
    reduce(C_app)`` of the cells. Each cell keeps its own ``ell``. The fixed
    point ``C_s = reduce(C_app(C_s))`` is solved for.

    Parameters
    ----------
    cells : Model or list of Model
        Cells, models with their conditions. Among them is one
        :class:`~fempy.constraints.Generalized` made of ``C`` and ``ell``, such
        as ``Generalized(d.boundary, H, C=model, ell=ell)``. Its own springs
        start the iteration only if the moduli of the cells are not known
        (see Notes).
    reduce : callable, optional
        Function ``reduce(C)``, in :mod:`jax.numpy`, which gives the tensor
        ``C_s`` of the stack ``(n, ...)`` of the apparent tensors of the cells.
        By default, their mean.
    tol : float, default 1e-10
        Tolerance. The iteration stops at ``|F| <= tol |c|``, with ``F =
        reduce(C_app(c)) - c`` and ``c`` the independent components of ``C_s``.
    maxiter : int, default 20
        Largest number of iterations.
    method : {"newton", "fixed"}, default "newton"
        Method of the iteration:

        - "newton": Newton's method on ``F(c)``, with its Jacobian by forward
          derivatives through the cells. It takes a few iterations.
        - "fixed": the fixed-point iteration ``c = reduce(C_app(c))``, which
          converges linearly.
    info : dict, optional
        Dict that gets the entries "iterations", "residuals" (``|F| / |c|`` at
        each) and "method".
    **options
        Options of :func:`~fempy.solvers.newton` (see :func:`apparent`).

    Returns
    -------
    tuple
        Pair ``(C_app, C_s)`` at the fixed point. ``C_app`` is the apparent
        tensor of the cell, or the stack ``(n, ...)`` of a list of cells. Of
        one cell, ``C_s = C_app``.

    Raises
    ------
    ValueError
        In the following cases:

        - The method is not known.
        - There are no cells.
        - A cell has not one Macro and one Generalized among its constraints.
        - A Generalized has no ``C`` and ``ell``.
        - The Macros of the cells differ in shape or symmetry.
        - The iteration is traced by :func:`jax.jit` or a second derivative.
    ConvergenceError
        If the iteration does not converge in ``maxiter``.

    See Also
    --------
    apparent : Return the apparent tensor under given conditions.

    Notes
    -----
    The iteration starts from the Voigt mean of the moduli of the cells, also
    of heterogeneous ones. For homogeneous cells, this is their tensor itself.
    If the moduli of the cells are not known, for example for laws without
    them, the iteration starts from their apparent tensor with their own
    springs.

    The result is differentiable, in the forward and the reverse mode, by the
    implicit function theorem at the fixed point. It is differentiable with
    respect to the material parameters of the cells (their floating-point
    leaves) and to ``ell``. The derivatives are ``dc = (I - dG/dc)^-1
    dG/dtheta`` and ``dC_app = dC_app/dtheta + dC_app/dc dc``. The iteration
    itself runs on concrete values, hence not under :func:`jax.jit` and not for
    second derivatives.

    Examples
    --------
    A homogeneous cell of the conductivity 2 is its own effective medium,
    reached at the start. The layered cell of :func:`apparent`, of the
    conductivities 1 and 3, lies between its harmonic and its arithmetic means
    in both directions:

    >>> import jax.numpy as jnp
    >>> import numpy as np
    >>> from fempy import Heat, Macro, eField, shapes
    >>> from fempy import materials as M
    >>> from fempy.constraints import Generalized
    >>> from fempy.homogenization import self_consistent
    >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
    >>> def cell(k):
    ...     m = Heat(d, M.Fourier(k))
    ...     H = Macro(grad=np.zeros(2), sym=False)
    ...     return m.with_constraints(
    ...         [Generalized(d.boundary, H, C=m, ell=0.3)])
    >>> info = {}
    >>> C, Cs = self_consistent(cell(2.0), info=info)
    >>> print(np.round(Cs, 10) + 0.0, info["iterations"])
    [[2. 0.]
     [0. 2.]] 0
    >>> k = eField(d, jnp.where(d.xe[:, 1] < 0.5, 1.0, 3.0))
    >>> C, Cs = self_consistent(cell(k), info=info)
    >>> bool(1.5 < Cs[1, 1] < Cs[0, 0] < 2.0), info["iterations"]
    (True, 3)
    """
    if method not in ("newton", "fixed"):
        raise ValueError(f"self_consistent: method 'newton' or 'fixed', "
                         f"got {method!r}")
    one = not isinstance(cells, (list, tuple))
    cells = [cells] if one else list(cells)
    if not cells:
        raise ValueError("self_consistent: no cells")
    gens = [_generalized(c) for c in cells]
    macros = [_macro(c) for c in cells]
    E = macros[0]
    if any(tuple(m.shape) != tuple(E.shape) or m.sym != E.sym
           for m in macros):
        raise ValueError("self_consistent: the cells' Macros differ in "
                         "shape or symmetry")
    reduce = _mean if reduce is None else reduce
    K = _Components(E)
    leaves, treedef = jax.tree_util.tree_flatten(cells)
    fl = [i for i, v in enumerate(leaves)
          if jnp.issubdtype(jnp.result_type(v), jnp.floating)]
    x0 = [leaves[i] for i in fl]
    ells0 = [g.ell for g in gens]

    def built(x):
        lv = list(leaves)
        for i, v in zip(fl, x):
            lv[i] = v
        return jax.tree_util.tree_unflatten(treedef, lv)

    def start(x):
        """c of the Voigt mean of the cells' moduli (reduced as C_app):
        C itself for homogeneous cells; else C_app with their own D."""
        cs = built(x)
        try:
            Cv = jnp.stack([_in_plane(c.moduli().average, c.domain.ndime)
                            for c in cs])
        except Exception:
            Cv = None
        if Cv is None or Cv.shape[1:] != K.shape:
            Cv = jnp.stack([apparent(c, **options) for c in cs])
        return jnp.asarray(K.of(reduce(Cv)), dtype=float)

    def capp(x, ells, c):
        """C_app of the cells (n, ...), their springs from C_s(c)."""
        cs = built(x)
        Cs = K.tensor(c)
        saved = [(g.D, g.springs.params) for g in gens]
        try:
            for g, ell in zip(gens, ells):
                g._set_D(g._springs_D(Cs, ell))
            return apparent(list(cs), **options)    # (a batch if they
        finally:                                    # stack)
            for g, (D, params) in zip(gens, saved):
                g.D, g.springs.params = D, params

    def G(x, ells, c):
        C = capp(x, ells, c)
        return K.of(reduce(C)), C

    def jac(x, ells, c):
        """((G(c), C_app), dG/dc (k, k)): a jvp per component."""
        def push(e):
            return jax.jvp(lambda c: G(x, ells, c), (c,), (e,))
        eye = jnp.eye(K.size, dtype=c.dtype)
        val, (dG, _) = jax.vmap(push, out_axes=(None, 0))(eye)
        return val, dG.T

    def fixed_point(x, ells):
        """(c, C_app at c, dG/dc at c or None), primal values."""
        if not _concrete((x, ells)):
            raise ValueError(
                "self_consistent: the iteration runs on concrete values "
                "(not under jax.jit, no second derivatives)")
        c = start(x)
        res = []
        for it in range(maxiter + 1):
            if method == "newton":
                (g, C), J = jac(x, ells, c)
            else:
                (g, C), J = G(x, ells, c), None
            F = g - c
            r = float(jnp.linalg.norm(F) / max(float(jnp.linalg.norm(c)),
                                               1e-300))
            res.append(r)
            if r <= tol:
                break
            if it == maxiter:
                raise ConvergenceError(
                    f"self_consistent: no convergence in {maxiter} "
                    f"iterations ({method}; |F|/|c| = {r:.3g})")
            c = c - jnp.linalg.solve(J - jnp.eye(K.size), F) \
                if J is not None else g
        if info is not None:
            info.update(iterations=len(res) - 1, residuals=res,
                        method=method)
        return c, C, J

    @jax.custom_jvp
    def solve(x, ells):
        c, C, _ = fixed_point(x, ells)
        return C, K.tensor(c)

    def rule(primals, tangents):
        x, ells = primals
        dx, dells = tangents
        c, C, J = fixed_point(x, ells)
        if J is None:
            _, J = jac(x, ells, c)
        dG = jax.jvp(lambda x, ells: G(x, ells, c)[0], (x, ells),
                     (dx, dells))[1]
        dc = jnp.linalg.solve(jnp.eye(K.size) - J, dG)
        _, dC = jax.jvp(capp, (x, ells, c), (dx, dells, dc))
        return (C, K.tensor(c)), (dC, K.tensor(dc))

    solve.defjvp(rule)
    C, Cs = solve(x0, ells0)
    return (C[0] if one else C), Cs
