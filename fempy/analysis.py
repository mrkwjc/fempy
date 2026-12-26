"""
Time-stepping analyses of finite element models.

An :class:`Analysis` solves a :class:`~fempy.model.Model` step by step.
Between the steps, it keeps what one step passes on to the next: the
solution, its rates (velocity and acceleration) and the state of the
materials. An analysis also records results, writes them to files for
viewing, and saves its own state, so that it can be resumed later. If a
step does not converge, it is cut in half. If the parts fail as well,
the analysis stays at the end of the last converged part.

After a step, the results are read by name with
:meth:`Analysis.field`. They include the stresses, fluxes, entries of
the material state and reactions. The tangent moduli of the laws are
available as :attr:`Analysis.moduli`. Moreover,
:meth:`Analysis.evaluate` evaluates any function of the fields, the
position and the time, for example a conductivity that depends on the
temperature (an :class:`~fempy.materials.of`).

The time integration is defined by an integrator:

- :class:`Static`: equilibrium at each time, without rates.
- :class:`BDF`: first-order problems, such as creep, consolidation or
  transient heat conduction.
- :class:`Newmark` and :class:`GeneralizedAlpha`: dynamics, with
  inertia.

:class:`Collapse` stops :meth:`Analysis.advance` when a collapse
mechanism forms. A model of several coupled fields
(:class:`~fempy.coupling.Coupled`) is solved by a
:class:`~fempy.coupling.CoupledAnalysis`, which is returned by
``Analysis(coupled)``.
"""

import functools
import inspect
import warnings

import jax
import jax.numpy as jnp
import numpy as np

from fempy import linearity as _L
from fempy import materials as _M
from fempy.fields import Field, nField
from fempy.model import _abstract_law
from fempy.model import Model, OutOfPlane

# a test aid: each step of a faster tier also solved by newton iterations
# (Analysis._check_tier; fempy's tests turn it on)
_CHECK_TIERS = False


# ### Time integration
class Static:
    """
    Static steps, with equilibrium at each time.

    A step solves ``f_int(u) = f_ext(t)``, so that the internal forces balance
    the external ones. Inertia and damping are ignored in the equilibrium. The
    velocity ``v`` is set to the change of ``u`` over the step divided by the
    length of the step. It is used by the results that need it, such as the
    strain rate and the viscous stress of
    :class:`~fempy.materials.KelvinVoigt`, which the result "stress" then
    includes. The acceleration ``a`` is left unchanged.

    See Also
    --------
    BDF : Steps with damping (for example creep) or storage.
    """

    order = 0

    def __repr__(self):
        return "Static()"

    def _solve(self, an, t, dt, base, inner, f, Mm, C, kw, S=None):
        """One step: (u, v, a, carry) of system base(u, *inner, f) (see
        Analysis._solve; S: the storage, unused)."""
        from fempy.solvers import newton
        u = newton(base, an.u, an.model.fixed, args=inner + (f,), **kw)
        v = (u.data - an.u.data) / dt if dt > 0 else an.v.data
        return u, v, an.a.data, an._carry


class BDF:
    """
    Backward differentiation formulas for first-order problems.

    A step solves ``C du/dt + dm(u)/dt + f_int(u) = f_ext(t)``. Here ``C``
    is the damping matrix of the model. It includes the heat capacity, the
    dashpots of Kelvin-Voigt materials and of the boundary, and Rayleigh
    damping. The term ``m`` is the content of the storage laws, such as
    the enthalpy of a freezing soil or the water content of an
    unsaturated soil. Its rate is computed from its values at the steps,
    so that the content is conserved exactly. Inertia is ignored.

    Parameters
    ----------
    order : {1, 2}, default 1
        Order of the formula. Order 1 is the backward Euler method. Order
        2 is the two-step formula with a variable step length, which
        accepts steps of any lengths, including cut ones. Its first step
        is of order 1.

    Raises
    ------
    ValueError
        If the order is not 1 or 2.

    Notes
    -----
    Both orders are A-stable, that is, stable for any step length, even
    in stiff problems. When the step length is halved, the error
    decreases by a factor of 2 for order 1 and by a factor of 4 for
    order 2.

    Examples
    --------
    A Kelvin-Voigt solid creeps under a constant stress of 1. The matrix
    of its dashpot is 0.5 times its stiffness. Therefore, the strain
    tends to ``1 / E = 0.1``, with a retardation time of 0.5. The strain
    at ``t = 1`` is computed with ten steps of each order and compared
    with the exact value:

    >>> import math
    >>> from fempy import Analysis, BDF, Dirichlet, Load, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    >>> C = M.isotropic(10.0, 0.0)
    >>> def strain(order):
    ...     an = Analysis(d, M.KelvinVoigt(M.Elastic(C), 0.5 * C),
    ...                   integrator=BDF(order),
    ...                   constraints=[Dirichlet("left", comps=0),
    ...                                Dirichlet("bottom", comps=1)],
    ...                   loads=[Load("right", [1.0, 0.0])])
    ...     an.run([0.1 * (i + 1) for i in range(10)], record=())
    ...     return round(float(an.u["right"][:, 0].mean()), 4)
    >>> strain(1), strain(2), round(0.1 * (1 - math.exp(-1 / 0.5)), 4)
    (0.0838, 0.0864, 0.0865)
    """

    def __init__(self, order=1):
        if order not in (1, 2):
            raise ValueError("BDF: order 1 or 2")
        self.order = order

    def __repr__(self):
        return f"BDF({self.order})"

    def _solve(self, an, t, dt, base, inner, f, Mm, C, kw, S=None):
        from fempy.solvers import newton
        if dt <= 0:
            raise ValueError("Analysis: a BDF step needs t > the current "
                             "time")
        un = an.u.data
        prev = an._carry.get("bdf")             # (u_old_old, dt_old)
        second = self.order == 2 and prev is not None
        if second:
            w = dt / prev[1]                    # du/dt = c0 u + h
            c0 = (1 + 2 * w) / ((1 + w) * dt)
            b1, b2 = -(1 + w) / dt, w ** 2 / ((1 + w) * dt)
            h = b1 * un + b2 * prev[0]
        else:
            c0, b1, b2 = 1 / dt, -1 / dt, 0.0
            h = -un / dt
        carry = dict(an._carry, bdf=(un, dt))
        if S is not None:                       # dm/dt = c0 m(u) + hs
            got = an._carry.get("storage")
            if isinstance(got, _Start):         # (the first step: its dt)
                got = (an._content(got.model.at_dt(dt)), None)
            Sn, Snn = got or (_content_of(S)(an.u, *inner), None)
            hs = b1 * Sn + (b2 * Snn if second else 0.0)
        if C is None and S is None:
            u = newton(base, an.u, an.model.fixed, args=inner + (f,),
                       **kw)
        else:
            u = newton(_first_order(base, S), an.u, an.model.fixed,
                       args=(inner, f, (C, c0, h,
                                        None if S is None else hs)), **kw)
        if S is not None:
            carry["storage"] = (_content_of(S)(u, *inner), Sn)
        v = c0 * u.data + h
        return u, v, an.a.data, carry


class Newmark:
    """
    Newmark's method for dynamics.

    A step solves ``M d2u/dt2 + C du/dt + f_int(u) = f_ext(t)``. Here ``M`` is
    the mass matrix, given by the density of the materials, and ``C`` is the
    damping matrix. The default parameters give the average acceleration
    method. This method is of second order and has no numerical damping. In
    linear problems, it is stable for any step length.

    Parameters
    ----------
    beta : float, default 0.25
        Parameter of the displacement update.
    gamma : float, default 0.5
        Parameter of the velocity update.

    Attributes
    ----------
    beta : float
        As given.
    gamma : float
        As given.
    am : float
        Weight of the previous step in the inertia, zero here (see
        :class:`GeneralizedAlpha`).
    af : float
        Weight of the previous step in the internal, damping and external
        forces, zero here.

    See Also
    --------
    GeneralizedAlpha : With numerical damping of the high frequencies.

    Notes
    -----
    The first step solves ``M a = f_ext - f_int - C v`` for the initial
    acceleration. The acceleration is zero at the fixed and prescribed
    degrees of freedom. Storage laws are not accepted, because their
    problems are of first order (see :class:`BDF`).
    """

    order = 2

    def __init__(self, beta=0.25, gamma=0.5):
        self.beta, self.gamma = float(beta), float(gamma)
        self.am = self.af = 0.0

    def __repr__(self):
        return f"Newmark(beta={self.beta:g}, gamma={self.gamma:g})"

    def _solve(self, an, t, dt, base, inner, f, Mm, C, kw, S=None):
        from fempy.solvers import newton
        if S is not None:
            raise ValueError(f"{self!r}: storage laws (a content) are of "
                             "first-order problems: BDF")
        if Mm is None:
            raise ValueError("Analysis: a dynamic step needs the density "
                             "(the materials' rho)")
        if dt <= 0:
            raise ValueError("Analysis: a dynamic step needs t > the "
                             "current time")
        b, g = self.beta, self.gamma
        c0, c1, c2 = 1 / (b * dt ** 2), 1 / (b * dt), 1 / (2 * b) - 1
        rn = an._carry.get("rn")
        an_ = an.a.data
        if rn is None:
            an_, rn = self._start(an, base, inner, Mm, C)
        un, vn = an.u.data, an.v.data
        if self.af:                     # the forces at t - af dt
            fe = nField(an.domain, (1 - self.af) * np.asarray(f.data)
                        + self.af * np.asarray(an.external(an.t).data))
        else:
            fe = f
        tr = (Mm, C, un, vn, an_, rn,
              (c0, c1, c2, dt, self.am, self.af, g))
        u = newton(_dynamic(base), an.u, an.model.fixed,
                   args=(inner, fe, tr), **kw)
        v, a = _rates(u.data, un, vn, an_, (c0, c1, c2, dt, g))
        if self.af:
            # the forces at t, for the next step; plain Newmark (af = 0)
            # does not use them (an analysis keeps its integrator)
            inner = _solved_inner(inner, kw)
            rn = _forces_of(base)(u, inner, f, C, v)
        return u, v, a, dict(an._carry, rn=rn)

    @staticmethod
    def _start(an, base, inner, Mm, C):
        """(a, r_n): the initial acceleration from M a = f - r_int - C v
        and the internal + damping forces at the current time."""
        from fempy.constraints import Dirichlet
        from fempy.solvers import solve
        f0 = an.external(an.t)
        r = _residual_of(base)(an.u, *inner, f0).data
        if C is not None:
            r = r + (C @ _flat(an.v.data)).reshape(an.u.shape)
        rn = r + f0.data
        # (r traced, e.g. by material parameters under jax.jvp: solved for,
        # a zero r gives a zero acceleration all the same)
        if not isinstance(r, jax.core.Tracer) and not np.any(np.asarray(r)):
            return an.a.data, rn
        fixed = [an.model.fixed]
        for c in an.model.constraints:
            if isinstance(c, Dirichlet):
                fixed.append(np.ravel(c.resolve(an.u)[1]))
        fixed = np.unique(np.concatenate(fixed)).astype(np.intp)
        return solve(Mm, an.u._new(r), fixed).data, rn


class GeneralizedAlpha(Newmark):
    """
    Generalized-alpha method for dynamics.

    The method is of second order. It damps numerically the high
    frequencies, which the mesh resolves poorly, while the low
    frequencies are damped only slightly. The internal, damping and
    external forces are taken at an intermediate time of the step. They
    are weighted means of their values at the ends of the step.
    Materials with history take their state at the end of the step.

    Parameters
    ----------
    rho_inf : float, default 0.8
        Spectral radius at infinite frequency, between 0 and 1. If 1,
        there is no numerical damping, and the method is the average
        acceleration method of :class:`Newmark`. If 0, the damping is
        the strongest, and the response at infinite frequency vanishes in
        three steps. For example, let a stiff body be displaced from its
        equilibrium, as by a sudden load. Its displacement is zero after
        the first step. In the second step, however, it returns at minus
        half of its initial value.

    Attributes
    ----------
    rho_inf : float
        As given.
    am : float
        Weight of the previous step in the inertia,
        ``(2 rho_inf - 1) / (rho_inf + 1)``.
    af : float
        Weight of the previous step in the internal, damping and external
        forces, ``rho_inf / (rho_inf + 1)``.
    beta : float
        Parameter of the displacement update, ``(1 - am + af)^2 / 4``.
    gamma : float
        Parameter of the velocity update, ``1/2 - am + af``.

    Raises
    ------
    ValueError
        If ``rho_inf`` is not between 0 and 1.

    References
    ----------
    J. Chung and G. M. Hulbert, A time integration algorithm for
    structural dynamics with improved numerical dissipation: the
    generalized-alpha method, Journal of Applied Mechanics 60 (1993)
    371-375.

    Examples
    --------
    A bar of unit stiffness and density, 10 long, is fixed at its left
    end and loaded suddenly at its right end. The wave runs to the fixed
    end and back. Then the free end swings to about twice its static
    displacement of 10:

    >>> from fempy import (Analysis, Dirichlet, GeneralizedAlpha, Load,
    ...                    Material, shapes)
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(10.0, 1.0, nx=20, ny=1, etype="quad8")
    >>> bar = Material(rho=1.0, solid=M.Elastic(M.isotropic(1.0, 0.0)))
    >>> an = Analysis(d, bar, integrator=GeneralizedAlpha(0.8),
    ...               constraints=[Dirichlet("left", comps=0),
    ...                            Dirichlet("bottom", comps=1)],
    ...               loads=[Load("right", [1.0, 0.0])])
    >>> tip = lambda an: an.u["right"][:, 0].mean()
    >>> results = an.run([0.5 * (i + 1) for i in range(50)],
    ...                  record={"tip": tip})
    >>> round(max(float(x) for x in results["tip"]), 1)
    19.5
    """

    def __init__(self, rho_inf=0.8):
        r = float(rho_inf)
        if not 0 <= r <= 1:
            raise ValueError("GeneralizedAlpha: 0 <= rho_inf <= 1")
        self.rho_inf = r
        self.am = (2 * r - 1) / (r + 1)
        self.af = r / (r + 1)
        self.gamma = 0.5 - self.am + self.af
        self.beta = 0.25 * (1 - self.am + self.af) ** 2

    def __repr__(self):
        return f"GeneralizedAlpha(rho_inf={self.rho_inf:g})"


def _integrator(ig):
    """An integrator from 'ig': None (chosen from the model at the first
    step), an object, True (Newmark) or a name."""
    names = {"static": Static, "bdf": BDF, "bdf1": BDF,
             "bdf2": lambda: BDF(2), "newmark": Newmark,
             "generalized-alpha": GeneralizedAlpha}
    if ig is None or isinstance(ig, (Static, BDF, Newmark)):
        return ig
    if ig is True:
        return Newmark()
    if isinstance(ig, str) and ig in names:
        return names[ig]()
    raise TypeError("Analysis: integrator = Static(), BDF(order), "
                    "Newmark(...), GeneralizedAlpha(rho_inf), True or a "
                    f"name ({', '.join(names)})")


def _default_linesearch(storing, constraints):
    """Whether newton's line search is on by default: for storage laws
    (sharp capacities), but not with Lagrange constraints, which it does
    not take (newton raises)."""
    if not storing:
        return False
    from fempy.constraints import Lagrange, _expand
    return not any(isinstance(c, Lagrange) for c in _expand(constraints))


def _flat(a):
    return a.reshape(-1)


_FLAT = {}


class _Start:
    """The model of the start, for the initial content (BDF.solve)."""

    def __init__(self, model):
        self.model = model


def _flat_system(tdef):
    """system(u, leaves, f) of a model and state flattened to 'leaves'
    (tdef: their treedef): only arrays cross into compiled code, the
    model is rebuilt inside (one function per structure: jax's caches
    hit)."""
    hit = _FLAT.get(tdef)
    if hit is None:
        def system(u, leaves, f):
            model, state = jax.tree_util.tree_unflatten(tdef, leaves)
            return model._scaled_system(u, state, f)

        def update(x, leaves):
            # (and whether its floating entries are finite: checked in
            # the compiled code, not leaf by leaf after it)
            model, state = jax.tree_util.tree_unflatten(tdef, leaves)
            new = model.update(nField(model.domain, x), state)
            return new, _all_finite(
                [y for y in jax.tree_util.tree_leaves(new) if _inexact(y)])

        def storage(u, leaves):
            model, state = jax.tree_util.tree_unflatten(tdef, leaves)
            return model.storage(u, state)
        hit = _FLAT[tdef] = (system, jax.jit(update), storage)
    return hit


def _inner_leaves(args):
    """The flattened (model, state) leaves in newton's args of a step
    system: base(u, leaves, f) (args (leaves, f)) or wrapped by an
    integrator (args ((leaves,), f, tr)); (leaves, nested)."""
    a0 = args[0]
    nested = isinstance(a0, tuple) and len(a0) == 1 and \
        isinstance(a0[0], tuple)
    return (a0[0] if nested else a0), nested


@functools.cache
def _out_of_plane_fns(tdef, idx):
    """(get, set, rows) of the Global of generalized plane strain over a
    step's args (see _inner_leaves): z the leaves 'idx' (the model's
    OutOfPlane and its copies in the bound laws), rows the model's
    (Model._out_of_plane_rows); one per structure (newton's compiled
    parts reused)."""
    def get(args):
        return _inner_leaves(args)[0][idx[0]]

    def put(args, z):
        leaves, nested = _inner_leaves(args)
        leaves = list(leaves)
        for i in idx:
            leaves[i] = z
        leaves = tuple(leaves)
        return (((leaves,),) if nested else (leaves,)) + tuple(args[1:])

    def rows(u, *args):
        model, state = jax.tree_util.tree_unflatten(
            tdef, _inner_leaves(args)[0])
        return model._out_of_plane_rows(u, state)
    return get, put, rows


@functools.cache
def _out_of_plane_resultants(tdef):
    """The resultants (N, Mx, My) of a step's model and state flattened
    (no free components: not newton's), compiled."""
    def res(u, leaves):
        model, state = jax.tree_util.tree_unflatten(tdef, leaves)
        return model._out_of_plane_rows(u, state)[2]
    return jax.jit(res)


def _out_of_plane_leaves(tree):
    """The positions of the out-of-plane strain z among the leaves of
    'tree' (its OutOfPlane objects: the model's and the bound laws')."""
    mark = _Mark()
    marked = jax.tree_util.tree_map(
        lambda n: n.replace(z=mark) if isinstance(n, OutOfPlane) else n,
        tree, is_leaf=lambda n: isinstance(n, OutOfPlane))
    return tuple(i for i, x in enumerate(jax.tree_util.tree_leaves(marked))
                 if x is mark)


class _Mark:
    """A leaf marking a position (_out_of_plane_leaves)."""


def _solved_inner(inner, kw):
    """inner (the step's (leaves,)) with the solved Global unknowns of
    newton's constraints in kw (generalized plane strain)."""
    from fempy.constraints import Global
    for c in kw.get("constraints", ()):
        if isinstance(c, Global) and c.z is not None:
            inner = c.set((inner, None, None), jnp.asarray(c.z))[0]
    return inner


def _all_finite(leaves):
    """All entries of the arrays 'leaves' finite (in compiled code)."""
    return jnp.all(jnp.stack([jnp.all(jnp.isfinite(x)) for x in leaves]
                             + [jnp.array(True)]))


@functools.cache
def _inexact_dtype(dtype):
    return bool(jnp.issubdtype(dtype, jnp.inexact))


def _inexact(x):
    """A floating (or complex) leaf (by its dtype: jnp.result_type costs
    ~15 us a leaf, and states have hundreds)."""
    dtype = getattr(x, "dtype", None)
    if dtype is None:
        return isinstance(x, (float, complex))
    return _inexact_dtype(dtype)


_VARYING = {}


def _flat_call(model, name, *args):
    """model.name(*args) compiled, the model flattened (one function per
    structure and method): the loads and matrices of a model with
    values of fields or t, rebuilt every step."""
    leaves, tdef = jax.tree_util.tree_flatten(model)
    fn = _VARYING.get((tdef, name))
    if fn is None:
        fn = _VARYING[tdef, name] = jax.jit(
            lambda leaves, *a: getattr(
                jax.tree_util.tree_unflatten(tdef, leaves), name)(*a))
    return fn(leaves, *args)


_RESULTS = {}


def _result(model, key, call, *args):
    """call(model, *args) compiled per model structure and key (the
    results read after a step: the laws evaluated eagerly would compile
    their inner loops, e.g. a return mapping, at every call)."""
    leaves, tdef = jax.tree_util.tree_flatten(model)
    fn = _RESULTS.get((tdef, key))
    if fn is None:
        fn = _RESULTS[tdef, key] = jax.jit(
            lambda leaves, *a: call(jax.tree_util.tree_unflatten(tdef, leaves),
                                    *a))
    return fn(leaves, *args)


def _reaction(model, u, state, f):
    return model.system(u, state, f)[0]


def _field(name):
    return functools.partial(_field_of, name)


def _field_of(name, model, u, state, v):
    return model.field(name, u, state, v)


@functools.cache
def _system_of(base):
    """base's (residual, tangent), compiled."""
    return jax.jit(lambda u, *a: base(u, *a)[:2])


@jax.jit
def _affine_parts(u, K, r0, f):
    """(K u + r0 - f, |K| |u| + |r0| + |f|) of _affine_system."""
    ku = (K @ _flat(u)).reshape(u.shape)
    a = (K.replace(data=jnp.abs(K.data)) @ jnp.abs(_flat(u))).reshape(
        u.shape) + jnp.abs(r0) + jnp.abs(f)
    return ku + r0 - f, a


def _affine_system(u, K, r0, f):
    """The system r = K u + r0 - f of a constant stiffness (see
    Analysis._stiffness), with the force scale |K| |u| + |r0| + |f|; K
    returned itself (newton does not jit it: _jitted), so the solver sees
    the same matrix each step (its reduced CSR and factorization kept:
    solvers._solve_host, Pardiso)."""
    f = f.data if isinstance(f, Field) else f
    r, a = _affine_parts(u.data, K, r0, f)
    return u._new(r), K, a


_affine_system._jitted = True


@functools.cache
def _residual_of(base):
    """base's residual only, compiled (the tangent dropped)."""
    return jax.jit(lambda u, *a: base(u, *a)[0])


@functools.cache
def _forces_of(base):
    """The internal and damping forces f_int(u) + C v, compiled."""
    def forces(u, inner, f, C, v):
        r = base(u, *inner, f * 0.0)[0].data
        return r if C is None else r + (C @ _flat(v)).reshape(u.shape)
    return jax.jit(forces)


@jax.jit
def _rates(u, un, vn, an, coefs):
    """(v, a) at the end of a Newmark / generalized-alpha step."""
    c0, c1, c2, dt, gamma = coefs
    a = c0 * (u - un) - c1 * vn - c2 * an
    return vn + dt * ((1 - gamma) * an + gamma * a), a


@functools.cache
@functools.cache
def _content_of(S):
    """The content vector of the storage S(u, *inner) compiled (its
    tangent not computed)."""
    return jax.jit(lambda u, *inner: S(u, *inner)[0])


@jax.jit
def _affine_first_parts(u, K, r0, f, C, c0, h):
    """(K u + r0 - f + C (c0 u + h), its force scale) of
    _affine_first_order."""
    cv = (C @ _flat(c0 * u + h)).reshape(u.shape)
    ku = (K @ _flat(u)).reshape(u.shape)
    a = (K.replace(data=jnp.abs(K.data)) @ jnp.abs(_flat(u))).reshape(
        u.shape) + jnp.abs(r0) + jnp.abs(f) + jnp.abs(cv)
    return ku + r0 - f + cv, a


_STEP_MATRIX = [None]           # (combine, matrices, coefs, the matrix)


def _step_matrix(combine, mats, coefs):
    """The step matrix combine(*mats, *coefs) of a constant stiffness,
    kept for the same matrices (objects: K, M, C) and coefficients (up to
    round-off, as Analysis._stiffness's dt: a time step off by an ulp): a
    run of equal steps gives the solver one matrix (its reduced CSR and
    factorization kept: solvers._solve_host); not kept while traced."""
    from fempy.solvers import _close
    coefs = tuple(coefs)
    traced = any(isinstance(x, jax.core.Tracer) for x in
                 jax.tree_util.tree_leaves((mats, coefs)))
    hit = _STEP_MATRIX[0]
    if not traced and hit is not None and hit[0] is combine and \
            len(hit[1]) == len(mats) and \
            all(a is b for a, b in zip(hit[1], mats)) and \
            _close(np.asarray(hit[2], float), np.asarray(coefs, float)):
        return hit[3]
    out = combine(*mats, *coefs)
    if not traced:
        _STEP_MATRIX[0] = (combine, tuple(mats), coefs, out)
    return out


@jax.jit
def _first_matrix(K, C, c0):
    """K + c0 C: the BDF step's matrix."""
    return K + c0 * C


def _affine_first_order(u, inner, f, tr):
    """_first_order of _affine_system (a constant stiffness, no storage):
    the step matrix K + c0 C kept (_step_matrix); newton does not jit it
    (_jitted)."""
    K, r0 = inner
    C, c0, h, _ = tr
    f = f.data if isinstance(f, Field) else f
    r, a = _affine_first_parts(u.data, K, r0, f, C, c0, h)
    return u._new(r), _step_matrix(_first_matrix, (K, C), (c0,)), a


_affine_first_order._jitted = True


@functools.cache
def _first_order(base, S=None):
    """base(u, *inner, f) with a viscous term C du/dt, du/dt = c0 u + h,
    and the rate of the storage S(u, *inner) (content vector, tangent),
    dm/dt = c0 m(u) + hs (a BDF step)."""
    if base is _affine_system and S is None:
        return _affine_first_order

    def system(u, inner, f, tr):
        C, c0, h, hs = tr
        r, K, *a = base(u, *inner, f)   # (a: the force scale, if given)
        data = r.data
        if C is not None:
            cv = (C @ _flat(c0 * u.data + h)).reshape(u.shape)
            data = data + cv
            K = K + c0 * C
            a = [x + jnp.abs(cv) for x in a]
        if S is not None:
            m, Km = S(u, *inner)
            rate = c0 * m + hs
            data = data + rate
            K = K + c0 * Km
            # (the scale of both contents: their difference is round-off
            # where the content does not change, e.g. undrained)
            a = [x + jnp.abs(c0 * m) + jnp.abs(hs) for x in a]
        return (r._new(data), K, *a)
    return system


@jax.jit
def _affine_dynamic_parts(u, K, r0, f, tr):
    """(residual, force scale) of _affine_dynamic: those of _dynamic's
    system with base's r = K u + r0 (internal forces) and scale |K| |u| +
    |r0|."""
    Mm, C, un, vn, an, rn, (c0, c1, c2, dt, am, af, gamma) = tr
    a = c0 * (u - un) - c1 * vn - c2 * an
    v = vn + dt * ((1 - gamma) * an + gamma * a)
    ri = (K @ _flat(u)).reshape(u.shape) + r0
    sc = (K.replace(data=jnp.abs(K.data)) @ jnp.abs(_flat(u))).reshape(
        u.shape) + jnp.abs(r0)
    if C is not None:
        cv = (C @ _flat(v)).reshape(u.shape)
        ri = ri + cv
        sc = sc + jnp.abs(cv)
    ma = (Mm @ _flat((1 - am) * a + am * an)).reshape(u.shape)
    res = ma + (1 - af) * ri + af * rn - f
    sc = jnp.abs(ma) + (1 - af) * sc + af * jnp.abs(rn) + jnp.abs(f)
    return res, sc


@jax.jit
def _dynamic_matrix(K, Mm, C, cm, ck, cc):
    """cm M + ck (K + cc C) (C None: none): the dynamic step's matrix."""
    return cm * Mm + ck * (K if C is None else K + cc * C)


def _affine_dynamic(u, inner, f, tr):
    """_dynamic of _affine_system (a constant stiffness): the step matrix
    (1 - am) c0 M + (1 - af) (K + dt gamma c0 C) kept (_step_matrix);
    newton does not jit it (_jitted)."""
    K, r0 = inner
    Mm, C, *_, (c0, c1, c2, dt, am, af, gamma) = tr
    f = f.data if isinstance(f, Field) else f
    res, sc = _affine_dynamic_parts(u.data, K, r0, f, tr)
    Ke = _step_matrix(_dynamic_matrix, (K, Mm, C),
                      ((1 - am) * c0, 1 - af, dt * gamma * c0))
    return u._new(res), Ke, sc


_affine_dynamic._jitted = True


@functools.cache
def _dynamic(base):
    """base(u, *inner, f) in a step of the generalized-alpha method (see
    Newmark.solve for 'tr')."""
    if base is _affine_system:
        return _affine_dynamic

    def system(u, inner, f, tr):
        Mm, C, un, vn, an, rn, (c0, c1, c2, dt, am, af, gamma) = tr
        a = c0 * (u.data - un) - c1 * vn - c2 * an
        v = vn + dt * ((1 - gamma) * an + gamma * a)
        r, K, *sc = base(u, *inner, f * 0.0)        # internal forces
        ri = r.data
        if C is not None:
            cv = (C @ _flat(v)).reshape(u.shape)
            ri = ri + cv
            sc = [x + jnp.abs(cv) for x in sc]
        ma = (Mm @ _flat((1 - am) * a + am * an)).reshape(u.shape)
        res = ma + (1 - af) * ri + af * rn - f.data
        Kv = K if C is None else K + (dt * gamma * c0) * C
        sc = [jnp.abs(ma) + (1 - af) * x + af * jnp.abs(rn)
              + jnp.abs(f.data) for x in sc]
        return (u._new(res), ((1 - am) * c0) * Mm + (1 - af) * Kv, *sc)
    return system


class _Stepping:
    """run and advance over step(t) (Analysis, CoupledAnalysis): a
    subclass has t, times, results, field(name), step(t) setting
    'cuts', 'last_dt' and 'iterations', and _maxiter() (newton's)."""

    _RECORD = ("u",)                    # (the default of record)

    def _maxiter(self):
        return self.options["maxiter"]

    def _easy(self, easy):
        """The last step easy for newton (advance's growth)."""
        return self.iterations <= easy

    def _models(self):
        """The models stepped (a monolithic block: its fields')."""
        return list(getattr(self.model, "models", None) or [self.model])

    def _implex(self):
        """Implex laws in the models' groups."""
        return any(_has_implex(_law_of(m)) for model in self._models()
                   for m in (getattr(model, "materials", None) or ()))

    def _recorder(self, record):
        """record as a dict name -> None or f(analysis)."""
        if record is None:
            record = self._RECORD
        if not isinstance(record, dict):
            record = {name: None for name in record}
        return record

    def _record(self, record):
        """t to 'times', the fields 'record' to 'results'."""
        self.times.append(self.t)
        for name, fn in record.items():
            self.results.setdefault(name, []).append(
                self.field(name) if fn is None else fn(self))

    def run(self, times, record=None, callback=None, monitor=None):
        """
        Step to each of the given times and record results.

        After each step, the time is appended to ``times``, and the
        recorded values are appended to ``results``.

        Parameters
        ----------
        times : sequence of float
            Times of the steps.
        record : sequence of str or dict, optional
            Results recorded after each step. It is either a sequence of
            names of fields and results (see :meth:`field`), or a dict
            that maps names to functions ``f(analysis)``. Each function
            returns the value to be recorded. If the function is None,
            the field of that name is recorded. Default is all the
            fields.
        callback : callable, optional
            Function ``callback(analysis)`` called after each step.
        monitor : Monitor, optional
            :class:`~fempy.monitor.Monitor` that records each step, with
            the progress, a time limit and checkpoints. It is stored as
            the ``monitor`` attribute. When its time limit is reached,
            the run ends, and ``ended`` is set to "tmax".

        Returns
        -------
        dict
            The ``results`` attribute. For each recorded name, it holds
            the list of the values at all the recorded times, including
            those of earlier runs.

        See Also
        --------
        advance : Steps of adaptive length.
        """
        from fempy.monitor import _monitoring
        record = self._recorder(record)
        with _monitoring(self, "run", monitor) as mon:
            for t in times:
                self.step(t)
                self._record(record)
                over = mon is not None and mon._row(self, t)
                if callback is not None:
                    callback(self)
                if over:
                    self.ended = "tmax"
                    break
        return self.results

    def advance(self, t_end, dt, dt_min=None, dt_max=None, grow=1.5,
                easy=None, stop=None, on_failure="raise", max_steps=None,
                record=None, callback=None, rule=None, monitor=None):
        """
        Step to a final time in steps of adaptive length.

        The first step has the length ``dt``. A step is *easy* if
        Newton's method solves it in at most ``easy`` iterations and
        without cuts. After an easy step, the step length grows by the
        factor ``grow``, up to ``dt_max``. After a step that needed cuts,
        the stepping goes on with the length of its last converged part.
        Results are recorded after each step, as in :meth:`run`.

        Parameters
        ----------
        t_end : float
            Final time.
        dt : float
            Length of the first step.
        dt_min : float, optional
            Shortest step length. If the length of the next step falls
            below it, after cuts or by ``rule``, that step is treated as
            not converged (see ``on_failure``). The last step, to
            ``t_end``, may be shorter.
        dt_max : float, optional
            Longest step length. Default is the whole interval up to
            ``t_end``.
        grow : float, default 1.5
            Factor by which the step length grows after an easy step. If
            1.0, all the steps have the same length.
        easy : int, optional
            Largest number of Newton iterations (linear solves) in an
            easy step. Default is half of ``maxiter``.
        stop : callable, optional
            Function ``stop(analysis)`` called after each step. If it
            returns True, the stepping ends early, and ``ended`` is set
            to "stop". It can be used, for example, to detect a load
            plateau under displacement control. A :class:`Collapse`
            detects the formation of a mechanism under any kind of
            control. If ``stop`` has a method ``start``,
            ``stop.start(analysis)`` is called before the first step.
        on_failure : {"raise", "stop"}, default "raise"
            Action taken when a step does not converge, even after cuts.
            If "raise", a :class:`~fempy.solvers.ConvergenceError` is
            raised. If "stop", the stepping ends, ``ended`` is set to
            "failed", and the time that was not reached is stored in
            ``failed``. The latter is useful, for example, for finding a
            limit load under load control.
        max_steps : int, optional
            Largest number of steps. When it is reached, the stepping
            ends, and ``ended`` is set to "max_steps". This is not
            treated as a failure.
        record, monitor
            As in :meth:`run`.
        callback : callable, optional
            As in :meth:`run`. It is called after ``stop``.
        rule : callable, optional
            Function ``rule(analysis, dt)`` that returns the length of
            the next step, given the length ``dt`` of the last one. If it
            returns None, the growth described above is used. Otherwise,
            it replaces that growth, but ``dt_max`` still applies. By
            default, the method ``next_dt`` of ``stop`` is used, if it
            has one, as :class:`Collapse` does.

        Returns
        -------
        dict
            The ``results`` attribute, as in :meth:`run`.

        Raises
        ------
        ConvergenceError
            If a step does not converge and ``on_failure`` is "raise".

        Warns
        -----
        UserWarning
            If the model has IMPL-EX laws, the steps may grow, and no
            rule is given. An IMPL-EX step is a single linear solve, so
            it is always easy. Its length would therefore grow at every
            step, and the accuracy would be lost.

        Notes
        -----
        After the stepping, ``ended`` gives the reason why it ended:

        - "end": ``t_end`` was reached.
        - "stop": ``stop`` returned True.
        - "failed": a step did not converge.
        - "max_steps": the number of steps reached ``max_steps``.
        - "tmax": the time limit of the monitor was reached.

        After a failure, ``failed`` holds the time that was not reached.
        Otherwise, it is None.

        Examples
        --------
        A bar of an elastic-plastic material is stretched in steps whose
        length grows from 0.1:

        >>> from fempy import Analysis, Dirichlet, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> an = Analysis(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
        >>> results = an.advance(1.0, dt=0.1)
        >>> an.ended, [round(t, 4) for t in an.times]
        ('end', [0.1, 0.25, 0.475, 0.8125, 1.0])
        """
        from fempy.monitor import _monitoring
        with _monitoring(self, "advance", monitor) as mon:
            self._advancing(t_end, dt, dt_min, dt_max, grow, easy, stop,
                            on_failure, max_steps, record, callback, rule,
                            mon)
        return self.results

    def _advancing(self, t_end, dt, dt_min, dt_max, grow, easy, stop,
                   on_failure, max_steps, record, callback, rule, mon):
        from fempy.solvers import ConvergenceError
        easy = self._maxiter() // 2 if easy is None else easy
        dt_max = float(t_end) - float(self.t) if dt_max is None else dt_max
        record = self._recorder(record)
        self.failed = None
        self.ended = "end"
        dt, t_end = float(dt), float(t_end)
        steps = 0
        if rule is None:
            rule = getattr(stop, "next_dt", None)
        if rule is None and grow > 1 and dt_max > dt and self._implex():
            warnings.warn(
                "advance: Implex laws and no step rule: the steps grow by "
                "newton's iterations, but an IMPL-EX step is one linear "
                "solve (always easy), so dt grows by 'grow' every step and "
                "the accuracy is lost; give grow=1.0 (fixed steps), a "
                "rule= or a stop with next_dt (Collapse)", stacklevel=2)
        if stop is not None and hasattr(stop, "start"):
            stop.start(self)
        while self.t < t_end * (1 - 1e-12):
            if max_steps is not None and steps >= max_steps:
                self.ended = "max_steps"
                break
            t = min(float(self.t) + dt, t_end)
            try:
                if dt_min is not None and dt < dt_min:
                    # (the planned length: the remainder to t_end may
                    # be shorter)
                    raise ConvergenceError(
                        f"Analysis: step {dt:g} below dt_min = "
                        f"{dt_min:g}")
                self.step(t)
                steps += 1
            except ConvergenceError:
                if on_failure != "stop":
                    raise
                self.failed, self.ended = t, "failed"
                break
            self._record(record)
            over = mon is not None and mon._row(self, self.t)
            fired = stop is not None and stop(self)
            if callback is not None:
                callback(self)
            if fired:
                self.ended = "stop"
                break
            if over:
                self.ended = "tmax"
                break
            new = None if rule is None else rule(
                self, self.last_dt if self.cuts else dt)
            if new is not None:
                dt = min(float(new), dt_max)
            elif self.cuts:
                dt = self.last_dt
            elif self._easy(easy):
                dt = min(dt * grow, dt_max)


class Analysis(_Stepping):
    """
    Time-stepping analysis of a model.

    An analysis holds the solution of a :class:`~fempy.model.Model` at
    the current time ``t``. The solution consists of the unknown field
    ``u``, its velocity ``v`` and acceleration ``a``, and the state of
    the materials. The state holds the internal variables of the laws,
    such as the plastic strain. Each call of :meth:`step` solves the
    model at a new time by Newton's method, starting from the last
    converged solution. In this way, the analysis follows a load path or
    a time history. In static problems, ``t`` acts as a load parameter.
    The prescribed values and the loads follow it through their
    amplitudes.

    Parameters
    ----------
    model : Model, Coupled or Domain
        Model to be solved. A :class:`~fempy.coupling.Coupled` model of
        several fields gives a :class:`~fempy.coupling.CoupledAnalysis`
        instead. A domain is turned into a model with the arguments
        below, as by ``Model(model, physics, constraints, ...)``.
    physics, constraints, loads, fixed, params
        Arguments of :class:`~fempy.model.Model` that define what is
        solved. They are accepted only when ``model`` is a domain.
    axisymmetric, plane, axis, rayleigh, dampers
        Arguments of :class:`~fempy.model.Model` that define the
        geometry and the damping. They are accepted only when ``model``
        is a domain.
    u : nField, optional
        Initial solution. Default is zero. A model defined by a kernel
        requires it, because it sets the shape of the unknown.
    state : dict, optional
        Initial state of the materials, given as values of the internal
        variables of the laws by name. Examples are
        ``{"plastic_strain": eps0}`` and ``{"ice": 1.0}`` (see
        :meth:`Model.initial_state <fempy.model.Model.initial_state>`).
        The other entries start from zero. Like ``u``, the values may
        depend on the inputs of a differentiated function.
    integrator : Static, BDF, Newmark, GeneralizedAlpha, str or True, optional
        Time integration scheme. The following integrators are
        available:

        - :class:`Static` for problems without rates.
        - :class:`BDF` for first-order problems, such as damping, creep
          or transient diffusion.
        - :class:`Newmark` and :class:`GeneralizedAlpha` for dynamics.
          They require the density ``rho`` of the materials.

        An integrator may also be given by name: "static", "bdf1",
        "bdf2", "newmark" or "generalized-alpha". ``True`` stands for
        Newmark. By default, the integrator is chosen at the first step.
        It is BDF(1) if the model has damping or storage, and Static
        otherwise.
    cutback : int, default 6
        Number of times a step that does not converge is cut in half
        before a :class:`~fempy.solvers.ConvergenceError` is raised.
    solver : str or object, default "auto"
        Linear solver of Newton's method (see :mod:`fempy.solvers`). The
        same solver is kept over the steps. Thus, PARDISO reuses its
        symbolic analysis and, as long as the matrix does not change,
        its factorization.
    tol : float, default 1e-10
        Tolerance of Newton's method. It is relative to the force scale
        of the terms of the model. Therefore, it does not depend on the
        units or on the step length.
    maxiter : int, default 20
        Largest number of Newton iterations in a step.
    verbose : bool, default False
        Whether to print the progress of Newton's method and the step
        cuts. At the first step, it also prints how the steps are solved.
    local : bool, default False
        Whether convergence is required at each degree of freedom,
        relative to its own force scale, instead of in the norm. The norm
        is dominated by the largest forces. The local test is therefore
        stricter where the forces in a part of the domain are much
        smaller than elsewhere.
    linesearch : bool, optional
        Whether Newton steps that do not reduce the residual are halved.
        This prevents Newton's method from cycling on sharp
        nonlinearities, such as plasticity near a limit load or a phase
        change. By default, it is on for models with storage laws and
        off otherwise. It is never on by default with Lagrange
        constraints, which it does not take.
    fastest : {"constant", "linear", "nonlinear"}, default "constant"
        Fastest allowed way of solving a step (see Notes). If
        "nonlinear", every step is solved by Newton iterations. This is
        the reference against which the faster ways can be checked.

    Attributes
    ----------
    model : Model
        Model being solved.
    t : float
        Current time, zero at the start.
    u : nField
        Solution at ``t``.
    v : nField
        Velocity at ``t``. In quasi-static steps, it is the mean
        velocity of the last step.
    a : nField
        Acceleration at ``t``.
    times : list of float
        Times of the steps taken by :meth:`run` and :meth:`advance`.
    results : dict
        Results recorded at these times. For each name, it holds the
        list of the values.
    cuts : int
        Number of times the last step was halved.
    last_dt : float
        Length of the last converged part of the last step.
    iterations : int
        Number of Newton iterations (linear solves) in the last step, the
        largest over its parts if it was cut. It is one for a linear
        step.
    ended : str
        Reason why the last :meth:`run` or :meth:`advance` ended (see
        :meth:`advance`).
    monitor : Monitor or None
        Monitor that records the steps, if one was attached or given to
        a run.

    See Also
    --------
    fempy.model.Model : Model to be solved.
    fempy.monitor.Monitor : Progress, time limits and checkpoints of a
        run.
    fempy.io.write : Writing results to files for other programs.

    Notes
    -----
    The way a step is solved depends on the model. The fastest way that
    the model allows is chosen (see :mod:`fempy.linearity`):

    - "constant": the stiffness matrix is assembled and factorized once
      for each step length, and a step takes a single solve. This is
      possible when every law is linear with a constant tangent, as in
      linear elasticity or in Fourier's and Darcy's laws.
    - "linear": the residual is affine in ``u`` at a fixed material
      state. A step then takes one evaluation of the residual and one
      solve. An example is IMPL-EX plasticity.
    - "nonlinear": Newton's method iterates until convergence.

    :meth:`summary` prints the chosen way. If a faster way is not
    possible, it also prints the reason.

    Damping acts in quasi-static steps too, where it gives creep. This
    applies to Rayleigh damping, Kelvin-Voigt materials and dashpots.
    After each step, every :class:`~fempy.constraints.Dirichlet`
    constraint holds its reaction, and every
    :class:`~fempy.constraints.Macro` constraint holds its results.

    An analysis is differentiable. Let a function build an analysis from
    its parameters, run it and return a result. This function can be
    differentiated by :func:`jax.grad`, :func:`jax.jacfwd` and the other
    transformations of JAX. The differentiation passes through all the
    steps and the evolution of the material state.

    Examples
    --------
    A cantilever beam in plane stress is clamped at its left end and
    loaded by a shear traction at its right end:

    >>> from fempy import Analysis, Dirichlet, Load, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(10.0, 1.0, nx=20, ny=2, etype="quad9")
    >>> an = Analysis(d, M.Elastic(M.isotropic(1.0, 0.3)), plane="stress",
    ...               constraints=[Dirichlet("left")],
    ...               loads=[Load("right", [0.0, -1e-5])])
    >>> an = an.step(1.0)
    >>> round(float(an.u["right"][:, 1].mean()), 5)    # tip deflection
    -0.0402

    The tip deflection is now written as a function of Young's modulus,
    and its derivative is computed:

    >>> import jax
    >>> def tip(E):
    ...     an = Analysis(d, M.Elastic(M.isotropic(E, 0.3)), plane="stress",
    ...                   constraints=[Dirichlet("left")],
    ...                   loads=[Load("right", [0.0, -1e-5])])
    ...     return an.step(1.0).u["right"][:, 1].mean()
    >>> round(float(jax.grad(tip)(1.0)), 5)
    0.0402
    """

    def __new__(cls, model=None, *args, **kwargs):
        from fempy.coupling import Coupled, CoupledAnalysis
        if cls is Analysis and isinstance(model, Coupled):
            return CoupledAnalysis(model, *args, **kwargs)
        return super().__new__(cls)

    def __init__(self, model, physics=None, constraints=(), loads=(),
                 fixed=(), u=None, params=(), axisymmetric=None,
                 integrator=None, rayleigh=None, dampers=(),
                 cutback=6, solver="auto", tol=1e-10, maxiter=20,
                 verbose=False, local=False,
                 linesearch=None, axis=None, fastest="constant",
                 plane="strain", state=None):
        if isinstance(model, Model) or getattr(model, "_is_model", False):
            if physics is not None or constraints or loads or len(fixed) \
                    or params or axisymmetric or rayleigh is not None \
                    or dampers or axis is not None or plane != "strain":
                raise TypeError("Analysis(model, ...): the physics "
                                "arguments belong to the Model")
        else:
            if physics is None:
                raise TypeError("Analysis(d, physics, ...) or "
                                "Analysis(model, ...)")
            if u is None and not isinstance(physics, (dict, _M.Law,
                                                      _M.Material, _M.of)):
                raise ValueError("Analysis with a kernel needs u (the "
                                 "initial unknown, an nField)")
            model = Model(model, physics, constraints, loads, fixed,
                          params, vshape=None if u is None else u.vshape,
                          axisymmetric=axisymmetric, rayleigh=rayleigh,
                          dampers=dampers, axis=axis, plane=plane)
        integrator = _integrator(integrator)
        if isinstance(integrator, Newmark) and model.densities is None:
            raise ValueError("Analysis: a dynamic integrator needs the "
                             "density (the materials' rho)")
        if fastest not in _L.TIERS:
            raise ValueError(f"Analysis: fastest {fastest!r}, not one of "
                             f"{_L.TIERS}")
        self.model = model
        self.integrator = integrator    # (None: chosen at the first step)
        self.cutback = cutback
        self.fastest = fastest          # (the fastest tier allowed)
        # one linear solver kept over the steps: PARDISO keeps its
        # symbolic analysis and, while the matrix stays the same (a linear
        # problem at a constant step), its factorization (a solve only)
        from fempy.solvers import _linear_solver
        if isinstance(solver, str):
            solver = _linear_solver(solver)[0]
        self.options = dict(solver=solver, tol=tol, maxiter=maxiter,
                            verbose=verbose, local=local)
        if linesearch is not None:
            self.options["linesearch"] = linesearch
        self.u = model.zero() if u is None else u
        self.v = self.u * 0.0           # velocity (quasi-static: of the
        self.a = self.u * 0.0           # last step), acceleration
        self._carry = {}                # kept by the integrator
        self._mats = None               # (mass, damping) matrices
        self._stiff = None              # (model, dt, K, r0): see _stiffness
        self._loadvecs = None           # the loads' vectors (kept)
        self._states = model.initial_state(state)
        self.t = 0.0
        self.times, self.results = [], {}
        self.monitor = None             # (fempy.Monitor)
        # the model and states the last step started from (results)
        self._last = (self._states, model)
        if model.material and not model._missing() and any(model._storing):
            # the initial content: of the inputs at the start (Coupled
            # rebinds the model to those of the end of each step), at the
            # first step's dt (the structure of the steps' models: one
            # compiled storage)
            self._carry["storage"] = _Start(self.model.at_time(self.t))

    def _content(self, m=None):
        """The content vector of the storage at the current u and state
        of model m (default: the model at the current time)."""
        m = self.model.at_time(self.t) if m is None else m
        leaves, tdef = jax.tree_util.tree_flatten((m, self._states))
        return _content_of(_flat_system(tdef)[2])(self.u,
                                                  tuple(leaves))

    # ### The model's parts (as attributes)
    @property
    def domain(self):
        """Domain of the model."""
        return self.model.domain

    @property
    def physics(self):
        """Physics of the model, as given to it."""
        return self.model.physics

    @property
    def material(self):
        """Whether the physics of the model are materials, not a kernel."""
        return self.model.material

    @property
    def axisymmetric(self):
        """Whether the model is axisymmetric."""
        return self.model.axisymmetric

    @property
    def constraints(self):
        """Constraints of the model."""
        return self.model.constraints

    @property
    def loads(self):
        """Loads of the model, including its boundary terms and body
        forces."""
        return self.model.loads

    @property
    def fixed(self):
        """Degrees of freedom of the model that are kept at their
        values."""
        return self.model.fixed

    def __repr__(self):
        r = repr(self.model)
        what = r[r.index("(") + 1:-1]
        return f"Analysis({what}, t={self.t:g})"

    def summary(self):
        """
        Describe the analysis at the current time.

        Returns
        -------
        str
            Summary of the model and of how a step is solved. The model
            is described by its laws, coupling terms, loads and
            constraints. The solution of a step is described by the
            integrator, the way of solving (see the Notes of
            :class:`Analysis`), the linear solver, the options of
            Newton's method, and the last step.

        Notes
        -----
        If no integrator was given, the summary shows the one that will
        be chosen at the first step. If a faster way of solving is not
        possible, the summary gives the reason. It names the first
        element group, law, effect, load or constraint that prevents it
        (see :mod:`fempy.linearity`).

        Examples
        --------
        The plasticity of the bar from the example of :meth:`run` needs
        Newton iterations. The summary also notes that its IMPL-EX
        version would take a single solve per step:

        >>> from fempy import Analysis, Dirichlet, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> an = Analysis(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
        >>> print(an.summary())  # doctest: +ELLIPSIS
        Analysis at t = 0
          Model 'u': Domain(quad4, nelem=10, ndime=2), 44 dofs
            law: Plastic(Mises)
            quadrature: degree 3 (4 points), faces degree 1 (1 point)
            constraints: Dirichlet('left', comps=0), Dirichlet('bottom', comps=1),
                Dirichlet('right', comps=0)
          integrator: Static() (chosen: Static, BDF(1) with damping or storage)
          solve: nonlinear, newton iterations (not linear: Plastic(Mises) has internal
              variables (plastic_strain, kappa, backstress; Implex of it: linear))
          newton: ..., tol 1e-10, maxiter 20
        """
        from fempy.model import _wrap
        return _wrap([f"Analysis at t = {self.t:g}"] + [
            "  " + line for line in self.model._summary() + self._setup()])

    def _setup(self):
        """The lines of summary on solving: integrator, tier, newton,
        what is reassembled, the last step."""
        model = self.model
        lines = []
        bound = not (model.material and model._missing())
        mm = model.at_time(self.t).at_dt(getattr(self, "last_dt", 0.0)) \
            if bound else None
        storing = bound and bool(model.material) and any(mm._storing)
        ig = self.integrator
        if ig is None:
            C = self.matrices()[1] if bound else None
            ig = f"{Static() if C is None and not storing else BDF(1)!r} " \
                "(chosen: Static, BDF(1) with damping or storage)"
        lines.append(f"integrator: {ig!r}" if not isinstance(ig, str)
                     else f"integrator: {ig}")
        lines.append("solve: " + (_L.describe(mm, storing, self.fastest)
                                  if bound else "decided at the first "
                                  "step (unbound inputs)"))
        o = self.options
        sv = o["solver"]
        name = getattr(sv, "__name__", None) or type(sv).__name__
        if getattr(sv, "precond", None) is not None:
            name += f"({sv.precond})"
        extra = [what for what, on in (
            ("line search", o.get("linesearch", _default_linesearch(
                storing, self.model.constraints))),
            ("local convergence", o["local"])) if on]
        lines.append(f"newton: {name}, tol {o['tol']:g}, maxiter "
                     f"{o['maxiter']}" + "".join(", " + e for e in extra))
        again = [what for what, on in (
            ("mass and damping", model._varying_matrices),
            ("loads", model._varying_loads)) if on]
        if again:
            lines.append(f"each step: {' and '.join(again)} (of fields or "
                         "t)")
        if hasattr(self, "last_dt"):
            lines.append(f"last step: dt {self.last_dt:g}, newton "
                         f"iterations {self.iterations}, cuts {self.cuts}")
        return lines

    @property
    def state(self):
        """State of the materials at the current time.

        The state is a tuple of gFields, which are the internal variables
        of the law. If the model has element groups, it is a dict of
        such tuples, keyed by group. If the physics are not materials,
        the tuple is empty. The entries of the state are also available
        as results by name (see :meth:`field`). The methods of the model
        accept the state as it is, for example
        ``an.model.stress(an.u, an.state)``.
        """
        if not self.model.material:
            return ()
        keys = self.model._s.keys
        if keys[0] is None:
            return self._states[0]
        return dict(zip(keys, self._states))

    # ### Solving
    def matrices(self):
        """
        Return the mass and damping matrices of the model.

        Returns
        -------
        tuple
            Pair ``(M, C)`` of the mass matrix and the damping matrix.
            Each is None if the model has no such matrix. The matrices
            are assembled at the first call and then kept.

        See Also
        --------
        fempy.model.Model.mass, fempy.model.Model.damping
        """
        if self._mats is None:
            m = self.model
            Mm = m.mass()
            C = m.damping(m.at_dt(0.0).initial_state(), mass=Mm)
            self._mats = (Mm, C)
        return self._mats

    def _stiffness(self, base, inner, dt, mm):
        """(K, r0) of the step's system base(u, *inner, f) of a constant
        stiffness (the tier "constant") of the step's model mm, r = K u +
        r0 - f: K the tangent, assembled once per model and dt (equal up
        to round-off: a time step off by an ulp; the model rebound to other
        inputs, by Coupled, is the same: _same_but_inputs), r0 = r(0) at
        the step's state and inputs (once too where it depends on
        neither: no material state and coupling inputs, or plane stress
        of an affine law; else a residual each step)."""
        from fempy.solvers import _close
        z = self.u * 0.0
        hit = self._stiff
        if hit is None or not _same_but_inputs(hit[0], self.model) or \
                not _close(np.asarray([hit[1]]), np.asarray([dt])):
            r0, K = _system_of(base)(z, *inner, z)
            fixed = all(_stateless(m, st) for m, st in
                        zip(mm.materials, self._states))
            hit = self._stiff = (self.model, dt, K,
                                 r0.data if fixed else None)
            if not fixed:
                return K, r0.data
        K, r0 = hit[2], hit[3]
        if r0 is None:
            r0 = _residual_of(base)(z, *inner, z).data
        return K, r0

    def external(self, t=None):
        """
        Return the external load vector at a given time.

        Parameters
        ----------
        t : float, optional
            Time. Default is the current time.

        Returns
        -------
        nField
            Nodal forces of the loads.

        See Also
        --------
        externals : Load vectors at several times.
        """
        t = self.t if t is None else t
        if self.model._varying_loads:   # (loads of fields or t: rebuilt)
            m = self.model.at_time(t)
            return m.external(t, _flat_call(m, "load_vectors"))
        if self._loadvecs is None:
            self._loadvecs = self.model.load_vectors()
        return self.model.external(self.t if t is None else t,
                                   self._loadvecs)

    def externals(self, times):
        """
        Return the external load vectors at several times.

        Parameters
        ----------
        times : sequence of float
            Times at which the loads are evaluated.

        Returns
        -------
        array
            Data of :meth:`external` at each time, stacked into an array
            of shape ``(len(times), nnode, ...)``.
        """
        model = self.model
        if model._varying_loads or not hasattr(model, "externals"):
            return jnp.stack([jnp.asarray(self.external(t).data,
                                          dtype=float) for t in times])
        if self._loadvecs is None:
            self._loadvecs = model.load_vectors()
        return model.externals(times, self._loadvecs)

    def _load_table(self, times):
        """(A, W) of the loads at each of 'times' (Model.load_table, the
        vectors kept: externals is the sum of A[j, i] W[i]); None if the
        load vectors vary (externals then)."""
        model = self.model
        if model._varying_loads or not hasattr(model, "load_table"):
            return None
        if self._loadvecs is None:
            self._loadvecs = model.load_vectors()
        return model.load_table(times, self._loadvecs)

    def _solve(self, t):
        """newton to time t from the current solution: (u, states,
        (states, model) of the step, (v, a, carry) at t)."""
        model = self.model
        model._set_time(t)
        model._check(self.u)
        dt = t - self.t
        f = self.external(t)
        mm = model.at_time(t).at_dt(dt)
        # (model, state) flattened once per step: only arrays into the
        # compiled system, forces and state update
        leaves, tdef = jax.tree_util.tree_flatten((mm, self._states))
        base, update, storage = _flat_system(tdef)
        S = storage if any(mm._storing) else None
        inner = (tuple(leaves),)
        if model._varying_matrices:     # (of fields or t: reassembled)
            Mm = _flat_call(mm, "mass")
            C = _flat_call(mm, "damping", mm.initial_state(), Mm)
        else:
            Mm, C = self.matrices()
        if self.integrator is None:     # quasi-static: viscous if damped
            self.integrator = Static() if C is None and S is None \
                else BDF(1)
        self.info = {}                  # (newton's iterations of the step)
        kw = dict(constraints=model.constraints, info=self.info,
                  **self.options)
        # generalized plane strain: its free components newton's Global
        # unknowns (z in the leaves of the step's model)
        oop = getattr(mm, "out_of_plane", None)
        G = None
        if oop is not None and any(oop.free):
            from fempy.constraints import Global
            idx = _out_of_plane_leaves((mm, self._states))
            G = Global(*_out_of_plane_fns(tdef, idx), oop.free)
            kw["constraints"] = tuple(model.constraints) + (G,)
        if _default_linesearch(S is not None, kw["constraints"]):
            kw.setdefault("linesearch", True)
        if self._least:                 # (a CoupledAnalysis's sweeps)
            kw["least"] = self._least
        if self.options["verbose"] and not getattr(self, "_told", False):
            print(f"Analysis: {_L.describe(mm, S is not None, self.fastest)}")
            self._told = True
        tier = _L.tier(mm, S is not None, self.fastest)[0]
        step = (base, inner)
        if tier != "nonlinear":
            # (one evaluation, one solve: the step systems of BDF and
            # Newmark are affine with the model's M, C fixed in the step)
            kw["linear"] = True
        if tier == "constant":
            # K assembled once (per dt): r = K u + r0 - f
            step = (_affine_system, self._stiffness(base, inner, dt, mm))
        u, v, a, carry = self.integrator._solve(self, t, dt, *step, f, Mm,
                                               C, kw, S=S)
        if _CHECK_TIERS and tier != "nonlinear":
            self._check_tier(tier, u, t, dt, base, inner, f, Mm, C, kw, S)
        if oop is not None:             # (the solved z, the resultants)
            if G is not None:
                z, res = jnp.asarray(G.z), jnp.asarray(G.resultant)
            else:
                z = oop.z
                res = _out_of_plane_resultants(tdef)(u, tuple(leaves))
            mm = mm.with_out_of_plane(oop.replace(z=z, resultant=res))
            leaves = jax.tree_util.tree_leaves((mm, self._states))
        new, ok = update(u.data, leaves) if mm.material else ((), True)
        if not bool(ok):
            # (a local return failed after equilibrium: IMPL-EX's stress
            # does not see it; the step is cut like newton's failures)
            from fempy.solvers import ConvergenceError
            raise ConvergenceError(f"Analysis: the material state at t = "
                                   f"{t:g} is not finite (a failed return)")
        return u, new, (self._states, mm), (v, a, carry)

    def _check_tier(self, tier, u, t, dt, base, inner, f, Mm, C, kw, S):
        """A test aid (_CHECK_TIERS, on in fempy's tests): the step of a
        faster tier solved again by newton iterations (the step system
        as such, its own solver), the same u, or an AssertionError: a
        law's or effect's linearity above the truth fails here."""
        if isinstance(u.data, jax.core.Tracer):
            return                      # (under differentiation)
        kw = dict(kw, linear=False, info={}, solver="auto")
        ref = self.integrator._solve(self, t, dt, base, inner, f, Mm, C,
                                    kw, S=S)[0].data
        x, y = np.asarray(u.data), np.asarray(ref)
        scale = float(np.abs(y).max())  # (+ a floor: round-off of a zero u)
        if not np.allclose(x, y, rtol=1e-6, atol=1e-6 * scale + 1e-12):
            raise AssertionError(
                f"Analysis: the step to t = {t:g} of the tier {tier!r} "
                f"differs from newton iterations by "
                f"{float(np.abs(x - y).max()):.3g} (max |u| {scale:.3g}): "
                "a linearity above the truth? (fempy.linearity)")

    def step(self, t):
        """
        Advance the analysis to time ``t``.

        The model is solved at ``t`` by Newton's method, starting from
        the current solution and material state. These are then replaced
        by the new ones. If the step does not converge, it is cut in
        half, and its parts are solved in turn. A part may be halved
        again, up to ``cutback`` times.

        Parameters
        ----------
        t : float
            Time to be reached.

        Returns
        -------
        Analysis
            The analysis itself. Thus, a result can be read directly, as
            in ``an.step(1.0).u``.

        Raises
        ------
        ConvergenceError
            If the step does not converge even after ``cutback``
            halvings. It is also raised at once if the matrix of a linear
            step is singular, because halving the step would not help.
            In both cases, the analysis stays at the end of its last
            converged part.

        Notes
        -----
        After the step, ``cuts`` holds the number of halvings, and
        ``last_dt`` holds the length of the last converged part.
        ``iterations`` holds the largest number of Newton iterations
        (linear solves) among the parts. It is one for a linear step.
        """
        t0 = float(self.t)
        targets = [float(t)]            # the pending ends of the steps
        self.cuts, self.iterations = 0, 0
        while targets:
            tt = targets[-1]
            try:
                self.u, self._states, last, (v, a, carry) = \
                    self._solve(tt)
            except RuntimeError as e:
                if getattr(e, "singular", False):
                    raise               # (the halvings would not help)
                if len(targets) > self.cutback:
                    from fempy.solvers import ConvergenceError
                    raise ConvergenceError(
                        f"Analysis: no convergence from t = {self.t:g} to "
                        f"{tt:g} after {self.cutback} step cuts")
                targets.append(0.5 * (self.t + tt))
                self.cuts += 1
                if self.options["verbose"]:
                    print(f"Analysis: step cut to t = {targets[-1]:g}")
                continue
            self.last_dt = tt - float(self.t)
            self.iterations = max(self.iterations,
                                  self.info.get("iterations", 0))
            self.t, self._last = tt, last
            if getattr(last[1], "out_of_plane", None) is not None:
                # (the solved z: the start of the next step)
                self.model = self.model.with_out_of_plane(
                    last[1].out_of_plane)
            # (static: newton's residual at u is the reaction, kept)
            r = self.info.get("residual")
            self._reaction = (self.u, r) if r is not None and isinstance(
                self.integrator, Static) else None
            self.v, self.a = self.u._new(v), self.u._new(a)
            self._carry = carry
            targets.pop()
        if self.t != float(t):          # (cannot happen)
            raise RuntimeError(f"Analysis: reached t = {self.t:g}, not {t:g}"
                               f" (from {t0:g})")
        return self

    # (a member of its own: the API reference shows a class's own ones)
    advance = _Stepping.advance
    _least = 0                          # (the fewest solves of a step)

    def run(self, times, record=None, callback=None, monitor=None):
        """
        Step through a sequence of times and record results.

        Each of the times is reached by :meth:`step`. After each step,
        the time is appended to ``times``, and the recorded results are
        appended to ``results``.

        Parameters
        ----------
        times : sequence of float
            Times of the steps, in increasing order.
        record : sequence of str or dict, optional
            Results recorded after each step. It is either a sequence of
            names accepted by :meth:`field`, or a dict that maps names to
            functions ``f(analysis)``. Each function returns the value to
            be recorded. If the function is None, the field of that name
            is recorded. Default is "u" only.
        callback : callable, optional
            Function ``callback(analysis)`` called after each step.
        monitor : Monitor, optional
            :class:`~fempy.monitor.Monitor` that records each step, with
            the progress, a time limit and checkpoints. It is stored as
            the ``monitor`` attribute. When its time limit is reached,
            the run ends, and ``ended`` is set to "tmax".

        Returns
        -------
        dict
            The ``results`` attribute. For each recorded name, it holds
            the list of the values at all the recorded times, including
            those of earlier runs.

        See Also
        --------
        advance : Steps of adaptive length.

        Notes
        -----
        Let a model have a constant stiffness matrix, and let the steps
        of a run have equal lengths. Such a run is compiled into a single
        program (:func:`jax.lax.scan`), in which the matrix is factorized
        only once. A callback prevents this, because it needs the
        analysis after each step.

        Within a compiled run, the record functions see ``t`` as a value
        traced by JAX. A function that needs ``t`` as a number therefore
        makes the steps run one by one. Moreover, the record functions
        must read the analysis that they are given as the argument. While
        they are called, the analysis object itself stays at the start
        of the program. For example, ``lambda _: an.u.max()`` would
        record the same value at each step. The ``reaction`` of a
        :class:`~fempy.constraints.Dirichlet` constraint is that of the
        step, as in a run of separate steps.

        Examples
        --------
        A bar of an elastic-plastic material (von Mises, yield stress
        250) is stretched in four steps. The displacement of its right
        end grows with ``t``:

        >>> from fempy import Analysis, Dirichlet, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> an = Analysis(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
        >>> results = an.run([0.25, 0.5, 0.75, 1.0],
        ...                  record=["u", "mises", "kappa"])
        >>> an.times
        [0.25, 0.5, 0.75, 1.0]
        >>> [round(float(s.max()), 1) for s in results["mises"]]
        [195.3, 250.0, 250.0, 250.0]
        >>> [round(float(k.max()), 5) for k in results["kappa"]]
        [0.0, 0.00079, 0.00192, 0.00306]
        """
        from fempy import _scan
        from fempy.monitor import _monitoring
        if callback is not None:
            return super().run(times, record, callback, monitor)
        record = self._recorder(record)
        with _monitoring(self, "run", monitor) as mon:
            metrics = {} if mon is None else dict(mon.metrics)
            key = tuple(record.items())
            if metrics:                 # (computed in the compiled steps)
                key += ((_METRICS, tuple(metrics.items())),)

            def rec(an):
                out = {n: an.field(n) if fn is None else fn(an)
                       for n, fn in record.items()}
                if metrics:
                    out[_METRICS] = {k: f(an) for k, f in metrics.items()}
                return out
            for t, got in zip(times, _scan.iterate(self, times, rec, key)):
                m = got.pop(_METRICS, None)
                self.times.append(float(t))
                for n, x in got.items():
                    self.results.setdefault(n, []).append(x)
                # (inside a run of compiled steps the analysis is at its
                # end: the time limit acts at the ends of such runs)
                if mon is not None and mon._row(
                        self, t, m, inside=float(self.t) != float(t)):
                    self.ended = "tmax"
                    break
        return self.results

    # ### Results
    @property
    def stress(self):
        """Stress at the Gauss points, a gField of 3 x 3 tensors.

        It includes the stress of Kelvin-Voigt dashpots.
        """
        return self.field("stress")

    @property
    def viscous_stress(self):
        """Stress of Kelvin-Voigt dashpots at the Gauss points.

        It is given by ``D : de/dt``, where ``D`` is the viscosity of the
        dashpot and ``de/dt`` is the strain rate. In element groups
        without a dashpot, it is zero. This stress is included in
        :attr:`stress`.
        """
        return self.field("viscous_stress")

    @property
    def strain_rate(self):
        """Strain rate at the Gauss points, computed from the velocity.

        In quasi-static steps, it is the change of the strain over the
        last step divided by the length of the step.
        """
        return self.field("strain_rate")

    @property
    def strain(self):
        """Small strain at the Gauss points, a gField of 3 x 3 tensors.

        In two dimensions, the zz component depends on the kind of the
        model. It is zero in plane strain, and it is the out-of-plane
        strain in plane stress. In an axisymmetric model, it is the hoop
        strain.
        """
        return self.field("strain")

    @property
    def mises(self):
        """Von Mises equivalent stress at the Gauss points."""
        return self.field("mises")

    @property
    def moduli(self):
        """Tangent moduli of the laws at the Gauss points, a gField.

        For a solid law, the moduli are ``C = d sigma / d eps``, given as
        3 x 3 x 3 x 3 tensors. For a diffusion law, they are the
        conductivity ``-d q / d grad u``, given as 3 x 3 tensors. The
        moduli are evaluated at the current solution and at the material
        state from which the last step started. Thus, for a law with
        internal variables, they are the consistent tangent of that step.
        A law that depends on the fields or on the time (an
        :class:`~fempy.materials.of`) is evaluated at their current
        values. For other values of the fields and the time, use
        :meth:`evaluate`.
        """
        return self.field("moduli")

    @property
    def out_of_plane(self):
        """Out-of-plane values of generalized plane strain.

        It is the :class:`~fempy.model.OutOfPlane` solved in the last
        step. It holds the out-of-plane strain ``e0``, the curvatures
        ``(kx, ky)``, the force ``N`` and the moments ``(Mx, My)``. For
        other models, it is None.
        """
        o = getattr(self._last[1], "out_of_plane", None)
        return o if o is not None else getattr(self.model, "out_of_plane",
                                               None)

    @property
    def reaction(self):
        """Nodal reactions, an nField.

        The reactions are the residual ``f_int - f_ext``. The residual is
        zero at the free degrees of freedom. At the fixed degrees of
        freedom, it equals the support forces.
        """
        return self.field("reaction")

    def field(self, name):
        """
        Return a result at the current time, given its name.

        Parameters
        ----------
        name : str
            Name of the result. The following names are accepted:

            - "u", "v" and "a": the solution, its velocity and its
              acceleration.
            - The name of the model's field, which is the same as "u".
              An example is "T" of a :class:`~fempy.model.Heat` model
              (see :attr:`Model.name <fempy.model.Model.name>`). Any of
              the results below may also be prefixed by this name, for
              example "T.flux" or "T.v". This is how the results are
              named in a :class:`~fempy.coupling.CoupledAnalysis`.
            - "reaction": the nodal reactions, that is, the residual. It
              is zero at the free degrees of freedom and equals the
              support forces at the fixed ones.
            - For solids: "stress", "viscous_stress", "strain",
              "strain_rate" and "mises". The "stress" includes the stress
              of Kelvin-Voigt dashpots, and "viscous_stress" is the
              stress of the dashpots alone. The "mises" is the von Mises
              equivalent stress.
            - For diffusion: "flux", "gradient" and "content".
            - For both: "moduli", the tangent moduli of the laws (see
              :attr:`moduli`).
            - "out_of_plane": the solved
              :class:`~fempy.model.OutOfPlane` of generalized plane
              strain.
            - An entry of the material state, such as "plastic_strain"
              or "kappa" of :class:`~fempy.materials.Plastic` (see
              :meth:`Model.state_names <fempy.model.Model.state_names>`).

        Returns
        -------
        nField or gField
            The result. The solution, its rates and the reactions are
            given at the nodes, and the other results at the Gauss
            points. If the model has element groups, a state entry is
            zero in the groups whose material has no such entry.

        Raises
        ------
        KeyError
            If the model has no result of this name. The message lists
            the results that it has.

        See Also
        --------
        fempy.model.Model.field : A result of a model, from a given
            solution and state.

        Examples
        --------
        The equivalent plastic strain of the bar from the example of
        :meth:`run` is read at the Gauss points:

        >>> from fempy import Analysis, Dirichlet, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> an = Analysis(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     Dirichlet("right", 0.004, comps=0)])
        >>> kappa = an.step(1.0).field("kappa")
        >>> kappa.shape, round(float(kappa.max()), 5)
        ((10, 4), 0.00307)

        In the next example, a square is held at a temperature of 10 on
        its left side and of 0 on its right side. The temperature is read
        by the name of the field of the :class:`~fempy.model.Heat` model,
        "T". The heat flux is read by the name prefixed with "T". It is
        uniform and directed along x:

        >>> from fempy import Heat, Material
        >>> sq = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
        >>> hot = Analysis(Heat(sq, Material(heat=M.Fourier(2.0)),
        ...                     constraints=[Dirichlet("left", 10.0),
        ...                                  Dirichlet("right", 0.0)]))
        >>> T = hot.step(1.0).field("T")
        >>> hot.model.name, bool((T.data == hot.u.data).all())
        ('T', True)
        >>> q = hot.field("T.flux")
        >>> q.shape, round(float(q[..., 0].min()), 9)
        ((16, 4, 3), 20.0)
        """
        own = self.model.name
        if name == own:
            name = "u"
        base, _, sub = name.partition(".")
        if sub and base == own:
            return self.field(sub)
        if name in ("u", "v", "a"):     # (on a linear(): the midsides
            f = getattr(self, name)     # interpolated)
            return f.domain.complete(f)
        if name == "out_of_plane":
            return self.out_of_plane
        states, mm = self._last         # (the step from the old states)
        if name == "reaction":
            kept = getattr(self, "_reaction", None)
            if kept is not None and kept[0] is self.u:
                return kept[1]
            return _result(mm, "reaction", _reaction, self.u, states,
                           self.external())
        if name in self.model.result_names:
            return _result(mm, name, _field(name), self.u, states, self.v)
        known = self.model.state_names()
        if name not in known:
            names = ("u", "v", "a") + ((own,) if own != "u" else ()) + \
                self.model.result_names + \
                ("reaction",) + (("out_of_plane",) if getattr(
                    self.model, "generalized", False) else ()) + \
                tuple(sorted(known))
            raise KeyError(f"no result {name!r} ({', '.join(names)})")
        return self.model.state_field(name, self._states, self.u)

    def evaluate(self, value, where=None):
        """
        Evaluate a function of the fields, the position and the time.

        The function is an :class:`~fempy.materials.of`, in the same form
        as given to the laws, coefficients, loads and boundary terms of a
        model. Examples are a conductivity that depends on the time and
        the temperature, or the film coefficient of a convective
        boundary. The function is evaluated at the Gauss points, from the
        current values of its sources.

        Parameters
        ----------
        value : fempy.materials.of
            Function to be evaluated, together with its sources. The
            following sources are accepted:

            - "x" and "t": the position and the current time.
            - The model's field by its name, such as "T" of a
              :class:`~fempy.model.Heat` model or "u" of a
              :class:`~fempy.model.Mechanics` model. Its results are
              accepted by their names prefixed with the field's name,
              for example "T.grad" (the gradient, which :meth:`field`
              gives as "gradient"), "u.strain", "u.stress" or "u.kappa".
              Any result of :meth:`field` may be used in this way.
            - The fields of other physics that the model reads, as they
              are given to it (see :class:`~fempy.coupling.Coupled`).
        where : str or Domain, optional
            Domain on which the function is evaluated. Default is the
            domain of the model. Otherwise, it is a boundary of that
            domain, given as a domain, such as ``d.boundary["top"]``, or
            as the name of a face group. On a boundary, the sources must
            be "x", "t" or fields. Results at the Gauss points of the
            domain are not accepted there.

        Returns
        -------
        gField
            Values at the Gauss points.

        Raises
        ------
        TypeError
            If ``value`` is not an ``of``.
        ValueError
            If a source is a field of other physics that the model is not
            given, or if a result at the Gauss points of the domain is
            read on a boundary.
        KeyError
            If the model has no result of a prefixed name.

        See Also
        --------
        field : Results by name.
        moduli : Tangent moduli of the laws.
        fempy.coupling.CoupledAnalysis.evaluate : Evaluation with the
            fields of a coupled model.

        Examples
        --------
        A square is held at a temperature of 10 on its left side and of
        0 on its right side. Its conductivity depends on the time and on
        the temperature. The conductivity is evaluated after a step and
        compared with the tangent moduli of the law:

        >>> from fempy import Analysis, Dirichlet, Heat, Material, shapes
        >>> from fempy import materials as M
        >>> def lam(t, T):
        ...     return 1.0 + 0.5 * t + 0.1 * T
        >>> law = M.of(("t", "T"), lambda t, T: M.Fourier(lam(t, T)))
        >>> d = shapes.rectangle(1.0, 1.0, nx=4, ny=4)
        >>> an = Analysis(Heat(d, Material(heat=law), constraints=[
        ...     Dirichlet("left", 10.0), Dirichlet("right", 0.0)]))
        >>> k = an.step(1.0).evaluate(M.of(("t", "T"), lam))
        >>> k.shape, round(float(k.min()), 3), round(float(k.max()), 3)
        ((16, 4), 1.564, 2.456)
        >>> float(abs(k - an.moduli[..., 0, 0]).max()) < 1e-12
        True
        """
        from fempy.materials import of
        from fempy.model import _StateSource, _of_at_points, _where
        if not isinstance(value, of):
            raise TypeError("evaluate: a function of the fields, the "
                            "position and the time (fempy.materials.of), "
                            f"got {type(value).__name__}")
        m = self.model
        own = m.name

        def source(n):
            if n == "t":
                return self.t
            base, _, sub = n.partition(".")
            if base == own and sub != "previous":
                return self.field({"": "u", "grad": "gradient"}.get(sub, sub))
            if n not in m.inputs:
                raise ValueError(
                    f"evaluate: {value!r} reads {n!r}, of other physics, "
                    "which the model is not given (fempy.Coupled, or "
                    "Model.with_fields)")
            v = m.inputs[n]
            return v.lagged() if isinstance(v, _StateSource) else v
        d = m.domain
        return _of_at_points(value, _where(d, where), d, None, source,
                             "evaluate")

    def _shown(self):
        """(fields, times) of preview and write: the recorded results
        that are fields (all steps, times t), or the current u."""
        if not self.results:
            return {"u": self.u}, None
        fields = {k: v for k, v in self.results.items()
                  if all(isinstance(f, Field) for f in v)}
        return fields, {k: self.times for k in fields}

    def write(self, path, binary=True):
        """
        Write the results to a file for viewing in other programs.

        The recorded results that are fields are written at all the
        recorded times. If nothing was recorded, the current solution
        ``u`` is written.

        Parameters
        ----------
        path : str
            Path of the file. Its extension sets the format (see
            :func:`fempy.io.write`). The formats are ".pvd" or ".xdmf"
            for ParaView, ".msh" for gmsh, and ".vtu" for a single step.
        binary : bool, default True
            Whether the data are written in binary rather than as text.
            It applies to the ".vtu", ".pvd" and ".msh" formats.

        See Also
        --------
        save : Save the exact state of the analysis, to resume from it.
        preview : Show the results in the window of gmsh.
        """
        import fempy.io
        fempy.io.write(path, self.domain, *self._shown(), binary=binary)

    def preview(self):
        """
        Show the results in the window of gmsh.

        The recorded results that are fields are shown at all the
        recorded times. If nothing was recorded, the current solution
        ``u`` is shown. This method requires gmsh with its graphical
        interface.

        See Also
        --------
        write : Write the results to a file.
        """
        import fempy.mesh
        fempy.mesh.preview(self.domain, *self._shown())

    # ### Restart
    _FORMAT, _VERSION = "fempy.analysis", 1

    def save(self, path):
        """
        Save the state of the analysis to a file, to resume from it
        later.

        The file contains everything from which the next steps start.
        This includes the time, the solution with its rates and the state
        of the materials. It also includes what the time integration and
        the constraints carry over to the next step, such as the
        gradients of :class:`~fempy.constraints.Macro` constraints and
        Lagrange multipliers, and the solved out-of-plane values.

        In addition, the file contains the recorded times and results,
        and the history of the monitor, if there is one. It also contains
        the domain. The domain is checked when the file is loaded, and it
        allows the results to be read without the script (see
        :func:`fempy.io.load`).

        The model is not saved, because its laws, loads and amplitudes
        are code. To resume, the analysis is built again in the same way,
        and then it loads the file (see :meth:`load`). The run then
        continues as if it had not stopped.

        Parameters
        ----------
        path : str
            Path of the file, which is written as a NumPy archive
            (".npz").

        Warns
        -----
        UserWarning
            If some recorded results are neither fields nor numeric data,
            for example arbitrary objects. These results are left out.

        See Also
        --------
        load : Resume from the saved state.
        write : Write the results to files for other programs.
        fempy.monitor.Monitor : Saves the state at intervals during a
            run.

        Examples
        --------
        The bar from the example of :meth:`run` is stretched halfway, and
        the analysis is saved:

        >>> from fempy import Analysis, Dirichlet, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> def bar():
        ...     law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        ...     return Analysis(d, law, constraints=[
        ...         Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...         Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
        >>> an = bar()
        >>> results = an.run([0.25, 0.5], record=["kappa"])
        >>> an.save("bar.npz")

        Later, for example in another session, the bar is built again
        and resumes from the file. The results are the same as without
        the break:

        >>> an = bar().load("bar.npz")
        >>> results = an.run([0.75, 1.0], record=["kappa"])
        >>> an.times, round(float(results["kappa"][-1].max()), 5)
        ([0.25, 0.5, 0.75, 1.0], 0.00306)
        """
        from fempy import _archive
        from fempy.io import _domain_plain
        d = self.domain
        arrays = {}
        meta = {"domain": _archive.encode(_domain_plain(d), arrays),
                "times": [float(t) for t in self.times],
                "results": _archive.encode(
                    _packed(self.results, d, "Analysis.save"), arrays),
                "state": _archive.encode(self._state(), arrays),
                "monitor": _monitor_plain(self, arrays)}
        _archive.save(path, self._FORMAT, self._VERSION, meta, arrays)

    def load(self, path):
        """
        Resume from a state saved by :meth:`save`.

        This analysis must be built in the same way as the saved one. It
        takes over the saved state, recorded times and results. From
        then on, its own model applies, with its loads, amplitudes and
        options. The saved history of a monitor is put into the monitor
        of this analysis, whose metrics and options are kept. If this
        analysis has no monitor, a new one is created (see
        :class:`~fempy.monitor.Monitor`).

        Parameters
        ----------
        path : str
            Path of a file saved by :meth:`save`.

        Returns
        -------
        Analysis
            This analysis.

        Raises
        ------
        ValueError
            If the file does not hold an analysis built in the same way.
            The domain (mesh, element, groups and measure), the structure
            of the material state, the constraints and the time
            integration must be those of the saved analysis.

        See Also
        --------
        save : Save the state, with an example.
        """
        from fempy import _archive
        from fempy.io import _domain_diff
        arrays, meta = _archive.load(path, {self._FORMAT: self._VERSION})
        bad = _bad("Analysis.load", path)
        diff = _domain_diff(_archive.decode(meta["domain"], arrays),
                            self.domain)
        if diff is not None:
            raise bad(diff)
        take = self._taking(_archive.decode(meta["state"], arrays), bad)
        take()
        self.times, self.results = _unpacked(meta, arrays, self.domain)
        _monitor_take(self, meta, arrays)
        return self

    def _state(self, bound=False):
        """
        The state 'save' keeps, as plain data; bound=True also the domain,
        the model and that of the last step (the analyses of a
        CoupledAnalysis: their models, bound to the other fields, are
        state).
        """
        from fempy.io import _domain_plain, _pack
        d = self.domain
        kept = getattr(self, "_reaction", None)
        kept = kept[1] if kept is not None and kept[0] is self.u else None
        oop = getattr(self.model, "out_of_plane", None)
        last_dt = getattr(self, "last_dt", None)
        s = {"t": float(self.t), "u": self.u.data, "v": self.v.data,
             "a": self.a.data,
             "states": _state_leaves(self._states),
             "last": _state_leaves(self._last[0]),
             "last_dt": None if last_dt is None else float(last_dt),
             "carry": {k: v for k, v in self._carry.items()
                       if not isinstance(v, _Start)},
             "integrator": None if self.integrator is None
             else repr(self.integrator),
             "constraints": [[type(c).__name__,
                              {k: getattr(c, k) for k in keys}]
                             for c, keys in _solved(self.model.constraints)],
             "out_of_plane": None if oop is None
             else jax.tree_util.tree_leaves(oop),
             "reaction": None if kept is None else _pack(kept, d, "reaction"),
             "cuts": getattr(self, "cuts", 0),
             "iterations": getattr(self, "iterations", 0)}
        if bound:
            s.update(domain=_domain_plain(d),
                     model=_state_leaves(self.model),
                     mm=_state_leaves(self._last[1]))
        return s

    def _taking(self, s, bad, bound=False):
        """
        The state s (of _state) checked against this analysis (errors by
        bad(what)), and a function that takes it over: all checks come
        first, so a CoupledAnalysis checks all its analyses before it
        changes any.
        """
        from fempy.io import _domain_diff, _unpack
        if bound:
            diff = _domain_diff(s["domain"], self.domain)
            if diff is not None:
                raise bad(diff)
        ig = s["integrator"]
        if ig is not None and self.integrator is not None and \
                repr(self.integrator) != ig:
            raise bad(f"another time integration ({ig}, here "
                      f"{self.integrator!r})")
        if s["u"].shape != self.u.shape:
            raise bad(f"another unknown (of shape {s['u'].shape}, here "
                      f"{self.u.shape})")
        solved = _solved(self.model.constraints)
        if [n for n, _ in s["constraints"]] != \
                [type(c).__name__ for c, _ in solved]:
            raise bad("other constraints (" + ", ".join(
                n for n, _ in s["constraints"]) + ")")
        states = _with_leaves(self._states, s["states"], "material state",
                              bad)
        last = _with_leaves(self._states, s["last"], "material state", bad)
        model = self.model
        if (s["out_of_plane"] is None) != \
                (getattr(model, "out_of_plane", None) is None):
            raise bad("another plane state (generalized plane strain)")
        if bound:
            model = _with_leaves(model, s["model"], "model", bad)
        elif s["out_of_plane"] is not None:
            model = model.with_out_of_plane(_with_leaves(
                model.out_of_plane, s["out_of_plane"], "out-of-plane values",
                bad))
        t, dt = s["t"], s["last_dt"]
        mm = model if dt is None else model.at_time(t).at_dt(dt)
        if bound:
            mm = _with_leaves(mm, s["mm"], "model", bad)

        def take():
            for (c, _), (_, values) in zip(solved, s["constraints"]):
                for k, v in values.items():
                    setattr(c, k, v)
            self.model = model
            self.t = t
            model._set_time(t)
            self.u = self.u._new(jnp.asarray(s["u"]))
            self.v = self.u._new(jnp.asarray(s["v"]))
            self.a = self.u._new(jnp.asarray(s["a"]))
            self._states, self._last = states, (last, mm)
            starts = {k: v for k, v in self._carry.items()
                      if isinstance(v, _Start)}
            self._carry = {**starts, **jax.tree_util.tree_map(
                lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x,
                s["carry"])}
            r = s["reaction"]
            self._reaction = None if r is None else (
                self.u, _unpack(r, self.domain))
            if dt is not None:
                self.last_dt = dt
            self.cuts, self.iterations = s["cuts"], s["iterations"]
        return take


# the signature of Analysis(...) that of __init__, not of __new__ (the
# dispatch of a Coupled model): for help() and the API reference
_sig = inspect.signature(Analysis.__init__)
Analysis.__signature__ = _sig.replace(
    parameters=list(_sig.parameters.values())[1:])
del _sig

_METRICS = "\x00monitor"  # (the monitor's metrics in a compiled record)


def _monitor_plain(an, arrays):
    """The analysis' monitor as plain data for its file, or None."""
    from fempy import _archive
    m = getattr(an, "monitor", None)
    return None if m is None else _archive.encode(m._plain(), arrays)


def _monitor_take(an, meta, arrays):
    """The saved monitor (if any) into the analysis' monitor (its metrics
    and options stay), or a new one; one more resume."""
    from fempy import _archive
    from fempy.monitor import Monitor
    p = meta.get("monitor")
    if p is None:
        return
    p = _archive.decode(p, arrays)
    if getattr(an, "monitor", None) is None:
        an.monitor = Monitor._from_plain(p)
    else:
        an.monitor._take(p)
    an.monitor._resume += 1


def _bad(who, path):
    """The error of a restart file that does not fit: bad(what)."""
    def bad(what):
        return ValueError(f"{who}: {path} is of {what} (an analysis built "
                          "differently)")
    return bad


def _packed(results, d, who):
    """Recorded results (name -> list) as plain data (fempy.io._pack);
    those that are neither fields of d nor numeric data left out with a
    warning."""
    from fempy.io import _pack
    out, skipped = {}, []
    for k, v in results.items():
        try:
            out[k] = [_pack(x, d, k) for x in v]
        except (TypeError, ValueError):
            skipped.append(k)
    if skipped:
        warnings.warn(f"{who}: the results {skipped} are neither fields "
                      "nor numeric data: not saved", stacklevel=3)
    return out


def _unpacked(meta, arrays, d):
    """(times, results) of a restart file's metadata, on domain d."""
    from fempy import _archive
    from fempy.io import _unpack
    results = _archive.decode(meta["results"], arrays)
    return list(meta["times"]), {k: [_unpack(x, d) for x in v]
                                 for k, v in results.items()}


def _state_leaves(tree):
    """The leaves of a material state (or another pytree), fields by
    their data (their domains are the model's)."""
    leaves = jax.tree_util.tree_leaves(
        tree, is_leaf=lambda x: isinstance(x, Field))
    return [x.data if isinstance(x, Field) else x for x in leaves]


def _with_leaves(tree, saved, what, bad):
    """'tree' (of the analysis built again) with the leaves 'saved' (of
    _state_leaves), checked part by part (bad(what): the error)."""
    leaves, tdef = jax.tree_util.tree_flatten(
        tree, is_leaf=lambda x: isinstance(x, Field))
    if len(saved) != len(leaves):
        raise bad(f"another {what} ({len(saved)} parts, here "
                  f"{len(leaves)})")

    def dtype(x):
        return x.dtype if hasattr(x, "dtype") else np.result_type(type(x))
    out = []
    for i, (x, v) in enumerate(zip(leaves, saved)):
        ref = x.data if isinstance(x, Field) else x
        if np.shape(v) != np.shape(ref) or dtype(v) != dtype(ref):
            raise bad(f"another {what} (part {i}: {dtype(v)} "
                      f"{np.shape(v)}, here {dtype(ref)} {np.shape(ref)})")
        if isinstance(ref, jax.Array):
            v = jnp.asarray(v)
        out.append(x._new(v) if isinstance(x, Field) else v)
    return jax.tree_util.tree_unflatten(tdef, out)


def _solved(constraints):
    """The constraints with results of newton that the next step starts
    from, with those attributes: Dirichlet (reaction), Tie and Lagrange
    (multipliers), then their Macros (the gradient, flux and solution)."""
    from fempy.constraints import Dirichlet, Lagrange, Tie, _find_macros
    out = []
    for c in constraints:
        if isinstance(c, Dirichlet):
            out.append((c, ("reaction",)))
        elif isinstance(c, (Tie, Lagrange)):
            out.append((c, ("lam",)))
    return out + [(m, ("grad", "flux", "_z"))
                  for m in _find_macros(constraints)]


# ### Global failure
def _mandel():
    """B (6, 3, 3): symmetric 3 x 3 <-> 6-vectors (Mandel: norms kept)."""
    B = np.zeros((6, 3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2),
                                (1, 2))):
        B[k, i, j] = B[k, j, i] = 1.0 if i == j else 2 ** -0.5
    return B


def _point_law(law):
    """The law at the points (an `of` with scalar inputs only, e.g. the
    time, evaluated); None where it varies over the points."""
    if isinstance(law, _M._Bound):
        if law.own or any(isinstance(v, (Field, _M.Input, _M.StateOf))
                          or np.ndim(v) != 0 for v in law.inputs.values()):
            return None
        law = law._law(law._src({}), _M.Solid)
    return law


def _law_of(m):
    """A group's law through its binding (that of an `of`: abstract, its
    type and structure); None if not known (an `of` unbound)."""
    if isinstance(m, _M._Bound):
        if not isinstance(m.base, _M.of):
            return m.base
        return _abstract_law(m.base, m.inputs, m.own)
    return None if isinstance(m, _M.of) else m


def _has_implex(law):
    """An Implex law in the law (at its top or inside wrappers)."""
    return law is not None and any(
        isinstance(x, _M.Implex) for x in jax.tree_util.tree_leaves(
            law, is_leaf=lambda x: isinstance(x, _M.Implex)))


def _same_but_inputs(a, b):
    """Models a and b the same up to their coupling inputs (by identity:
    a model and its rebinding by with_fields; the laws, effects and the
    rest kept, the bound laws' inputs replaced)."""
    if a is b:
        return True
    da, db = a.__dict__, b.__dict__
    if type(a) is not type(b) or da.keys() != db.keys():
        return False
    for k, v in da.items():
        w = db[k]
        if v is w or k in ("inputs", "out_of_plane"):
            continue
        if k != "materials" or len(v) != len(w):
            return False
        for p, q in zip(v, w):
            if p is q:
                continue
            if type(p) is not type(q) or not isinstance(p, _M._Bound) or \
                    p.__dict__.keys() != q.__dict__.keys():
                return False
            if any(x is not q.__dict__[n] for n, x in p.__dict__.items()
                   if n not in ("inputs", "oop")):
                return False
    return True


def _stateless(m, state):
    """r(0) of a group of law m (bound or not) with its state 'state'
    the same at every step: neither the state nor inputs read."""
    if isinstance(m, _M.BoundSolid) and m._stateless:
        return True
    return not isinstance(m, _M._Bound) and \
        not any(np.size(x) for x in jax.tree_util.tree_leaves(state))


def _reference_stiffness(law):
    """dsigma/deps at eps = 0 and the zero state (by AD) of the law with
    its internal variables fixed (stress_at; the stress of laws without:
    Elastic's C, a damage law's undamaged stiffness), through the
    wrappers (Implex, Delayed: their law; KelvinVoigt: its material)."""
    while isinstance(law, (_M.Implex, _M.Delayed, _M.KelvinVoigt)):
        law = law.material if isinstance(law, _M.KelvinVoigt) else law.law
    f = law.stress if law.internal is None else law.stress_at
    st = tuple(jnp.zeros(s) for s in law.state_shapes)
    return np.asarray(jax.jacfwd(lambda e: f(e, st)[0])(jnp.zeros((3, 3))))


@jax.jit
def _state_stresses(law, eps, state):
    """An Implex law's _state_stress at the Gauss points of its group."""
    return jax.vmap(jax.vmap(law._state_stress))(eps, state)


@jax.jit
def _whitened(eps, sig, gap, rel, B, Lt, Li, sw):
    """Collapse's fields: (sigma, eps, gap, released stress) whitened
    (see Collapse._setup)."""
    def white(M, x):
        x = jnp.einsum("aij,...ij->...a", B, x)
        return sw[..., None] * jnp.einsum("eab,egb->ega", M, x)
    return white(Li, sig), white(Lt, eps), white(Li, gap), white(Li, rel)


class Collapse:
    r"""
    Stop of :meth:`Analysis.advance` when a collapse mechanism forms.

    The collapse test is general. It works under any kind of control,
    such as prescribed displacements, loads, gravity or strength
    reduction. It uses only the stress, the strain and a reference
    stiffness ``C``. The loads, the reactions and the control are not
    needed.

    After each step, the elastic share of the change of the deformation
    is measured over a window:

    .. math::

        \eta_W^2 = \frac{\int \Delta_W\sigma : \mathbb{C}^{-1} :
                         \Delta_W\sigma \, dV}
                        {\int \Delta_W\varepsilon : \mathbb{C} :
                         \Delta_W\varepsilon \, dV}.

    Here the changes :math:`\Delta_W` are taken since the latest earlier step
    whose strain :math:`\varepsilon_W` satisfies :math:`\|\varepsilon -
    \varepsilon_W\|_{\mathbb{C}} \ge w \, \|\varepsilon -
    \varepsilon_0\|_{\mathbb{C}}`. Thus, the window ``w`` is a fraction of the
    deformation since the start of :meth:`~Analysis.advance`. An elastic
    response gives :math:`\eta_W = 1`. When a mechanism forms, the stresses
    stop changing while the deformation goes on, and :math:`\eta_W` falls to 0.

    The stop fires when :math:`\eta_W` has stayed below ``eta`` while
    the strain grew by one more window. This delay is needed because,
    under non-associated flow, :math:`\eta_W` hovers near the threshold
    before the collapse. The stop also fires when the strain or the
    stress is not finite.

    Parameters
    ----------
    eta : float, default 0.05
        Threshold of :math:`\eta_W`.
    window : float, default 0.2
        The window ``w``, as a fraction of the deformation since the
        start.
    C : array, dict or None, optional
        Reference stiffness, an array of shape ``(3, 3, 3, 3)``, or a
        dict of such arrays keyed by element group. By default, it is
        taken from the laws. It is then the derivative of the stress with
        respect to the strain at zero strain and state, with the internal
        variables fixed. For plastic laws, this is the elastic
        stiffness, and for damage laws, it is the undamaged stiffness. An
        ``of`` law with scalar inputs, such as the time, is evaluated. An
        ``of`` law that varies over the points requires ``C``.
    dlog_eta : float, default 0.03
        Largest change of :math:`\log \eta_W` in a step. It applies to
        the steps of IMPL-EX laws (see Notes).
    release : float, default 3.0
        Largest stress released in a step, relative to the stress at the
        point. It applies to the steps of IMPL-EX laws (see Notes).
    err : float, default 1e-3
        Target error of IMPL-EX in a step (see Notes).

    Attributes
    ----------
    reason : str or None
        Reason why the stop fired, "collapse" or "non-finite". It is
        None before the stop fires.
    first : float or None
        Time of the first step below ``eta``, if all the steps since then
        are below it. Otherwise, it is None.
    etas : list of tuple
        Pairs ``(t, eta_W)`` for the steps.
    errors : list of tuple
        Pairs ``(t, e)`` of the IMPL-EX error for the steps, if the
        model has IMPL-EX laws.
    grow : float
        Largest factor of the step length in the steps of IMPL-EX laws,
        equal to 1.2.
    shrink : float
        Smallest factor of the step length in such steps, equal to 0.5.

    Raises
    ------
    TypeError
        At the start, if the analysis is a
        :class:`~fempy.coupling.CoupledAnalysis`, or if the model is not
        a solid with laws. Coupled problems need another stop, such as a
        plateau or a displacement, fixed steps or a step rule.
    ValueError
        At the start, if a law has no reference stiffness and ``C`` is
        not given.

    Warns
    -----
    UserWarning
        At the start, if some IMPL-EX laws are not measured. These are
        the laws inside an ``of`` that varies over the points, the laws
        with coupling effects, the laws in plane stress and the laws
        inside other laws.

    See Also
    --------
    fempy.materials.Implex : Plasticity and damage at one solve a step.

    Notes
    -----
    The stress :math:`\sigma` is the stress of the material state. For
    an IMPL-EX law, it is the stress at the new state, which lies on
    the yield surface. It is not the equilibrium stress of the step,
    which does not lie on the yield surface. The second-order work
    :math:`\Delta\sigma : \Delta\varepsilon` is another measure of
    collapse. However, it would not serve here, because it is
    identically zero under strength reduction, where the loads are
    constant.

    With IMPL-EX laws, :meth:`next_dt` also sets the length of the
    steps of :meth:`~Analysis.advance`. The new length is the last
    length multiplied by

    .. math::

        \max\left(s, \min\left(g, \frac{\delta}{|\Delta \log \eta_W|},
        \frac{\bar\rho}{\rho}, \sqrt{\frac{\bar e}{e}}\right)\right),

    where :math:`s` is ``shrink``, :math:`g` is ``grow``,
    :math:`\delta` is ``dlog_eta``, :math:`\bar\rho` is ``release`` and
    :math:`\bar e` is ``err``. The three limits control the following:

    - The global failure process. The change of :math:`\eta_W` in a
      step is bounded. This limit is the binding one under strength
      reduction.
    - The bands. Here :math:`\rho` is the largest stress released in the step
      by the change of the internal variables,
      :math:`\|\sigma(\varepsilon, q) - \sigma(\varepsilon, q - \Delta
      q)\|_{\mathbb{C}^{-1}}`, relative to the stress of the state at the
      point. It scales with the element size, and so does the step. For von
      Mises flow in :class:`~fempy.materials.Plastic`, it is :math:`3 G
      \Delta\varepsilon_p / \sigma_y`, which is about the plastic strain
      increment measured in yield strains. In frictional laws, it is smaller
      under a pressure. In :class:`~fempy.materials.Damage`, it is
      :math:`\Delta d / (1 - d)`.
    - The error of IMPL-EX [1]_, given by :math:`e = \|\sigma -
      \sigma_s\|_{\mathbb{C}^{-1}} / \|\varepsilon -
      \varepsilon_0\|_{\mathbb{C}}`. The numerator is the gap between the
      equilibrium stress and the stress of the state. This gap is the error of
      the extrapolation, of the order of :math:`\Delta t^2`. The denominator is
      the deformation since the start. Both are measured in the energy norm
      over the domain, so that no single point, such as one at a singular edge,
      stalls the steps. This limit binds where the inelastic flow accelerates.
      Too long steps there would make the response too stiff and the collapse
      late. Sometimes the gap does not fall when the step is shortened. In that
      case, it is not the error of the step itself, but the drift of the
      earlier steps, which the returns work off at any step length. This
      happens, for example, when a whole body yields at once. The step is then
      held, and it is not shortened again.

    With associated flow and the default ``err``, the collapse load is
    within about 0.8 % of that of Newton's method on any mesh, as found
    for slopes and footings. Non-associated flow without a length scale
    does not converge as the steps are shortened. Without IMPL-EX laws,
    :meth:`next_dt` returns None, and the steps grow according to the
    Newton iterations, as without a stop.

    References
    ----------
    .. [1] J. Oliver, A. E. Huespe and J. C. Cante, An implicit/explicit
       integration scheme to increase computability of non-linear
       material and contact/friction problems, Computer Methods in
       Applied Mechanics and Engineering 197 (2008) 1865-1889.

    Examples
    --------
    The bar from the example of :meth:`Analysis.run` is stretched by
    0.01, which is about eight times its yield strain, in steps of fixed
    length. It yields at about ``t = 0.13``. The value of
    :math:`\eta_W` falls below 0.05 at ``t = 0.4``. The stop fires at
    ``t = 0.5``, after :math:`\eta_W` has stayed below the threshold
    while the strain grew by one window:

    >>> from fempy import Analysis, Collapse, Dirichlet, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
    >>> an = Analysis(d, law, constraints=[
    ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
    ...     Dirichlet("right", 0.01, comps=0, amplitude=lambda t: t)])
    >>> stop = Collapse()
    >>> results = an.advance(1.0, dt=0.05, grow=1.0, stop=stop)
    >>> an.ended, stop.reason, round(stop.first, 2), round(an.t, 2)
    ('stop', 'collapse', 0.4, 0.5)
    """

    grow, shrink = 1.2, 0.5

    def __init__(self, eta=0.05, window=0.2, C=None, dlog_eta=0.03,
                 release=3.0, err=1e-3):
        self.eta, self.window, self.C = float(eta), float(window), C
        self.dlog_eta, self.release, self.err = float(dlog_eta), \
            float(release), float(err)
        self.etas, self.errors, self.first, self.reason = [], [], None, None
        self._hist, self._n0, self._n0e, self._last = None, 0, 0, None

    def __repr__(self):
        return f"Collapse(eta={self.eta:g}, window={self.window:g})"

    @property
    def fired(self):
        """Whether the stop fired."""
        return self.reason is not None

    def _laws(self, an):
        """The groups' laws at the current time (None: varying)."""
        return [_point_law(m) for m in an.model.at_time(an.t).materials]

    def _implex_laws(self, an):
        """The groups' Implex laws (None: other laws, varying ones, and
        those with coupling effects: their stress not the law's)."""
        ms = an.model.at_time(an.t).materials
        return [law if isinstance(law, _M.Implex) and not (
            isinstance(m, _M._Bound) and (m.effects or m.plane)) else None
            for m, law in zip(ms, self._laws(an))]

    def _setup(self, an):
        from fempy.coupling import CoupledAnalysis
        if isinstance(an, CoupledAnalysis):
            raise TypeError(
                "Collapse: one solid Analysis, not a CoupledAnalysis (on "
                "coupled problems: a plateau or displacement stop, fixed "
                "steps or a rule)")
        model = an.model
        if not model.material or model.kind != "solid":
            raise TypeError("Collapse: a solid model with laws is needed")
        d, B = an.domain, _mandel()
        Cm = np.zeros((d.nelem, 6, 6))
        keys = model._s.keys
        for key, ids, law in zip(keys, model._s.ids, self._laws(an)):
            C = self.C.get(key) if isinstance(self.C, dict) else self.C
            grp = "" if key is None else f" of group {key!r}"
            if C is None and isinstance(law, _M.Solid):
                try:
                    C = _reference_stiffness(law)
                except Exception as exc:
                    raise ValueError(f"Collapse: no reference stiffness "
                                     f"of the law{grp} ({exc}): give C="
                                     ) from exc
            if C is None or np.shape(C) != (3, 3, 3, 3):
                raise ValueError(f"Collapse: no reference stiffness C (3, "
                                 f"3, 3, 3) for the law{grp}: give C=")
            Cm[ids] = np.einsum("aij,ijkl,bkl->ab", B, np.asarray(C), B)
        w = np.asarray(d.dv.data)       # (with the measure: 2 pi r, t)
        # the energy norms as plain sums of squares (whitened: C = L L^T
        # per element, |de|_C^2 = |sqrt(w) L^T de|^2, |ds|_C^-1^2 =
        # |sqrt(w) L^-1 ds|^2; the fields mapped once a step)
        L = np.linalg.cholesky(Cm)
        self._W = (B, np.swapaxes(L, 1, 2), np.linalg.inv(L), np.sqrt(w))
        self._implex = any(law is not None
                           for law in self._implex_laws(an))
        self._warn_unmeasured(an)

    def _warn_unmeasured(self, an):
        """Warn of Implex laws whose gap and release are not measured
        (bound with coupling effects, an `of` varying over the points,
        inside another law)."""
        groups = []
        ms = an.model.at_time(an.t).materials
        for key, m, seen in zip(an.model._s.keys, ms,
                                self._implex_laws(an)):
            if seen is not None or not _has_implex(_law_of(m)):
                continue
            why = "coupling effects" if isinstance(m, _M._Bound) and \
                m.effects else "plane stress" if getattr(m, "plane", False) \
                else "an `of` varying over the points" \
                if _point_law(m) is None else \
                f"inside {type(_point_law(m)).__name__}"
            groups.append(("the model" if key is None else
                           f"group {key!r}") + f" ({why})")
        if groups:
            warnings.warn(
                f"Collapse: the Implex laws of {', '.join(groups)} are not "
                "measured: " + ("the step rule (next_dt) sees only the "
                                "other groups" if self._implex else
                                "next_dt falls back to newton's growth, "
                                "and IMPL-EX steps always look easy: give "
                                "grow=1.0 (fixed steps) or a rule"),
                stacklevel=4)

    def _fields(self, an):
        """(sigma, eps) at the Gauss points, whitened 6-vectors (and of
        the Implex laws the gap and the released stress)."""
        eps = np.asarray(an.field("strain").data)
        sig = np.array(an.field("stress").data)
        gap, rel = np.zeros_like(sig), np.zeros_like(sig)
        if self._implex:
            for ids, law, st in zip(an.model._s.ids, self._implex_laws(an),
                                    an._states):
                if law is None:
                    continue
                ids = slice(None) if ids is None else ids
                st = tuple(getattr(x, "data", x) for x in st)
                s1, s0 = (np.asarray(x) for x in
                          _state_stresses(law, eps[ids], st))
                gap[ids], rel[ids] = sig[ids] - s1, s1 - s0
                sig[ids] = s1
        sig, e, gap, rel = (np.asarray(x) for x in
                            _whitened(eps, sig, gap, rel, *self._W))
        self._gap, self._rel, self._sig = gap, rel, sig
        return sig, e

    @staticmethod
    def _sq(x):
        x = x.reshape(-1)
        return float(np.dot(x, x))

    def start(self, an):
        """
        Measure the deformation from the current state.

        :meth:`~Analysis.advance` calls this method at its start. Thus,
        each stage of an analysis is measured from the state in which it
        starts, for example after the weight has been applied. Without
        this call, the deformation would be measured from rest.

        Parameters
        ----------
        an : Analysis
            Analysis whose deformation is measured.
        """
        self._setup(an)
        self._hist = [self._fields(an)]
        self._e0 = self._hist[0][1]
        self.first, self.reason, self._n0 = None, None, len(self.etas)
        self._n0e, self._last = len(self.errors), None

    def __call__(self, an):
        """
        Whether the structure collapses, after a step (see the class).
        """
        if self._hist is None:          # (not started: from rest)
            self._setup(an)
            z = np.zeros(self._W[3].shape + (6,))
            self._hist, self._e0 = [(z, z)], z
        sig, e = cur = self._fields(an)
        t = float(an.t)
        if not (np.isfinite(sig).all() and np.isfinite(e).all()):
            self.etas.append((t, float("nan")))
            self.reason = "non-finite"
            return True
        tot = self._sq(e - self._e0)
        guard = 1e-14 * self._sq(e)
        win = self.window ** 2 * tot
        for m in range(len(self._hist) - 1, -1, -1):
            ds, de = sig - self._hist[m][0], e - self._hist[m][1]
            den = self._sq(de)
            if den >= win:
                break
        self._hist = self._hist[max(0, m - 1):] + [cur]
        eta = 1.0 if den <= guard else float(np.sqrt(self._sq(ds) / den))
        self.etas.append((t, eta))
        if self._implex:
            self.errors.append((t, float(np.sqrt(self._sq(self._gap) / tot))
                                if tot > guard else 0.0))
        if not np.isfinite(eta):
            self.reason = "non-finite"
            return True
        if eta < self.eta:
            if self.first is None:
                self.first, self._eb = t, e
            elif self._sq(e - self._eb) >= win:
                self.reason = "collapse"
                return True
        else:
            self.first = None
        return False

    def released(self):
        """
        Return the largest relative stress released in the last step.

        Returns
        -------
        float
            Largest stress released in the last step by the change of the
            internal variables of the IMPL-EX laws. It is relative to the
            stress of the state at the point. Stresses below 1e-3 of the
            largest one are raised to that value. The result is NaN if
            there are no IMPL-EX laws, or before the first step.
        """
        if not getattr(self, "_implex", False) or \
                getattr(self, "_rel", None) is None:
            return float("nan")
        r = np.sqrt(np.sum(self._rel ** 2, -1))
        s = np.sqrt(np.sum(self._sig ** 2, -1))
        s = np.maximum(s, 1e-3 * s.max())
        out = r / np.where(s > 0, s, 1.0)
        return float(out.max()) if np.isfinite(out).all() else float("nan")

    def next_dt(self, an, dt):
        """
        Return the length of the next step of :meth:`~Analysis.advance`.

        Parameters
        ----------
        an : Analysis
            Analysis being advanced.
        dt : float
            Length of the last step.

        Returns
        -------
        float or None
            Length of the next step (see the Notes of the class). It is
            None if there are no IMPL-EX laws.
        """
        if not getattr(self, "_implex", False):
            return None
        f = self.grow
        e = [v for _, v in self.etas[self._n0:]][-2:]
        if len(e) == 2 and e[0] > 0 and e[1] > 0:
            dle = abs(np.log(e[1] / e[0]))
            if dle > 0:
                f = min(f, self.dlog_eta / dle)
        p = self.released()
        if np.isfinite(p) and p > 0:
            f = min(f, self.release / p)
        e = self.errors[-1][1] if len(self.errors) > self._n0e else 0.0
        if np.isfinite(e) and e > 0:
            fe, last = np.sqrt(self.err / e), self._last
            if fe < 1 and last is not None and dt < last[0] and \
                    e > dt / last[0] * last[1]:
                fe = 1.0                # (not the step's: a drift, held)
            f = min(f, fe)
        self._last = (dt, e)
        return dt * max(self.shrink, f)


__all__ = ["Analysis", "Static", "BDF", "Newmark", "GeneralizedAlpha",
           "Collapse"]
