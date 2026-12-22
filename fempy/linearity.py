"""
How linear a law and a model are, and so how an analysis solves a step.

A law declares its *linearity* in the class attribute ``linearity``. A law that
wraps another has it as a property, taken from the wrapped law. The linearity
is one of the following:

- "nonlinear": Newton's method iterates. This is the default, and it is always
  correct.
- "affine": the stress is affine in the strain at a fixed state. For a law with
  internal variables, this is the stress of ``stress_at`` with the internal
  variables fixed. The flux of a diffusion law is affine in the gradient and
  the value.
- "constant": the law is affine, and the tangent depends neither on the strain
  nor on the state or the time, only on the time step. The law thus has no
  internal variables, that is, no rate-independent state
  (:attr:`Solid.internal <fempy.materials.Solid.internal>` is None). A state
  that evolves with the time step, such as the viscous strains of
  :class:`~fempy.materials.Burgers`, is allowed.

A level above the truth gives silently wrong answers, such as a single Newton
step or a stale stiffness matrix. A level below it only costs time.
:func:`check` therefore tests the declared level numerically, a test worth
adding for every new law. fempy's own tests also solve every step of a faster
way again by Newton's iterations.

From the levels of its laws and from its other terms, a model allows one of
three ways of solving a step of an :class:`~fempy.analysis.Analysis`.
:meth:`Analysis.summary <fempy.analysis.Analysis.summary>` shows the way,
together with the reason against the next faster one. The ways are the
following:

- "constant": the stiffness matrix is assembled once for each length ``dt`` of
  the time step, ``r = K u + r0 - f``. This way needs every law to be
  "constant" and the effects to be affine. No coupling term may depend on the
  model's own field, and the coefficients on the boundary may depend on no
  field or time.
- "linear": the residual is affine in ``u`` at a fixed state, so that a step
  takes one evaluation and one solve. This way needs every law to be "affine"
  or "constant" and to have no internal variables. An IMPL-EX version of an
  "affine" law qualifies. There may be no storage laws, and the effects must be
  affine. The loads may be of :class:`~fempy.model.Load`, body forces and
  bilinear terms only. There may be no Lagrange or Macro constraints and no
  radiation.
- "nonlinear": Newton's iterations.

The option ``fastest`` of an analysis caps the way. For example,
``fastest="nonlinear"`` gives the reference against which the faster ways are
checked on a run.

Examples
--------
A law declared "constant" whose stress is not even affine fails the check:

>>> from fempy import materials as M
>>> from fempy.linearity import check
>>> class Cubic(M.Solid):
...     linearity = "constant"
...     def __init__(self, E):
...         self.E = E
...     def stress(self, eps, state):
...         return self.E * (eps + 100.0 * eps @ eps), state
>>> check(Cubic(1.0))  # doctest: +ELLIPSIS
Traceback (most recent call last):
    ...
AssertionError: Cubic: declared 'constant', but its stress ... not affine ...
"""

import jax
import jax.numpy as jnp
import numpy as np

from fempy import materials as _M

__all__ = ["check"]

LEVELS = ("nonlinear", "affine", "constant")
TIERS = ("nonlinear", "linear", "constant")


def _level(law):
    """The declared linearity of a law (an error if it is not a level)."""
    level = law.linearity
    if level not in LEVELS:
        raise ValueError(f"{_M._describe(law)}: linearity {level!r}, not "
                         f"one of {LEVELS}")
    return level


# ### Checking a law
def check(law, samples=3, seed=0, scale=2e-3):
    """
    Check the declared linearity of a law.

    The properties of the declared level are tested at random points. These are
    pairs of strains and of states or, for a diffusion law, of gradients,
    values and states. The properties are the following:

    - "affine": the stress at a fixed state is affine, ``f(a x + (1 - a) y) = a
      f(x) + (1 - a) f(y)``. For a law with internal variables, this is the
      stress of ``stress_at``, and for a diffusion law, the flux.
    - "constant": the property of "affine" holds, the law has no internal
      variables (:attr:`Solid.internal <fempy.materials.Solid.internal>` is
      None), and the tangent is the same at all the points and states.

    A "nonlinear" law always passes.

    Parameters
    ----------
    law : Solid or Diffusive
        Law to be checked.
    samples : int, default 3
        Number of the pairs of points.
    seed : int, default 0
        Seed of the random points.
    scale : float, default 2e-3
        Largest entry of the strains, which are symmetric 3 x 3 tensors. The
        gradients and the values of a diffusion law are up to 1. The entries of
        tensors of the state are up to 1e-3, and the other entries of the state
        between 0.05 and 0.3.

    Raises
    ------
    TypeError
        If ``law`` is not a Solid or Diffusive law.
    AssertionError
        If a property fails, which the message names.

    Notes
    -----
    The test is at points only. A law affine in a part of its domain passes
    there, such as a plastic law's stress at small strains in its elastic
    range. A level is thus worth testing on a run too, against the reference of
    ``Analysis(..., fastest="nonlinear")``. Nor do the points tell which level
    a law may declare.

    Examples
    --------
    An elastic law and a law of heat conduction are checked, and both pass:

    >>> from fempy import materials as M
    >>> from fempy.linearity import check
    >>> check(M.Elastic(M.isotropic(200e3, 0.3)))
    >>> check(M.Fourier(1.0))
    """
    if not isinstance(law, (_M.Solid, _M.Diffusive)):
        raise TypeError(f"check: a Solid or Diffusive law, got "
                        f"{type(law).__name__}")
    declared = _level(law)
    name = _M._describe(law)
    rng = np.random.default_rng(seed)

    def sym(s):
        a = rng.uniform(-s, s, (3, 3))
        return jnp.asarray(0.5 * (a + a.T))

    def state():
        return tuple(sym(1e-3) if s == (3, 3)
                     else jnp.asarray(rng.uniform(0.05, 0.3, s))
                     for s in law.state_shapes)
    if isinstance(law, _M.Solid):
        def point():
            return sym(scale)
        at = law.stress if law.internal is None else law.stress_at

        def f(x, s):
            return at(x, s)[0]

        def tangent(x, s):              # (that of stress: assembled)
            return jax.jacfwd(lambda e: law.stress(e, s)[0])(x)
    else:
        def point():
            return (jnp.asarray(rng.uniform(-1, 1, 3)),
                    jnp.asarray(rng.uniform(-1, 1)))

        def f(x, s):
            return law.flux(x[0], x[1], s)[0]

        def tangent(x, s):
            return jnp.concatenate([
                jnp.ravel(j) for j in jax.jacfwd(
                    lambda g, p: law.flux(g, p, s)[0], (0, 1))(*x)])
    probes = [(point(), point(), state(), state()) for _ in range(samples)]

    def close(a, b):
        a, b = np.asarray(a), np.asarray(b)
        return bool(np.all(np.isfinite(a))) and np.allclose(
            a, b, rtol=1e-10, atol=1e-12 * max(np.abs(b).max(), 1e-300))

    def affine():
        for x, y, s, _ in probes:
            for a in (0.3, 2.0):
                mix = jax.tree_util.tree_map(
                    lambda p, q: a * p + (1 - a) * q, x, y)
                if not close(f(mix, s), a * f(x, s) + (1 - a) * f(y, s)):
                    return False
        return True

    def constant():
        ref = tangent(probes[0][0], probes[0][2])
        return all(close(tangent(x, s), ref) and close(tangent(y, t), ref)
                   for x, y, s, t in probes)
    if declared == "nonlinear":
        return
    assert affine(), f"{name}: declared {declared!r}, but its stress " \
        "(flux) at a fixed state is not affine in the strain (gradient, " \
        "value)"
    if declared == "constant":
        assert getattr(law, "internal", None) is None, \
            f"{name}: declared 'constant', but it has internal variables " \
            "(its tangent changes with them): 'affine'"
        assert constant(), f"{name}: declared 'constant', but its " \
            "tangent changes with the strain or the state"


# ### A model's tier
_OF_AFFINE = {}
_NOT_YET = object()


def _law_nonlinear(law):
    """Why a law does not make the residual affine at a fixed state, or
    None: a solid "affine" or "constant" without internal variables
    (Elastic, an Implex of an "affine" law), a diffusion law "affine" or
    "constant" without a content (Fourier, Darcy, Fick)."""
    n = _M._describe(law)
    if not isinstance(law, (_M.Solid, _M.Diffusive)):
        return f"{n} is not a solid or diffusion law"
    level = _level(law)
    if isinstance(law, _M.Solid) and law.internal is not None:
        hint = "; Implex of it: linear" if level != "nonlinear" else ""
        return f"{n} has internal variables " \
            f"({', '.join(law.internal)}{hint})"
    if isinstance(law, _M.Diffusive) and law.stores:
        return f"{n} has a content (a storage law)"
    return None if level != "nonlinear" else \
        f"{n}: its linearity is 'nonlinear'"


def _of_nonlinear(f, t, ndime):
    """_law_nonlinear of the laws an `of` of x and t gives (a reason if
    it reads fields): evaluated at t, abstractly in x (its class is the
    same at every point); kept per function unless it reads t."""
    fields = sorted(set(f.sources) - {"x", "t"})
    if fields:
        return f"{f!r} reads {', '.join(fields)} (the law changes with " \
            "the solution)"
    key = (f.f, f.sources, jax.tree_util.tree_structure(f.args), ndime)
    hit = _OF_AFFINE.get(key, _NOT_YET)
    if hit is not _NOT_YET:
        return hit
    out = []

    def law(x, args):
        src = {"x": x, "t": t}
        out.append(_law_nonlinear(f.f(*(src[n] for n in f.sources),
                                      *args)))
        return 0.0
    try:
        jax.eval_shape(law, jax.ShapeDtypeStruct(
            (ndime,), jnp.result_type(float)), f.args)
    except Exception:                   # (e.g. Python branches on x)
        return f"{f!r}: its law not traceable in x (Python branches?)"
    why = None if out[0] is None else f"{f!r}: {out[0]}"
    if "t" not in f.sources:
        _OF_AFFINE[key] = why
    return why


def _nonlinear(model):
    """
    Why the residual is not affine in u at a fixed state (the tier
    "linear"), or None. Affine: in every group a law affine at a fixed
    state (_law_nonlinear; an `of` of x and t: the laws it gives), its
    coupling effects affine (their 'affine': BiotStorage,
    EffectiveStress, InitialStress, the expansions with coefficients of
    no fields), loads of Load, the body forces and the bilinear terms
    (Convection, Reaction, Springs: h u v, their coefficients of no own
    field: of other fields, x, t, fixed in a step), no Lagrange, Macro
    or MacroEnergy constraints, no radiation (boundary terms of the
    field's fourth power). A monolithic block: every field's model
    affine, no loads or boundary coefficients of the block's fields (the
    effects' sources are linear in them).
    """
    from fempy.constraints import Lagrange, Macro, MacroEnergy, _expand
    from fempy.model import Acceleration, Convection, Load, Springs
    from fempy._monolithic import Monolithic
    if isinstance(model, Monolithic):
        block = set(model.names)
        for name, m in zip(model.names, model.models):
            coefs = jax.tree_util.tree_leaves(
                m.bterm_coefs, is_leaf=lambda v: isinstance(v, _M.of))
            reads = sorted({n.partition(".")[0] for c in coefs
                            for n in _M._sources(c)} & block)
            if reads:
                return (f"field {name!r}: boundary coefficients of the "
                        f"block's fields ({', '.join(reads)})")
        for name, r in zip(model.names, model._load_reads):
            if r:
                return f"field {name!r}: loads of the block's fields"
        for name, m in zip(model.names, model.models):
            why = _nonlinear(m)
            if why is not None:
                return f"field {name!r}: {why}"
        return None
    if not model.material:
        return "no material laws (a kernel)"
    kind = getattr(model, "kind", None)
    if kind not in ("solid", "diffusion"):
        return f"laws of kind {kind!r} (solid or diffusion only)"
    if "radiation" in model._s.bkinds:
        return "radiation (a boundary term of the field's fourth power)"
    for f in model.loads:
        if not isinstance(f, (Load, Acceleration, Convection, Springs)):
            return f"the load {type(f).__name__} (not Load, a body force " \
                "or a bilinear term)"
    for c in _expand(model.constraints):
        if isinstance(c, (Lagrange, Macro, MacroEnergy)):
            return f"the constraint {type(c).__name__} (multipliers, " \
                "macro unknowns)"
    for key, m in zip(model._s.keys, model.materials):
        where = "" if key is None else f"group {key!r}: "
        if not isinstance(m, _M._Bound):
            why = _law_nonlinear(m)
        else:
            bad = [e for e in m.effects if not getattr(e, "affine", False)]
            t = m.inputs.get("t", 0.0)
            if bad:
                why = f"the effect {_M._describe(bad[0])} is not affine"
            elif not isinstance(m.base, _M.of):
                why = _law_nonlinear(m.base)
            elif np.ndim(t) != 0:
                why = f"{m.base!r} at a t that is not a number"
            else:
                why = _of_nonlinear(m.base, float(t), model.domain.ndime)
        if why is not None:
            return where + why
    return None


def _stiffness_varies(model):
    """Why the tangent of a model "linear" (_nonlinear None) depends on
    u, the state or the time, or None (the tier "constant"): a model of
    a solid or diffusion whose every law is "constant" (Elastic,
    Viscoelastic at its dt, KelvinVoigt of such a law; Fourier, Darcy,
    Fick), none an `of`; coupling effects allowed if they read none of
    the own field's quantities (its strain, its state): affine, they
    shift the strain (Eigenstrain, Prestress) or add a stress
    (PoreStress) independent of u, so the tangent is the law's at every
    value of the inputs; the boundary terms' coefficients of no fields
    or time."""
    kind = getattr(model, "kind", None)
    if kind is None:
        return "a monolithic block"
    for key, m in zip(model._s.keys, model.materials):
        where = "" if key is None else f"group {key!r}: "
        n = _M._describe(m)
        base = m.base if isinstance(m, _M._Bound) else m
        if isinstance(base, _M.of):
            return f"{where}{n}: a law of the point or time"
        if _level(base) != "constant":
            return f"{where}{n}: its tangent is not constant"
        if isinstance(m, _M._Bound) and m.own:
            terms = ", ".join(_M._describe(e) for e in m.effects)
            reads = ", ".join(name for name, _ in m.own)
            return f"{where}{n} with coupling terms ({terms}) of its " \
                f"own field ({reads})"
    coefs = jax.tree_util.tree_leaves(
        model.bterm_coefs, is_leaf=lambda v: isinstance(v, _M.of))
    if model._varying([c for c in coefs if isinstance(c, _M.of)]):
        return "boundary coefficients of fields or time"
    return None


def tier(model, storing=False, fastest="constant"):
    """
    The tier of a step of the model (at its time and dt; 'storing': with
    storage terms, whose content changes K each step): (tier, why), the
    tier one of TIERS, 'why' the reason against the next faster one
    (None at "constant"): the first group, law, effect, load or
    constraint against it. 'fastest': a cap ("linear", "nonlinear": the
    reference of a faster tier, e.g. to test a law's linearity on a
    run).
    """
    if fastest not in TIERS:
        raise ValueError(f"tier: fastest {fastest!r}, not one of {TIERS}")
    if fastest == "nonlinear":
        return "nonlinear", "the tier capped (fastest='nonlinear')"
    why = _nonlinear(model)
    if why is not None:
        return "nonlinear", why
    if storing:
        return "linear", "storage terms"
    if fastest == "linear":
        return "linear", "the tier capped (fastest='linear')"
    why = _stiffness_varies(model)
    if why is not None:
        return "linear", why
    o = getattr(model, "out_of_plane", None)
    if o is not None and any(o.free):
        return "linear", "generalized plane strain (its unknowns in newton)"
    return "constant", None


def describe(model, storing=False, fastest="constant"):
    """tier(...) as the text of Analysis.summary."""
    name, why = tier(model, storing, fastest)
    if name == "nonlinear":
        return f"nonlinear, newton iterations (not linear: {why})"
    if name == "linear":
        return f"linear, one evaluation and one solve a step (K each " \
            f"step: {why})"
    return "linear, constant stiffness: K assembled once per dt"
