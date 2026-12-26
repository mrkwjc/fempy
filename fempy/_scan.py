"""
Compiled steps of an Analysis: a run of equal steps whose system is
affine with a constant stiffness (the tier "constant", fempy.linearity)
as one jax.lax.scan - the step matrix factorized once
(solvers._kept_solver), each step one residual assembly, one solve (a
callback with the right-hand side only), the rates and the state update
in compiled code, the outputs of each step recorded inside the scan
(only what changes from step to step: not the domain of a field).
The results are those of the eager steps (Analysis.step) up to
round-off; Analysis.run and Application.run step through iterate().

Compiled: steps of equal length (up to round-off), at least _MIN in a
row, the first step too (its start eager: the integrator chosen as
Analysis.step does, Newmark's initial acceleration; not while
analysis._CHECK_TIERS checks the eager steps' tiers, as in the tests),
of a model without the time among its needs, mass and damping fixed,
no storage, no free out-of-plane components, constraints Dirichlet
(with amplitudes: the values of each step) and fixed dofs, the
integrators Static, BDF (BDF(2): its previous step of the same length)
and Newmark / GeneralizedAlpha, a solver that keeps a factorization
(PARDISO, SuperLU, cuDSS). Anything else is stepped eagerly, as is a
structure whose record does not trace (not tried again in the
process); a step whose solution or state update is not finite (e.g. a
singular matrix: NaN from solvers._HostLinear.again) sends the analysis
back to the start of its run of steps, stepped eagerly (its errors and
step cuts as there). One compilation per structure (the model and
state, the integrator, the constraints, the solver, the record) and
number of steps.

batch() steps many analyses of one structure (other values: e.g. the
points of a study) at once, their runs of compiled steps as one
jit(vmap) of the run.
"""
import contextlib
import copy

import jax
import jax.numpy as jnp
import numpy as np

_ENABLED = True         # (False: every step eager; tests, debugging)
_MIN = 2                # the fewest equal steps compiled in a row
_RUNS = {}              # the compiled runs by structure
_RUNS_MAX = 32
_REJECTED = set()       # structures whose record does not trace


@contextlib.contextmanager
def released():
    """The kept factorizations made inside (of traced runs: kept for
    their derivatives' solves, e.g. jax.vjp's pullbacks) freed at the
    end: around a derivative computed in full (Application.jacobian),
    so that they do not pile up until the next ones push them out.
    Also the host solves cached inside for the solvers of the runs'
    analyses (not the shared ones kept per name): those analyses are
    gone, while the cache held their solvers with their last
    factorizations, and the next run factorized beside them (at 430k
    dofs with PARDISO two factorizations of ~5.6 GiB at once). And the
    solvers of the runs' newton calls (_RUNS), whatever their analyses'
    lifetime, and those of the host solves used inside (e.g. a compiled
    rule's own, for the pullbacks of reverse mode after the run's solver
    is gone). The memory freed is returned to the system (_trim_heap)."""
    from fempy.solvers import (_HOST, _HOSTS, _RUNS, _SHARED, _run_solver,
                               _trim_heap)
    before = {(id(h), t) for h in _HOSTS
              for t in h.__dict__.get("_kept", ())}
    cached = dict(_HOST)
    runs = set(_RUNS)
    used = {id(h): h.used for h in _HOSTS}
    try:
        yield
    finally:
        for h in list(_HOSTS):
            new = [t for t in h.__dict__.get("_kept", ())
                   if (id(h), t) not in before]
            if new:
                h.release(new)
        shared = {id(f) for f in _SHARED.values()}
        done = set(shared)

        def free(f):
            if f is not None and id(f) not in done:
                done.add(id(f))
                if hasattr(f, "free"):
                    f.free()
        for key, h in list(_HOST.items()):
            if cached.get(key) is h or id(h.f) in shared:
                continue
            del _HOST[key]
            for f in [h.f] + h.__dict__.get("_pool", []):
                free(f)
        for t in [t for t in list(_RUNS) if t not in runs]:
            free(_run_solver(t))
        for h in list(_HOSTS):
            if h.used != used.get(id(h), 0):
                for f in [h.f] + h.__dict__.get("_pool", []):
                    free(f)
        _trim_heap()


class _Fallback(Exception):
    """A run of steps not compiled after all: stepped eagerly."""


def iterate(an, times, record, key):
    """
    Steps the analysis 'an' to each of 'times', yielding record(a) after
    each step: a = an after an eager step, a view of an at that step
    inside the compiled ones (u, v, a, t, the states and the results of
    field(); t traced), an then at the end of their run. 'key': the
    record's identity in the compiled runs' cache (hashable; None: not
    compiled).
    """
    times = [float(t) for t in times]
    i = 0
    while i < len(times):
        plan = None if key is None else _plan(an, times, i, key)
        if plan is None:
            an.step(times[i])
            yield record(an)
            i += 1
            continue
        j = i + plan["n"]
        snap = _snapshot(an)
        try:
            recs = _run(an, plan, times[i:j], record)
        except _Fallback:
            _restore(an, snap)
            an.step(times[i])
            yield record(an)
            i += 1
            continue
        yield from recs
        i = j


def batch(analyses, times, record, key, plain=None):
    """
    Steps each of 'analyses' (e.g. of one application at other parameter
    values) to each of 'times' as iterate() does, the members whose runs
    of compiled steps are of one structure (the plan's key, the shapes
    of the arguments, at the same step) together: one jit(vmap) of the
    run (compiled per structure, batch size and the arguments that
    differ: those the same for all, one object or equal NumPy values,
    not stacked), the kept factorizations of the batch together
    (_HostLinear.factorize: cuDSS uniform batches, PARDISO on threads).
    A member whose state update is not finite goes back to the start of
    the run, stepped eagerly, as one whose steps are not compiled.
    Traced members (jax.jvp, jax.vjp of the runs of several points at
    once: Application.jacobian_batch) batch too: their factorizations
    kept for the derivatives, the finiteness not checked (as the
    eager steps). Returns an iterator per analysis yielding its
    records as iterate's (of a batched run: NumPy leaves, traced: JAX
    ones); an error of its steps raised there, after the records
    before it.

    plain: per analysis None or its twin at the plain values (traced
    analyses: the same build without the tracers; a plain one may be
    its own: Application.run_batch, planned without Newmark's initial
    acceleration, found by the group's preparation): a member whose whole
    run is one run of compiled steps from its start is then planned
    and prepared on its twin (the host's fast paths), the arguments of
    its run from its own (traced) model and state by one jit(vmap) of
    the preparation for the group (_preparer: instead of the eager
    traced setup of each member, costly under jax.jvp, jax.vmap);
    otherwise, or if the preparation does not trace, as without it.
    """
    times = [float(t) for t in times]
    count = len(analyses)
    plain = [None] * count if plain is None else list(plain)
    pos, recs, errs = [0] * count, [[] for _ in analyses], [None] * count

    def eager(m):
        an = analyses[m]
        try:
            an.step(times[pos[m]])
            recs[m].append(record(an))
            pos[m] += 1
        except Exception as e:
            errs[m] = e

    def single(m, plan, seg, prepared, snap):
        try:
            got = _run(analyses[m], plan, seg, record, prepared)
        except _Fallback:
            _restore(analyses[m], snap)
            eager(m)
            return
        except Exception as e:
            errs[m] = e
            return
        recs[m].extend(got)
        pos[m] += len(seg)

    while True:
        live = [m for m in range(count)
                if errs[m] is None and pos[m] < len(times)]
        if not live:
            break
        groups = {}
        for m in live:
            an = analyses[m]
            try:
                plan = _twin_plan(an, plain[m], times, pos[m], key)
                if plan is None:
                    plain[m] = None
                    plan = None if key is None else _plan(an, times,
                                                          pos[m], key)
            except Exception as e:      # (the start's checks: as a step's)
                errs[m] = e
                continue
            if plan is None:
                eager(m)
                continue
            snap = _snapshot(an)
            seg = times[pos[m]:pos[m] + plan["n"]]
            if plain[m] is not None:    # (its arguments: _run_twins)
                prepared, leaves = (None, _static(plain[m], plan)), []
                sig = (pos[m], plan["n"], plan["key"], prepared[1][2],
                       None, (), _state_sig(an))
            else:
                prepared = _args(an, plan, seg)
                leaves, adef = jax.tree_util.tree_flatten(prepared[0])
                sig = (pos[m], plan["n"], plan["key"], prepared[1][2],
                       adef, tuple((np.shape(x), str(getattr(
                           x, "dtype", type(x)))) for x in leaves), None)
            groups.setdefault(sig, []).append(
                (m, plan, seg, prepared, leaves, snap))
        for (_, _, _, _, adef, _, twin), g in groups.items():
            if twin is not None:
                done = _run_twins(analyses, plain, g, record)
                for (m, plan, seg, _, _, _), got in zip(g, done):
                    if isinstance(got, _Segment):
                        recs[m].append(got)
                        pos[m] += len(seg)
                    else:               # (as without the twin, again)
                        plain[m] = None
                continue
            if len(g) == 1:
                for m, plan, seg, prepared, _, snap in g:
                    single(m, plan, seg, prepared, snap)
                continue
            done = _run_batch(analyses, g, adef, record)
            for (m, plan, seg, prepared, _, snap), got in zip(g, done):
                if got is None:         # (not finite, or not compiled)
                    _restore(analyses[m], snap)
                    eager(m)
                elif isinstance(got, Exception):
                    _restore(analyses[m], snap)
                    single(m, plan, seg, _args(analyses[m], plan, seg),
                           _snapshot(analyses[m]))
                else:
                    recs[m].append(got)
                    pos[m] += len(seg)

    return [_Records(recs[m], errs[m]) for m in range(count)]


class _Segment:
    """The records of a member's run of n compiled steps (batch): the
    leaves that change, stacked (n, ...), and the layout of the records
    (_split_record)."""

    def __init__(self, leaves, n, layout):
        self.leaves, self.n, self.layout = leaves, n, layout

    def step(self, j):
        """The records of step j."""
        return _join(self.layout, [x[j] for x in self.leaves])

    def stacked(self):
        """The records stacked (n, ...), the leaves alike in all steps
        broadcast."""
        return _join(self.layout, self.leaves, self.n)


def _split_record(rec):
    """(the leaves of a step's record that change from step to step, the
    layout of the record: (treedef, which leaves change, the others)).
    An array not traced in the step, e.g. the domain of a field, is
    alike in all steps: not stacked by the run (nor split at its end)."""
    leaves, rdef = jax.tree_util.tree_flatten(rec)
    moves = [isinstance(x, jax.core.Tracer) or
             not isinstance(x, (jax.Array, np.ndarray)) for x in leaves]
    return [x for x, m in zip(leaves, moves) if m], \
        (rdef, moves, [x for x, m in zip(leaves, moves) if not m])


def _join(layout, moving, n=None):
    """The record of the leaves that change ('moving') and the layout
    (_split_record); n: of n steps stacked (n, ...), the other leaves
    broadcast."""
    rdef, moves, same = layout
    if n is not None:
        same = [(np if isinstance(x, np.ndarray) else jnp).broadcast_to(
            x, (n,) + x.shape) for x in same]
    moving, same = iter(moving), iter(same)
    return jax.tree_util.tree_unflatten(
        rdef, [next(moving) if m else next(same) for m in moves])


def _steps(layout, moving, n):
    """The records of each of n steps from the leaves stacked by a run
    ('moving': each split at once, not indexed per step)."""
    cols = [list(x) for x in moving]
    return [_join(layout, [c[k] for c in cols]) for k in range(n)]


class _Records:
    """
    A member's records (batch): an iterator of the records of each step
    (the error of its steps raised after the records before it), or by
    take() a run of compiled steps at once, stacked (for traced records:
    no operation per step, each costly under jax.jvp, jax.vmap).
    """

    def __init__(self, items, error):
        self._items, self._error = items, error
        self._i = self._j = 0           # (the item, the step in a segment)

    def __iter__(self):
        return self

    def __next__(self):
        if self._i == len(self._items):
            e, self._error = self._error, None
            if e is not None:
                raise e
            raise StopIteration
        x = self._items[self._i]
        if not isinstance(x, _Segment):
            self._i += 1
            return x
        j = self._j
        self._j += 1
        if self._j == x.n:
            self._i, self._j = self._i + 1, 0
        return x.step(j)

    def take(self):
        """(the records stacked (n, ...), n) of the next n steps, a run
        of compiled steps; None: the next is one step's (next())."""
        if self._i < len(self._items) and self._j == 0 and isinstance(
                self._items[self._i], _Segment):
            x = self._items[self._i]
            self._i += 1
            return x.stacked(), x.n
        return None


def _run_batch(analyses, group, adef, record):
    """The compiled run of a group of members (batch): per member its
    records (a _Segment), None (its state update not finite, or the
    structure not compiled after all) or an exception of the batch (each
    member then run alone); the members' analyses set to the end."""
    from fempy.solvers import _running
    m0, plan0, seg, prepared0, _, _ = group[0]
    axes, stacked = _stack([e[4] for e in group])
    fn, layout = _runner(analyses[m0], plan0, record, prepared0[1],
                         (tuple(axes), adef))
    try:
        out = _running(fn, *stacked)
    except (jax.errors.JAXTypeError, _Fallback):
        _reject(plan0)
        return [None] * len(group)
    except Exception as e:
        return [e] * len(group)
    traced = any(isinstance(x, jax.core.Tracer) for x in stacked)
    return _members(analyses, group, out, traced,
                    [plan for _, plan, _, _, _, _ in group], layout["rec"])


def _stack(per_member):
    """(axes, stacked) of the members' leaves (a list per member): a
    leaf the same for all (one object or equal NumPy values) not
    stacked (axis None), else stacked (axis 0; NumPy on the host)."""
    axes, stacked = [], []
    for xs in zip(*per_member):
        x0 = xs[0]
        host = all(isinstance(x, np.ndarray) for x in xs)
        if all(x is x0 for x in xs) or host and all(
                np.array_equal(x, x0) for x in xs[1:]):
            axes.append(None)
            stacked.append(x0)
        else:
            axes.append(0)
            stacked.append(np.stack(xs) if host else jnp.stack(xs))
    return axes, stacked


def _members(analyses, group, out, traced, plans, layout):
    """The members' records (_Segment; None: not finite) from the
    output 'out' of a batched run, their analyses set to the end (as by
    plans, one per member); 'layout': of the records (_split_record)."""
    from fempy.solvers import release_kept
    *out, token = out
    if not traced:
        # (traced, e.g. jax.vjp: kept for the backward pass, as _run)
        release_kept(np.asarray(token))
    try:
        ok = np.all(np.asarray(out[1][1]), axis=-1)
    except Exception:                   # (traced: as the eager steps)
        ok = np.ones(len(group), dtype=bool)
    recs = out[1][0]                    # (the leaves that change: B, n, ...)
    if not traced:                      # (NumPy leaves)
        recs = [np.asarray(x) for x in recs]
        layout = layout[:2] + ([np.asarray(x) for x in layout[2]],)
    ends = _split((out[0], out[2]), len(group))
    done = []
    for k, ((m, _, seg, _, _, _), plan) in enumerate(zip(group, plans)):
        if not ok[k]:
            done.append(None)
            continue
        end, rv = ends[k]
        _finish(analyses[m], plan, seg, (end, None, rv))
        done.append(_Segment([x[k] for x in recs], len(seg), layout))
    return done


_PREP = {}              # the compiled preparations of twins (_preparer)
_NO_TWIN = set()        # structures whose preparation does not trace


def _state(an):
    """The model and state of an analysis at its start (the inputs of
    _preparer's preparation)."""
    return (an.model, an._states, an.u.data, an.v.data, an.a.data)


def _state_sig(an):
    leaves, sdef = jax.tree_util.tree_flatten(_state(an))
    return sdef, tuple((np.shape(x), str(getattr(x, "dtype", type(x))))
                       for x in leaves)


def _twin_plan(an, twin, times, i, key):
    """The plan of 'an' (not started) by its twin at the plain values
    (batch's plain), if its whole run is one run of compiled steps from
    its start; else None. Its prescribed values V and lift: of 'an'
    (its own values, maybe traced)."""
    from fempy.constraints import _expand
    if twin is None or key is None or i != 0 or hasattr(an, "last_dt") \
            or hasattr(twin, "last_dt"):
        return None
    plan = _plan(twin, times, 0, key, accel=False)
    if plan is None or plan["n"] != len(times) or \
            plan["rkey"] in _NO_TWIN:
        return None
    cons = _expand(an.model.constraints)
    V = _dirichlet(an, cons, times)[1] if cons else plan["V"]
    lift = _lift(an, plan["dofs"], V)
    return dict(plan, V=V, lift=lift, key=plan["key"][:-1] + (lift,))


def _run_twins(analyses, plain, group, record):
    """The compiled run of a group of members planned by their twins
    (batch's plain): the arguments from each member's model and state
    (_preparer, one call for the group), then as _run_batch. Per member
    its records (a _Segment), or None: not run (the preparation does
    not trace, the run fails or is not compiled; then as without the
    twin)."""
    m0, plan, seg, prepared0, _, _ = group[0]
    ans = [analyses[m] for m, _, _, _, _, _ in group]
    # the structure of the twin (its static parts concrete: a Model's
    # constraints and amplitudes are there, the values of its own the
    # member's: its prescribed values and loads given, as computed
    # from it: _dirichlet, externals)
    sdef = jax.tree_util.tree_structure(_state(plain[m0]))
    inputs = []
    for an, (_, pm, _, _, _, _) in zip(ans, group):
        an.integrator = plan["ig"]      # (as _start)
        leaves = jax.tree_util.tree_leaves(_state(an))
        if len(leaves) != sdef.num_leaves:
            return [None] * len(group)
        inputs.append(leaves + [_host(pm["V"])] + _loads(an, plan, seg))
    axes, stacked = _stack(inputs)
    try:
        prep, adef = _preparer(plain[m0], plan, seg, sdef, tuple(axes),
                               len(group))
        args = prep(*stacked)
    except Exception:                   # (does not trace: not tried again)
        _NO_TWIN.add(plan["rkey"])
        return [None] * len(group)
    from fempy.solvers import _running
    adef = adef[0]
    fn, layout = _runner(ans[0], plan, record, prepared0[1],
                         ((0,) * len(args), adef))
    try:
        out = _running(fn, *args)
    except (jax.errors.JAXTypeError, _Fallback):
        _reject(plan)
        return [None] * len(group)
    except Exception:
        return [None] * len(group)
    from fempy.constraints import _expand
    plans = []
    for an in ans:
        # (the step model and constraints of the member's own model)
        an.model._set_time(seg[-1])     # (as _dirichlet)
        plans.append(dict(plan, mm=an.model.at_time(seg[0]).at_dt(
            plan["dt"]), dirs=_expand(an.model.constraints)))
    traced = any(isinstance(x, jax.core.Tracer) for x in args)
    return _members(analyses, group, out, traced, plans, layout["rec"])


def _preparer(an, plan, seg, sdef, axes, count):
    """jit(vmap) of the preparation of a run of compiled steps (the
    step model, the Newmark start, _args) from the leaves of _state
    (the members' model and state at their start; their structure sdef:
    the twin's), the prescribed values V and the loads of the run's
    times (_loads: amplitudes and vectors, or the vectors at each;
    'axes': stacked or not; 'count' members) as planned on the twin
    'an' (its structure; cached by the plan's structure, the times, the
    leaves' axes and the count).
    Nothing of the twin's values enters (its static parts: only their
    structure, e.g. the dofs of its constraints). Returns (fn, adef):
    adef[0] the treedef of the arguments of one member (once traced).
    """
    k = (plan["key"], tuple(seg), float(an.t), sdef, axes, count)
    got = _PREP.get(k)
    if got is not None:
        return got
    tpl, ig, dt = copy.copy(an), plan["ig"], plan["dt"]
    adef = [None]

    nl = 2 if plan["table"] else 1

    def prepare(*leaves):
        leaves, V, loads = leaves[:-nl - 1], leaves[-nl - 1], leaves[-nl:]
        model, states, u, v, a = jax.tree_util.tree_unflatten(sdef, leaves)
        b = copy.copy(tpl)
        b.__dict__.update(model=model, _states=states, u=tpl.u._new(u),
                          v=tpl.u._new(v), a=tpl.u._new(a), _carry={},
                          _mats=None, _stiff=None, _loadvecs=None)
        f0 = _load(loads[0][0], loads[1]) if nl == 2 else loads[0][0]
        b.external = lambda t=None: b.u._new(f0)        # (at the start)
        mm = model.at_time(seg[0]).at_dt(dt)
        lv, tdef = jax.tree_util.tree_flatten((mm, states))
        _start(b, ig, mm, lv, tdef, seg[0], check=False)
        args, _ = _args(b, dict(plan, mm=mm, leaves=lv, V=V), seg,
                        list(loads))
        leaves, adef[0] = jax.tree_util.tree_flatten(args)
        return tuple(leaves)
    got = _PREP[k] = (jax.jit(jax.vmap(prepare, in_axes=axes,
                                       axis_size=count)), adef)
    while len(_PREP) > _RUNS_MAX:
        _PREP.pop(next(iter(_PREP)))
    return got


def _split(tree, count):
    """The members of a batch's arrays (leading axis 'count'): each
    leaf unstacked (one call; a jitted split of the whole tree compiles
    for minutes at count 64: count x leaves outputs)."""
    leaves, tdef = jax.tree_util.tree_flatten(tree)
    parts = [jnp.unstack(x) for x in leaves]
    return [jax.tree_util.tree_unflatten(tdef, [p[k] for p in parts])
            for k in range(count)]


def _plan(an, times, i, key, accel=True):
    """The compiled run of steps from times[i] (a dict), or None
    (accel False: at the start no Newmark initial acceleration, see
    _start)."""
    from fempy import analysis
    from fempy.analysis import BDF, Analysis, Newmark, Static, _flat_system
    from fempy.analysis import _L
    from fempy.constraints import Dirichlet, _expand
    from fempy.solvers import CuDSS, Pardiso, SuperLU, _close, \
        _linear_solver
    if not _ENABLED or type(an) is not Analysis:
        return None
    started = hasattr(an, "last_dt")
    if not started and analysis._CHECK_TIERS:
        return None                     # (the first step eager: checked)
    t0 = float(an.t)
    dt = times[i] - t0
    if dt <= 0:
        return None
    n = 1
    while i + n < len(times) and _close(
            np.asarray([times[i + n] - times[i + n - 1]]), np.asarray([dt])):
        n += 1
    if n < _MIN:
        return None
    ig, model = an.integrator, an.model
    if ig is None and not started and not model._varying_matrices:
        # (as Analysis._solve: storage laws are not compiled, below)
        ig = BDF(1) if model._damped else Static()
    if not isinstance(ig, (Static, BDF, Newmark)):
        return None
    if isinstance(ig, Newmark) and model.densities is None:
        return None                     # (eager: its error)
    if isinstance(ig, BDF) and ig.order == 2:
        prev = an._carry.get("bdf")
        if prev is None or not _close(np.asarray([prev[1]]),
                                      np.asarray([dt])):
            return None
    if model.material and model._missing():
        return None
    if "t" in model._all_needs() or model._varying_matrices:
        return None
    if getattr(model, "out_of_plane", None) is not None:
        return None
    f, _ = _linear_solver(an.options["solver"])
    if not isinstance(f, (Pardiso, SuperLU, CuDSS)):
        return None
    cons = _expand(model.constraints)
    if not all(isinstance(c, Dirichlet) for c in cons):
        return None
    mm = model.at_time(times[i]).at_dt(dt)
    storing = bool(mm.material) and any(mm._storing)
    if storing or _L.tier(mm, False, an.fastest)[0] != "constant":
        return None
    leaves, tdef = jax.tree_util.tree_flatten((mm, an._states))
    mdef = jax.tree_util.tree_structure(model)
    # (the loads by their amplitudes and vectors, or per step: varying)
    table = not model._varying_loads and hasattr(model, "load_table")
    ck = (tdef, mdef, type(ig), _coefs_key(ig), table,
          not model._damped,      # (the structure: nothing assembled)
          np.asarray(model.fixed, dtype=np.intp).tobytes(),
          tuple(np.asarray(c._resolve(an.u, values=False)[1]).tobytes()
                for c in cons), _solver_kind(f), key)
    if ck in _REJECTED:
        return None
    if not started:
        _start(an, ig, mm, leaves, tdef, times[i], accel=accel)
    seg = times[i:i + n]
    dofs, V = (np.zeros(0, np.intp), jnp.zeros((n, 0))) if not cons \
        else _dirichlet(an, cons, seg)
    lift = _lift(an, dofs, V)
    return dict(n=n, dt=dt, ig=ig, mm=mm, leaves=leaves, tdef=tdef,
                nm=len(jax.tree_util.tree_leaves(mm)), dirs=cons,
                base=_flat_system(tdef)[0], update=_flat_system(tdef)[1],
                dofs=dofs, V=V, lift=lift, table=table, key=ck + (lift,),
                rkey=ck)


def _lift(an, dofs, V):
    """A prescribed value changes in the run or differs from u at its
    start, or is traced: its jump brought in by the step's solve (else
    the Dirichlet dofs stay as they are)."""
    try:
        v = np.asarray(V)
        u0 = np.ravel(np.asarray(an.u.data))[dofs]
        return bool(np.any(v != u0[None, :]))
    except Exception:                   # (traced values)
        return True


def _start(an, ig, mm, leaves, tdef, t, check=True, accel=True):
    """The start of an analysis's first step, compiled: as
    Analysis._solve before its solve (the integrator, the constraints
    checked, Newmark's initial acceleration and forces; check False:
    not checked, not told, as in _preparer's traced preparation; accel
    False: no initial acceleration, as for a twin, whose member's
    preparation finds it)."""
    from fempy.analysis import Newmark, _flat_system, _L
    model = an.model
    model._set_time(t)
    if check:
        model._check(an.u)
    told = getattr(an, "_told", False)
    if check and an.options["verbose"] and not told:
        print(f"Analysis: {_L.describe(mm, False, an.fastest)}")
        an._told = True
    an.integrator = ig
    if accel and isinstance(ig, Newmark) and an._carry.get("rn") is None:
        Mm, C = an.matrices()
        a, rn = ig._start(an, _flat_system(tdef)[0], (tuple(leaves),),
                          Mm, C)
        an.a = an.u._new(a)
        an._carry = dict(an._carry, rn=rn)


def _coefs_key(ig):
    return tuple(float(getattr(ig, a, 0.0)) for a in
                 ("beta", "gamma", "am", "af", "order"))


def _solver_kind(f):
    return (type(f).__name__, getattr(f, "symmetric", None),
            getattr(f, "refine", None), getattr(f, "spd", None))


def _snapshot(an):
    d = dict(an.__dict__)
    d["_carry"] = dict(an._carry)
    d["results"] = {k: list(v) for k, v in an.results.items()}
    d["times"] = list(an.times)
    return d


def _restore(an, snap):
    an.__dict__.clear()
    an.__dict__.update(snap)


def _dirichlet(an, dirs, times):
    """(dofs, values per step (n, ndofs)) of the Dirichlet constraints
    at 'times' (the amplitudes set to each; a dof in several: the first
    value, as newton's)."""
    from fempy.constraints import _tracer
    from fempy.model import amplitude
    model = an.model
    if all(c._override is None for c in dirs):
        # (each constraint's values once, times its amplitude at each
        # step: as resolved at each step, value * factor)
        parts = [c._resolve(an.u, factor=1.0)[1:] for c in dirs]
        amps = [[amplitude(c.amplitude)(t) for t in times] for c in dirs]
        i = np.concatenate([np.ravel(p[0]) for p in parts])
        order = np.argsort(i, kind="stable")
        sel = order[np.r_[True, i[order][1:] != i[order][:-1]]]
        traced = _tracer([p[1] for p in parts], amps)
        xp = jnp if traced else np
        v = xp.concatenate([
            xp.asarray(a, dtype=float)[:, None] * xp.ravel(xp.broadcast_to(
                p[1], np.shape(p[0])))[None, :]
            for p, a in zip(parts, amps)], axis=1)
        model._set_time(times[-1])      # (the factors: as stepped)
        return i[sel], xp.asarray(v[:, sel], dtype=float)
    idx, vals = None, []
    for t in times:
        model._set_time(t)
        parts = [c.resolve(an.u)[1:] for c in dirs]
        i = np.concatenate([np.ravel(p[0]) for p in parts])
        traced = _tracer([p[1] for p in parts])
        xp = jnp if traced else np
        v = xp.concatenate([xp.ravel(xp.broadcast_to(p[1], np.shape(p[0])))
                            for p in parts])
        if idx is None:
            order = np.argsort(i, kind="stable")
            keep = np.r_[True, i[order][1:] != i[order][:-1]]
            sel = order[keep]
            idx = i[sel]
        vals.append(v[sel])
    return idx, jnp.stack([jnp.asarray(v, dtype=float) for v in vals])


def _run(an, plan, times, record, prepared=None):
    """The compiled steps of 'plan' to 'times': the records of each
    step; 'an' set to the end ('prepared': _args(an, plan, times))."""
    from fempy.solvers import _running, release_kept
    args, static = prepared or _args(an, plan, times)
    fn, layout = _runner(an, plan, record, static)
    traced = any(isinstance(x, jax.core.Tracer)
                 for x in jax.tree_util.tree_leaves(args))
    try:
        out = _running(fn, *args)
    except (jax.errors.JAXTypeError, _Fallback):
        # (the record does not trace, or the structure is not for this
        # path after all: not tried again)
        _reject(plan)
        raise _Fallback from None
    *out, token = out
    if not traced:
        # (traced, e.g. jax.vjp: kept for the backward pass, freed with
        # the newest kept, _HostLinear.factorize)
        release_kept(np.asarray(token))
    try:
        bad = not bool(np.all(np.asarray(out[1][1])))
    except Exception:                   # (traced: as the eager steps)
        bad = False
    if bad:
        raise _Fallback
    _finish(an, plan, times, out)
    return _steps(layout["rec"], out[1][0], len(times))


def _host(x):
    """x as a float array: NumPy if it is (stacked on the host in
    batches, one transfer), else JAX."""
    return np.asarray(x, dtype=float) if isinstance(x, np.ndarray) else \
        jnp.asarray(x, dtype=float)


def _loads(an, plan, times):
    """The loads of the compiled run of 'plan' at an.t and 'times' (a
    list): [A, W] (their amplitudes and vectors, Model.load_table: the
    step's vector formed in the step, not stored for each), or [F] (the
    vectors at each: varying loads)."""
    ts = [float(an.t)] + list(times)
    if plan["table"]:
        return [_host(x) for x in an._load_table(ts)]
    return [_host(an.externals(ts))]


def _load(a, W):
    """The load vector of amplitudes a of the vectors W (the sum of
    a[i] W[i], in order from zeros: as Model.externals)."""
    f = jnp.zeros(W.shape[1:])
    for i in range(W.shape[0]):
        f = f + a[i] * W[i]
    return f


def _args(an, plan, times, loads=None):
    """(the arguments of the compiled run of 'plan' to 'times' for 'an',
    (fixed, dpos, fixed_r0): of its structure; loads: as _loads, by
    default of 'an')."""
    from fempy.analysis import BDF, Newmark
    ig, model, dt = an.integrator, an.model, plan["dt"]
    mm, leaves, nm = plan["mm"], plan["leaves"], plan["nm"]
    K, _ = an._stiffness(plan["base"], (tuple(leaves),), dt, mm)
    Mm, C = an.matrices()
    # the loads of each step (and the start's: generalized-alpha's mean)
    if loads is None:
        loads = _loads(an, plan, times)
    static = _static(an, plan)
    if isinstance(ig, Newmark):
        b, g = ig.beta, ig.gamma
        coefs = (1 / (b * dt ** 2), 1 / (b * dt), 1 / (2 * b) - 1, dt,
                 ig.am, ig.af, g)
        extra = an._carry["rn"]
    elif isinstance(ig, BDF):
        coefs = (dt, float(ig.order))
        extra = an._carry["bdf"][0] if ig.order == 2 else an.u.data
    else:
        coefs = (dt,)
        extra = an.u.data
    st = tuple(leaves[nm:])
    z = np.zeros(an.u.shape)
    carry = (an.u.data, an.v.data, an.a.data, extra, st, st, an.u.data, z,
             z.reshape(-1))
    args = (tuple(leaves[:nm]), tuple(jax.tree_util.tree_leaves(model)),
            K, Mm, C, np.asarray(coefs, dtype=float), carry, tuple(loads),
            _host(plan["V"]), np.asarray(times, dtype=float))
    return args, static


def _static(an, plan):
    """(fixed, dpos, fixed_r0) of the compiled run of 'plan' for 'an':
    the fixed dofs (with the prescribed), the prescribed among them,
    r(0) fixed (no material state)."""
    from fempy.analysis import _stateless
    mm, dofs = plan["mm"], plan["dofs"]
    fixed_r0 = all(_stateless(m, st) for m, st in
                   zip(mm.materials, an._states)) if mm.material else True
    fixed = np.union1d(np.asarray(an.model.fixed, dtype=np.intp), dofs)
    return fixed, np.searchsorted(fixed, dofs), fixed_r0


def _finish(an, plan, times, out):
    """The analysis 'an' at the end of the run of 'plan' to 'times'
    (as after Analysis.step), from the run's output 'out' (end,
    (records, ok), residual)."""
    from fempy.analysis import BDF, Newmark, Static
    from fempy.constraints import _hold, _Live
    from fempy.fields import nField
    (u, v, a, extra, st, st_old, u_old, _, _), _, rv = out
    ig, dt = an.integrator, plan["dt"]
    sdef = jax.tree_util.tree_structure(an._states)
    an.u, an.v, an.a = an.u._new(u), an.u._new(v), an.u._new(a)
    an._states = jax.tree_util.tree_unflatten(sdef, list(st))
    an._last = (jax.tree_util.tree_unflatten(sdef, list(st_old)),
                plan["mm"])
    if isinstance(ig, Newmark):
        an._carry = dict(an._carry, rn=extra)
    elif isinstance(ig, BDF):
        an._carry = dict(an._carry, bdf=(u_old, dt))
    an._reaction = (an.u, nField(an.domain, rv.reshape(an.u.shape))) \
        if isinstance(ig, Static) else None
    dirs, live = plan["dirs"], None     # (newton's results)

    def reactions(rv):
        return [{"reaction": rv.reshape(-1)[
            c._resolve(an.u, values=False)[1]]} for c in dirs]
    plain = rv
    if isinstance(rv, jax.core.Tracer):     # (plain after the derivative,
        live = _Live(lambda: reactions(rv))     # None where not known)
        plain = rv.to_concrete_value()
    _hold(list(zip(dirs, [{"reaction": None}] * len(dirs) if plain is None
                   else reactions(np.asarray(plain)))), live)
    an.t = float(times[-1])
    an.last_dt, an.cuts, an.iterations = dt, 0, 1
    an.info = {"iterations": 1}


def _reject(plan):
    """A structure not compiled (its record does not trace): eager
    from now on."""
    for k in [k for k in _RUNS if k[0] == plan["key"]]:
        _RUNS.pop(k)
    _REJECTED.add(plan["rkey"])


def _runner(an, plan, record, static, batch=None):
    """(the jitted run of a plan's structure, its layout: {"rec": of
    the records, _split_record, once traced}) (cached): of one
    analysis, or with 'batch' (axes, adef: 0 / None for each leaf of
    the arguments, their treedef) jit(vmap) of a batch (of the
    leaves)."""
    k = (plan["key"], batch)
    got = _RUNS.get(k)
    if got is None:
        fixed, dpos, fixed_r0 = static
        run, layout = _compile(an, plan, record, fixed, dpos,
                               plan["dofs"], fixed_r0, plan["lift"])
        if batch is None:
            fn = jax.jit(run)
        else:                           # (the arguments' leaves)
            axes, adef = batch

            def flat(*xs):
                return run(*jax.tree_util.tree_unflatten(adef, xs))
            fn = jax.jit(jax.vmap(flat, in_axes=axes))
        got = _RUNS[k] = fn, layout
        while len(_RUNS) > _RUNS_MAX:
            _RUNS.pop(next(iter(_RUNS)))
    return got


def _compile(an, plan, record, fixed, dpos, dofs, fixed_r0, lift):
    """(the run of steps of a plan's structure (to jit), its layout:
    {"rec": of the records, set when the run is traced}); the token of
    its kept factorization the last of the run's outputs
    (solvers.release_kept), the records of its steps only their leaves
    that change (_split_record)."""
    from fempy.analysis import BDF, Newmark, Static, _flat
    from fempy.constraints import _Live, _expand
    from fempy.fields import nField
    from fempy.solvers import _kept_solver
    ig, base, update = an.integrator, plan["base"], plan["update"]
    tdef, mm = plan["tdef"], plan["mm"]
    domain, shape = an.domain, an.u.shape
    solver = an.options["solver"]
    material = bool(mm.material)
    sdef = jax.tree_util.tree_structure(an._states)
    proto = copy.copy(an)               # (the views: copies of it)
    kind = Newmark if isinstance(ig, Newmark) else \
        BDF if isinstance(ig, BDF) else Static

    mdef = jax.tree_util.tree_structure(an.model)
    # the Dirichlet constraints, whose reactions a record may read: those
    # of the analysis and of the plan (a twin's)
    cons = list(_expand(an.model.constraints)) + list(plan["dirs"])

    table = plan["table"]
    layout = {}

    def run(mleaves, model_leaves, K, Mm, C, coefs, carry, loads, V, times):
        # (the views' model and step model of the leaves given: of this
        # run, not of the one traced)
        model = jax.tree_util.tree_unflatten(mdef, list(model_leaves))
        held_by = list({id(c): c for c in
                        cons + list(_expand(model.constraints))}.values())
        mmt = jax.tree_util.tree_unflatten(
            tdef, list(mleaves) + list(carry[4]))[0]
        z = nField(domain, jnp.zeros(shape))
        dt = coefs[0] if kind is not Newmark else coefs[3]
        if kind is Newmark:
            c0, c1, c2, _, am, af, g = (coefs[i] for i in range(7))
            A = (1 - am) * c0 * Mm + (1 - af) * (
                K if C is None else K + (dt * g * c0) * C)
        elif kind is BDF:
            second = ig.order == 2
            c0 = 1.5 / dt if second else 1 / dt    # (equal steps)
            A = K if C is None else K + c0 * C
        else:
            A = K
        got = _kept_solver(A, fixed, solver)
        if got is None:
            raise _Fallback
        solve, token, _ = got
        r00 = base(z, tuple(mleaves) + carry[4], z)[0].data \
            if fixed_r0 else None

        def step(c, xs):
            u, v, a, extra, st = c[:5]
            f_prev, f, vals, t = xs
            if table:                   # (the step's of the amplitudes)
                f_prev, f = _load(f_prev, loads[1]), _load(f, loads[1])
            leaves = tuple(mleaves) + st
            r0 = r00 if fixed_r0 else base(z, leaves, z)[0].data
            ku = (K @ _flat(u)).reshape(shape)
            if kind is Newmark:                 # (Newmark.solve)
                rn = extra
                acc = c0 * 0.0 - c1 * v - c2 * a    # (at u = u_n)
                vv = v + dt * ((1 - g) * a + g * acc)
                ri = ku + r0
                if C is not None:
                    ri = ri + (C @ _flat(vv)).reshape(shape)
                ma = (Mm @ _flat((1 - am) * acc + am * a)).reshape(shape)
                fe = (1 - af) * f + af * f_prev
                res = ma + (1 - af) * ri + af * rn - fe
            elif kind is BDF:                   # (BDF.solve)
                if second:
                    h = -2 / dt * u + 0.5 / dt * extra
                else:
                    h = -u / dt
                res = ku + r0 - f
                if C is not None:
                    res = res + (C @ _flat(c0 * u + h)).reshape(shape)
            else:
                res = ku + r0 - f
            uf = _flat(u)
            duf = jnp.zeros(fixed.size).at[dpos].set(vals - uf[dofs]) \
                if lift else None
            du = solve(_flat(res)[:, None], duf)[:, 0]
            un = (uf + du).reshape(shape)
            if kind is Newmark:
                an_ = c0 * (un - u) - c1 * v - c2 * a
                vn = v + dt * ((1 - g) * a + g * an_)
                rnn = (K @ _flat(un)).reshape(shape) + r0
                if C is not None:
                    rnn = rnn + (C @ _flat(vn)).reshape(shape)
                nxt = rnn
            elif kind is BDF:
                vn, an_, nxt = c0 * un + h, a, u
            else:
                vn, an_, nxt = (un - u) / dt, a, un
            if material:
                new, ok = update(un, leaves)
                nst = tuple(jax.tree_util.tree_leaves(new))
                if jax.tree_util.tree_structure(new) != sdef:
                    raise _Fallback
            else:
                nst, ok = st, jnp.array(True)
            ok = jnp.logical_and(ok, jnp.all(jnp.isfinite(du)))
            view = copy.copy(proto)
            view.model = model
            view.u, view.v, view.a = (nField(domain, x)
                                      for x in (un, vn, an_))
            view.t = t
            view._states = jax.tree_util.tree_unflatten(sdef, list(nst))
            view._last = (jax.tree_util.tree_unflatten(sdef, list(st)),
                          mmt)
            view._reaction = (view.u, nField(domain, (   # (if recorded)
                _flat(res) + A @ du).reshape(shape))) \
                if kind is Static else None
            view.external = lambda t=None, f=f: nField(domain, f)
            # (the reactions as newton's: of the step's residual)
            live = _Live(lambda: [{"reaction": (_flat(res) + A @ du)[
                c._resolve(proto.u, values=False)[1]]} for c in held_by])
            for i, c in enumerate(held_by):
                c._live["reaction"] = (live, i)
            try:
                rec = record(view)
            finally:
                for c in held_by:
                    c._live.pop("reaction", None)
            rec, layout["rec"] = _split_record(rec)
            return (un, vn, an_, nxt, nst, st, u, res, du), (rec, ok)
        F = loads[0]                    # (the amplitudes, or the vectors)
        xs = (F[:-1], F[1:], V, times)
        end, (recs, ok) = jax.lax.scan(step, carry, xs)
        rv = _flat(end[7]) + A @ end[8]     # (the last step's residual)
        return end, (recs, ok), rv, token

    return run, layout
