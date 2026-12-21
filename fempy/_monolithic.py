"""
A monolithic block of coupled fields (fempy.Coupled(..., scheme=
"monolithic")): the fields of a cycle of the dependencies solved as one
system by one newton. With one mesh and equal interpolation the block is
one vector field, k = sum of the fields' components per node (u: 2, p: 1,
e: 1 -> 4); `Monolithic` presents the Model interface that
fempy.Analysis uses (system, storage, damping, loads, constraints,
update), so the integrators, newton (and its derivatives) work on it
unchanged.

    R = [r_1; r_2; ...],   K_ij = d r_i / d u_j

The diagonal blocks are each physics' tangent, the coupling blocks those
of fempy.Model._cross_tangent / _cross_content (AD through the coupling
inputs). State entries of other physics in the block ("u.damage" read by
p) are taken from the current iterate's state update without their
derivative (newton converges linearly in that coupling only).
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np

from fempy.assembly import Matrix, Pattern
from fempy.constraints import Dirichlet
from fempy.fields import nField
from fempy.model import _StateSource
from fempy.pytree import Pytree


class _Stacked(Dirichlet):
    """A Dirichlet constraint of one field of a block on the stacked
    unknown (its components shifted by the field's offset); the values
    and the amplitude factor are those of the field's constraint."""

    def __init__(self, c, offset, k, kf, vshape):
        self.c, self.offset, self.k, self.kf = c, offset, k, kf
        self.vshape = vshape
        self.nodes, self.comps, self.amplitude = c.nodes, c.comps, None
        self.reaction = None
        self._override = None
        self._map = None                # (the field's dofs -> stacked)

    @property
    def factor(self):
        return self.c.factor

    @factor.setter
    def factor(self, value):            # (set by the field's model)
        pass

    def __repr__(self):
        return f"{self.c!r}@{self.offset}"

    def _resolve(self, u, values=True):
        # (only its domain and value shape are read: NumPy, no device
        # array each call)
        sub = nField._make(u.domain, np.broadcast_to(
            0.0, u.data.shape[:u._nprefix] + tuple(self.vshape)))
        nodes, dofs, v = self.c.resolve(sub) if values else \
            self.c._resolve(sub, values=False)
        hit = self._map
        if hit is None or hit[0] is not dofs:   # (the field's kept ids)
            comps = dofs - nodes[:, None] * self.kf
            hit = self._map = (dofs, nodes[:, None] * self.k + self.offset
                               + comps)
        return nodes, hit[1], v


def _load_sources(m):
    """The field names the loads of model m read (their `of`)."""
    from fempy import materials as M
    out = set()
    for f in tuple(m.load_f) + tuple(m.load_F) + tuple(
            x for fs in m.bterm_f for x in fs):
        out.update(s.partition(".")[0] for s in M._sources(f))
    return out


_STACKED = {}


def _stacked(c, offset, k, kf, vshape):
    """The _Stacked of c, kept (the same object every step: static data
    of the model, no recompilation)."""
    key = (id(c), offset, k)
    hit = _STACKED.get(key)
    if hit is None or hit.c is not c:
        hit = _STACKED[key] = _Stacked(c, offset, k, kf, vshape)
    return hit


def _scatter_blocks(blocks, d, k):
    """One Matrix of k x k blocks on d's pattern from (row offset, column
    offset, Matrix) entries (their patterns within d's: groups, faces)."""
    P = Pattern.of(d)
    data = jnp.zeros((P.nnzb, k, k))
    for oi, oj, B in blocks:
        if B is None:
            continue
        U, _, ib = P.union(B.pattern)
        if U.nnzb != P.nnzb:
            raise ValueError("Monolithic: a block outside the domain's "
                             "pattern")
        ki, kj = B.data.shape[-2:]
        data = data.at[ib, oi:oi + ki, oj:oj + kj].add(B.data)
    return Matrix(data, P)


@functools.cache
def _splitter(n, k, offsets, sizes, vshapes):
    """The columns of a stacked (n, k) array per field, compiled (eager:
    a reshape and a slice per field, ~0.1 ms each)."""
    def split(data):
        data = data.reshape(n, k)
        return tuple(data[:, o:o + s].reshape((n,) + vs)
                     for o, s, vs in zip(offsets, sizes, vshapes))
    return jax.jit(split)


_SPLIT = {}


_LAYOUT = {}


class _Untraced:
    """A static value used only outside traced code (the constraints:
    newton applies them): equal for jax's caches, so a block built again
    with the same structure compiles once (as Model's _Static)."""

    def __init__(self, value):
        self.value = value

    def __eq__(self, other):
        return isinstance(other, _Untraced)

    def __hash__(self):
        return 0


class Monolithic(Pytree):
    """
    The fields 'names' of a fempy.Coupled solved as one system (see the
    module docstring); 'models': their physics, bound to the other
    fields' values (those outside the block fixed, those inside replaced
    by the current iterate in each evaluation). Made by
    fempy.coupling.CoupledAnalysis.
    """

    _static = ("names", "offsets", "sizes", "vshapes", "reads",
               "_constraints", "_fixed", "_load_reads")
    _is_model = True                    # (fempy.Analysis accepts it)
    material = True
    densities = None
    loads = ()
    physics = None

    def __init__(self, names, models, time=0.0):
        for n, m in zip(names, models):
            if getattr(m, "generalized", False):
                raise ValueError(f"Coupled: {n!r} in generalized plane "
                                 "strain in a monolithic block: not yet "
                                 "(scheme='staggered')")
        self.names = tuple(names)
        self.models = tuple(models)
        self.time = time
        # (the layout from the models' structures and domains: kept, a
        # block is built again every step)
        key = (self.names, tuple(id(m._s) for m in self.models))
        doms = tuple(m.domain for m in self.models)
        hit = _LAYOUT.get(key)
        if hit is not None and all(
                a is m._s and d is m.domain
                for a, d, m in zip(hit[0], hit[1], self.models)):
            self.__dict__.update(hit[2])
            return
        self._layout()
        _LAYOUT[key] = (tuple(m._s for m in self.models), doms,
                        {n: getattr(self, n) for n in self._static})

    def _layout(self):
        d0 = self.models[0].domain
        for m in self.models[1:]:
            if not m.domain._same_measure(d0):
                raise ValueError(
                    f"Monolithic: the models' domains have different "
                    f"measures ({self.names[0]}: {d0._mkind or 'none'}, "
                    f"{m.name}: {m.domain._mkind or 'none'}; thickness, "
                    "axisymmetric: one body)")
        self.vshapes = tuple(tuple(m.vshape) for m in self.models)
        self.sizes = tuple(int(np.prod(v)) for v in self.vshapes)
        self.offsets = tuple(int(o) for o in np.cumsum((0,) + self.sizes)
                             [:-1])
        block = set(self.names)
        self.reads = tuple(tuple(n for n in m.reads
                                 if n.partition(".")[0] in block)
                           for m in self.models)
        self._load_reads = tuple(bool(_load_sources(m) & block)
                                 for m in self.models)
        for m, rd in zip(self.models, self.reads):
            bad = [n for n in rd if n.endswith(".previous")]
            if bad:
                raise ValueError(f"Monolithic: {m!r} reads {bad[0]!r} (a "
                                 "previous iterate: staggered only)")
        k = self.k
        cons, fixed = [], []
        for m, off, kf, vs in zip(self.models, self.offsets, self.sizes,
                                  self.vshapes):
            for c in m.constraints:
                if not isinstance(c, Dirichlet):
                    raise TypeError(f"Monolithic: {type(c).__name__} "
                                    "constraints are not supported in a "
                                    "block (Dirichlet only)")
                cons.append(_stacked(c, off, k, kf, vs))
            f = np.asarray(m.fixed, dtype=np.intp)
            fixed.append(f // kf * k + off + f % kf)
            unused = np.setdiff1d(self.domain.nodes, m.domain.nodes)
            if unused.size:             # (a linear() field: its midsides)
                fixed.append((unused[:, None] * k + off
                              + np.arange(kf)).ravel())
        self._constraints = _Untraced(tuple(cons))
        self._fixed = tuple(int(i) for i in np.concatenate(fixed)) \
            if fixed else ()            # (static: hashable)

    def __repr__(self):
        return f"Monolithic({', '.join(self.names)})"

    def summary(self):
        """The block as text: one system of its fields' models (each as
        Model.summary)."""
        from fempy.model import _wrap
        return _wrap(self._summary())

    def _summary(self):
        lines = [f"block ({', '.join(self.names)}): one system"]
        for m in self.models:
            lines += ["  " + line for line in m._summary()]
        return lines

    # ### Layout
    @property
    def k(self):
        return int(sum(self.sizes))

    @property
    def domain(self):
        """The domain of the stacked unknown: the fields' one of the most
        nodes per element (their linear() ones are on its nodes)."""
        return max((m.domain for m in self.models), key=lambda d: d.nenod)

    @property
    def vshape(self):
        return (self.k,)

    @property
    def name(self):
        return "+".join(self.names)

    @property
    def axisymmetric(self):
        return self.models[0].axisymmetric  # (the measures agree: _layout)

    @property
    def constraints(self):
        return list(self._constraints.value)

    @property
    def fixed(self):
        return np.asarray(self._fixed, dtype=np.intp)

    def split(self, U):
        """The fields of the stacked U, a dict name -> nField (each on its
        model's domain; the last split of a layout kept for the same U
        and domains: a step splits its solution several times)."""
        data = U.data
        doms = tuple(m.domain for m in self.models)
        key = (self.names, self.offsets, self.sizes, self.vshapes)
        hit = _SPLIT.get(key)
        if hit is not None and hit[0] is data and all(
                a is b for a, b in zip(hit[1], doms)):
            return dict(hit[2])
        cols = _splitter(self.domain.nnode, self.k, self.offsets,
                         self.sizes, self.vshapes)(data)
        parts = {nm: nField(d, c) for nm, d, c in zip(self.names, doms,
                                                      cols)}
        if not isinstance(data, jax.core.Tracer):
            _SPLIT[key] = (data, doms, parts)
        return dict(parts)

    def join(self, fields):
        """The stacked unknown of fields (a dict name -> nField)."""
        d = self.domain
        cols = [jnp.asarray(fields[n].data).reshape(d.nnode, s)
                for n, s in zip(self.names, self.sizes)]
        return nField(d, jnp.concatenate(cols, axis=1))

    def _stack(self, vectors):
        """Per field vectors (arrays (nnode, *vshape) or None) stacked to
        (nnode, k)."""
        n = self.domain.nnode
        return jnp.concatenate([
            jnp.zeros((n, s)) if v is None else
            jnp.asarray(v).reshape(n, s)
            for v, s in zip(vectors, self.sizes)], axis=1)

    def zero(self):
        return nField(self.domain, jnp.zeros((self.k,)))

    # ### The fields' models at the current iterate
    def _bound(self, U, state):
        """The models with the block's fields from U: values, gradients,
        strains (differentiated: coupling blocks); state entries of other
        fields of the block from their state update at U (not)."""
        parts = self.split(U)
        first = []
        for m, rd in zip(self.models, self.reads):
            kw = {}                     # (on m's domain: the models are
            for n in rd:                # rebuilt apart in compiled code)
                b, _, sub = n.partition(".")
                if sub in ("", "grad", "strain"):
                    f = parts[b]        # (another interpolation: its own)
                    kw[b] = nField(m.domain, f.data) if type(
                        f.domain.etype) is type(m.domain.etype) else f
                else:                   # (as bound; set below)
                    kw[n] = m.inputs[n]
            first.append(m.with_fields(**kw) if kw else m)
        out = []
        for i, (m, rd) in enumerate(zip(first, self.reads)):
            kw = {}
            for n in rd:
                b, _, sub = n.partition(".")
                if sub not in ("", "grad", "strain"):
                    j = self.names.index(b)
                    mj = first[j]       # (its update at the point: exact)
                    kw[n] = _StateSource(mj, state[j],
                                         nField(mj.domain, parts[b].data),
                                         sub)
            out.append(m.with_fields(**kw) if kw else m)
        own = [nField(m.domain, parts[n].data)
               for m, n in zip(out, self.names)]
        return out, dict(zip(self.names, own))

    # ### The Model interface of fempy.Analysis
    def initial_state(self, values=None):
        # values: field name -> {entry: value} (CoupledAnalysis)
        values = values or {}
        return tuple(m.initial_state(values.get(n))
                     for m, n in zip(self.models, self.names))

    def _missing(self):
        return [n for m in self.models for n in m._missing()]

    @property
    def _storing(self):
        return (any(any(m._storing) for m in self.models),)

    @property
    def _varying_matrices(self):
        return any(m._varying_matrices for m in self.models)

    @property
    def _varying_loads(self):
        return any(m._varying_loads for m in self.models)

    @property
    def result_names(self):
        return ()

    def state_names(self):
        return set()

    def _set_time(self, t):
        for m in self.models:
            m._set_time(t)

    def _check(self, U):
        for m, (n, u) in zip(self.models, self.split(U).items()):
            m._check(u)

    def at_time(self, t):
        return self.replace(models=tuple(m.at_time(t) for m in self.models),
                            time=float(t))

    def at_dt(self, dt):
        return self.replace(models=tuple(m.at_dt(dt) for m in self.models))

    def _scaled_system(self, U, state, F):
        ms, parts = self._bound(U, state)
        fp = self.split(F) if isinstance(F, nField) else \
            self.split(nField(self.domain, F))
        r, a, blocks = [], [], []
        for i, (m, n) in enumerate(zip(ms, self.names)):
            f = fp[n]
            if self._load_reads[i]:     # (loads of the block's fields:
                f = m.external(self.time, m.load_vectors())  # this iterate)
            ri, Ki, ai = m._scaled_system(parts[n], state[i], f)
            r.append(ri.data)
            a.append(ai)
            blocks.append((self.offsets[i], self.offsets[i], Ki))
            for j, nj in enumerate(self.names):
                if j != i:              # (also through a state's inputs)
                    blocks.append((self.offsets[i], self.offsets[j],
                                   m._cross_tangent(parts[n], state[i], nj,
                                                    self.time)))
        K = _scatter_blocks(blocks, self.domain, self.k)
        return U._new(self._stack(r)), K, self._stack(a)

    def system(self, U, state, F):
        return self._scaled_system(U, state, F)[:2]

    def storage(self, U, state):
        if not self._storing[0]:
            return None
        ms, parts = self._bound(U, state)
        vecs, blocks = [], []
        for i, (m, n) in enumerate(zip(ms, self.names)):
            out = m.storage(parts[n], state[i]) if any(m._storing) else None
            if out is None:
                vecs.append(None)
                continue
            vecs.append(out[0])
            blocks.append((self.offsets[i], self.offsets[i], out[1]))
            for j, nj in enumerate(self.names):
                if j != i:
                    blocks.append((self.offsets[i], self.offsets[j],
                                   m._cross_content(parts[n], state[i], nj)))
        return self._stack(vecs), _scatter_blocks(blocks, self.domain,
                                                  self.k)

    def mass(self):
        # a block is quasi-static (BDF, Static: inertia ignored; Newmark
        # refused by coupling._block_integrator): a density only weighs
        # (Gravity, Acceleration)
        return None

    def damping(self, state=None, mass=None):
        blocks = []
        for i, m in enumerate(self.models):
            st = None if state is None else state[i]
            C = m.damping(st)
            if C is not None:
                blocks.append((self.offsets[i], self.offsets[i], C))
        if not blocks:
            return None
        return _scatter_blocks(blocks, self.domain, self.k)

    def load_vectors(self):
        return tuple(m.load_vectors() for m in self.models)

    def external(self, t=0.0, vectors=None):
        vectors = self.load_vectors() if vectors is None else vectors
        return nField(self.domain, self._stack(
            [m.external(t, v).data for m, v in zip(self.models, vectors)]))

    def update(self, U, state):
        ms, parts = self._bound(U, state)
        return tuple(m.update(parts[n], st)
                     for m, n, st in zip(ms, self.names, state))

    def fields(self, U, state):
        """The fields' models bound at U (results), a dict name ->
        (model, nField)."""
        ms, parts = self._bound(U, state)
        return {n: (m, parts[n]) for m, n in zip(ms, self.names)}


class FieldView:
    """One field of a monolithic block's analysis, as the per-field
    analyses of fempy.coupling.CoupledAnalysis: u, v, model, field(name)
    (the models bound at the block's solution once per step)."""

    def __init__(self, block, name):
        self.block, self.name = block, name
        self.i = block.model.names.index(name)

    @property
    def u(self):
        return self.block.model.split(self.block.u)[self.name]

    @property
    def v(self):
        return self.block.model.split(self.block.v)[self.name]

    @property
    def model(self):
        """The field's model (as bound for the step: names of results and
        state entries)."""
        return self.block.model.models[self.i]

    @property
    def _states(self):
        return self.block._states[self.i]

    def _bound(self):
        """(model, u) of the field bound at the block's solution (cached
        while the solution stays)."""
        b = self.block
        states, mm = b._last
        key = (id(b.u), id(states), id(mm))
        hit = getattr(b, "_fields", None)
        if hit is None or hit[0] != key:
            hit = b._fields = (key, mm.fields(b.u, states), b.u, states,
                               mm)
        return hit[1][self.name]

    def field(self, name):
        if name in ("u", "v"):
            return getattr(self, name)
        m0 = self.model
        if name not in ("reaction",) + tuple(m0.result_names):
            return m0.state_field(name, self.block._states[self.i], self.u)
        # (compiled per model structure as Analysis.field: eager, the laws
        # would be traced op by op, and the reaction would assemble the
        # tangent too)
        from fempy.analysis import _field, _reaction, _result
        states, mm = self.block._last
        m, u = self._bound()
        st = states[self.i]
        if name == "reaction":
            f = m.external(self.block.t, m.load_vectors()) \
                if mm._load_reads[self.i] else \
                mm.split(self.block.external())[self.name]
            return _result(m, "reaction", _reaction, u, st, f)
        return _result(m, name, _field(name), u, st, self.v)
