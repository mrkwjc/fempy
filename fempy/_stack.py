"""
Cells of one structure as one batch (batched apparent tensors of SVE
ensembles: voxel cells, one mesh with random material fields, meshes
moved by their coordinates). A batch keeps what newton traces for each
cell (newton's arguments): the model (Model.solve's args), the
controlled values of its Macros, the Dirichlet values and the params of
its MacroEnergy terms; the leaves that differ between the cells get a
leading axis (jax.vmap's in_axes 0), equal ones are kept once (None).
Everything else (the treedef, the dofs, ties, constraints, Macro
structure, fixed dofs) is the structure: the same in all cells, taken
from the first one.

    st = stack(cells)          # None: the structures differ
    st.n, st.leaves, st.axes   # vmap over st.leaves with st.axes
    cell, vals, dvals, pv = st.unflatten(leaves)
"""

import jax
import jax.numpy as jnp
import numpy as np

from fempy.pytree import value_key


def _parts(cell):
    """(constraints expanded, Macros, Dirichlets, MacroEnergy terms) of
    a cell."""
    from fempy.constraints import Dirichlet, MacroEnergy, _expand, \
        _find_macros
    cons = _expand(cell.constraints)
    return (cons, _find_macros(cons),
            [c for c in cons if isinstance(c, Dirichlet)],
            [c for c in cons if isinstance(c, MacroEnergy)])


def _zero(cell):
    from fempy.fields import nField
    return nField(cell.domain, jnp.zeros(cell.vshape))


def values(cell):
    """What newton traces of a cell: (cell, the controls (grad, flux) of
    its Macros, the Dirichlet values, the MacroEnergy params)."""
    _, found, dirs, ens = _parts(cell)
    u = _zero(cell)
    return (cell, [(m._given_of("grad"), m._given_of("flux"))
                   for m in found],
            [c.resolve(u)[2] for c in dirs], [e.params for e in ens])


def _aval(x):
    return (tuple(np.shape(x)), jnp.result_type(x).str)


def structure_key(cell):
    """A hashable key of a cell's structure: equal for cells that one
    batch can hold (the treedef and the shapes of what newton traces,
    the fixed dofs, loads and dampers, the constraints by value without
    their values, the Macros by their structure and place)."""
    from fempy.constraints import (Dirichlet, Global, Lagrange, Macro,
                                   MacroEnergy, Tie, _macro_key)
    cons, found, _, _ = _parts(cell)
    leaves, tdef = jax.tree_util.tree_flatten(values(cell))
    place = {id(m): i for i, m in enumerate(found)}

    def at(m):
        return None if m is None else place.get(id(m), _Other(m))
    u = _zero(cell)
    keys = []
    for c in cons:
        if isinstance(c, Dirichlet):
            k = ("Dirichlet", value_key(c.resolve(u)[1]))
        elif isinstance(c, (Lagrange, MacroEnergy, Global)):
            k = (type(c).__name__, c._key(), at(getattr(c, "macro", None)))
        elif isinstance(c, Tie):
            k = (type(c).__name__, value_key(
                {a: v for a, v in vars(c).items()
                 if a not in ("macro", "_lam", "_live")}),  # (results)
                at(c.macro))
        elif isinstance(c, Macro):
            k = ("Macro", at(c))
        else:                               # (unknown: by identity)
            k = ("other", _Other(c))
        keys.append(k)
    s = cell._s
    return (tdef, tuple(_aval(x) for x in leaves), tuple(keys),
            tuple((_macro_key(m), value_key(m.volume)) for m in found),
            value_key((s.fixed, s.loads, s.dampers, s.amplitudes,
                       s.accels, s.bload)))


class _Other:
    """An object in a structure key, compared by identity."""

    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __hash__(self):
        return id(self.obj)

    def __eq__(self, other):
        return isinstance(other, _Other) and self.obj is other.obj


def _same(xs):
    """All the leaves xs are equal (concrete: by value, NaNs equal;
    traced: the same object)."""
    x0 = xs[0]
    if any(isinstance(x, jax.core.Tracer) for x in xs):
        return all(x is x0 for x in xs)
    a0 = np.asarray(x0)
    nan = a0.dtype.kind in "fc"
    return all(x is x0 or np.array_equal(a0, np.asarray(x), equal_nan=nan)
               for x in xs[1:])


class Stack:
    """Cells of one structure as one batch (see the module docstring)."""

    def __init__(self, cells, treedef, leaves, axes):
        self.cells = list(cells)
        self.n = len(self.cells)
        self.treedef = treedef
        self.leaves = leaves
        self.axes = axes

    def __repr__(self):
        nb = sum(a is not None for a in self.axes)
        return (f"Stack({self.n} cells, {nb} of {len(self.axes)} leaves "
                "batched)")

    @property
    def template(self):
        """The first cell: the structure of all."""
        return self.cells[0]

    def unflatten(self, leaves):
        """(cell, vals, dvals, pv) of leaves (one member's, or batched
        inside jax.vmap with in_axes=self.axes)."""
        return jax.tree_util.tree_unflatten(self.treedef, list(leaves))

    def member(self, i):
        """The leaves of cell i (the batched ones indexed)."""
        return [x if a is None else x[i]
                for x, a in zip(self.leaves, self.axes)]


def stack(cells):
    """The cells (Models with their conditions) as a Stack if they have
    one structure (structure_key), else None."""
    cells = list(cells)
    if not cells:
        raise ValueError("stack: no cells")
    key = structure_key(cells[0])
    if any(structure_key(c) != key for c in cells[1:]):
        return None
    flat = [jax.tree_util.tree_flatten(values(c)) for c in cells]
    treedef = flat[0][1]
    leaves, axes = [], []
    for xs in zip(*(f[0] for f in flat)):
        if _same(xs):
            leaves.append(xs[0])
            axes.append(None)
        else:
            leaves.append(jnp.stack([jnp.asarray(x) for x in xs]))
            axes.append(0)
    return Stack(cells, treedef, leaves, axes)
