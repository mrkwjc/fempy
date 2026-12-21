"""
Cells of one structure as one batch (fempy._stack, batched apparent
tensors of SVE ensembles, step 1): random voxel cells on one mesh under
each condition stack with only their differing leaves batched, the
members give back each cell's values, the stacked model evaluates under
jax.vmap as each cell; other conditions, other meshes and other Dirichlet
dofs do not stack; traced parameters stack.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import Mechanics, dofs, eField, nField, shapes
from fempy import materials as M
from fempy._stack import stack, structure_key, values
from fempy.constraints import (Affine, Dirichlet, Generalized, Macro,
                               Minimal, Periodic)

CONDITIONS = ["periodic", "affine", "minimal", "generalized"]
D6 = shapes.rectangle(1.0, 1.0, 6, 6)


def corner(d):
    c = np.flatnonzero(np.all(np.asarray(d.coors) == 0, axis=1))
    return dofs(nField(d, [0.0, 0.0]), c)


def cell(d, mask, bc, E_inc=10.0):
    """A random voxel cell (inclusions where mask) under condition bc."""
    E = eField(d, jnp.where(mask, E_inc, 1.0))
    law = M.Elastic(M.isotropic(E, 0.3))
    H = Macro(strain=np.zeros((2, 2)))
    if bc == "periodic":
        return Mechanics(d, law, fixed=corner(d)).with_constraints(
            [Periodic("left", "right", macro=H),
             Periodic("bottom", "top", macro=H)])
    m = Mechanics(d, law)
    if bc == "affine":
        return m.with_constraints([Affine(d.boundary, H)])
    if bc == "minimal":
        return m.with_constraints([Minimal(d.boundary, H)])
    return m.with_constraints([Generalized(d.boundary, H, C=m, ell=0.05)])


def cells(bc, n=4, d=D6, seed=0, E_inc=10.0):
    rng = np.random.default_rng(seed)
    return [cell(d, rng.random(len(d.conec)) < 0.4, bc, E_inc)
            for _ in range(n)]


def same(a, b):
    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and np.array_equal(a, b, equal_nan=True)


@pytest.mark.parametrize("bc", CONDITIONS)
def test_stack_members_and_vmap(bc):
    cs = cells(bc)
    st = stack(cs)
    assert st is not None and st.n == len(cs)
    # only what differs is batched: the moduli (and the springs of
    # Generalized, from them); the mesh, the controls once
    batched = [x for x, a in zip(st.leaves, st.axes) if a == 0]
    assert 2 <= len(batched) <= 3
    assert all(x.shape[0] == st.n for x in batched)
    for i, c in enumerate(cs):
        ref = jax.tree_util.tree_leaves(values(c))
        assert all(same(a, b) for a, b in zip(st.member(i), ref))

    def K(leaves):
        m = st.unflatten(leaves)[0]
        return m.system(m.zero(), m.initial_state(), m.external())[1].data
    Kb = jax.vmap(K, in_axes=(st.axes,))(st.leaves)
    for i, c in enumerate(cs):
        Ki = c.system(c.zero(), c.initial_state(), c.external())[1].data
        # (entries that cancel to rounding: absolute, on the scale of K)
        np.testing.assert_allclose(Kb[i], Ki, rtol=1e-13,
                                   atol=1e-13 * np.abs(Ki).max())


def test_other_structures_do_not_stack():
    p = cells("periodic", 2)
    assert stack(p + cells("affine", 2)) is None
    assert stack(p + cells("periodic", 2, shapes.rectangle(1, 1, 8, 8))) \
        is None
    # an equal mesh built again: its topology is another object (one
    # batch needs one mesh: the cells built on one domain)
    assert stack(p + cells("periodic", 2, shapes.rectangle(1, 1, 6, 6))) \
        is None
    # other Dirichlet dofs; the same dofs with other values stack
    m = Mechanics(D6, M.Elastic(M.isotropic(1.0, 0.3)))

    def fixed(nodes, value):
        return m.with_constraints([Dirichlet(nodes, value=value)])
    assert stack([fixed("left", 0.0), fixed("right", 0.0)]) is None
    st = stack([fixed("left", 0.0), fixed("left", 0.1)])
    assert st is not None and sum(a == 0 for a in st.axes) == 1
    assert structure_key(fixed("left", 0.0)) == \
        structure_key(fixed("left", 0.1))


def test_solved_cells_stack():
    """The tie forces of a solve (Tie.lam) are results, not structure:
    cells solved before stack with others."""
    cs = cells("periodic", 3)
    for c in cs[:2]:
        c.solve(c.zero(), c.initial_state())
    assert cs[0].constraints[0].lam is not None
    assert cs[2].constraints[0].lam is None
    st = stack(cs)
    assert st is not None and st.n == 3


def test_controls_batched():
    cs = cells("periodic", 3)
    for i, c in enumerate(cs):
        (H,) = {id(x.macro): x.macro for x in c.constraints}.values()
        H.grad = np.array([[0.01 * i, 0.0], [0.0, 0.0]])
    st = stack(cs)
    assert sum(a == 0 for a in st.axes) == 3
    _, vals, _, _ = st.unflatten(st.member(2))
    np.testing.assert_allclose(vals[0][0], [[0.02, 0.0], [0.0, 0.0]])


def test_traced_parameters():
    """Under jax.jvp (Application.jacobian) the moduli are traced: they
    stack, their tangents through the batch."""
    def f(E):
        st = stack(cells("affine", 3, E_inc=E))
        k = next(k for k, (x, a) in enumerate(zip(st.leaves, st.axes))
                 if a == 0 and x.ndim == 6)         # (a moduli C)
        return st.leaves[k].sum(axis=tuple(range(1, 6)))
    v, t = jax.jvp(f, (10.0,), (1.0,))
    assert v.shape == t.shape == (3,)
    h = 1e-6
    np.testing.assert_allclose(t, (f(10.0 + h) - f(10.0 - h)) / (2 * h),
                               rtol=1e-6)
