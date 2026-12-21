"""
Apparent tensors of cells of one structure as one batch (apparent of a
list, fempy.homogenization._apparent_batch, step 2 of batched SVE
ensembles): random voxel cells under each condition give the tensors of
the cells in turn, also under stress control; derivatives with respect
to a material parameter, forward and reverse; what does not batch (a
law whose tangent is not constant, other structures, a given u,
batch=False) is solved in turn.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import Mechanics, eField
from fempy import materials as M
from fempy.constraints import Macro, Periodic
from fempy.homogenization import _apparent_batch, apparent
from fempy.solvers import _have_pardiso
from fempy.tests.test_stack import CONDITIONS, D6, cells, corner


def loop(cs, **kw):
    return apparent(cs, batch=False, **kw)


def close(a, b):
    """a = b to round-off: rtol 1e-12, atol 1e-12 of the largest
    component (the smallest components, ~1e-5 of it, are round-off on a
    GPU, where even two equal runs differ: ~4e-11 relative to them)."""
    b = np.asarray(b)
    np.testing.assert_allclose(a, b, rtol=1e-12,
                               atol=1e-12 * np.abs(b).max())


@pytest.mark.parametrize("bc", CONDITIONS)
def test_batch_equals_loop(bc):
    cs = cells(bc, 5)
    assert _apparent_batch(cs, 0.0, {}) is not None
    C = apparent(cs)
    assert C.shape == (5, 2, 2, 2, 2)
    np.testing.assert_allclose(C, loop(cs), rtol=1e-12, atol=1e-13)


def test_stress_control():
    """Cells under stress control (switched to strain control for the
    tensor, then restored, as for one cell)."""
    cs = cells("minimal", 3)
    for c in cs:
        E = c.constraints[0].macro
        E.grad, E.flux = np.full((2, 2), np.nan), np.zeros((2, 2))
        E.__init__(stress=np.zeros((2, 2)))
    C = apparent(cs)
    np.testing.assert_allclose(C, loop(cs), rtol=1e-12, atol=1e-13)
    E = cs[0].constraints[0].macro
    assert not E._fixed.any()               # (restored)


@pytest.mark.parametrize("bc", ["periodic", "generalized"])
def test_derivatives(bc):
    def f(E_inc, batch):
        C = apparent(cells(bc, 3, E_inc=E_inc), batch=batch)
        return jnp.sum(C.mean(0) ** 2) + jnp.sum(C.std(0))
    g = jax.grad(f)(10.0, True)
    np.testing.assert_allclose(g, jax.grad(f)(10.0, False), rtol=1e-11)
    t = jax.jvp(lambda E: f(E, True), (10.0,), (1.0,))[1]
    np.testing.assert_allclose(t, g, rtol=1e-11)


def plastic_cells(n=3):
    """Cells of a law whose tangent depends on the state."""
    rng = np.random.default_rng(1)
    out = []
    for _ in range(n):
        mask = rng.random(len(D6.conec)) < 0.4
        C = M.isotropic(eField(D6, jnp.where(mask, 10.0, 1.0)), 0.3)
        H = Macro(strain=np.zeros((2, 2)))
        m = Mechanics(D6, M.Plastic(C, M.Mises(1e3)), fixed=corner(D6))
        out.append(m.with_constraints([Periodic("left", "right", macro=H),
                                       Periodic("bottom", "top",
                                                macro=H)]))
    return out


def test_in_turn():
    cs = plastic_cells()
    assert _apparent_batch(cs, 0.0, {}) is None
    close(apparent(cs), loop(cs))
    mixed = cells("periodic", 2) + cells("affine", 2)
    assert _apparent_batch(mixed, 0.0, {}) is None
    close(apparent(mixed), loop(mixed))
    cs = cells("affine", 2)
    u = cs[0].zero()
    close(apparent(cs, u=u), loop(cs))
    np.testing.assert_allclose(apparent(cs, batch=False), loop(cs))


@pytest.mark.skipif(not _have_pardiso(), reason="PARDISO not available")
@pytest.mark.parametrize("bc", ["periodic", "generalized"])
def test_one_factorization_per_cell(bc):
    """PARDISO: each cell of a batch factorized once, by a solver of its
    own (its factorization kept for the tangent solves of derivatives:
    forward mode adds none). A symmetric factorization with perturbed
    pivots is redone as LU (a fallback): MKL's pivoting depends on the
    CPU, so the fallbacks are not counted. The shared solvers are counted
    also when no host holds them: a host made by the call takes the
    shared one, with the factorizations of earlier tests."""
    from fempy import solvers as S
    S.free_shared()
    cs = cells(bc, 4)

    def solvers():              # (the solvers of all: kept over calls;
        # the shared ones also when no host holds them now)
        return {id(f): f for f in list(S._SHARED.values()) + [
            g for h in S._HOSTS
            for g in [h.f] + list(h.__dict__.get("_pool", []))]}.values()

    def count():
        return sum(getattr(f, "factorizations", 0)
                   - getattr(f, "fallbacks", 0) for f in solvers())

    def fallbacks():
        return sum(getattr(f, "fallbacks", 0) for f in solvers())
    n, nf = count(), fallbacks()
    apparent(cs, solver="pardiso")
    assert count() - n == 4, f"fallbacks: {fallbacks() - nf}"
    apparent(cells(bc, 4), solver="pardiso")
    assert count() - n == 4, f"fallbacks: {fallbacks() - nf}"   # (kept)
    jax.jvp(lambda E: apparent(cells(bc, 4, E_inc=E), solver="pardiso"),
            (12.0,), (1.0,))
    assert count() - n == 8, f"fallbacks: {fallbacks() - nf}"   # (new values)
    S.free_shared()


def _in_turn(monkeypatch):
    """apparent in turn inside self_consistent (the reference)."""
    from fempy import homogenization as H
    orig = H.apparent
    monkeypatch.setattr(H, "apparent",
                        lambda c, *a, **k: orig(c, *a, **{**k,
                                                          "batch": False}))


def _counting(monkeypatch):
    from fempy import homogenization as H
    calls = []
    orig = H._apparent_batch

    def counted(*a, **k):
        out = orig(*a, **k)
        calls.append(out is not None)
        return out
    monkeypatch.setattr(H, "_apparent_batch", counted)
    return calls


def test_self_consistent(monkeypatch):
    """The cells of each iteration as one batch: the fixed point and
    its derivatives as in turn."""
    from fempy.homogenization import self_consistent

    def f(E_inc):
        C, Cs = self_consistent(cells("generalized", 3, E_inc=E_inc))
        return C, Cs
    with monkeypatch.context() as mp:
        calls = _counting(mp)
        (C, Cs), (dC, dCs) = jax.jvp(f, (10.0,), (1.0,))
        assert calls and all(calls)
    with monkeypatch.context() as mp:
        _in_turn(mp)
        (C0, Cs0), (dC0, dCs0) = jax.jvp(f, (10.0,), (1.0,))
    for a, b in ((C, C0), (Cs, Cs0), (dC, dC0), (dCs, dCs0)):
        np.testing.assert_allclose(a, b, rtol=1e-11, atol=1e-13)
