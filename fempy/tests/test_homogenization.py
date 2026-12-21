"""
Apparent tensors of cells (fempy.homogenization.apparent, D10 step 3a):
against solves of unit strains under each condition, a homogeneous cell,
the ordering of the conditions, lists of cells, a stress-controlled
Macro, derivatives with respect to material parameters and ell, a scalar
field (a periodic laminate: the arithmetic and harmonic means).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import Heat, Mechanics, shapes, tensor as T
from fempy import materials as M
from fempy.constraints import (Affine, Generalized, Lagrange, Macro,
                               Minimal, Periodic)
from fempy.homogenization import apparent
from fempy.solvers import _have_cudss, dofs

cudss = pytest.mark.skipif(not _have_cudss(),
                           reason="cuDSS (nvmath-python, GPU) not available")

FRAC = 0.4                              # (rows of 5: two below)
CONDITIONS = ["affine", "periodic", "lagrange", "minimal", "generalized"]


def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def laminate(n=5):
    """[0, 2] x [0, 1], phase 'one' below y = FRAC."""
    d = shapes.rectangle(2, 1, 2 * n, n)
    yc = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)[:, 1]
    return d.with_groups(egroups={"one": np.flatnonzero(yc < FRAC),
                                  "two": np.flatnonzero(yc >= FRAC)})


D = laminate()
X = np.asarray(D.coors)
CORNER = np.flatnonzero(np.all(X == 0, axis=1))
TOP_LEFT = np.flatnonzero(np.all(X == [0, 1], axis=1))


def mechanics(E2=10.0, nu2=0.2, fixed=()):
    return Mechanics(D, {"one": M.Elastic(M.isotropic(1.0, 0.3)),
                         "two": M.Elastic(M.isotropic(E2, nu2))},
                     fixed=fixed)


def mean_strain(u):
    b = u.domain.boundary
    return T.sym(T.outer(u.onboundary, b.normal)).integrate() / 2.0


def cell(bc, E, E2=10.0, nu2=0.2, ell=0.3):
    """A laminate cell (a Model) under the condition bc driving E."""
    u0 = mechanics().zero()
    if bc == "periodic":
        m = mechanics(E2, nu2, fixed=dofs(u0, CORNER))
        return m.with_constraints([Periodic("left", "right", macro=E),
                                   Periodic("bottom", "top", macro=E)])
    if bc == "lagrange":                    # the average, anchors by hand
        fixed = np.r_[dofs(u0, CORNER), dofs(u0, TOP_LEFT, comps=[0])]
        m = mechanics(E2, nu2, fixed=fixed)
        return m.with_constraints([Lagrange(mean_strain, macro=E)])
    m = mechanics(E2, nu2)
    if bc == "affine":
        return m.with_constraints([Affine(D.boundary, E)])
    if bc == "minimal":
        return m.with_constraints([Minimal(D.boundary, E)])
    return m.with_constraints([Generalized(D.boundary, E, C=m, ell=ell)])


def zero_strain():
    return Macro(strain=np.zeros((2, 2)))


def unit(k, m):
    e = np.zeros((2, 2))
    e[k, m] += 0.5
    e[m, k] += 0.5
    return e


@pytest.mark.parametrize("bc", CONDITIONS)
def test_against_unit_strains(bc):
    """C[..., k, l] the stress of the symmetric unit strain kl (solves
    of the cell with a Macro under strain control); minor and major
    symmetric; the Macro left as it was."""
    E = zero_strain()
    C = np.asarray(apparent(cell(bc, E)))
    assert C.shape == (2, 2, 2, 2)
    assert np.allclose(E.grad, 0.0) and E._fixed.all() and E._z is None
    for k, m in ((0, 0), (1, 1), (0, 1)):
        Ek = Macro(strain=unit(k, m))
        c = cell(bc, Ek)
        c.solve(c.zero(), c.initial_state())
        assert np.allclose(C[..., k, m], Ek.stress, rtol=1e-11,
                           atol=1e-12)
    assert np.allclose(C, C.transpose(0, 1, 3, 2), atol=1e-13)
    assert np.allclose(C, C.transpose(1, 0, 2, 3), atol=1e-13)
    assert np.allclose(C, C.transpose(2, 3, 0, 1), atol=1e-12)


@pytest.mark.parametrize("bc", CONDITIONS)
def test_homogeneous_cell(bc):
    """The material's C under every condition (the patch test)."""
    C = apparent(cell(bc, zero_strain(), E2=1.0, nu2=0.3))
    assert np.allclose(C, T.isotropic(*lame(1.0, 0.3), 2), atol=1e-12)


def test_ordering_and_lists():
    """minimal <= generalized (softer with ell) <= affine as quadratic
    forms; a list of cells gives the tensors stacked."""
    cells = [cell("minimal", zero_strain())] + \
        [cell("generalized", zero_strain(), ell=ell) for ell in (3.0, 0.3)] + \
        [cell("affine", zero_strain())]
    Cs = np.asarray(apparent(cells))
    assert Cs.shape == (4, 2, 2, 2, 2)
    assert np.allclose(Cs[1], apparent(cells[1]), atol=1e-14)
    e = np.random.default_rng(0).normal(size=(20, 2, 2))
    e = e + e.transpose(0, 2, 1)
    w = np.einsum("pij,cijkl,pkl->cp", e, Cs, e)
    assert np.all(np.diff(w, axis=0) > 0)
    with pytest.raises(ValueError, match="no cells"):
        apparent([])


def test_stress_controlled_macro():
    """A Macro under stress (or mixed) control: the same tensor, its
    controls and attributes restored."""
    nan = np.nan
    E0 = zero_strain()
    C0 = apparent(cell("generalized", E0))
    s = np.array([[0.01, 0.002], [0.002, nan]])
    E = Macro(strain=[[nan, nan], [nan, 0.0]], stress=s)
    fixed = E._fixed.copy()
    C = apparent(cell("generalized", E))
    assert np.allclose(C, C0, atol=1e-13)
    assert np.array_equal(E._fixed, fixed) and E._z is None
    assert np.array_equal(E.stress, s, equal_nan=True)


@pytest.mark.parametrize("bc", ["generalized", "periodic", "minimal"])
def test_derivatives(bc):
    """dC/dE2 and dC/dnu2 (material parameters of the cell's Model):
    forward = reverse = central differences (to ~1e-7: Minimal's LU
    under PARDISO, its pivots perturbed at ~1e-13, over h); for
    generalized also dC/dell."""
    def f(E2, nu2, ell=0.3):
        return apparent(cell(bc, zero_strain(), E2, nu2, ell))
    dF = jax.jacfwd(f, (0, 1))(10.0, 0.2)
    dR = jax.jacrev(f, (0, 1))(10.0, 0.2)
    h = 1e-5
    fd = ((f(10.0 + h, 0.2) - f(10.0 - h, 0.2)) / (2 * h),
          (f(10.0, 0.2 + h) - f(10.0, 0.2 - h)) / (2 * h))
    for a, b, c in zip(dF, dR, fd):
        assert np.allclose(a, b, atol=1e-11)
        assert np.allclose(a, c, rtol=1e-6, atol=1e-7)
    assert float(jnp.abs(dF[0]).max()) > 1e-3
    if bc == "generalized":
        dl = jax.jacfwd(f, 2)(10.0, 0.2, 0.3)
        fdl = (f(10.0, 0.2, 0.3 + h) - f(10.0, 0.2, 0.3 - h)) / (2 * h)
        assert np.allclose(dl, fdl, rtol=1e-6, atol=1e-8)
        assert float(dl[0, 0, 0, 0]) < 0                 # softer with ell


@cudss
@pytest.mark.parametrize("bc", CONDITIONS)
def test_cudss(bc):
    """C and dC/dE2 with cuDSS on the GPU as with the default solver,
    under every condition (Minimal's singular K bordered by its
    constraints: LDL^T with pivoting)."""
    def f(E2, solver="auto"):
        return apparent(cell(bc, zero_strain(), E2), solver=solver)
    C = f(10.0)
    assert np.allclose(f(10.0, "cudss"), C, rtol=1e-10, atol=1e-11)
    dC = jax.jacfwd(f)(10.0)
    assert np.allclose(jax.jacfwd(lambda e: f(e, "cudss"))(10.0), dC,
                       rtol=1e-8, atol=1e-10)


@pytest.mark.parametrize("bc", ["periodic", "generalized"])
def test_scalar_laminate(bc):
    """Conduction (Macro of the temperature gradient, sym=False): a
    periodic laminate gives k_xx the arithmetic mean, k_yy the harmonic
    one (exact); generalized conditions between minimal and affine; a
    homogeneous anisotropic cell its conductivity."""
    k1, k2 = 1.0, 5.0

    def heat(a1, a2, fixed=()):
        return Heat(D, {"one": M.Fourier(a1), "two": M.Fourier(a2)},
                    fixed=fixed)

    def make(a1, a2):
        E = Macro(grad=np.zeros(2), sym=False)
        if bc == "periodic":
            h = heat(a1, a2)
            m = heat(a1, a2, fixed=dofs(h.zero(), CORNER))
            return m.with_constraints([Periodic("left", "right", macro=E),
                                       Periodic("bottom", "top",
                                                macro=E)])
        m = heat(a1, a2)
        return m.with_constraints([Generalized(D.boundary, E, C=m,
                                               ell=0.3)])
    K = np.asarray(apparent(make(k1, k2)))
    assert K.shape == (2, 2)
    mean = FRAC * k1 + (1 - FRAC) * k2
    harm = 1 / (FRAC / k1 + (1 - FRAC) / k2)
    if bc == "periodic":
        assert np.allclose(K, np.diag([mean, harm]), atol=1e-12)
    else:
        assert harm < K[1, 1] < mean and K[0, 0] <= mean + 1e-12
        assert np.allclose(K, K.T, atol=1e-13)
    a = np.array([[2.0, 0.5], [0.5, 1.0]])
    assert np.allclose(apparent(make(a, a)), a, atol=1e-12)


def test_errors():
    m = mechanics()
    with pytest.raises(ValueError, match="one Macro"):
        apparent(m)
    E1, E2 = zero_strain(), zero_strain()
    with pytest.raises(ValueError, match="found 2"):
        apparent(m.with_constraints([Affine(D.boundary, E1),
                                     Minimal(D.boundary, E2)]))
    with pytest.raises(TypeError, match="a Model"):
        apparent(object())


def test_model_solve_return_macro():
    """Model.solve(..., return_macro=True): (u, {Macro: (grad, flux)})."""
    E = Macro(strain=unit(0, 0))
    c = cell("affine", E)
    u, out = c.solve(c.zero(), c.initial_state(), return_macro=True)
    assert np.allclose(out[E][1], E.stress)
    u1 = c.solve(c.zero(), c.initial_state())
    assert np.allclose(u.data, u1.data)
