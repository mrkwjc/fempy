"""
MacroEnergy: an energy U(u, H) coupled to the macro gradient of a cell,
in newton's residual, tangent and bordered system (D10 step 1). The
cell: a plane strain laminate on the unit square, the minimal kinematic
average (Lagrange) or periodic ties, with springs holding the boundary
to H (x - x_c).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import shapes, tensor as T
from fempy.assembly import average_stress, energy, residual, tangent
from fempy.constraints import Lagrange, Macro, MacroEnergy, Periodic
from fempy.fields import nField
from fempy.solvers import _have_cudss, dofs, newton

pardiso = pytest.mark.skipif(
    __import__("importlib").util.find_spec("pypardiso") is None,
    reason="pypardiso (MKL) not available")
amg = pytest.mark.skipif(
    __import__("importlib").util.find_spec("pyamg") is None,
    reason="pyamg not available")
cudss = pytest.mark.skipif(not _have_cudss(),
                           reason="cuDSS (nvmath-python, GPU) not available")
SOLVERS = ["scipy", pytest.param("pardiso", marks=pardiso),
           pytest.param("cudss", marks=cudss),
           pytest.param("amg", marks=amg), "cg",
           pytest.param("cg-amg", marks=amg)]
nan = np.nan
EPS = np.array([[0.01, 0.003], [0.003, -0.002]])
I2 = np.eye(2)


def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


L1, M1 = lame(1.0, 0.3)


def system_of(d, E2=10.0, nu2=0.2, frac=0.4):
    """A laminate, phase 2 (E2, nu2) for y >= frac; system(u, E2)."""
    def psi(u, gu, x, E2):
        L2, M2 = lame(E2, nu2)
        one = x[1] < frac
        lam, mu = jnp.where(one, L1, L2), jnp.where(one, M1, M2)
        e = T.sym(gu)
        return 0.5 * lam * T.tr(e) ** 2 + mu * T.ddot(e, e)
    kern = energy(psi)

    def system(u, E2=E2):
        return residual(d, kern, u, E2), tangent(d, kern, u, E2)
    return system


def mean_full(u):
    """int_boundary sym(u (x) n) dS (the unit cell: the average)."""
    b = u.domain.boundary
    return T.sym(T.outer(u.onboundary, b.normal)).integrate()


def springs(u, gu, x, H, k):
    """Isotropic springs to H (x - x_c), x_c the centre of the cell."""
    w = u - H @ (x - 0.5)
    return 0.5 * k * w @ w


def cell(E, bc="minimal", k=2.0, n=6, solver="scipy", frac=0.4, u0=None,
         jit=True, **kw):
    """Solve the cell under Macro E; (u, constraints, system)."""
    d = shapes.rectangle(1, 1, n, n, "quad4")
    system = system_of(d, frac=frac)
    u = nField(d, [0.0, 0.0]) if u0 is None else u0
    spr = MacroEnergy(d.boundary, springs, k, macro=E)
    if bc == "minimal":
        cons = [Lagrange(mean_full, macro=E), spr]
        fixed = ()                      # (the springs: no anchors)
    else:
        cons = [Periodic("left", "right", macro=E),
                Periodic("bottom", "top", macro=E), spr]
        fixed = ()
    u = newton(system, u, fixed, constraints=cons, solver=solver, jit=jit,
               **kw)
    return u, cons, system


def iso(lam, mu):
    """The isotropic C_ijkl."""
    return lam * np.einsum("ij,kl->ijkl", I2, I2) + mu * (
        np.einsum("ik,jl->ijkl", I2, I2) + np.einsum("il,jk->ijkl", I2, I2))


@pytest.mark.parametrize("bc", ["minimal", "periodic"])
def test_patch_homogeneous(bc):
    """A homogeneous cell: u = H (x - x_c) exactly, Sigma = C : H, for any
    spring stiffness (strain and stress control)."""
    x = None
    for k in (0.1, 2.0, 100.0):
        E = Macro(strain=EPS)
        u, _, _ = cell(E, bc, k=k, frac=2.0)
        x = np.asarray(u.domain.coors)
        assert np.allclose(u.data, (x - 0.5) @ EPS.T, atol=1e-12)
        sig = np.tensordot(iso(L1, M1), EPS)
        assert np.allclose(E.stress, sig, atol=1e-12)
        E2 = Macro(stress=sig)
        u2, _, _ = cell(E2, bc, k=k, frac=2.0)
        assert np.allclose(E2.strain, EPS, atol=1e-12)
        assert np.allclose(u2.data, u.data, atol=1e-12)


def test_quadratic_in_H_closed_form():
    """E = int_boundary c/2 H : H dS (no u): Sigma = C : H + c P H / V
    (P = 4 the perimeter), the K_zz and dE/dz terms; stress control
    gives back H; jacfwd the closed-form C_eff."""
    c = 0.3
    d = shapes.rectangle(1, 1, 4, 4, "quad4")
    x = np.asarray(d.coors)
    system = system_of(d, frac=2.0)                 # homogeneous
    fixed = np.r_[dofs(nField(d, [0.0, 0.0]),
                       np.flatnonzero(np.all(x == 0, axis=1))),
                  dofs(nField(d, [0.0, 0.0]),
                       np.flatnonzero(np.all(x == [0, 1], axis=1)),
                       comps=[0])]

    def hh(u, gu, x, H, c):
        return 0.5 * c * T.ddot(H, H)
    Ceff = iso(L1, M1) + 4 * c * 0.5 * (np.einsum("ik,jl->ijkl", I2, I2)
                                        + np.einsum("il,jk->ijkl", I2, I2))

    def solve(E, c=c):
        cons = [Lagrange(mean_full, macro=E),
                MacroEnergy(d.boundary, hh, c, macro=E)]
        u, out = newton(system, nField(d, [0.0, 0.0]), fixed,
                        constraints=cons, return_macro=True)
        return u, out[E]
    E = Macro(strain=EPS)
    solve(E)
    sig = np.tensordot(Ceff, EPS)
    assert np.allclose(E.stress, sig, atol=1e-12)
    E2 = Macro(stress=sig)
    solve(E2)
    assert np.allclose(E2.strain, EPS, atol=1e-12)
    M = Macro(strain=EPS)

    def stress(eps, c=c):
        M.strain = eps
        return solve(M, c)[1][1]
    assert np.allclose(jax.jacfwd(stress)(EPS), Ceff, atol=1e-10)
    # d Sigma / dc = P H / V
    assert np.allclose(jax.jacfwd(stress, 1)(EPS, c), 4 * EPS, atol=1e-10)


@pytest.mark.parametrize("bc", ["minimal", "periodic"])
def test_stress_round_trip(bc):
    """A laminate: strain control, then stress control with that Sigma:
    the same strain and u; E.stress is the volume average of the stress
    (the springs' traction in the boundary forces)."""
    E1 = Macro(strain=EPS)
    u1, _, system = cell(E1, bc)
    r = system(u1)[0]
    assert np.allclose(E1.stress, average_stress(r), atol=1e-12)
    E2 = Macro(stress=E1.stress)
    u2, _, _ = cell(E2, bc)
    assert np.allclose(E2.strain, EPS, atol=1e-11)
    assert np.allclose(u2.data, u1.data, atol=1e-11)


def test_springs_between_bounds():
    """Stress control: the average strain under springs lies between the
    minimal kinematic (k -> 0) and stiffer (k large) ones, and decreases
    with k."""
    sig = np.array([[1.0, 0.0], [0.0, 0.0]])
    exx = []
    for k in (1e-3, 0.5, 5.0, 1e3):
        E = Macro(stress=sig)
        cell(E, k=k)
        exx.append(E.strain[0, 0])
    assert np.all(np.diff(exx) < 0)


def test_mixed_control():
    """Uniaxial stress (eps_xx given, sig_xy = sig_yy given): the strain
    of the strain-controlled solve with those stresses."""
    E1 = Macro(strain=EPS)
    u1, _, _ = cell(E1)
    s = E1.stress
    E2 = Macro(strain=[[EPS[0, 0], nan], [nan, nan]],
               stress=[[nan, s[0, 1]], [s[1, 0], s[1, 1]]])
    u2, _, _ = cell(E2)
    assert np.allclose(E2.strain, EPS, atol=1e-11)
    assert np.allclose(E2.stress, s, atol=1e-11)
    assert np.allclose(u2.data, u1.data, atol=1e-11)


@pytest.mark.parametrize("bc", ["minimal", "periodic"])
def test_strain_steps(bc):
    """A strain step from the previous solution (ties: the lifting step
    with the energy's coupling) equals a solve from scratch."""
    E = Macro(strain=EPS)
    u, cons, system = cell(E, bc)
    E.strain = 2 * EPS
    newton(system, u, (), constraints=cons)
    E2 = Macro(strain=2 * EPS)
    cell(E2, bc)
    assert np.allclose(E.stress, E2.stress, atol=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_solvers(solver):
    """Stress control (no anchors: the springs remove the rigid motion)
    with each solver."""
    E0 = Macro(stress=[[0.04, 0.007], [0.007, 0.005]])
    u0, _, _ = cell(E0)
    E = Macro(stress=E0.stress)
    u, _, _ = cell(E, solver=solver)
    assert np.allclose(E.strain, E0.strain, atol=1e-9)
    assert np.allclose(u.data, u0.data, atol=1e-9)


def fd(f, x, h=1e-6):
    """Central differences of f at x along symmetric perturbations."""
    out = np.zeros(np.shape(f(x)) + (2, 2))
    for a in range(2):
        for b in range(2):
            dE = np.zeros((2, 2))
            dE[a, b] += 0.5
            dE[b, a] += 0.5
            out[..., a, b] = (f(x + h * dE) - f(x - h * dE)) / (2 * h)
    return out


def stiffness(bc, solver="scipy", jit=True):
    """stress(eps, k, E2): the cell's Sigma, differentiable."""
    M = Macro(strain=np.zeros((2, 2)))
    d = shapes.rectangle(1, 1, 5, 5, "quad4")
    system = system_of(d)

    def stress(eps, k=2.0, E2=10.0):
        M.strain = eps
        cons = [MacroEnergy(d.boundary, springs, k, macro=M)]
        if bc == "minimal":
            cons.append(Lagrange(mean_full, macro=M))
        else:
            cons += [Periodic("left", "right", macro=M),
                     Periodic("bottom", "top", macro=M)]
        u, out = newton(system, nField(d, [0.0, 0.0]), (),
                        constraints=cons, args=(E2,), return_macro=True,
                        solver=solver, jit=jit)
        return out[M][1]
    return stress


@pytest.mark.parametrize("bc", ["minimal", "periodic"])
def test_stiffness_derivatives(bc):
    """C = dSigma/deps by jacfwd against differences, symmetric; dSigma/dk
    (a param of psi) and dSigma/dE2 (an arg of the system); dC/dk forward
    and reverse over forward; jit=False the same."""
    stress = stiffness(bc)
    C = np.asarray(jax.jacfwd(stress)(EPS))
    assert np.allclose(C, fd(stress, EPS), rtol=1e-7, atol=1e-9)
    assert np.allclose(C, C.transpose(2, 3, 0, 1))
    assert np.allclose(C, C.transpose(0, 1, 3, 2))
    h = 1e-6
    for i, p in ((1, 2.0), (2, 10.0)):
        def f(t):
            a = [EPS, 2.0, 10.0]
            a[i] = t
            return stress(*a)
        dp = jax.jacfwd(f)(p)
        assert np.allclose(dp, (f(p + h) - f(p - h)) / (2 * h), rtol=1e-6,
                           atol=1e-10)
    dC = np.asarray(jax.jacfwd(jax.jacfwd(stress), 1)(EPS, 2.0))
    dCr = np.asarray(jax.jacrev(jax.jacfwd(stress), 1)(EPS, 2.0))
    Cs = [np.asarray(jax.jacfwd(stress)(EPS, k)) for k in (2 + 1e-5,
                                                           2 - 1e-5)]
    assert np.allclose(dC, (Cs[0] - Cs[1]) / 2e-5, rtol=1e-5, atol=1e-9)
    assert np.allclose(dCr, dC, atol=1e-12)
    Cn = jax.jacfwd(stiffness(bc, jit=False))(EPS)
    assert np.allclose(Cn, C, atol=1e-12)


@pytest.mark.parametrize("solver", SOLVERS)
def test_stiffness_solvers(solver):
    ref = np.asarray(jax.jacfwd(stiffness("minimal"))(EPS))
    C = np.asarray(jax.jacfwd(stiffness("minimal", solver))(EPS))
    assert np.allclose(C, ref, rtol=1e-7, atol=1e-8 * np.abs(ref).max())


class Pair:
    """A composite constraint: the average and the springs, one object."""

    def __init__(self, d, k, macro):
        self.avg = Lagrange(mean_full, macro=macro)
        self.spr = MacroEnergy(d.boundary, springs, k, macro=macro)

    def parts(self):
        return [self.avg, self.spr]

    @property
    def lam(self):
        return self.avg.lam


def test_composite_equals_parts():
    """A composite (parts()) solves as its parts given apart; its results
    reach it through them; also inside a list with other constraints and
    under differentiation."""
    E1 = Macro(stress=[[0.04, 0.007], [0.007, 0.005]])
    u1, cons, system = cell(E1)
    d = u1.domain
    E2 = Macro(stress=E1.stress)
    g = Pair(d, 2.0, E2)
    u2 = newton(system, nField(d, [0.0, 0.0]), (), constraints=[g])
    assert np.allclose(u2.data, u1.data, atol=1e-12)
    assert np.allclose(E2.strain, E1.strain, atol=1e-12)
    assert np.allclose(g.lam, cons[0].lam, atol=1e-12)
    M = Macro(strain=EPS)

    def stress(eps):
        M.strain = eps
        _, out = newton(system, nField(d, [0.0, 0.0]), (),
                        constraints=[Pair(d, 2.0, M)], return_macro=True)
        return out[M][1]
    assert np.allclose(jax.jacfwd(stress)(EPS),
                       jax.jacfwd(stiffness_on(d, system))(EPS), atol=1e-12)


def stiffness_on(d, system):
    M = Macro(strain=EPS)

    def stress(eps):
        M.strain = eps
        cons = [Lagrange(mean_full, macro=M),
                MacroEnergy(d.boundary, springs, 2.0, macro=M)]
        _, out = newton(system, nField(d, [0.0, 0.0]), (),
                        constraints=cons, return_macro=True)
        return out[M][1]
    return stress


def test_errors():
    d = shapes.rectangle(1, 1, 2, 2, "quad4")
    with pytest.raises(ValueError, match="macro"):
        MacroEnergy(d.boundary, springs, 1.0, macro=None)
    e = MacroEnergy(d.boundary, springs, 1.0, macro=EPS)  # (an array)
    assert isinstance(e.macro, Macro) and np.allclose(e.macro.grad, EPS)
