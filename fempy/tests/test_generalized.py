"""
Generalized boundary conditions of a cell (D10 step 2a): the average
gradient by multipliers and springs to H (x - x_c) of stiffness
D = acoustic(C, n) / ell; and fempy.tensor.acoustic.
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import shapes, tensor as T
from fempy.assembly import average_stress, energy, functional, residual, \
    tangent
from fempy.constraints import (Affine, Generalized, Lagrange, Macro,
                               _springs_psi, recenter)
from fempy.fields import nField
from fempy.solvers import dofs, newton

nan = np.nan
EPS = np.array([[0.01, 0.003], [0.003, -0.002]])


def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


L1, M1 = lame(1.0, 0.3)
L2, M2 = lame(10.0, 0.2)
C1 = np.asarray(T.isotropic(L1, M1, 2))


# ### acoustic
def test_acoustic_isotropic_and_fields():
    """Isotropic C: (lam + 2 mu) n n + mu (I - n n), also on the normals
    of a boundary (a gField)."""
    for dim in (2, 3):
        C = T.isotropic(L1, M1, dim)
        n = np.arange(1.0, dim + 1)
        n /= np.linalg.norm(n)
        ref = (L1 + 2 * M1) * np.outer(n, n) + M1 * (np.eye(dim)
                                                     - np.outer(n, n))
        assert np.allclose(T.acoustic(C, n), ref)
    b = shapes.rectangle(2, 1, 3, 2).boundary
    Q = T.acoustic(C1, b.normal)
    n = np.asarray(b.normal.data)
    ref = (L1 + 2 * M1) * np.einsum("egi,egk->egik", n, n) + M1 * (
        np.eye(2) - np.einsum("egi,egk->egik", n, n))
    assert Q.data.shape == n.shape + (2,) and np.allclose(Q.data, ref)


def test_acoustic_anisotropic_and_scalar():
    rng = np.random.default_rng(0)
    C = rng.normal(size=(3, 3, 3, 3))
    n = rng.normal(size=3)
    ref = sum(C[:, j, :, m] * n[j] * n[m] for j in range(3)
              for m in range(3))
    assert np.allclose(T.acoustic(C, n), ref)
    a = np.array([[2.0, 0.5], [0.5, 1.0]])
    assert np.isclose(T.acoustic(a, np.array([0.6, 0.8])),
                      0.36 * 2 + 2 * 0.48 * 0.5 + 0.64)
    assert T.acoustic(3.0, np.array([1.0, 0.0])) == 3.0
    with pytest.raises(ValueError, match="order"):
        T.acoustic(np.ones(3), np.ones(3))


# ### The cell: a laminate on [0, 2] x [0, 1] (origin at a corner)
def elastic(frac):
    def psi(u, gu, x):
        one = x[1] < frac
        lam, mu = jnp.where(one, L1, L2), jnp.where(one, M1, M2)
        e = T.sym(gu)
        return 0.5 * lam * T.tr(e) ** 2 + mu * T.ddot(e, e)
    return psi


def domain(n=4, etype="quad4"):
    return shapes.rectangle(2, 1, 2 * n, n, etype)


def solve(E, bc="generalized", ell=0.3, frac=0.4, n=4, solver="scipy",
          etype="quad4", **kw):
    """(u, g, system) of the cell under Macro E."""
    d = domain(n, etype)
    kern = energy(elastic(frac))

    def system(u):
        return residual(d, kern, u), tangent(d, kern, u)
    u0 = nField(d, [0.0, 0.0])
    x = np.asarray(d.coors)
    fixed = ()
    if bc == "generalized":
        g = Generalized(d.boundary, macro=E, C=C1, ell=ell, **kw)
    elif bc == "affine":
        g = Affine(d.boundary, macro=E)
    else:                                   # minimal kinematic
        def avg(u):
            b = u.domain.boundary
            return T.sym(T.outer(u.onboundary, b.normal)).integrate() / 2
        g = Lagrange(avg, macro=E)
        fixed = np.r_[dofs(u0, np.flatnonzero(np.all(x == 0, axis=1))),
                      dofs(u0, np.flatnonzero(np.all(x == [0, 1], axis=1)),
                           comps=[0])]
    u = newton(system, u0, fixed, constraints=[g], solver=solver)
    return u, g, system


def test_volume():
    d = domain()
    g = Generalized(d.boundary, macro=EPS, D=1.0)
    assert np.isclose(g.volume, 2.0) and np.allclose(g.center, 0.0)
    d3 = shapes.box(2, 1, 3, 2, 1, 2)
    g = Generalized(d3.boundary, macro=np.zeros((3, 3)), D=1.0)
    assert np.isclose(g.volume, 6.0)


def test_center_shifts_rigidly():
    """x_c moves the solution by - H x_c only: the same Sigma, the same
    strains; recenter gives the same field."""
    xc = np.array([1.0, 0.5])
    E0, E1 = Macro(strain=EPS), Macro(strain=EPS)
    u0, _, _ = solve(E0)
    u1, _, _ = solve(E1, center=xc)
    assert np.allclose(E1.stress, E0.stress, rtol=1e-10, atol=1e-12)
    assert np.allclose(u1.data, u0.data - EPS @ xc, atol=1e-12)
    assert np.allclose(recenter(u1, EPS).data, recenter(u0, EPS).data,
                       atol=1e-12)


@pytest.mark.parametrize("ell", [1e-3, 0.3, 1e3])
def test_patch(ell):
    """Homogeneous: u = H x and Sigma = C : H for any ell, under strain
    and stress control (no anchors)."""
    E = Macro(strain=EPS)
    u, g, _ = solve(E, ell=ell, frac=2.0)
    x = np.asarray(u.domain.coors)
    assert np.allclose(u.data, x @ EPS.T, atol=1e-12)
    sig = np.tensordot(C1, EPS)
    assert np.allclose(E.stress, sig, atol=1e-12)
    E2 = Macro(stress=sig)
    u2, _, _ = solve(E2, ell=ell, frac=2.0)
    assert np.allclose(E2.strain, EPS, atol=1e-11)
    assert np.allclose(u2.data, u.data, atol=1e-11)


@pytest.mark.parametrize("etype", ["quad4", "quad8", "tria3"])
def test_affine_limit_nodes(etype):
    """ell -> 0: u = H x on the boundary nodes, as Affine (the
    springs' quadrature: no zero-energy mode of alternating values)."""
    Ea, Eg = Macro(strain=EPS), Macro(strain=EPS)
    ua, _, _ = solve(Ea, "affine", n=3, etype=etype)
    ug, _, _ = solve(Eg, ell=1e-9, n=3, etype=etype)
    assert np.allclose(ug.data, ua.data, atol=1e-9)
    assert np.allclose(Eg.stress, Ea.stress, rtol=1e-7)


def test_limits_and_ordering():
    """ell -> 0: the affine conditions; ell -> inf: the minimal kinematic
    ones; in between H : Sigma between the two, decreasing with ell."""
    s = {}
    for bc in ("affine", "minimal"):
        E = Macro(strain=EPS)
        solve(E, bc)
        s[bc] = E.stress
    w = []
    for ell in (1e-6, 1e-2, 0.1, 1.0, 10.0, 1e6):
        E = Macro(strain=EPS)
        solve(E, ell=ell)
        w.append(np.sum(E.stress * EPS))
        if ell == 1e-6:
            assert np.allclose(E.stress, s["affine"], rtol=1e-4)
        if ell == 1e6:
            assert np.allclose(E.stress, s["minimal"], rtol=1e-5)
    assert np.all(np.diff(w) < 0)
    assert np.sum(s["minimal"] * EPS) < w[-1] and w[0] < np.sum(
        s["affine"] * EPS)


def test_hill_mandel_and_average():
    """V Sigma : H = int sigma : eps dV + int w . D . w dS (linear: twice
    the energies); E.stress is the volume average of the stress."""
    E = Macro(strain=EPS)
    u, g, system = solve(E)
    d = u.domain
    W = functional(d, elastic(0.4), u)
    Es = functional(g.where, _springs_psi, u, jnp.asarray(EPS),
                    *g.springs.params)
    assert np.isclose(g.volume * np.sum(E.stress * EPS), 2 * (W + Es),
                      rtol=1e-12)
    assert Es > 0
    assert np.allclose(E.stress, average_stress(system(u)[0]), atol=1e-14)
    # the flux: -Lam / V - (1/V) int D w (x) x~ dS
    assert g.lam.shape == (2, 2)


def test_stress_and_mixed_control():
    """Strain -> stress -> the same strain and u; mixed (eps_xx and the
    other stresses given) likewise; no anchor dofs."""
    E1 = Macro(strain=EPS)
    u1, _, _ = solve(E1)
    E2 = Macro(stress=E1.stress)
    u2, _, _ = solve(E2)
    assert np.allclose(E2.strain, EPS, atol=1e-11)
    assert np.allclose(u2.data, u1.data, atol=1e-11)
    s = E1.stress
    E3 = Macro(strain=[[EPS[0, 0], nan], [nan, nan]],
               stress=[[nan, s[0, 1]], [s[1, 0], s[1, 1]]])
    u3, _, _ = solve(E3)
    assert np.allclose(E3.strain, EPS, atol=1e-11)
    assert np.allclose(u3.data, u1.data, atol=1e-11)


def test_stiffness_forms():
    """D given (a gField, a matrix, a number) as C and ell; D = k I and D = k
    the same."""
    E = Macro(strain=EPS)
    solve(E, ell=0.3)
    d = domain()
    E2 = Macro(strain=EPS)
    D = T.acoustic(C1, d.boundary.normal).map(lambda a: a / 0.3)
    g = Generalized(d.boundary, macro=E2, D=D)
    kern = energy(elastic(0.4))
    newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
           nField(d, [0.0, 0.0]), (), constraints=[g])
    assert np.allclose(E2.stress, E.stress, atol=1e-14)
    out = []
    for D in (2.0, 2.0 * np.eye(2)):
        E3 = Macro(strain=EPS)
        newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
               nField(d, [0.0, 0.0]), (),
               constraints=[Generalized(d.boundary, macro=E3, D=D)])
        out.append(E3.stress)
    assert np.allclose(out[0], out[1], atol=1e-14)


def test_stiffness_and_derivative_in_l():
    """C by jacfwd against differences; dSigma/dl with a traced ell (the
    springs' D a param of newton's derivative)."""
    M = Macro(strain=np.zeros((2, 2)))
    d = domain(3)
    kern = energy(elastic(0.4))

    def system(u):
        return residual(d, kern, u), tangent(d, kern, u)

    def stress(eps, ell=0.3):
        M.strain = eps
        g = Generalized(d.boundary, macro=M, C=C1, ell=ell)
        _, out = newton(system, nField(d, [0.0, 0.0]), (), constraints=[g],
                        return_macro=True)
        return out[M][1]
    C = np.asarray(jax.jacfwd(stress)(EPS))
    h = 1e-6
    for a, b in ((0, 0), (1, 1), (0, 1)):
        dE = np.zeros((2, 2))
        dE[a, b] += 0.5
        dE[b, a] += 0.5
        fd = (stress(EPS + h * dE) - stress(EPS - h * dE)) / (2 * h)
        assert np.allclose(C[..., a, b], fd, rtol=1e-7, atol=1e-10)
    dl = jax.jacfwd(stress, 1)(EPS, 0.3)
    fd = (stress(EPS, 0.3 + h) - stress(EPS, 0.3 - h)) / (2 * h)
    assert np.allclose(dl, fd, rtol=1e-6, atol=1e-11)
    assert np.all(np.asarray(dl * EPS).sum() < 0)       # softer with ell


def test_3d_cell():
    """A small 3D laminate: the patch test, and strain -> stress."""
    d = shapes.box(1, 1, 1, 2, 2, 2)
    C3 = T.isotropic(L1, M1, 3)
    eps = np.array([[0.01, 0.002, 0.0], [0.002, -0.003, 0.001],
                    [0.0, 0.001, 0.004]])

    def run(E, frac):
        def psi(u, gu, x):
            one = x[2] < frac
            lam, mu = jnp.where(one, L1, L2), jnp.where(one, M1, M2)
            e = T.sym(gu)
            return 0.5 * lam * T.tr(e) ** 2 + mu * T.ddot(e, e)
        kern = energy(psi)
        g = Generalized(d.boundary, macro=E, C=C3, ell=0.5)
        return newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
                      nField(d, [0.0, 0.0, 0.0]), (), constraints=[g])
    E = Macro(strain=eps)
    u = run(E, 2.0)
    x = np.asarray(d.coors)
    assert np.allclose(u.data, x @ eps.T, atol=1e-12)
    assert np.allclose(E.stress, np.tensordot(C3, eps), atol=1e-12)
    E1 = Macro(strain=eps)
    run(E1, 0.5)
    E2 = Macro(stress=E1.stress)
    run(E2, 0.5)
    assert np.allclose(E2.strain, eps, atol=1e-11)


def test_scalar_field_and_value():
    """Conduction (k = 2): homogeneous T = G . x + value, flux k G;
    a two-phase cell: the gradient back from its flux, independent of
    the level."""
    d = domain()
    G = np.array([1.0, -0.5])

    def run(M, frac, value=0.0, ell=0.3):
        def psi(u, gu, x):
            k = jnp.where(x[1] < frac, 2.0, 7.0)
            return 0.5 * k * gu @ gu
        kern = energy(psi)
        g = Generalized(d.boundary, macro=M, C=2.0, ell=ell, value=value)
        return newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
                      nField(d, 0.0), (), constraints=[g])
    M = Macro(grad=G, sym=False)
    u = run(M, 2.0, value=3.0)
    x = np.asarray(d.coors)
    assert np.allclose(u.data, x @ G + 3.0, atol=1e-12)
    assert np.allclose(M.flux, 2.0 * G, atol=1e-12)
    M1 = Macro(grad=G, sym=False)
    run(M1, 0.4)
    M2 = Macro(flux=M1.flux, sym=False)
    run(M2, 0.4, value=5.0)
    assert np.allclose(M2.grad, G, atol=1e-11)


def test_errors():
    d = domain(2)
    with pytest.raises(ValueError, match="D, or C and ell"):
        Generalized(d.boundary, macro=EPS)
    with pytest.raises(ValueError, match="D, or C and ell"):
        Generalized(d.boundary, macro=EPS, D=1.0, C=C1)
    with pytest.raises(ValueError, match="needs the length"):
        Generalized(d.boundary, macro=EPS, C=C1)
    with pytest.raises(ValueError, match="ell goes with C"):
        Generalized(d.boundary, macro=EPS, D=1.0, ell=0.3)
