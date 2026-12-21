import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import shapes, tensor as T
from fempy.assembly import (average_stress, energy, functional, load,
                            residual, tangent)
from fempy.constraints import (Affine, Dirichlet, Lagrange, Macro, Periodic,
                               Rotation, Tie, _Reduction, recenter)
from fempy.fields import grad, nField
from fempy.solvers import _have_cudss, _have_pardiso, dofs, newton

pi = np.pi
pardiso = pytest.mark.skipif(not _have_pardiso(),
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


def poisson(n, ties, exact, source, solver="scipy"):
    """-lap u = source on the unit square, u = 0 on bottom and top."""
    d = shapes.rectangle(1, 1, n, n, "quad9")
    u = nField(d, 0.0)
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    f = load(d, d.xg.map(source))
    fixed = np.r_[dofs(u, "bottom"), dofs(u, "top")]
    u = newton(lambda u: (residual(d, kern, u) - f, tangent(d, kern, u)),
               u, fixed, constraints=ties, solver=solver)
    return np.abs(np.asarray(u.data) - exact(np.asarray(d.coors))).max()


def test_periodic_poisson():
    def exact(x):
        return np.sin(2 * pi * x[:, 0]) * np.sin(pi * x[:, 1])

    def source(x):
        return 5 * pi ** 2 * jnp.sin(2 * pi * x[0]) * jnp.sin(pi * x[1])

    tie = [Periodic("left", "right")]
    e = [poisson(n, tie, exact, source) for n in (4, 8)]
    assert e[1] < 2e-4 and e[0] / e[1] > 8
    assert poisson(8, [], exact, source) > 0.5     # needs the tie


def test_antiperiodic_poisson():
    def exact(x):
        return np.sin(pi * x[:, 0] + 0.3) * np.sin(pi * x[:, 1])

    def source(x):
        return 2 * pi ** 2 * jnp.sin(pi * x[0] + 0.3) * jnp.sin(pi * x[1])

    tie = [Tie("left", "right", R=-1.0)]
    e = [poisson(n, tie, exact, source) for n in (4, 8)]
    assert e[1] < 1e-4 and e[0] / e[1] > 8


# ### Elasticity (plane strain)
def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


L1, M1 = lame(1.0, 0.3)
L2, M2 = lame(10.0, 0.2)
FRAC = 0.4                      # layer 1 for y < FRAC


def moduli(x):
    one = x[1] < FRAC
    return jnp.where(one, L1, L2), jnp.where(one, M1, M2)


def stress(e, x):
    lam, mu = moduli(x)
    return lam * T.tr(e) * T.eye(2) + 2 * mu * e


def psi(u, gu, x):
    e = T.sym(gu)
    return 0.5 * T.ddot(stress(e, x), e)


def rve(eps, n=5, etype="quad4", solver="scipy"):
    """Unit cell periodic in x and y under the macro strain eps."""
    d = shapes.rectangle(1, 1, n, n, etype)
    u = nField(d, [0.0, 0.0])
    kern = energy(psi)

    def jump(xs, xm):
        return (xs - xm) @ np.asarray(eps).T

    ties = [Periodic("left", "right", jump=jump),
            Periodic("bottom", "top", jump=jump)]
    corner = np.flatnonzero(np.all(np.asarray(d.coors) == 0, axis=1))
    u = newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)), u,
               dofs(u, corner), constraints=ties, solver=solver)
    r = residual(d, kern, u)
    check_tie_forces(d, r, ties, dofs(u, corner))
    assert np.allclose(average_stress(r), sig_from(u), atol=1e-12)
    return d, u, sig_from(u)


def sig_from(u):
    """Average stress by integration (unit cell)."""
    e = T.sym(grad(u))
    x = u.domain.xg.data
    sig = jnp.vectorize(stress, signature="(2,2),(2)->(2,2)")(e.data, x)
    return np.asarray(e._new(sig).integrate())


def check_tie_forces(d, r, ties, fixed):
    """r + tie forces = 0 at every node, except fixed dofs."""
    k = int(np.prod(r.vshape))
    acc = np.asarray(r.data, dtype=float).reshape(-1, k).copy()
    for t in ties:
        m, s = t.pairs(d)
        R = t._R(d, k)
        np.add.at(acc, s, t.lam)
        np.add.at(acc, m, -t.lam @ R)               # -R^T lam
    acc = acc.reshape(-1)
    acc[fixed] = 0
    assert np.abs(acc).max() < 1e-8 * max(np.abs(r.data).max(), 1e-300)
    for t in ties:                                  # simple pairs
        m, s = t.pairs(d)
        assert t.lam.shape == (m.size, k)


@pytest.mark.parametrize("solver", SOLVERS)
def test_homogeneous_rve(solver):
    """One material: u = eps x exactly, corners chained and fixed."""
    global FRAC
    eps = np.array([[0.01, 0.003], [0.003, -0.002]])
    old, FRAC = FRAC, 2.0
    try:
        d, u, sig = rve(eps, n=3, etype="quad8", solver=solver)
    finally:
        FRAC = old
    assert np.allclose(u.data, np.asarray(d.coors) @ eps.T, atol=1e-10)
    assert np.allclose(sig, L1 * np.trace(eps) * np.eye(2) + 2 * M1 * eps,
                       atol=1e-10)


def test_laminate_rve():
    """Layers normal to y under eps_xx: exact effective stress."""
    e = 0.01
    d, u, sig = rve([[e, 0.0], [0.0, 0.0]])
    f = np.array([FRAC, 1 - FRAC])
    lam, mu = np.array([L1, L2]), np.array([M1, M2])
    # equal sigma_yy in both layers, mean eps_yy = 0
    A = np.array([[lam[0] + 2 * mu[0], -(lam[1] + 2 * mu[1])], f])
    ey = np.linalg.solve(A, [(lam[1] - lam[0]) * e, 0.0])
    sxx = f @ ((lam + 2 * mu) * e + lam * ey)
    syy = lam[0] * e + (lam[0] + 2 * mu[0]) * ey[0]
    assert np.allclose(sig, [[sxx, 0], [0, syy]], atol=1e-12)


def test_cyclic_sector():
    """60 degree sector of a ring, inner radius pushed out: Lame."""
    a, b, u0, t0 = 1.0, 2.0, 0.01, pi / 3
    lam, mu = L1, M1

    def polar(x):
        r, t = x[:, 0], x[:, 1]
        return np.c_[r * np.cos(t), r * np.sin(t)]

    d = shapes.rectangle(b - a, t0, 6, 4, "quad9", origin=(a, 0.0),
                         map=polar)
    x = np.asarray(d.coors)
    u = nField(d, u0 * x / np.linalg.norm(x, axis=1)[:, None])
    kern = energy(lambda u, gu, x: 0.5 * T.ddot(
        lam * T.tr(T.sym(gu)) * T.eye(2) + 2 * mu * T.sym(gu), T.sym(gu)))

    def system(u):
        return residual(d, kern, u), tangent(d, kern, u)

    tie = [Tie("bottom", "top", transform=Rotation(t0))]
    u = newton(system, u, dofs(u, "left"), constraints=tie)
    check_tie_forces(d, system(u)[0], tie, dofs(u, "left"))
    m, s = tie[0].pairs(d)
    free = ~np.isin(m, d.ngroup("left"))
    assert np.allclose(tie[0].lam[free], -np.asarray(system(u)[0].data)[s][free])
    # u_r = A r + B / r, sigma_rr(b) = 0, u_r(a) = u0
    B_A = (lam + mu) / mu * b ** 2
    A = u0 / (a + B_A / a)
    r = np.linalg.norm(x, axis=1)
    ur = np.sum(np.asarray(u.data) * x, axis=1) / r
    assert np.abs(ur - (A * r + A * B_A / r)).max() < 1e-5 * u0
    ud = np.asarray(u.data)
    ut = (x[:, 0] * ud[:, 1] - x[:, 1] * ud[:, 0]) / r
    assert np.abs(ut).max() < 1e-10
    # without the tie the free edges give a different solution
    u1 = newton(system, nField(d, u0 * x / r[:, None]), dofs(u, "left"))
    assert np.abs(np.asarray(u1.data) - np.asarray(u.data)).max() > 1e-4


def test_average_stress_any_u():
    """sum r_n x_n = int sigma dV for any displacement."""
    d = shapes.rectangle(1, 1, 3, 3, "quad8")
    u = nField(d, np.random.default_rng(0).normal(size=(d.nnode, 2)))
    r = residual(d, energy(psi), u)
    assert np.allclose(average_stress(r), sig_from(u), atol=1e-12)
    d2 = shapes.rectangle(2, 1, 3, 3, "quad4")     # volume 2
    u2 = nField(d2, np.asarray(d2.coors) @ np.array([[0.1, 0], [0, 0]]).T)
    r2 = residual(d2, energy(lambda u, gu, x: 0.5 * gu[0, 0] ** 2), u2)
    assert np.allclose(average_stress(r2), [[0.1, 0], [0, 0]])
    assert np.allclose(average_stress(r2, volume=1.0), [[0.2, 0], [0, 0]])


# ### Resolution details
def test_rotation_axis_node():
    """A node tied to itself by a rotation keeps the axial component."""
    d = shapes.box(1, 1, 1, 1)
    u = nField(d, [0.1, 0.2, 0.3])
    tie = Tie([0], [0], transform=Rotation(0.5, axis=(0, 0, 1)),
              match=False)
    red = _Reduction([tie], u, [])
    assert set(red.fixed) == {0, 1}
    assert np.allclose(red.project(u).data[0], [0, 0, 0.3])
    d2 = shapes.rectangle(1, 1, 1)
    u2 = nField(d2, 1.0)                # scalar: R = 1, nothing fixed
    red = _Reduction([Tie([0], [0], transform=Rotation(0.5), match=False)],
                     u2, [])
    assert red.fixed.size == 0


def test_antiperiodic_loops():
    d = shapes.rectangle(1, 1, 2)
    x = np.asarray(d.coors)
    u = nField(d, 1.0 + x[:, 0])
    # corners, antiperiodic both ways: a consistent loop, one class
    red = _Reduction([Tie("left", "right", R=-1.0),
                      Tie("bottom", "top", R=-1.0)], u, [])
    v = np.asarray(red.project(u).data)

    def at(p):
        return v[np.flatnonzero(np.all(x == p, axis=1))[0]]

    c = at([0, 0])
    assert np.allclose([at([1, 0]), at([0, 1]), at([1, 1])], [-c, -c, c])
    assert red.fixed.size == 5
    # a node antiperiodic with itself: u = -u + 1, fixed at 1/2
    red = _Reduction([Tie([4], [4], R=-1.0, b=1.0, match=False)], u, [])
    assert np.array_equal(red.fixed, [4])
    assert np.isclose(red.project(u).data[4], 0.5)


def test_chain_and_projection():
    d = shapes.rectangle(1, 1, 2)
    u = nField(d, np.arange(d.nnode, dtype=float))
    jump = 0.5
    red = _Reduction([Periodic("left", "right", jump=jump)], u, [])
    v = np.asarray(red.project(u).data)
    x = np.asarray(d.coors)
    left, right = np.flatnonzero(x[:, 0] == 0), np.flatnonzero(x[:, 0] == 1)
    assert np.allclose(v[right], v[left] + jump)
    assert np.allclose(v[x[:, 0] == 0.5], np.asarray(u.data)[x[:, 0] == 0.5])
    assert set(red.fixed) == set(right)


def test_fixed_slave_moves_to_master():
    d = shapes.rectangle(1, 1, 2)
    x = np.asarray(d.coors)
    right = np.flatnonzero(x[:, 0] == 1)
    u = nField(d, np.where(x[:, 0] == 1, 2.0, 0.0))
    red = _Reduction([Periodic("left", "right")], u, right)
    v = np.asarray(red.project(u).data)
    assert np.allclose(v[x[:, 0] != 0.5], 2.0)
    assert len(red.fixed) == 2 * right.size


def test_errors():
    d = shapes.rectangle(1, 1, 2)
    x = np.asarray(d.coors)
    u = nField(d, 0.0)
    with pytest.raises(ValueError, match="without a matching"):
        _Reduction([Periodic("left", "top")], u, [])
    with pytest.raises(ValueError, match="slave"):
        _Reduction([Periodic("left", [0], match=False)], u, [])
    # fixed on both sides with different values
    v = nField(d, np.where(x[:, 0] == 1, 1.0, 0.0))
    fix = np.flatnonzero(x[:, 0] != 0.5)
    with pytest.raises(ValueError, match="inconsistent"):
        _Reduction([Periodic("left", "right")], v, fix)
    # jumps not adding up around the corners: TR = BL vs TR = BL + 1
    with pytest.raises(ValueError, match="closed loop"):
        _Reduction([Periodic("left", "right", jump=lambda xs, xm: xs[:, 1]),
                    Periodic("bottom", "top")], u, [])
    # a single fixed component on a rotated slave
    # one fixed component on each of two nodes tied by a rotation: x of
    # the slave is a combination of x and y of the representative
    w = nField(shapes.box(1, 1, 1, 1), [0.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="combination"):
        _Reduction([Tie([1], [2], transform=Rotation(pi / 4),
                        match=False)], w, [1 * 3 + 2, 2 * 3 + 0])
    with pytest.raises(ValueError, match="give R"):
        _Reduction([Tie([0], [1], transform=Rotation(0.1), match=False)],
                   nField(d, [0.0, 0.0, 0.0]), [])


def test_match_false_keeps_order():
    d = shapes.rectangle(1, 1, 2)
    x = np.asarray(d.coors)
    left = np.flatnonzero(x[:, 0] == 0)
    right = np.flatnonzero(x[:, 0] == 1)[::-1]
    m, s = Periodic(left, right, match=False).pairs(d)
    assert np.array_equal(m, left) and np.array_equal(s, right)
    m, s = Periodic(left, right).pairs(d)
    assert np.allclose(x[s] - x[m], [1, 0])
    m2, s2 = Periodic(d.boundary["left"], d.boundary["right"]).pairs(d)
    assert np.array_equal(m2, m) and np.array_equal(s2, s)


# ### Lagrange multipliers
def cosine(n, ties=(), cons=None, fixed=(), solver="scipy", f0=0.7, c=0.3,
           kx=1):
    """-lap u = f on the unit square, u = cos(kx pi x) cos(pi y) + c."""
    d = shapes.rectangle(1, 1, n, n, "quad9")
    u = nField(d, 0.0)
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    a = (kx ** 2 + 1) * pi ** 2
    f = load(d, d.xg.map(lambda x: a * jnp.cos(kx * pi * x[0])
                         * jnp.cos(pi * x[1]) + f0))
    vol = Lagrange(lambda u: u.integrate() - c) if cons is None else cons
    fixed = dofs(u, fixed) if len(fixed) else ()
    u = newton(lambda u: (residual(d, kern, u) - f, tangent(d, kern, u)),
               u, fixed, constraints=list(ties) + [vol], solver=solver)
    x = np.asarray(d.coors)
    exact = np.cos(kx * pi * x[:, 0]) * np.cos(pi * x[:, 1]) + c
    return d, u, vol, np.abs(np.asarray(u.data) - exact).max()


@pytest.mark.parametrize("solver", ["scipy", pytest.param(
    "pardiso", marks=pardiso)])
def test_lagrange_pure_neumann(solver):
    """K singular, the bordered system is not; lam = mean source."""
    d, u, vol, err = cosine(8, solver=solver)
    assert err < 1e-4
    assert np.isclose(u.integrate(), 0.3)
    assert vol.lam.shape == () and np.isclose(vol.lam, 0.7)


@pardiso
def test_lagrange_pardiso_symmetric():
    from fempy.solvers import Pardiso
    p = Pardiso()
    cosine(4, solver=p)
    assert p._pattern[0] == -2              # symmetric indefinite kept
    p.free()


@pytest.mark.parametrize("solver", SOLVERS)
def test_lagrange_solvers_agree(solver):
    """Dirichlet bottom: K nonsingular, bordered vs Schur."""
    def run(s):
        _, u, vol, _ = cosine(4, fixed="bottom", solver=s)
        return np.asarray(u.data), float(vol.lam)
    u, lam = run(solver)
    u0, lam0 = run("scipy")
    assert np.allclose(u, u0, atol=1e-8) and np.isclose(lam, lam0)


def test_lagrange_with_ties():
    """Periodic in x, Neumann in y: both singular without int u = c."""
    d, u, vol, err = cosine(8, ties=[Periodic("left", "right")], kx=2)
    assert err < 1e-3
    assert np.isclose(vol.lam, 0.7)


def test_lagrange_nonlinear_and_warm_start():
    d = shapes.rectangle(1, 1, 4, 4, "quad8")
    u = nField(d, 0.5).at["bottom"].set(0.0)     # B(0) = 0: start off
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    f = load(d, 1.0)
    calls = []

    def system(u):
        calls.append(1)
        return residual(d, kern, u) - f, tangent(d, kern, u)

    def g(u):                       # int u_h^2 (products at Gauss points)
        return (u.ongauss * u.ongauss).integrate() - 0.5

    sq = Lagrange(g)
    fixed = dofs(u, "bottom")
    u = newton(system, u, fixed, constraints=[sq], jit=False, maxiter=50)
    assert np.isclose(g(u), 0, atol=1e-10)
    # stationarity: r + lam dg/du = 0 on the free dofs
    r = np.asarray(system(u)[0].data)
    m = np.asarray(load(d, 2 * u))          # dg/du = int 2 u N
    free = np.setdiff1d(np.arange(d.nnode), fixed)
    assert np.allclose((r + sq.lam * m)[free], 0, atol=1e-8)
    # restart from the stored multiplier: converged at once
    n = len(calls)
    newton(system, u, fixed, constraints=[sq], jit=False)
    assert len(calls) - n == 1


def mean_strain(u):
    """Voigt [xx, yy, 2 xy] of int_boundary sym(u (x) n) dS (unit cell)."""
    b = u.domain.boundary
    e = T.sym(T.outer(u.onboundary, b.normal)).integrate()
    return jnp.array([e[0, 0], e[1, 1], 2 * e[0, 1]])


@pytest.mark.parametrize("frac", [2.0, FRAC])
def test_average_strain_rve(frac):
    """Minimal kinematic conditions: lam = -average stress (Voigt)."""
    global FRAC
    eps = np.array([[0.01, 0.003], [0.003, -0.002]])
    ev = np.array([eps[0, 0], eps[1, 1], 2 * eps[0, 1]])
    old, FRAC = FRAC, frac
    try:
        d = shapes.rectangle(1, 1, 5, 5, "quad8")
        x = np.asarray(d.coors)
        u = nField(d, x @ eps.T)
        kern = energy(psi)
        # rigid motion: the origin, and x of (0, 1) (rotation)
        o = np.flatnonzero(np.all(x == 0, axis=1))
        t = np.flatnonzero(np.all(x == [0, 1], axis=1))
        fixed = np.r_[dofs(u, o), dofs(u, t, comps=[0])]
        avg = Lagrange(lambda u: mean_strain(u) - ev)
        u = newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
                   u, fixed, constraints=[avg])
        s = np.asarray(average_stress(residual(d, kern, u)))
        assert np.allclose(-avg.lam, [s[0, 0], s[1, 1], s[0, 1]],
                           atol=1e-10)
        assert np.allclose(mean_strain(u), ev)
        if frac > 1:                        # homogeneous: u = eps x
            assert np.allclose(u.data, x @ eps.T, atol=1e-10)
            assert np.allclose(s, L1 * np.trace(eps) * np.eye(2)
                               + 2 * M1 * eps)
    finally:
        FRAC = old


# ### Macro: strain, stress and mixed control
nan = np.nan
EPS = np.array([[0.01, 0.003], [0.003, -0.002]])


def cell(bc, E, frac=FRAC, n=5, solver="scipy"):
    """Unit cell, laminate (or homogeneous for frac > 1), condition bc."""
    global FRAC
    old, FRAC = FRAC, frac
    try:
        d = shapes.rectangle(1, 1, n, n, "quad4")
        x = np.asarray(d.coors)
        u = nField(d, [0.0, 0.0])
        kern = energy(psi)
        o = np.flatnonzero(np.all(x == 0, axis=1))
        fixed = dofs(u, o)
        if bc == "periodic":
            cons = [Periodic("left", "right", macro=E),
                    Periodic("bottom", "top", macro=E)]
        elif bc == "affine":
            cons = [Affine(d.boundary, macro=E)]
            fixed = ()
        else:                                       # minimal kinematic
            t = np.flatnonzero(np.all(x == [0, 1], axis=1))
            fixed = np.r_[fixed, dofs(u, t, comps=[0])]
            cons = [Lagrange(mean_full, macro=E)]
        u = newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
                   u, fixed, constraints=cons, solver=solver)
        return u, np.asarray(average_stress(residual(d, kern, u))), cons
    finally:
        FRAC = old


def mean_full(u):
    """int_boundary sym(u (x) n) dS, the full tensor (unit cell)."""
    b = u.domain.boundary
    return T.sym(T.outer(u.onboundary, b.normal)).integrate()


@pytest.mark.parametrize("bc", ["periodic", "affine", "minimal"])
def test_macro_strain_control(bc):
    """Strain given: E.stress is the average stress; homogeneous exact."""
    E = Macro(strain=EPS)
    u, s, cons = cell(bc, E, frac=2.0)
    sig = L1 * np.trace(EPS) * np.eye(2) + 2 * M1 * EPS
    assert np.allclose(E.strain, EPS) and np.allclose(E.stress, sig)
    assert np.allclose(s, sig)
    if bc == "minimal":
        assert np.allclose(cons[0].lam, -sig)       # -V sigma, V = 1



@pytest.mark.parametrize("bc", ["periodic", "affine", "minimal"])
def test_macro_strain_steps_lifted(bc):
    """Stepped macro strain (linear laminate): the lifting step carries
    the jump of the tie offsets (Lagrange: of the targets), one solve
    and the check; the same as a solve from scratch."""
    E = Macro(strain=EPS)
    u, _, cons = cell(bc, E)
    d = u.domain
    x = np.asarray(d.coors)
    o = np.flatnonzero(np.all(x == 0, axis=1))
    fixed = () if bc == "affine" else dofs(u, o)
    if bc == "minimal":
        t = np.flatnonzero(np.all(x == [0, 1], axis=1))
        fixed = np.r_[fixed, dofs(u, t, comps=[0])]
    kern = energy(psi)
    system, calls = counted(lambda u: (residual(d, kern, u),
                                       tangent(d, kern, u)))
    E.strain = 2 * EPS
    newton(system, u, fixed, constraints=cons, jit=False)
    assert len(calls) == 2
    s2 = np.array(E.stress)
    E2 = Macro(strain=2 * EPS)
    _, s, _ = cell(bc, E2)
    assert np.allclose(s2, E2.stress) and np.allclose(s2, s)

@pytest.mark.parametrize("bc", ["periodic", "affine", "minimal"])
def test_macro_stress_round_trip(bc):
    """Laminate: strain -> stress -> the same strain, each condition."""
    E1 = Macro(strain=EPS)
    u1, s1, _ = cell(bc, E1)
    E2 = Macro(stress=E1.stress)
    u2, s2, _ = cell(bc, E2)
    assert np.allclose(E2.strain, EPS, atol=1e-10)
    assert np.allclose(E2.stress, E1.stress) and np.allclose(s2, s1)
    assert np.allclose(u2.data, u1.data, atol=1e-10)


def test_macro_mixed_uniaxial():
    """Homogeneous, uniaxial stress in x: plane strain Poisson effect."""
    E = Macro(strain=[[0.01, nan], [nan, nan]],
              stress=[[nan, 0.0], [0.0, 0.0]])
    cell("periodic", E, frac=2.0)
    eyy = -L1 / (L1 + 2 * M1) * 0.01
    assert np.allclose(E.strain, [[0.01, 0], [0, eyy]])
    Ep = 4 * M1 * (L1 + M1) / (L1 + 2 * M1)         # plane strain modulus
    assert np.allclose(E.stress, [[Ep * 0.01, 0], [0, 0]])


def test_minimal_kinematic_is_uniform_traction():
    """Stress-controlled average strain = traction sigma n, no constraint."""
    E = Macro(stress=[[1.0, 0.2], [0.2, -0.5]])
    u1, s1, _ = cell("minimal", E)
    d = u1.domain
    b = d.boundary
    x = np.asarray(d.coors)
    u = nField(d, [0.0, 0.0])
    o = np.flatnonzero(np.all(x == 0, axis=1))
    t = np.flatnonzero(np.all(x == [0, 1], axis=1))
    f = load(b, jnp.asarray(E.stress) @ b.normal)
    kern = energy(psi)
    u2 = newton(lambda u: (residual(d, kern, u) - f, tangent(d, kern, u)),
                u, np.r_[dofs(u, o), dofs(u, t, comps=[0])])
    assert np.allclose(u2.data, u1.data, atol=1e-10)
    assert np.allclose(mean_full(u2), E.strain, atol=1e-12)


def test_macro_ordering_of_compliances():
    """Stress control: minimal kinematic >= periodic >= affine strains."""
    sig = np.array([[1.0, 0.0], [0.0, 0.0]])
    exx = []
    for bc in ("minimal", "periodic", "affine"):
        E = Macro(stress=sig)
        cell(bc, E, n=6)
        exx.append(E.strain[0, 0])
    assert exx[0] >= exx[1] - 1e-12 and exx[1] >= exx[2] - 1e-12


@pytest.mark.parametrize("solver", SOLVERS)
def test_macro_solvers(solver):
    E = Macro(strain=[[0.01, nan], [nan, nan]],
              stress=[[nan, 0.1], [0.1, 0.0]])
    cell("periodic", E, solver=solver)
    E0 = Macro(strain=[[0.01, nan], [nan, nan]],
               stress=[[nan, 0.1], [0.1, 0.0]])
    cell("periodic", E0)
    assert np.allclose(E.strain, E0.strain, atol=1e-9)
    assert np.allclose(E.stress, E0.stress, atol=1e-8)


def test_macro_scalar_gradient():
    """Heat conduction: periodic, prescribed mean flux -> gradient."""
    d = shapes.rectangle(1, 1, 4, 4, "quad8")
    u = nField(d, 0.0)
    kern = energy(lambda u, gu, x: 0.5 * 2.0 * gu @ gu)    # k = 2
    G = Macro(flux=[1.0, -0.5], sym=False)                 # = k grad T
    ties = [Periodic("left", "right", macro=G),
            Periodic("bottom", "top", macro=G)]
    newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)), u,
           dofs(u, [0]), constraints=ties)
    assert np.allclose(G.grad, [0.5, -0.25])
    assert G.strain is G.grad and np.allclose(G.flux, [1.0, -0.5])


def test_macro_errors():
    with pytest.raises(ValueError, match="either"):
        Macro(strain=EPS, stress=EPS)
    with pytest.raises(ValueError, match="either"):
        Macro(strain=[[1.0, nan], [nan, nan]])
    with pytest.raises(ValueError, match="square"):
        Macro(strain=[1.0, 2.0])
    with pytest.raises(ValueError, match="once"):
        Macro(grad=EPS, strain=EPS)
    with pytest.raises(ValueError, match="components"):
        d = shapes.rectangle(1, 1, 2)
        newton(lambda u: (residual(d, energy(lambda u, gu, x: gu @ gu), u),
                          tangent(d, energy(lambda u, gu, x: gu @ gu), u)),
               nField(d, 0.0), (), constraints=[
                   Periodic("left", "right", macro=Macro(strain=EPS))])


def test_macro_array_and_jump_add():
    """macro=array is a fixed Macro; a jump adds to it."""
    E = Macro(strain=EPS)
    u1, s1, _ = cell("periodic", E)
    u2, s2, _ = cell("periodic", EPS)
    assert np.allclose(u2.data, u1.data) and np.allclose(s2, s1)
    d = shapes.rectangle(1, 1, 2)
    t = Periodic("left", "right", jump=[0.1, 0.0], macro=EPS)
    red = _Reduction([t], nField(d, [0.0, 0.0]), [])
    v = np.asarray(red.project(nField(d, [0.0, 0.0])).data)
    m, s = t.pairs(d)
    assert np.allclose(v[s] - v[m], [0.1, 0.0] + np.array([1.0, 0]) @ EPS.T)
    with pytest.raises(TypeError, match="macro="):
        Periodic("left", "right", jump=E)


def test_lagrange_macro_symmetry_check():
    """h not symmetric for a symmetric macro gradient: an error."""
    def h(u):
        return T.outer(u.onboundary, u.domain.boundary.normal).integrate()
    with pytest.raises(ValueError, match="not symmetric"):
        cell_lagrange(h, Macro(strain=EPS))
    # with sym=False (and the rotation fixed by the gauge H_yx = 0) fine
    E = Macro(strain=[[EPS[0, 0], nan], [0.0, EPS[1, 1]]],
              stress=[[nan, 0.1], [nan, nan]], sym=False)
    cell_lagrange(h, E)
    assert np.isclose(E.stress[0, 1], 0.1)


def cell_lagrange(h, E):
    d = shapes.rectangle(1, 1, 3, 3, "quad4")
    x = np.asarray(d.coors)
    u = nField(d, [0.0, 0.0])
    o = np.flatnonzero(np.all(x == 0, axis=1))
    kern = energy(psi)
    return newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
                  u, dofs(u, o), constraints=[Lagrange(h, macro=E)])


def test_recenter():
    """Cells under different conditions: the same placement after it."""
    # homogeneous: all conditions give eps (x - x_c) after recentering
    us = []
    for bc in ("periodic", "affine", "minimal"):
        E = Macro(strain=EPS)
        u, _, _ = cell(bc, E, frac=2.0)
        us.append(np.asarray(recenter(u, E).data))
    x = np.asarray(u.domain.coors) - 0.5
    for v in us:
        assert np.allclose(v, x @ EPS.T, atol=1e-12)
    # laminate: zero mean fluctuation and rotation, stress unchanged,
    # idempotent; a rigid motion added before is removed
    E = Macro(strain=EPS)
    u, s, _ = cell("periodic", E)
    rigid = u._new(u.data + jnp.asarray([0.3, -0.2])
                   + jnp.asarray(u.domain.coors) @ jnp.array(
                       [[0.0, -1e-3], [1e-3, 0.0]]).T)
    v = recenter(rigid, E)
    w = v._new(v.data - jnp.asarray(x) @ EPS.T)
    assert np.allclose(w.integrate(), 0, atol=1e-12)
    G = np.asarray(grad(w).integrate())
    assert np.allclose(G - G.T, 0, atol=1e-12)
    assert np.allclose(v.data, recenter(u, E).data, atol=1e-12)
    assert np.allclose(recenter(v, E).data, v.data, atol=1e-12)
    d = u.domain
    assert np.allclose(average_stress(residual(d, energy(psi), v)), s)
    # scalar field: only the mean is removed
    t = nField(d, 1.0 + np.asarray(d.coors)[:, 0])
    assert np.allclose(recenter(t, [1.0, 0.0]).data, x[:, 0])


# ### Hessian of the constraints
def counted(system):
    calls = []

    def f(u):
        calls.append(1)
        return system(u)
    return f, calls


def test_hessian_quadratic_convergence():
    """int u^2 = c: point form (Hessian) vs black box, same solution."""
    d = shapes.rectangle(1, 1, 4, 4, "quad8")
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    f = load(d, 1.0)
    fixed = dofs(nField(d, 0.0), "bottom")
    res = {}
    for name in ("box", "integral"):
        if name == "box":
            c = Lagrange(lambda u: (u.ongauss * u.ongauss).integrate() - 0.5)
        else:
            c = Lagrange.integral(d, lambda u, gu, x: u * u, value=0.5)
        sysf, calls = counted(lambda u: (residual(d, kern, u) - f,
                                         tangent(d, kern, u)))
        u0 = nField(d, 0.5).at["bottom"].set(0.0)   # B(0) = 0: start off
        u = newton(sysf, u0, fixed, constraints=[c], jit=False, maxiter=60)
        res[name] = (np.asarray(u.data), float(c.lam), len(calls))
    assert np.allclose(res["box"][0], res["integral"][0], atol=1e-8)
    assert np.isclose(res["box"][1], res["integral"][1])
    assert res["integral"][2] <= 6 < 8 <= res["box"][2]


def test_hessian_volume_constraint():
    """Neo-Hookean block stretched at constant volume: lam = pressure."""
    lam0, mu = 1.0, 1.0

    def psi(u, gu, x):
        F = T.eye(2) + gu
        J = T.det(F)
        return 0.5 * mu * (T.tr(F.T @ F) - 2 - 2 * jnp.log(J)) \
            + 0.5 * lam0 * jnp.log(J) ** 2

    d = shapes.rectangle(1, 1, 3, 3, "quad4")
    x = np.asarray(d.coors)
    u = nField(d, np.c_[0.3 * x[:, 0], 0 * x[:, 0]])
    fixed = np.r_[dofs(u, "left", comps=[0]), dofs(u, "right", comps=[0]),
                  dofs(u, "bottom", comps=[1])]
    kern = energy(psi)
    vol = Lagrange.integral(d, lambda u, gu, x: T.det(T.eye(2) + gu),
                            value=1.0)
    sysf, calls = counted(lambda u: (residual(d, kern, u),
                                     tangent(d, kern, u)))
    u = newton(sysf, u, fixed, constraints=[vol], jit=False)
    assert len(calls) <= 7
    J = np.asarray(grad(u).map(lambda g: T.det(T.eye(2) + g)).data)
    assert np.allclose(J, 1.0, atol=1e-8)       # homogeneous: J = 1 point-
    assert np.isclose(u["top"][:, 1].mean(), 1 / 1.3 - 1)   # wise


@pytest.mark.parametrize("solver", SOLVERS)
def test_hessian_on_boundary_domain(solver):
    """A constraint integrated over a boundary: patterns differ."""
    d = shapes.rectangle(1, 1, 4, 4, "quad8")
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    f = load(d, 1.0)
    b = d.boundary["top"]
    c = Lagrange.integral(b, lambda u, gu, x: u * u, value=0.2)
    sysf, calls = counted(lambda u: (residual(d, kern, u) - f,
                                     tangent(d, kern, u)))
    u0 = nField(d, 0.5).at["bottom"].set(0.0)
    u = newton(sysf, u0, dofs(u0, "bottom"), constraints=[c], jit=False,
               solver=solver)
    assert np.isclose(float(functional(b, lambda u, gu, x: u * u, u)), 0.2)
    assert np.isclose(float(c.lam), 0.0590169943749)
    assert len(calls) <= 6


def test_constraint_gradient_vanishes():
    d = shapes.rectangle(1, 1, 2, 2, "quad4")
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    u = nField(d, 0.0)
    system = lambda u: (residual(d, kern, u), tangent(d, kern, u))  # noqa
    c = Lagrange.integral(d, lambda u, gu, x: u * u, value=0.5)
    with pytest.raises(ValueError, match="vanishes"):
        newton(system, u, dofs(u, "bottom"), constraints=[c])
    # a constraint on fixed dofs only: no gradient on the unknowns
    c = Lagrange(lambda u: u["bottom"].sum() - 1.0)
    with pytest.raises(ValueError, match="component 0"):
        newton(system, u, dofs(u, "bottom"), constraints=[c])



# ### Dirichlet
def beam():
    d = shapes.rectangle(4, 1, 8, 2, "quad8")
    kern = energy(lambda u, gu, x: 0.5 * T.ddot(T.sym(gu), T.sym(gu))
                  + 0.25 * T.tr(gu) ** 2)
    f = load(d.boundary["right"], [0.0, -0.1])
    return d, kern, f, (lambda u: (residual(d, kern, u) - f,
                                   tangent(d, kern, u)))


def test_dirichlet_same_as_dofs():
    d, kern, f, system = beam()
    u0 = nField(d, [0.0, 0.0])
    ref = newton(system, u0, dofs(u0, "left"))
    clamp = Dirichlet("left")
    u = newton(system, u0, constraints=[clamp])
    assert np.allclose(u.data, ref.data)
    # the support forces balance the load
    assert clamp.reaction.shape == (len(d.ngroup("left")), 2)
    assert np.allclose(clamp.reaction.sum(0) + np.asarray(f.data).sum(0), 0)
    assert np.allclose(clamp.reaction,
                       np.asarray(residual(d, kern, u).data)[
                           d.ngroup("left")])


def test_dirichlet_values_comps_and_merging():
    d, kern, f, system = beam()
    x = np.asarray(d.coors)
    u0 = nField(d, [0.0, 0.0])
    left = Dirichlet(d.boundary["left"], comps=[0])          # domain key
    pin = Dirichlet([int(np.flatnonzero(np.all(x == 0, 1))[0])],
                    comps=1)
    pull = Dirichlet("right", value=lambda x: 0.01 * x[:, 1], comps=0)
    u = newton(system, u0, constraints=[left, pin, pull])
    ur = np.asarray(u["right"])
    assert np.allclose(ur[:, 0], 0.01 * x[d.ngroup("right"), 1])
    assert np.allclose(np.asarray(u["left"])[:, 0], 0)
    assert pull.reaction.shape == (len(d.ngroup("right")), 1)
    # mixed with fixed=: the same dofs; overlapping equal values fine
    u2 = newton(system, u0, dofs(u0, "left", comps=[0]),
                constraints=[left, Dirichlet("left", comps=[0]), pin,
                             pull])
    assert np.allclose(u2.data, u.data)
    # load stepping: change the value, solve again
    pull.value = lambda x: 0.02 * x[:, 1]
    u3 = newton(system, u, constraints=[left, pin, pull])
    assert np.allclose(np.asarray(u3["right"])[:, 0],
                       0.02 * x[d.ngroup("right"), 1])
    with pytest.raises(ValueError, match="differ"):
        newton(system, u0, constraints=[Dirichlet("left"),
                                        Dirichlet("left", value=1.0)])
    with pytest.raises(ValueError, match="out of range"):
        newton(system, u0, constraints=[Dirichlet("left", comps=[2])])


def test_dirichlet_with_ties():
    """Fixed values on a periodic cell: moved to the representatives."""
    d = shapes.rectangle(1, 1, 4, 4, "quad8")
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    f = load(d, d.xg.map(lambda x: jnp.sin(2 * pi * x[0])))
    bottom = Dirichlet("bottom")
    top = Dirichlet("top", value=1.0)
    u = newton(lambda u: (residual(d, kern, u) - f, tangent(d, kern, u)),
               nField(d, 0.0), constraints=[Periodic("left", "right"),
                                             bottom, top])
    assert np.allclose(u["top"], 1.0) and np.allclose(u["bottom"], 0.0)
    m, s = Periodic("left", "right").pairs(d)
    assert np.allclose(np.asarray(u.data)[s], np.asarray(u.data)[m])
    assert np.isclose(bottom.reaction.sum() + top.reaction.sum()
                      + np.asarray(f.data).sum(), 0)



def test_lifting_with_ties():
    """Stepped Dirichlet values on a periodic cell (linear): the lifting
    step is the solution, newton evaluates the system twice (the step
    and the check); the same as a solve from scratch."""
    d = shapes.rectangle(1, 1, 4, 4, "quad8")
    kern = energy(lambda u, gu, x: 0.5 * gu @ gu)
    f = load(d, d.xg.map(lambda x: jnp.sin(2 * pi * x[0])))
    top = Dirichlet("top", value=1.0)
    cons = [Periodic("left", "right"), Dirichlet("bottom"), top]
    system, calls = counted(
        lambda u: (residual(d, kern, u) - f, tangent(d, kern, u)))
    u = newton(system, nField(d, 0.0), constraints=cons)
    top.value = 2.0
    calls.clear()
    u = newton(system, u, constraints=cons, jit=False)
    assert len(calls) == 2
    assert np.allclose(u["top"], 2.0)
    ref = newton(system, nField(d, 0.0), constraints=cons)
    assert np.allclose(u.data, ref.data)

# ### Derivatives through newton with Macro unknowns (homogenization)
def lam_mu(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def laminate(bc, n=4):
    """
    Two-phase cell (phase 2 for x > 1/2, E2 and nu2 the args) under the
    macro strain of M (strain-controlled), condition bc: stress(eps, E2,
    nu2, solver) -> the macro stress, and the Macro.
    """
    from fempy.fields import eField
    d = shapes.rectangle(1, 1, n, n, "quad4")
    x = np.asarray(d.coors)
    two = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)[:, 0] > 0.5
    L, Mu = lam_mu(1.0, 0.3)

    def psi(u, gu, x, lam, mu):
        e = T.sym(gu)
        return 0.5 * lam * T.tr(e) ** 2 + mu * T.ddot(e, e)
    kern = energy(psi)

    def system(u, E2, nu2):
        L2, M2 = lam_mu(E2, nu2)
        lam = eField(d, jnp.where(two, L2, L))
        mu = eField(d, jnp.where(two, M2, Mu))
        return residual(d, kern, u, lam, mu), tangent(d, kern, u, lam, mu)
    u0 = nField(d, [0.0, 0.0])
    M = Macro(strain=np.zeros((2, 2)))
    fixed = dofs(u0, np.flatnonzero(np.all(x == 0, axis=1)))
    if bc == "periodic":
        cons = [Periodic("left", "right", macro=M),
                Periodic("bottom", "top", macro=M)]
    elif bc == "affine":
        cons, fixed = [Affine(d.boundary, macro=M)], ()
    else:                                           # minimal kinematic
        t = np.flatnonzero(np.all(x == [0, 1], axis=1))
        fixed = np.r_[fixed, dofs(u0, t, comps=[0])]
        cons = [Lagrange(mean_full, macro=M)]

    def stress(eps, E2=3.0, nu2=0.2, solver="scipy"):
        M.strain = eps
        u, out = newton(system, u0, fixed, constraints=cons,
                        args=(E2, nu2), solver=solver, return_macro=True)
        return out[M][1]
    return stress, M


def fd_stiffness(stress, eps, h=1e-6):
    """C_ijkl by central differences of the macro stress, symmetric
    strain perturbations."""
    C = np.zeros((2, 2, 2, 2))
    for k in range(2):
        for m in range(2):
            E = np.zeros((2, 2))
            E[k, m] += 0.5
            E[m, k] += 0.5
            C[..., k, m] = (stress(eps + h * E) - stress(eps - h * E)) / (2 * h)
    return C


@pytest.mark.parametrize("bc", ["periodic", "affine", "minimal"])
def test_macro_effective_stiffness(bc):
    """C = d sigma / d eps by jax.jacfwd through newton: finite
    differences, minor and major symmetry; a homogeneous cell: the
    material's C."""
    stress, M = laminate(bc)
    C = np.asarray(jax.jacfwd(stress)(EPS))
    assert np.allclose(C, fd_stiffness(stress, EPS), rtol=1e-7, atol=1e-9)
    assert np.allclose(C, C.transpose(0, 1, 3, 2))          # minor
    assert np.allclose(C, C.transpose(2, 3, 0, 1))          # major
    L, Mu = lam_mu(1.0, 0.3)
    I = np.eye(2)
    ref = L * np.einsum("ij,kl->ijkl", I, I) + Mu * (
        np.einsum("ik,jl->ijkl", I, I) + np.einsum("il,jk->ijkl", I, I))
    C1 = jax.jacfwd(lambda e: stress(e, 1.0, 0.3))(EPS)     # homogeneous
    assert np.allclose(C1, ref, atol=1e-10)


@pytest.mark.parametrize("bc", ["periodic", "minimal"])
def test_macro_stiffness_derivatives(bc):
    """dC/dE2 and dC/dnu2 (second order): forward over forward, reverse
    over forward, finite differences of C."""
    stress, M = laminate(bc)
    C = jax.jacfwd(stress)
    dC = jax.jacfwd(C, (1, 2))(EPS, 3.0, 0.2)
    dCr = jax.jacrev(C, (1, 2))(EPS, 3.0, 0.2)
    h = 1e-5
    fd = ((C(EPS, 3.0 + h, 0.2) - C(EPS, 3.0 - h, 0.2)) / (2 * h),
          (C(EPS, 3.0, 0.2 + h) - C(EPS, 3.0, 0.2 - h)) / (2 * h))
    for a, b, c in zip(dC, dCr, fd):
        assert np.allclose(a, c, rtol=1e-6, atol=1e-9)
        assert np.allclose(a, b, atol=1e-12)


def test_macro_controls_from_attributes():
    """Each solve reads the controlled values from the attributes (load
    steps); the returned (grad, flux) are the attributes set, concrete
    after a differentiated solve; mixed control: the strain from a given
    stress (compliance by jax.jacfwd)."""
    E = Macro(strain=EPS)
    u, s1, _ = cell("periodic", E)
    E.strain = 2 * EPS                              # a load step
    u, s2, _ = cell("periodic", E)
    assert np.allclose(s2, 2 * s1) and np.allclose(E.strain, 2 * EPS)
    E.strain = np.full((2, 2), np.nan)
    with pytest.raises(ValueError, match="NaN"):
        cell("periodic", E)
    stress, M = laminate("periodic")
    jax.jacfwd(stress)(EPS)
    assert isinstance(M.strain, np.ndarray) and np.allclose(M.strain, EPS)
    # mixed: strain given in xx, stress in xy and yy
    d = shapes.rectangle(1, 1, 4, 4, "quad4")
    x = np.asarray(d.coors)
    kern = energy(lambda u, gu, x, a: a * (0.5 * T.tr(T.sym(gu)) ** 2
                                           + T.ddot(T.sym(gu), T.sym(gu))))

    def system(u, a):
        return residual(d, kern, u, a), tangent(d, kern, u, a)
    u0 = nField(d, [0.0, 0.0])
    fixed = dofs(u0, np.flatnonzero(np.all(x == 0, axis=1)))
    nan = np.nan
    Mx = Macro(strain=[[0.01, nan], [nan, nan]],
               stress=[[nan, 0.0], [0.0, 0.0]])
    cons = [Periodic("left", "right", macro=Mx),
            Periodic("bottom", "top", macro=Mx)]

    def strain(H, a=1.0):           # H: eps_xx, sig_xy and sig_yy
        Mx.strain = Mx.stress = H
        u, out = newton(system, u0, fixed, constraints=cons, args=(a,),
                        return_macro=True)
        return out[Mx][0]
    H = np.array([[0.01, 0.0], [0.0, 0.0]])
    e = strain(H)
    u, out = newton(system, u0, fixed, constraints=cons, args=(1.0,),
                    return_macro=True)
    assert out[Mx][0] is Mx.strain and out[Mx][1] is Mx.stress
    assert np.allclose(e, Mx.strain)
    J = jax.jacfwd(strain)(H)
    h = 1e-6
    dH = np.array([[0, 0], [0, h]])
    fd = (strain(H + dH) - strain(H - dH)) / (2 * h)
    assert np.allclose(J[..., 1, 1], fd, rtol=1e-6, atol=1e-10)
    assert np.allclose(jax.jacfwd(strain, 1)(H, 1.0),
                       (strain(H, 1 + h) - strain(H, 1 - h)) / (2 * h),
                       rtol=1e-6, atol=1e-10)


@pytest.mark.parametrize("solver", SOLVERS)
def test_macro_stiffness_solvers(solver):
    """C and dC/dE2 (periodic) are the same with each solver."""
    stress, M = laminate("periodic")
    ref = jax.jacfwd(stress)(EPS)
    C = jax.jacfwd(lambda e: stress(e, solver=solver))(EPS)
    assert np.allclose(C, ref, rtol=1e-7, atol=1e-8 * np.abs(ref).max())
    ref = jax.jacfwd(jax.jacfwd(stress), 1)(EPS, 3.0)
    dC = jax.jacfwd(jax.jacfwd(lambda e, E2: stress(e, E2, solver=solver)),
                    1)(EPS, 3.0)
    assert np.allclose(dC, ref, rtol=1e-6, atol=1e-7 * np.abs(ref).max())


def test_macro_shape_derivative():
    """dC/ds of a periodic laminate whose interface moves by s (the cell
    boundary fixed): the moved mesh captured by system, second order
    through newton, vs finite differences of C."""
    from fempy.fields import eField
    d0 = shapes.rectangle(1, 1, 6, 6, "quad4")
    x0 = np.asarray(d0.coors)
    two = x0[np.asarray(d0.conec)].mean(1)[:, 0] > 0.5
    kern = energy(lambda u, gu, x, lam, mu: 0.5 * lam * T.tr(T.sym(gu)) ** 2
                  + mu * T.ddot(T.sym(gu), T.sym(gu)))
    lam = eField(d0, jnp.where(two, 3.0, 1.0))
    mu = eField(d0, jnp.where(two, 2.0, 0.7))
    u0 = nField(d0, [0.0, 0.0])
    fixed = dofs(u0, np.flatnonzero(np.all(x0 == 0, axis=1)))
    M = Macro(strain=np.zeros((2, 2)))
    ties = [Periodic("left", "right", macro=M),
            Periodic("bottom", "top", macro=M)]
    inner = (x0[:, 0] > 0) & (x0[:, 0] < 1)

    def stress(eps, s):
        bump = jnp.where(inner[:, None], s * np.sin(np.pi * x0[:, :1])
                         * jnp.array([1.0, 0.0]), 0.0)
        d = d0.move(bump)

        def system(u):
            return residual(d, kern, u, lam, mu), tangent(d, kern, u, lam, mu)
        M.strain = eps
        u, out = newton(system, u0, fixed, constraints=ties,
                        return_macro=True)
        return out[M][1]
    C = jax.jacfwd(stress)
    dC = jax.jacfwd(C, 1)(EPS, 0.1)
    h = 1e-5
    fd = (C(EPS, 0.1 + h) - C(EPS, 0.1 - h)) / (2 * h)
    assert np.allclose(dC, fd, rtol=1e-6, atol=1e-9)
    assert np.abs(dC).max() > 0.1


# ### The results held by the constraints, inside a differentiated function
def held_cell(kind, E2):
    """(a cell of two layers, the second of the modulus E2, under the
    constraints 'kind', what they hold: a function)."""
    from fempy import Mechanics, eField
    from fempy import materials as Ma
    d = shapes.rectangle(1, 1, 4, 3, "quad4")
    right = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)[:, 0] > 0.5
    law = Ma.Elastic(Ma.isotropic(eField(d, jnp.where(right, E2, 1.0)), 0.3))
    H = Macro(strain=EPS)
    corner = dofs(nField(d, [0.0, 0.0]), [0])
    if kind == "reaction":
        pull = Dirichlet("right", 0.01, comps=0)
        return Mechanics(d, law, constraints=[
            Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
            pull]), lambda: pull.reaction
    if kind == "minimal":
        from fempy.constraints import Minimal
        c = Minimal(d.boundary, H)
        return Mechanics(d, law, constraints=[c]), lambda: c.lam
    if kind == "lagrange":
        c = Lagrange(lambda u: u["right"].mean(0) - jnp.array([0.01, 0.0]))
        return Mechanics(d, law, constraints=[Dirichlet("left"), c]), \
            lambda: c.lam
    plane = "generalized" if kind == "generalized" else "strain"
    ties = [Periodic("left", "right", macro=H),
            Periodic("bottom", "top", macro=H)]
    return Mechanics(d, law, plane=plane, fixed=corner, constraints=ties), \
        lambda: ties[0].lam if kind == "tie" else H.flux


@pytest.mark.parametrize("kind", ["reaction", "tie", "lagrange", "minimal",
                                  "flux", "generalized"])
def test_held_results_differentiated(kind):
    """What the constraints hold after a solve (the reactions, the
    multipliers, a Macro's flux) has its derivatives where it is read
    inside the function differentiated: forward = reverse = finite
    differences (they were zero), the values those of a plain solve
    (with out-of-plane unknowns: they were not)."""
    def f(E2):
        m, held = held_cell(kind, E2)
        m.solve()
        return held()
    h = 1e-5
    fd = (np.asarray(f(3.0 + h)) - np.asarray(f(3.0 - h))) / (2 * h)
    v, dv = jax.jvp(f, (3.0,), (1.0,))
    assert np.abs(fd).max() > 1e-5
    assert np.allclose(v, f(3.0), atol=1e-12)
    assert np.allclose(dv, fd, rtol=1e-6, atol=1e-9)
    assert np.allclose(jax.jacrev(f)(3.0), fd, rtol=1e-6, atol=1e-9)
    # second order: the derivative of the traced value
    d2 = jax.jacfwd(jax.jacfwd(f))(3.0)
    fd2 = (np.asarray(jax.jacfwd(f)(3.0 + h)) -
           np.asarray(jax.jacfwd(f)(3.0 - h))) / (2 * h)
    assert np.allclose(d2, fd2, rtol=1e-5, atol=1e-8)


def test_held_results_plain_after():
    """After a differentiation the constraints hold plain arrays, those of
    the solve, also when they were read inside it, and the next solve
    starts from them."""
    from fempy import Mechanics
    from fempy import materials as Ma
    d = shapes.rectangle(1, 1, 3, 2, "quad4")
    pull = Dirichlet("right", 0.01, comps=0)
    H = Macro(strain=EPS)
    sides = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1), pull]

    def force(E):
        Mechanics(d, Ma.Elastic(Ma.isotropic(E, 0.3)),
                  constraints=sides).solve()
        return pull.reaction.sum()

    def flux(s, E):
        H.strain = s * EPS
        Mechanics(d, Ma.Elastic(Ma.isotropic(E, 0.3)), constraints=[
            Affine(d.boundary, H)]).solve()
        return H.flux[0, 0]
    plain = force(2.0)
    assert np.isclose(jax.grad(force)(2.0), plain / 2.0)
    assert type(pull.reaction) is np.ndarray
    assert np.isclose(pull.reaction.sum(), plain)
    one = flux(1.0, 2.0)
    assert np.allclose(jax.grad(flux, (0, 1))(1.5, 2.0), (one, 0.75 * one))
    assert type(H.flux) is np.ndarray and type(H.grad) is np.ndarray
    assert np.allclose(H.strain, 1.5 * EPS)
    # a later derivative by E alone: the plain strain of the last solve

    def again(E):
        Mechanics(d, Ma.Elastic(Ma.isotropic(E, 0.3)), constraints=[
            Affine(d.boundary, H)]).solve()
        return H.flux[0, 0]
    assert np.isclose(jax.grad(again)(2.0), 0.75 * one)
    assert np.isclose(again(2.0), 1.5 * one)


@pytest.mark.parametrize("control", ["strain", "stress"])
def test_macro_traced_control_over_steps(control):
    """A traced control given once, then several steps of an Analysis:
    its derivative is that of every step (it was lost after the first,
    the results of which are put into the same attributes)."""
    from fempy import Analysis, Mechanics
    from fempy import materials as Ma
    d = shapes.rectangle(1, 1, 3, 2, "quad4")
    fixed = dofs(nField(d, [0.0, 0.0]), [0])

    def f(s, n):
        H = Macro(**{control: EPS})
        setattr(H, control, s * EPS)
        an = Analysis(Mechanics(
            d, Ma.Elastic(Ma.isotropic(2.0, 0.3)), fixed=fixed,
            constraints=[Periodic("left", "right", macro=H),
                         Periodic("bottom", "top", macro=H)]))
        for i in range(n):
            an.step(i + 1.0)
        return an.u["right"][:, 0].sum()
    for n in (1, 3):
        assert np.isclose(jax.grad(f)(1.5, n), f(1.5, n) / 1.5)
        assert np.isclose(jax.jvp(lambda s: f(s, n), (1.5,), (1.0,))[1],
                          f(1.5, n) / 1.5)
