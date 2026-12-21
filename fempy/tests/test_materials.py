import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import materials as M
from fempy import shapes, tensor as T
from fempy.assembly import energy, load, residual, tangent
from fempy.fields import eField, nField
from fempy.pytree import Pytree
from fempy.solvers import dofs, newton

allc = np.allclose
E, NU, SY, H, HK = 200.0, 0.3, 0.25, 10.0, 5.0
ZERO = (jnp.zeros((3, 3)), jnp.array(0.0), jnp.zeros((3, 3)))


def sym_rand(rng, scale):
    a = rng.normal(size=(3, 3)) * scale
    return jnp.array(a + a.T)


# ### Stiffness tensors
def test_isotropic_and_voigt():
    C = M.isotropic(E, NU)
    lam, mu = E * NU / ((1 + NU) * (1 - 2 * NU)), E / (2 * (1 + NU))
    assert allc(C, T.isotropic(lam, mu, 3))
    assert allc(M.from_voigt(M.voigt(C)), C)
    assert allc(M.bulk(1.0) + M.shear(1.0), T.isotropic(1 - 2 / 3, 1.0, 3))


def test_orthotropic_constants():
    """The compliance of orthotropic(...) holds the engineering constants;
    transversely isotropic: invariant under rotations about axis 1."""
    c = dict(E1=10.0, E2=2.0, E3=3.0, nu12=0.25, nu13=0.2, nu23=0.3,
             G12=1.5, G13=1.2, G23=0.8)
    S = np.linalg.inv(np.asarray(M.voigt(M.orthotropic(**c))))
    assert allc(1 / np.diag(S), [c["E1"], c["E2"], c["E3"], c["G23"],
                                 c["G13"], c["G12"]])
    assert allc([-S[0, 1] * c["E1"], -S[0, 2] * c["E1"],
                 -S[1, 2] * c["E2"]], [c["nu12"], c["nu13"], c["nu23"]])
    C = M.transversely_isotropic(10.0, 1.0, 0.25, 0.3, 0.6)
    assert allc(M.rotate(C, M.rotation(0.7, axis=(1, 0, 0))), C)
    Cr = M.rotate(C, M.rotation(np.pi / 2))         # axis 1 -> y
    assert allc(Cr[1, 1, 1, 1], C[0, 0, 0, 0])
    assert allc(Cr, Cr.transpose(1, 0, 2, 3))
    assert allc(Cr, Cr.transpose(2, 3, 0, 1))


# ### Elastic in assembly
def cantilever():
    d = shapes.rectangle(2, 1, 8, 4, "quad4")
    u0 = nField(d, [0.0, 0.0])
    return d, u0, dofs(u0, "left"), load(d.boundary["right"], [0.0, -0.01])


def solve(d, mat, u0, fixed, f, state=()):
    return newton(lambda u: (M.residual(d, mat, u, state) - f,
                             M.tangent(d, mat, u, state)), u0, fixed)


def test_elastic():
    """Isotropic: the energy kernel's solution; two phases by a field of C
    or by subdomains alike; d/dE through newton."""
    d, u0, fixed, f = cantilever()
    u = solve(d, M.Elastic(M.isotropic(2.0, NU)), u0, fixed, f)
    lam, mu = 2.0 * NU / ((1 + NU) * (1 - 2 * NU)), 2.0 / (2 * (1 + NU))
    kern = energy(lambda u, gu, x: 0.5 * lam * T.tr(T.sym(gu)) ** 2
                  + mu * T.ddot(T.sym(gu), T.sym(gu)))
    ref = newton(lambda u: (residual(d, kern, u) - f, tangent(d, kern, u)),
                 u0, fixed)
    assert allc(u.data, ref.data)
    two = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)[:, 0] > 1
    Cf = M.rotate(M.transversely_isotropic(10.0, 1.0, 0.25, 0.3, 0.6),
                  M.rotation(0.5))
    Cm = M.isotropic(1.0, NU)
    mat = M.Elastic(eField(d, jnp.where(two[:, None, None, None, None], Cf,
                                        Cm)))
    ua = solve(d, mat, u0, fixed, f)
    d2 = d.with_groups(egroups={"m": np.flatnonzero(~two),
                                "f": np.flatnonzero(two)})
    dm, df = d2.subdomain("m"), d2.subdomain("f")
    mm, mf = M.Elastic(Cm), M.Elastic(Cf)
    ub = newton(lambda u: (M.residual(dm, mm, u) + M.residual(df, mf, u) - f,
                           M.tangent(dm, mm, u) + M.tangent(df, mf, u)),
                u0, fixed)
    assert allc(ua.data, ub.data)
    assert M.stress(d, mat, ua).data.shape == (d.nelem, d.ngauss, 3, 3)

    def tip(E):
        return solve(d, M.Elastic(M.isotropic(E, NU)), u0, fixed,
                     f).data[:, 1].min()
    assert allc(jax.grad(tip)(2.0), -tip(2.0) / 2.0)


# ### Plasticity at a point
def closed_j2(eps, ep0, k0, b0):
    """J2 radial return, linear isotropic + kinematic hardening."""
    K, mu = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
    xi = 2 * mu * T.dev(eps - ep0) - b0
    norm = jnp.sqrt(jnp.sum(xi * xi) + 1e-30)
    f = jnp.sqrt(1.5) * norm - (SY + H * k0)
    dg = jnp.where(f > 0, f / (3 * mu + H + HK), 0.0)
    n = xi / norm
    ep = ep0 + jnp.sqrt(1.5) * dg * n
    sig = K * T.tr(eps) * jnp.eye(3) + 2 * mu * T.dev(eps - ep)
    return sig, (ep, k0 + dg, b0 + jnp.sqrt(2 / 3) * HK * dg * n)


def test_plastic_j2_closed_form():
    """The generic return map with Mises: the closed form (stress, state,
    consistent tangent on symmetric strains)."""
    mat = M.Plastic(M.isotropic(E, NU), M.Mises(SY), H=H, Hk=HK)
    rng = np.random.default_rng(0)

    def symm(C):
        return 0.5 * (C + C.transpose(0, 1, 3, 2))
    for _ in range(10):
        eps = sym_rand(rng, 2e-3)
        st = (T.dev(sym_rand(rng, 5e-4)), jnp.array(1e-3),
              T.dev(sym_rand(rng, 1e-2)))
        s1, n1 = mat.stress(eps, st)
        s2, n2 = closed_j2(eps, *st)
        assert allc(s1, s2, atol=1e-12)
        for a, b in zip(n1, n2):
            assert allc(a, b, atol=1e-14)
        C1 = jax.jacfwd(lambda e: mat.stress(e, st)[0])(eps)
        C2 = jax.jacfwd(lambda e: closed_j2(e, *st)[0])(eps)
        assert allc(symm(C1), symm(C2), atol=1e-9 * float(jnp.abs(C2).max()))


@jax.jit
def _uniaxial(mat, s11, unit):
    def strain(x):
        e = x.reshape(3, 3)
        return 0.5 * (e + e.T)

    def res(x):
        e = x.reshape(3, 3)
        s = mat.stress(strain(x), ZERO)[0]
        return (s - s11 * unit).reshape(-1) + (e - e.T).reshape(-1)

    def step(_, x):
        return x - jnp.linalg.lstsq(jax.jacfwd(res)(x), res(x))[0]
    return strain(jax.lax.fori_loop(0, 30, step, jnp.zeros(9)))


def uniaxial(mat, s11, direction=0):
    """The strain of uniaxial stress s11 along an axis at a point (the
    other stresses zero, Newton iterations on the strain)."""
    unit = jnp.zeros((3, 3)).at[direction, direction].set(1.0)
    return _uniaxial(mat, s11, unit)


def plastic_strain(mat, s11, direction=0):
    e = uniaxial(mat, s11, direction=direction)
    return float(jnp.abs(mat.stress(e, ZERO)[1][0]).max())


@pytest.mark.parametrize("crit", [M.Hill48(SY), M.DruckerPrager(SY,
                                                                alpha=0.0)])
def test_criteria_reduce_to_mises(crit):
    mises = M.Plastic(M.isotropic(E, NU), M.Mises(SY), H=H, Hk=HK)
    mat = M.Plastic(M.isotropic(E, NU), crit, H=H, Hk=HK)
    eps = jnp.diag(jnp.array([3e-3, -1e-3, -1e-3])) + 5e-4
    assert allc(mat.stress(eps, ZERO)[0], mises.stress(eps, ZERO)[0])


def test_hill48_yield_stresses():
    """Uniaxial yield along axis 1 at R11 sy, along 2 at R22 sy; rotated
    by Q (90 degrees about z) the two exchange."""
    crit = M.Hill48(SY, R11=1.4, R22=0.8, R33=1.0)
    mat = M.Plastic(M.isotropic(E, NU), crit)
    for direction, R in ((0, 1.4), (1, 0.8)):
        assert plastic_strain(mat, 0.99 * R * SY, direction) == 0
        assert plastic_strain(mat, 1.01 * R * SY, direction) > 0
    rot = M.Plastic(M.isotropic(E, NU), M.Hill48(
        SY, R11=1.4, R22=0.8, R33=1.0, Q=M.rotation(np.pi / 2)))
    assert plastic_strain(rot, 0.99 * 0.8 * SY, 0) == 0
    assert plastic_strain(rot, 1.01 * 0.8 * SY, 0) > 0


def test_drucker_prager():
    """Tension yields at sy / (1 + alpha), compression at sy / (1 -
    alpha); a potential without dilatancy (non-associated): isochoric
    plastic flow, the associated one dilates."""
    a = 0.2
    mat = M.Plastic(M.isotropic(E, NU), M.DruckerPrager(SY, alpha=a))
    for s, lim in ((1, SY / (1 + a)), (-1, SY / (1 - a))):
        assert plastic_strain(mat, 0.99 * s * lim) == 0
        assert plastic_strain(mat, 1.01 * s * lim) > 0
    eps = jnp.diag(jnp.array([3e-3, -1e-3, -1e-3]))
    na = M.Plastic(M.isotropic(E, NU), M.DruckerPrager(SY, alpha=a),
                   M.DruckerPrager(alpha=0.0))
    assert abs(float(T.tr(na.stress(eps, ZERO)[1][0]))) < 1e-14
    assert float(T.tr(mat.stress(eps, ZERO)[1][0])) > 1e-6


def _fd_tangent(f, e, h=1e-7):
    cols = [(f(e + h * d) - f(e - h * d)) / (2 * h)
            for d in jnp.eye(9).reshape(9, 3, 3)]
    return jnp.stack(cols, -1).reshape(3, 3, 3, 3)


def _pq(sig):
    s = T.dev(sig)
    return float(T.tr(sig)) / 3, float(jnp.sqrt(1.5 * jnp.sum(s * s)))


@pytest.mark.parametrize("ret", ["closed", "newton"])
def test_drucker_prager_apex(ret):
    """Beyond the apex (tension): the exact return to it, sigma - beta =
    p_a I, f = 0, kappa = tr(d eps_p) / (3 alpha_g); with isotropic and
    kinematic hardening and non-associated flow. A hydrostatic strain
    plus shear t: the apex up to t* = G / (6 sqrt(3) K alpha^2)
    (associated, perfect), the cone beyond; the stress continuous, the
    tangent = finite differences on both sides (zero at the apex), the
    reverse = the forward one. The closed-form return and the local
    Newton's."""
    def Plastic(*a, **kw):
        law = M.Plastic(*a, **kw)
        return law if ret == "closed" else _newton(law)
    a, K, G = 0.3, E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
    pa = SY / (3 * a)
    eh = 2 * pa / (3 * K) * jnp.eye(3)
    shear = jnp.array([[0, 1, 0], [1, 0, 0], [0, 0, 0.0]]) * SY / G
    triax = jnp.diag(jnp.array([7.0, 4.0, 4.0])) * SY / E
    for kw in ({}, dict(H=H), dict(Hk=HK), dict(H=H, Hk=HK),
               dict(g=M.DruckerPrager(alpha=0.1))):
        mat = Plastic(M.isotropic(E, NU), M.DruckerPrager(SY, alpha=a),
                        **kw)
        ag = kw["g"].alpha if "g" in kw else a
        for e in (eh, eh + 0.1 * shear, triax):
            sig, (ep, kappa, beta) = mat.stress(e, ZERO)
            p, q = _pq(sig - beta)
            assert q < 1e-9 * SY and kappa > 0
            assert allc(3 * a * p, SY + mat.H * kappa, rtol=1e-12)
            assert allc(kappa, T.tr(ep) / (3 * ag), rtol=1e-12)
    mat = Plastic(M.isotropic(E, NU), M.DruckerPrager(SY, alpha=a))
    f = jax.jit(lambda e: mat.stress(e, ZERO)[0])
    D = jax.jit(jax.jacfwd(f))
    Dr = jax.jit(jax.jacrev(f))
    ts = G / (6 * np.sqrt(3) * K * a ** 2)
    for t, apex in ((0.99 * ts, True), (1.01 * ts, False)):
        e = eh + t * shear
        assert (_pq(f(e))[1] < 1e-9 * SY) == apex
        assert allc(D(e), _fd_tangent(f, e), atol=1e-6)
        assert allc(Dr(e), D(e), atol=1e-9)
    assert float(jnp.abs(D(eh + 0.99 * ts * shear)).max()) < 1e-12
    qs = [_pq(f(eh + t * shear))[1] for t in np.linspace(0, 2 * ts, 41)]
    dq = np.abs(np.diff(qs))            # continuous: no jump at t*
    assert dq.max() <= 1.001 * dq[-1]
    hard = Plastic(M.isotropic(E, NU), M.DruckerPrager(SY, alpha=a),
                     M.DruckerPrager(alpha=0.1), H=H, Hk=HK)
    g = jax.jit(lambda e: hard.stress(e, ZERO)[0])
    for e in (triax, eh + 0.3 * shear):
        assert allc(jax.jacfwd(g)(e), _fd_tangent(g, e), atol=1e-6)
        assert allc(jax.jacrev(g)(e), jax.jacfwd(g)(e), atol=1e-9)


def _newton(law):
    """The law with the local Newton return (C taken as unknown)."""
    return law.replace(isotropic=None)


@pytest.mark.parametrize("kind", ["associated", "psi", "psi 0", "psi 0 H",
                                  "hardening", "cohesionless", "alpha",
                                  "mises"])
def test_closed_form_returns(kind):
    """DruckerPrager (potential None or DruckerPrager) and Mises with an
    isotropic C: the return in closed form (the cone or Mises radially,
    the apex) = the local Newton's at random strains and states (the
    elastic region, the cone and the apex each reached): the stress,
    the state and the tangent; the reverse tangent = the forward one."""
    c, phi = 0.1, np.radians(30)
    C = M.isotropic(E, NU)
    dp = M.DruckerPrager(c, phi)
    mat = {"associated": lambda: M.Plastic(C, dp),
           "psi": lambda: M.Plastic(C, dp, M.DruckerPrager(
               phi=np.radians(10))),
           "psi 0": lambda: M.Plastic(C, dp, M.DruckerPrager(phi=0.0)),
           "psi 0 H": lambda: M.Plastic(C, dp, M.DruckerPrager(phi=0.0),
                                        H=H),
           "hardening": lambda: M.Plastic(C, dp, M.DruckerPrager(
               phi=np.radians(10)), H=H, Hk=HK),
           "cohesionless": lambda: M.Plastic(C, M.DruckerPrager(0.0, phi),
                                             M.DruckerPrager(
                                                 phi=np.radians(5))),
           "alpha": lambda: M.Plastic(C, M.DruckerPrager(c, alpha=0.3),
                                      H=H),
           "mises": lambda: M.Plastic(C, M.Mises(SY), H=H, Hk=HK)}[kind]()
    assert mat.isotropic is True
    new = _newton(mat)
    crit, pot = mat.surfaces()
    assert crit.return_map(mat, ZERO[0], ZERO, mat.g) is not None
    assert crit.return_map(new, ZERO[0], ZERO, new.g) is None
    K = E / (3 * (1 - 2 * NU))
    pa = c / (3 * crit.pressure) if kind != "mises" else 0.0
    rng = np.random.default_rng(5)
    eps, states = [], []
    for k in range(300):
        h = rng.uniform(-1.0, 3.0) * pa / (3 * K)
        e = sym_rand(rng, 10.0 ** rng.uniform(-5, -2)) + h * jnp.eye(3)
        b = sym_rand(rng, 1e-2) if mat.Hk else jnp.zeros((3, 3))
        eps.append(e)
        states.append((sym_rand(rng, 2e-4 if kind == "mises" else 1e-3),
                       jnp.asarray(abs(rng.normal()) * 1e-3), b))
    eps = jnp.stack(eps)
    states = jax.tree_util.tree_map(lambda *a: jnp.stack(a), *states)

    def run(law):
        f = lambda e, st: law.stress(e, st)
        D = jax.jacfwd(lambda e, st: law.stress(e, st)[0])
        return jax.jit(jax.vmap(f))(eps, states), \
            jax.jit(jax.vmap(D))(eps, states)
    (s1, n1), D1 = run(mat)
    (s2, n2), D2 = run(new)
    sc = float(jnp.abs(s2).max())
    assert allc(s1, s2, rtol=0, atol=1e-10 * sc)
    for a, b in zip(n1, n2):
        assert allc(a, b, rtol=1e-9, atol=1e-12)
    assert allc(D1, D2, rtol=0, atol=1e-7 * float(jnp.abs(D2).max()))
    dk = n1[1] - states[1]
    q = jax.vmap(lambda x: jnp.sqrt(1.5 * jnp.sum(T.dev(x) ** 2)))(
        s1 - n1[2])
    regions = {"elastic": int(jnp.sum(dk == 0)),
               "cone": int(jnp.sum((dk > 0) & (q > 1e-9 * sc))),
               "apex": int(jnp.sum((dk > 0) & (q <= 1e-9 * sc)))}
    want = {"elastic", "cone"} | (set() if kind == "mises" else {"apex"})
    assert {k for k, v in regions.items() if v} >= want, regions
    Sr = jax.jit(jax.vmap(jax.jacrev(lambda e, st: mat.stress(e, st)[0])))
    assert allc(Sr(eps, states), D1, rtol=0,
                atol=1e-9 * float(jnp.abs(D1).max()))


def test_closed_form_applies():
    """The closed-form return only for a C known isotropic and circular
    potentials of the surface's kind: an anisotropic C, a C traced at
    construction (AD in E) not made by isotropic() and a Mises potential
    of a DruckerPrager surface take the local Newton (the same result
    for a traced isotropic C, and its derivative); a traced C made by
    isotropic() keeps the closed form (the same derivative)."""
    dp = M.DruckerPrager(0.1, np.radians(30))
    C = M.isotropic(E, NU)
    aniso = C.at[0, 0, 0, 0].multiply(1.5)
    assert M.Plastic(aniso, dp).isotropic is False
    law = M.Plastic(C, dp, M.Mises())
    assert law.f.return_map(law, ZERO[0], ZERO, law.g) is None
    e = jnp.diag(jnp.array([4e-3, -1e-3, -2e-3]))

    def stress(E_):
        law = M.Plastic(1.0 * M.isotropic(E_, NU), dp)
        assert law.isotropic is None            # (not isotropic()'s C)
        return law.stress(e, ZERO)[0]

    def closed(E_):
        law = M.Plastic(M.isotropic(E_, NU), dp)
        assert law.isotropic is True            # (traced too)
        return law.stress(e, ZERO)[0]
    assert allc(jax.jit(stress)(E), closed(E), rtol=1e-12)
    assert allc(jax.jit(closed)(E), closed(E), rtol=1e-14)
    h = 1e-3 * E
    fd = (closed(E + h) - closed(E - h)) / (2 * h)
    assert allc(jax.jacfwd(stress)(E), fd, rtol=1e-6, atol=1e-12)
    assert allc(jax.jacfwd(closed)(E), jax.jacfwd(stress)(E), rtol=1e-10,
                atol=1e-15)
    from fempy.materials import _MADE_ISOTROPIC
    n = len(_MADE_ISOTROPIC)
    C2 = M.isotropic(1.0, 0.25)         # (recorded while it lives)
    assert len(_MADE_ISOTROPIC) == n + 1
    del C2
    assert len(_MADE_ISOTROPIC) == n


def test_return_at_round_off():
    """A point of the footing (large plastic strains, the trial far in
    tension, the return just above the apex: q / q_trial ~ 4e-5): the
    flow residual's round-off (s / q) above the local tol; its floor
    accepted, not a failure (NaN): the radial (exact) solution, on the
    surface, the tangent finite (forward = reverse)."""
    eps = jnp.array([[2.7427910110224087, 2.0366571349665548, 0.0],
                     [2.0366571349665548, -0.21899139838937476, 0.0],
                     [0.0, 0.0, 0.0]])
    ep0 = jnp.array([[2.6119483585117123, 1.9224063770756072, 0.0],
                     [1.9224063770756072, -0.22957580680800713, 0.0],
                     [0.0, 0.0, 0.007884173582863729]])
    state = (ep0, jnp.array(2.8727310615144557), jnp.zeros((3, 3)))
    law = _newton(M.Plastic(M.isotropic(1000.0, 0.3),
                            M.DruckerPrager(1.0, np.radians(30))))
    sig, (ep, kappa, _) = law.stress(eps, state)
    closed = M.Plastic(law.C, law.f).stress(eps, state)
    assert allc(closed[0], sig, rtol=1e-9, atol=1e-12)
    x0 = law._radial(eps, state, T.ddot(law.C, eps - ep0), *law.surfaces())
    assert allc(kappa - state[1], x0[9], rtol=1e-12)
    assert abs(float(law.f.equivalent(sig) - 1.0)) < 1e-12
    D = jax.jacfwd(lambda e: law.stress(e, state)[0])(eps)
    assert jnp.all(jnp.isfinite(D))
    assert allc(jax.jacrev(lambda e: law.stress(e, state)[0])(eps), D,
                rtol=1e-9, atol=1e-9)


def _principal(p, q, theta):
    """Principal stresses (tension positive) of the paper's p = (s1 +
    s3) / 2, q = (s1 - s3) / 2 (compression positive) and Lode angle."""
    a = jnp.sqrt(3.0) * jnp.tan(theta)
    return -jnp.stack([p + q, p - a * q, p - q])


def test_drucker_prager_fits():
    """Fits to Mohr-Coulomb (Wojciechowski 2018): theta0 = pi/6 (the
    compression corners) gives MC's uniaxial compression strength,
    -pi/6 its tension strength; the DP strength / MC's (A) over the
    Lode angles and phi: the paper's Table 1 ranges, 1 on average at
    4.22 degrees; phi -> 0: Tresca's (sy = 2 c, plane strain sqrt(3)
    c); derivatives in c, phi, psi = finite differences."""
    c, phi = 0.1, np.radians(30)
    s = np.sin(phi)
    for fit, sgn, lim in (("compression", -1, 2 * c * np.cos(phi) / (1 - s)),
                          ("extension", 1, 2 * c * np.cos(phi) / (1 + s)),
                          (np.pi / 6, -1, 2 * c * np.cos(phi) / (1 - s))):
        mat = M.Plastic(M.isotropic(E, NU), M.DruckerPrager(c, phi, fit=fit))
        assert plastic_strain(mat, 0.99 * sgn * lim) == 0
        assert plastic_strain(mat, 1.01 * sgn * lim) > 0
    th = jnp.radians(jnp.linspace(-30, 30, 61))
    ph = jnp.radians(jnp.linspace(0, 90, 61))

    def ratio(fit):         # A = q_DP / q_MC (at p = c: any p)
        def one(t, f):
            m = M.DruckerPrager(c, f, fit=fit)
            g = lambda q: m.equivalent(jnp.diag(_principal(c, q, t))) \
                - c                                 # (linear in q)
            qmc = c * (jnp.sin(f) + jnp.cos(f))
            return -g(0.0) / (g(1.0) - g(0.0)) / qmc
        return jax.vmap(jax.vmap(one, (0, None)), (None, 0))(th, ph)
    for fit, lo, hi in (("extension", 0.6, 1.155), (0.0, 0.672, 1.217),
                        ("compression", 1.0, 3.0), ("inscribed", 0.6, 1.0)):
        A = ratio(fit)
        assert allc([A.min(), A.max()], [lo, hi], atol=2e-3)
    A = ratio("average")
    assert abs(float(jnp.mean((A[1:] + A[:-1]) / 2)) - 1) < 2e-3
    for fit, k in (("compression", 2), ("extension", 2),
                   ("plane_strain", np.sqrt(3)), ("average", None)):
        alpha, kk = M.DruckerPrager(c, 0.0, fit=fit).cone()
        assert alpha == 0
        if k is not None:
            assert allc(kk, k)
    g = M.DruckerPrager(phi=np.radians(10), fit="compression")
    assert allc(g.cone()[0], 2 * np.sin(np.radians(10))
                / (3 - np.sin(np.radians(10))))
    eps = jnp.diag(jnp.array([3e-3, -1e-3, -2e-3]))

    def sig(x, i=0):
        return M.Plastic(M.isotropic(E, NU), M.DruckerPrager(x[0], x[1]),
                         M.DruckerPrager(phi=x[2]), H=H).stress(eps, ZERO)[i]
    x = jnp.array([c, phi, np.radians(10)])
    assert float(sig(x, 1)[1]) > 0                     # (plastic there)
    h = 1e-6
    fd = jnp.stack([(sig(x + h * d) - sig(x - h * d)) / (2 * h)
                    for d in jnp.eye(3)], -1)
    assert allc(jax.jacfwd(sig)(x), fd, rtol=1e-6, atol=1e-9)
    with pytest.raises(ValueError, match="fit 'outer'"):
        M.DruckerPrager(c, phi, fit="outer")


@pytest.mark.parametrize("psi", [30.0, 0.0, 12.0])
def test_drucker_prager_plane_strain_fit(psi):
    """The plane-strain fit: a point in plane strain (eps_zz = 0) driven
    to steady plastic flow (in-plane, the dilatancy of MC: sin(psi))
    ends on MC in its plane: (s1 - s3) + (s1 + s3) sin(phi) = 2 c
    cos(phi), for associated, isochoric and between."""
    c, phi, psi = 0.1, np.radians(30), np.radians(psi)
    mat = M.Plastic(M.isotropic(E, NU), M.DruckerPrager(c, phi),
                    M.DruckerPrager(phi=psi))
    stress = jax.jit(mat.stress)
    s = np.sin(psi)
    flow = jnp.diag(jnp.array([1 + s, -(1 - s), 0.0]))
    eps = jnp.diag(jnp.array([-1.0, -1.0, 0.0])) * c / E      # (compressed)
    state = ZERO
    for k in range(16):             # (steady: geometric, ~5 x a step)
        eps = eps + 0.05 * c * flow
        ep0 = state[0]
        sig, state = stress(eps, state)
    s1, s3 = float(sig[0, 0]), float(sig[1, 1])
    f = (s1 - s3) + (s1 + s3) * np.sin(phi) - 2 * c * np.cos(phi)
    assert abs(f) < 1e-10 * c and s3 < 0
    assert abs(float(state[0][2, 2] - ep0[2, 2])) < 1e-13   # (steady)


def test_plastic_surfaces():
    """Plastic(C, f, g): f a yield surface with its strength, g its
    shape only; a plane-strain DruckerPrager f takes its Lode angle from
    g's dilatancy angle (0 for Mises; f's own when associated); a
    plane-strain f with a raw-alpha g, no strength, phi and alpha
    together: errors; the derivative in the surface's angle (a leaf of
    the law) = finite differences."""
    C, c, phi = M.isotropic(E, NU), 0.1, np.radians(30)
    t0 = lambda psi: -np.arctan(np.sin(psi) / np.sqrt(3))
    for g, psi in ((None, phi), (M.DruckerPrager(phi=0.2), 0.2),
                   (M.MohrCoulomb(phi=0.1), 0.1), (M.Mises(), 0.0)):
        f, _ = M.Plastic(C, M.DruckerPrager(c, phi), g).surfaces()
        assert allc(f.theta0(), t0(psi))
    f, g = M.Plastic(C, M.DruckerPrager(c, phi, fit="compression"),
                     M.DruckerPrager(phi=0.2)).surfaces()
    assert allc(f.theta0(), np.pi / 6) and allc(g.theta0(), t0(0.2))
    with pytest.raises(ValueError, match="dilatancy angle of g"):
        M.Plastic(C, M.DruckerPrager(c, phi), M.DruckerPrager(alpha=0.1))
    M.Plastic(C, M.DruckerPrager(c, phi, fit=0.0), M.DruckerPrager(alpha=0.1))
    for f in (M.Mises(), M.MohrCoulomb(phi=phi), 250.0):
        with pytest.raises(ValueError, match="strength"):
            M.Plastic(C, f)
    for kw in ({}, dict(phi=phi, alpha=0.1)):
        with pytest.raises(ValueError, match="phi or alpha"):
            M.DruckerPrager(c, **kw)
    with pytest.raises(ValueError, match="phi is required"):
        M.MohrCoulomb(c)
    eps = jnp.diag(jnp.array([3e-3, -1e-3, -2e-3]))
    for law in (M.Plastic(C, M.DruckerPrager(c, phi), M.DruckerPrager(
            phi=0.1)), M.Plastic(C, M.MohrCoulomb(c, phi))):
        assert float(law.stress(eps, ZERO)[1][1]) > 0      # (plastic)
        s = lambda a: law.replace(f=law.f.replace(phi=a)).stress(
            eps, ZERO)[0]
        h = 1e-6
        assert allc(jax.jacfwd(s)(phi), (s(phi + h) - s(phi - h)) / (2 * h),
                    rtol=1e-6, atol=1e-9)


def _mc_exact(sig, phi):
    s1, s2, s3 = jnp.sort(jnp.linalg.eigvalsh(sig))[::-1]
    return ((s1 - s3) + (s1 + s3) * jnp.sin(phi)) / (2 * jnp.cos(phi))


def test_mohr_coulomb_criterion():
    """The smooth Mohr-Coulomb: theta = +-pi/6 in triaxial compression
    and extension (tension positive); exactly MC within theta_t
    (Tresca at phi = 0); beyond, D(theta) continuous to its second
    derivative at theta_t, zero slope at the edges, the deviatoric
    section convex; the strength at the edges below MC's (uniaxial,
    phi = 30 degrees: 5.3 % in compression, 0.6 % in tension); finite
    derivatives at triaxial and hydrostatic states; the dual norm =
    the maximum over deviators."""
    rot = M.rotation(0.7, (1.0, 2.0, 0.5))
    full = lambda p3: rot @ jnp.diag(jnp.asarray(p3, float)) @ rot.T
    assert allc(M._lode_sin3(T.dev(full([1, 1, -2]))), 1)
    assert allc(M._lode_sin3(T.dev(full([2, -1, -1]))), -1)
    rng = np.random.default_rng(0)
    for deg in (0.0, 30.0):
        phi = np.radians(deg)
        mc = M.MohrCoulomb(phi=phi, corners="smooth")
        n = 0
        for p3 in rng.normal(size=(300, 3)):
            if abs(M._lode_sin3(T.dev(full(p3)))) < np.sin(3 * mc.theta_t):
                assert allc(mc.equivalent(full(p3)), _mc_exact(full(p3),
                                                               phi),
                            rtol=1e-12)
                n += 1
        assert n > 200
    phi = np.radians(30)
    mc = M.MohrCoulomb(phi=phi, corners="smooth")
    for p3, loss in (([0, 0, -1], 0.0535), ([1, 0, 0], 0.0062)):
        ratio = _mc_exact(full(p3), phi) / mc.equivalent(full(p3))
        assert allc(ratio, 1 - loss, atol=5e-4)        # (below MC)
    for deg in (0.0, 30.0, 60.0, 85.0):
        m = M.MohrCoulomb(phi=np.radians(deg), corners="smooth")
        h = lambda t: m._D(jnp.sin(3 * t))
        dh, ddh = jax.grad(h), jax.grad(jax.grad(h))
        for tt in (m.theta_t, -m.theta_t):
            for f in (h, dh, ddh):
                assert allc(f(tt - 1e-9), f(tt + 1e-9), atol=1e-6)
        assert allc([dh(np.pi / 6), dh(-np.pi / 6)], 0, atol=1e-12)
        t = jnp.linspace(-np.pi / 6, np.pi / 6, 241)
        r = lambda t: 1 / h(t)
        r1, r2 = jax.vmap(jax.grad(r)), jax.vmap(jax.grad(jax.grad(r)))
        rr = jax.vmap(r)(t)
        assert float(jnp.min(rr ** 2 + 2 * r1(t) ** 2 - rr * r2(t))) > \
            -1e-10                                      # (convex)
    for p3 in ([0, 0, -1], [1, 0, 0], [1, 1, 1], [0, 0, 0]):
        hess = jax.hessian(mc.equivalent)(full(p3))
        assert bool(jnp.all(jnp.isfinite(hess)))
    sds = jax.vmap(lambda v: T.dev(full(v)))(rng.normal(size=(4000, 3)))
    g = jax.jit(jax.vmap(mc.deviatoric))(sds)
    for _ in range(3):
        mm = T.dev(full(rng.normal(size=3)))
        best = float(jnp.max(jnp.sum(mm * sds, (1, 2)) / g))
        assert best <= float(mc.dual(mm)) < best * (1 + 1e-4)


def _mc_cases(c):
    """Strains: in the plane region, exactly triaxial compression and
    extension, near-uniaxial tension, and three beyond the apex."""
    K = E / (3 * (1 - 2 * NU))
    eh = 2 * c / np.tan(np.radians(30)) / (3 * K) * jnp.eye(3)
    return {"plane": jnp.array([[-2e-3, 3e-3, 0], [3e-3, -1e-3, 0],
                                [0, 0, -1e-3]]),
            "TXC": jnp.diag(jnp.array([1e-3, 1e-3, -8e-3])),
            "TXE": jnp.diag(jnp.array([3e-3, -5e-3, -5e-3])),
            "tension": jnp.diag(jnp.array([3e-3, -1e-3, -1e-3])),
            "hydrostatic": eh,
            "apex shear": eh + 1e-5 * jnp.array([[0, 1, 0], [1, 0, 0],
                                                 [0, 0, 0.0]]),
            "triaxial tension": jnp.diag(jnp.array([7.0, 4.0, 4.0])) * c / E}


@pytest.mark.parametrize("kind", ["associated", "hardening", "psi",
                                  "cohesionless", "dp potential"])
def test_mohr_coulomb_returns(kind):
    """Returns to the smooth Mohr-Coulomb end on the yield surface: in
    its plane, at the edges, beyond the apex (to it: q = 0); the
    tangent = finite differences (exactly triaxial states too), the
    reverse = the forward one; hardening, non-associated (psi = 10
    degrees, a DP potential), cohesionless."""
    c, phi = 0.1, np.radians(30)
    C = M.isotropic(E, NU)
    mc = M.MohrCoulomb(c, phi, corners="smooth")
    mat = {"associated": lambda: M.Plastic(C, mc),
           "hardening": lambda: M.Plastic(C, mc, H=H, Hk=HK),
           "psi": lambda: M.Plastic(C, mc, M.MohrCoulomb(phi=np.radians(10))),
           "cohesionless": lambda: M.Plastic(C, M.MohrCoulomb(
               0.0, phi, corners="smooth")),
           "dp potential": lambda: M.Plastic(
               C, mc, M.DruckerPrager(alpha=0.2))}[kind]()
    S = jax.jit(lambda e: mat.stress(e, ZERO))
    f = lambda e: S(e)[0]
    D, Dr = jax.jit(jax.jacfwd(f)), jax.jit(jax.jacrev(f))
    for name, e in _mc_cases(c).items():
        sig, (ep, kappa, beta) = S(e)
        y = mat.f.equivalent(sig - beta) - mat.f.c - mat.H * kappa
        assert abs(float(y)) < 1e-12 and kappa > 0, name
        if name in ("hydrostatic", "apex shear", "triaxial tension"):
            assert _pq(sig - beta)[1] < 1e-12, name
        assert allc(D(e), _fd_tangent(f, e), atol=1e-5), name
        assert allc(Dr(e), D(e), atol=1e-9), name


def test_mohr_coulomb_edges_and_apex():
    """Uniaxial yield at the rounded edges (below MC's 2 c cos(phi) /
    (1 -+ sin(phi))); the switch from the apex to the plane continuous;
    psi = 0: beyond the apex to it (free volumetric flow); the corners
    option."""
    c, phi = 0.1, np.radians(30)
    mat = M.Plastic(M.isotropic(E, NU),
                    M.MohrCoulomb(c, phi, corners="smooth"))
    for sgn, mc in ((1, 2 * c * np.cos(phi) / (1 + np.sin(phi))),
                    (-1, 2 * c * np.cos(phi) / (1 - np.sin(phi)))):
        unit = jnp.diag(jnp.array([sgn, 0.0, 0.0]))
        lim = c / float(mat.f.equivalent(unit))
        assert 0.94 * mc < lim < mc
        assert plastic_strain(mat, 0.99 * sgn * lim) == 0
        assert plastic_strain(mat, 1.01 * sgn * lim) > 0
    f = jax.jit(lambda e: mat.stress(e, ZERO)[0])
    eh = _mc_cases(c)["hydrostatic"]
    shear = jnp.array([[0, 1, 0], [1, 0, 0], [0, 0, 0.0]]) * c / E
    qs = np.array([_pq(f(eh + t * shear))[1] for t in np.linspace(0, 3, 61)])
    assert qs[0] < 1e-12 < qs[-1]                       # (apex, then cone)
    dq = np.abs(np.diff(qs))
    assert dq.max() <= 1.05 * dq[-1]            # continuous (q concave)
    nd = M.Plastic(M.isotropic(E, NU), M.MohrCoulomb(c, phi, corners="smooth"),
                   M.MohrCoulomb(phi=0.0))
    sig, (ep, kappa, beta) = nd.stress(eh, ZERO)
    assert _pq(sig)[1] < 1e-12 and allc(_pq(sig)[0], c / np.tan(phi))
    assert float(T.tr(ep)) > 0
    with pytest.raises(ValueError, match="corners 'round'"):
        M.MohrCoulomb(c, phi, corners="round")


def test_mohr_coulomb_auto():
    """corners="auto" (the default): Plastic takes the exact pyramid for
    a potential None or MohrCoulomb and an isotropic or traced C (the
    same stress as corners="exact"), the smooth surface for another
    potential or an anisotropic C (no error); explicit corners stay;
    alone, the pyramid."""
    c, phi = 0.1, np.radians(30)
    C = M.isotropic(E, NU)
    mc, psi = M.MohrCoulomb(c, phi), M.MohrCoulomb(phi=np.radians(10))
    assert mc.corners == "auto"
    rng = np.random.default_rng(2)
    for _ in range(20):
        sig = sym_rand(rng, 1.0)
        assert allc(mc.equivalent(sig), _mc_exact(sig, phi), rtol=1e-13)
    ortho = M.orthotropic(E1=10.0, E2=2.0, E3=3.0, nu12=0.25, nu13=0.2,
                          nu23=0.3, G12=1.5, G13=1.2, G23=0.8)
    for law, f, g in ((M.Plastic(C, mc), "exact", None),
                      (M.Plastic(C, mc, psi), "exact", "exact"),
                      (M.Plastic(C, mc, M.DruckerPrager(phi=0.1)),
                       "smooth", None),
                      (M.Plastic(C, mc, M.Mises()), "smooth", None),
                      (M.Plastic(ortho, mc), "smooth", None),
                      (M.Plastic(ortho, mc, psi), "smooth", "smooth"),
                      (M.Plastic(C, M.MohrCoulomb(c, phi, corners="smooth"),
                                 psi), "smooth", "smooth")):
        assert law.f.corners == f
        assert g is None or law.g.corners == g
    e = _mc_cases(c)["TXC"]
    ex = M.Plastic(C, M.MohrCoulomb(c, phi, corners="exact"), psi, H=H)
    assert allc(M.Plastic(C, mc, psi, H=H).stress(e, ZERO)[0],
                ex.stress(e, ZERO)[0], rtol=0, atol=1e-15)

    def traced(E_, made=True):
        C_ = M.isotropic(E_, NU) if made else 1.0 * M.isotropic(E_, NU)
        law = M.Plastic(C_, mc, psi, H=H)
        assert law.isotropic is (True if made else None)
        assert law.f.corners == "exact"
        return law.stress(e, ZERO)[0]
    for made in (True, False):
        assert allc(jax.jit(traced, static_argnums=1)(E, made),
                    ex.stress(e, ZERO)[0], rtol=1e-13)


def _mc_planes6(phi):
    """The six Mohr-Coulomb planes in principal stresses (any order), in
    units of the cohesion."""
    sp, cp = np.sin(phi), np.cos(phi)
    out = []
    for i in range(3):
        for j in range(3):
            if i != j:
                v = np.zeros(3)
                v[i] += (1 + sp) / (2 * cp)
                v[j] -= (1 - sp) / (2 * cp)
                out.append(v)
    return np.array(out)


def _mc_exact_kkt(mat, e, state, stress=None):
    """Checks the exact return of mat at strain e from state: xi = sigma
    - beta within all six planes, on the active ones (f = 0); d kappa >=
    0; the plastic strain coaxial with the trial and in the normal cone
    of the potential's active planes, d kappa the sum of their
    multipliers (psi = 0 at the apex: its deviator's dual norm 2 max
    |e_i| = d kappa and tr(d eps_p) >= 0 for H = 0, <= d kappa and
    tr(d eps_p) = 0 otherwise). stress: mat.stress (e.g.
    jitted). Returns the number of active planes (0 elastic, 1 the
    plane, 2 an edge, 6 the apex)."""
    from scipy.optimize import nnls
    f = mat.f
    psi = f.phi if mat.g is None else mat.g.phi
    sig, (ep, kappa, beta) = (stress or mat.stress)(e, state)
    dl = float(kappa - state[1])
    r = f.c + mat.H * float(kappa)
    lam = np.sort(np.linalg.eigvalsh(np.asarray(sig - beta)))[::-1]
    fs = _mc_planes6(f.phi) @ lam - r
    tol = 1e-10 * (1 + abs(r) + np.abs(lam).max())
    assert dl >= -1e-14 and fs.max() <= tol
    if dl == 0:
        assert allc(ep, state[0], rtol=0, atol=1e-15)
        return 0
    act = np.abs(fs) <= tol
    assert act.any()
    xt = np.asarray(T.ddot(mat.C, e - state[0]) - state[2])
    Q = np.linalg.eigh(xt)[1][:, ::-1]
    dep = Q.T @ np.asarray(ep - state[0]) @ Q
    d = np.diag(dep)
    big = np.abs(d).max()
    assert np.abs(dep - np.diag(d)).max() <= 1e-10 * big
    if act.sum() == 6 and psi == 0:     # (the multipliers not unique)
        dual = 2 * np.abs(d - d.mean()).max()
        if mat.H == 0:
            assert d.sum() >= -1e-12 * big and allc(dl, dual, rtol=1e-10)
        else:
            assert abs(d.sum()) <= 1e-12 * big and dual <= dl * (1 + 1e-10)
    else:
        x, res = nnls(_mc_planes6(psi)[act].T, d)
        assert res <= 1e-8 * big and allc(x.sum(), dl, rtol=1e-8)
    return int(act.sum())


def _random_states(rng, n, sc, hk):
    """Strains (every fourth: triaxial, two principal values equal) and
    states (kappa >= 0; a backstress if hk)."""
    for k in range(n):
        if k % 4 == 0:
            R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
            d = rng.normal(size=3) * sc
            d[1] = d[0] if k % 8 == 0 else d[2]
            e = R @ np.diag(d) @ R.T
        else:
            e = sym_rand(rng, sc)
        b = sym_rand(rng, 1e-2) if hk else jnp.zeros((3, 3))
        yield jnp.asarray(e), (sym_rand(rng, 1e-3),
                               jnp.asarray(abs(rng.normal()) * 1e-3), b)


@pytest.mark.parametrize("kind", ["associated", "psi", "psi 0", "psi 0 H",
                                  "hardening", "cohesionless", "tresca"])
def test_mohr_coulomb_exact_returns(kind):
    """The exact Mohr-Coulomb return (principal stresses) at random
    strains and states: on the surface, the flow in the potential's
    normal cone at the plane, edges and apex (each region reached,
    triaxial trials too); the tangent = finite differences at the
    plane, exactly triaxial compression and extension and beyond the
    apex, the reverse = the forward one."""
    c, phi = 0.1, np.radians(30)
    C = M.isotropic(E, NU)
    mc = M.MohrCoulomb(c, phi, corners="exact")
    mat = {"associated": lambda: M.Plastic(C, mc),
           "psi": lambda: M.Plastic(C, mc, M.MohrCoulomb(phi=np.radians(10))),
           "psi 0": lambda: M.Plastic(C, mc, M.MohrCoulomb(phi=0.0)),
           "psi 0 H": lambda: M.Plastic(C, mc, M.MohrCoulomb(phi=0.0), H=H),
           "hardening": lambda: M.Plastic(C, mc, M.MohrCoulomb(
               phi=np.radians(10)), H=H, Hk=HK),
           "cohesionless": lambda: M.Plastic(C, M.MohrCoulomb(
               0.0, phi, corners="exact"), M.MohrCoulomb(phi=np.radians(5))),
           "tresca": lambda: M.Plastic(C, M.MohrCoulomb(
               c, 0.0, corners="exact"), H=H, Hk=HK)}[kind]()
    rng = np.random.default_rng(3)
    stress = jax.jit(mat.stress)
    seen = set()
    for e, st in _random_states(rng, 160, 4e-3, mat.Hk != 0):
        seen.add(_mc_exact_kkt(mat, e, st, stress))
    assert seen >= ({1, 2} if kind == "tresca" else {0, 1, 2, 6}), seen
    S = jax.jit(lambda e: mat.stress(e, ZERO)[0])
    D, Dr = jax.jit(jax.jacfwd(S)), jax.jit(jax.jacrev(S))
    for name, e in _mc_cases(c).items():
        if kind == "tresca" and name == "hydrostatic":
            continue                        # (elastic: no apex)
        Dn = D(e)
        assert bool(jnp.all(jnp.isfinite(Dn))), name
        assert allc(Dn, _fd_tangent(S, e), atol=1e-5), name
        assert allc(Dr(e), Dn, atol=1e-9), name


def test_mohr_coulomb_exact():
    """The exact Mohr-Coulomb: its equivalent stress MC's at every Lode
    angle; uniaxial yield at 2 c cos(phi) / (1 -+ sin(phi)) (tension,
    compression), Tresca's 2 c at phi = 0; the same return as the
    smooth one where that one ends within theta_t (exactly MC there);
    the tangent finite at a hydrostatic and the zero strain; AD in c,
    phi, psi and E = finite differences; the restrictions: isotropic C,
    the potential None or MohrCoulomb, an exact potential only with an
    exact f."""
    c, phi = 0.1, np.radians(30)
    C = M.isotropic(E, NU)
    mc = M.MohrCoulomb(c, phi, corners="exact")
    rng = np.random.default_rng(1)
    for _ in range(50):
        sig = sym_rand(rng, 1.0)
        assert allc(mc.equivalent(sig), _mc_exact(sig, phi), rtol=1e-13)
    mat = M.Plastic(C, mc)
    for sgn, lim in ((1, 2 * c * np.cos(phi) / (1 + np.sin(phi))),
                     (-1, 2 * c * np.cos(phi) / (1 - np.sin(phi)))):
        assert plastic_strain(mat, (1 - 1e-6) * sgn * lim) == 0
        assert plastic_strain(mat, (1 + 1e-6) * sgn * lim) > 0
    tr = M.Plastic(C, M.MohrCoulomb(c, 0.0, corners="exact"))
    assert plastic_strain(tr, (1 - 1e-6) * 2 * c) == 0
    assert plastic_strain(tr, (1 + 1e-6) * 2 * c) > 0
    for g in (None, M.MohrCoulomb(phi=np.radians(10))):
        ex = jax.jit(M.Plastic(C, mc, g, H=H, Hk=HK).stress)
        sm = M.Plastic(C, M.MohrCoulomb(c, phi, corners="smooth"), g,
                       H=H, Hk=HK)
        sm_stress = jax.jit(sm.stress)
        n = 0
        for e, st in _random_states(rng, 120, 2e-3, True):
            s_sm, st_sm = sm_stress(e, st)
            xi = T.dev(s_sm - st_sm[2])         # (the apex: no Lode angle)
            if float(st_sm[1] - st[1]) > 0 and _pq(xi)[1] > 1e-3 and \
                    abs(float(M._lode_sin3(xi))) < 0.95 * np.sin(
                        3 * sm.f.theta_t):
                s_ex, st_ex = ex(e, st)
                assert allc(s_ex, s_sm, rtol=0, atol=1e-11)
                assert allc(st_ex[1], st_sm[1], rtol=1e-10)
                n += 1
        assert n > 20
    S = lambda e: mat.stress(e, ZERO)[0]
    for e in (jnp.zeros((3, 3)), 1e-4 * jnp.eye(3), -1e-2 * jnp.eye(3)):
        assert bool(jnp.all(jnp.isfinite(jax.jacfwd(S)(e))))
        assert bool(jnp.all(jnp.isfinite(jax.jacrev(S)(e))))
    e = _mc_cases(c)["plane"]

    def s(p):                                   # (c, phi, psi, E)
        law = M.Plastic(M.isotropic(p[3], NU), M.MohrCoulomb(
            p[0], p[1], corners="exact"), M.MohrCoulomb(phi=p[2]), H=H)
        return law.stress(e, ZERO)[0]
    p = jnp.array([c, phi, np.radians(10), E])
    J = jax.jacfwd(s)(p)
    for i, h in enumerate((1e-7, 1e-7, 1e-7, 1e-4)):
        dp = jnp.zeros(4).at[i].set(h)
        assert allc(J[..., i], (s(p + dp) - s(p - dp)) / (2 * h),
                    rtol=1e-6, atol=1e-8)
    with pytest.raises(ValueError, match="not isotropic"):
        M.Plastic(M.orthotropic(E1=10.0, E2=2.0, E3=3.0, nu12=0.25,
                                nu13=0.2, nu23=0.3, G12=1.5, G13=1.2,
                                G23=0.8), mc)
    with pytest.raises(ValueError, match="None or MohrCoulomb"):
        M.Plastic(C, mc, M.DruckerPrager(alpha=0.2))
    with pytest.raises(ValueError, match="needs an exact"):
        M.Plastic(C, M.MohrCoulomb(c, phi, corners="smooth"), mc)


@pytest.mark.parametrize("kind", ["dp", "dp newton", "mc",
                                  "mc dp potential"])
def test_apex_without_dilatancy(kind):
    """A potential without dilatancy (psi = 0): the limit of a dilatant
    one (alpha_g = 1e-9: the same stress and plastic strain). Perfect
    plasticity: beyond the apex (the trial pressure p_t > p_a) to it,
    tr(d eps_p) > 0 (free volumetric flow), the tangent zero; below
    it the cone (isochoric); the stress continuous at p_t = p_a, the
    tangent = finite differences on both sides, the reverse = the
    forward one; random strains: no NaN, on the yield surface. With H:
    tr(d eps_p) = 0, the apex hardened to p_t."""
    c, phi = SY, np.radians(30)
    C = M.isotropic(E, NU)
    K, G = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
    theta0 = float(-np.arctan(np.sin(phi) / np.sqrt(3.0)))
    crit = M.DruckerPrager(c, phi, fit=theta0) if kind.startswith("dp") \
        else M.MohrCoulomb(c, phi, corners="smooth")
    pot = (lambda g: M.MohrCoulomb(phi=np.arcsin(3 * g)) if kind == "mc"
           else M.DruckerPrager(alpha=g))   # (alpha_g: tan(psi) / 3, MC)

    def mat(g, h=0.0):
        law = M.Plastic(C, crit, pot(g), H=h)
        return _newton(law) if kind == "dp newton" else law
    pa = c / (3 * crit.pressure)
    shear = jnp.array([[0, 1, 0], [1, 0, 0], [0, 0, 0.0]]) * c / G
    e = lambda t: t * pa / (3 * K) * jnp.eye(3) + 0.5 * shear
    m0 = mat(0.0)
    S = jax.jit(lambda e: m0.stress(e, ZERO))
    for t in (1.2, 3.0):
        sig, (ep, kappa, beta) = S(e(t))
        p, q = _pq(sig)
        assert q < 1e-9 * c and allc(p, pa, rtol=1e-12)
        assert allc(T.tr(ep), (t - 1) * pa / K, rtol=1e-9) and kappa > 0
        ref = mat(1e-9).stress(e(t), ZERO)
        assert allc(sig, ref[0], atol=1e-9 * c)
        assert allc(ep, ref[1][0], atol=1e-12)
    sig, (ep, kappa, beta) = S(e(0.9))                  # (the cone)
    assert _pq(sig)[1] > 1e-3 * c and abs(float(T.tr(ep))) < 1e-14
    ts = np.linspace(0.9, 1.1, 41)
    sigs = np.array([S(e(t))[0] for t in ts])
    ds = np.abs(np.diff(sigs, axis=0)).max((1, 2))
    assert ds.max() <= 1.001 * ds[0] and ds[-1] < 1e-12 * c
    f = jax.jit(lambda e: m0.stress(e, ZERO)[0])
    D, Dr = jax.jit(jax.jacfwd(f)), jax.jit(jax.jacrev(f))
    for t in (0.95, 1.05):
        assert allc(D(e(t)), _fd_tangent(f, e(t)), atol=1e-6)
        assert allc(Dr(e(t)), D(e(t)), atol=1e-9)
    assert float(jnp.abs(D(e(1.05))).max()) < 1e-12
    if kind != "mc":                # (MC potentials: not robust, plan)
        rng = np.random.default_rng(0)
        eps = jnp.stack([sym_rand(rng, s * c / E) for s in (3, 30, 300)
                         for _ in range(100)])
        sig, (ep, kappa, beta) = jax.jit(jax.vmap(
            lambda e: m0.stress(e, ZERO)))(eps)
        assert bool(jnp.all(jnp.isfinite(sig)))
        y = jax.vmap(crit.equivalent)(sig) - c
        assert float(jnp.max(y)) < 1e-9 * c
        assert float(jnp.min(jnp.where(kappa > 0, y, 0.0))) > -1e-9 * c
    mh = mat(0.0, H)
    for t in (1.2, 3.0):
        sig, (ep, kappa, beta) = mh.stress(e(t), ZERO)
        assert _pq(sig)[1] < 1e-9 * c and allc(_pq(sig)[0], t * pa)
        assert abs(float(T.tr(ep))) < 1e-12
        ref = mat(1e-9, H).stress(e(t), ZERO)
        assert allc(sig, ref[0], atol=1e-6 * c)
        assert allc(kappa, ref[1][1], rtol=1e-6)


class Steep(Pytree):
    """The Mises surface as q^m / sy^(m-1): the local Newton fails from
    trial stresses far outside it (a return that cannot converge)."""

    def __init__(self, sy, m=20):
        self.sy, self.m = sy, m

    @property
    def strength(self):
        return self.sy

    def equivalent(self, sig):
        return M.Mises().equivalent(sig) ** self.m / self.sy ** (self.m - 1)


def _min_eig(D):
    """The least eigenvalue of the symmetric part of a tangent on
    symmetric strains (Mandel basis)."""
    B = np.zeros((6, 3, 3))
    for k, (i, j) in enumerate(((0, 0), (1, 1), (2, 2), (0, 1), (0, 2),
                                (1, 2))):
        B[k, i, j] = B[k, j, i] = 1.0 if i == j else 2 ** -0.5
    Dm = jnp.einsum("aij,ijkl,bkl->ab", B, D, B)
    return float(jnp.linalg.eigvalsh(0.5 * (Dm + Dm.T)).min())


@pytest.mark.parametrize("kind", ["dp", "dp psi=0", "mc dp potential",
                                  "hardening"])
def test_viscoplastic_duvaut_lions(kind):
    """Duvaut-Lions (Delayed(Plastic, tau)): tau = 0 or no dt the
    rate-independent law exactly; the tangent = finite differences and = (1 - w) C +
    w C_ep, w = dt / (tau + dt); a strain step then held: the overstress
    decays by 1 / (1 + dt / tau) a step (-> exp(-t / tau)), the state
    to the rate-independent return; non-associated flow: the symmetric
    part of C_ep indefinite, of the viscoplastic tangent not for small
    dt / tau (perfect plasticity; hardening may keep it definite)."""
    c, phi = 0.1, np.radians(30)
    C = M.isotropic(E, NU)
    dp = M.DruckerPrager(c, phi)
    m0 = {"dp": lambda: M.Plastic(C, dp),
          "dp psi=0": lambda: M.Plastic(C, dp, M.DruckerPrager(phi=0.0)),
          "mc dp potential": lambda: M.Plastic(
              C, M.MohrCoulomb(c, phi), M.DruckerPrager(phi=phi)),
          "hardening": lambda: M.Plastic(C, dp, M.DruckerPrager(phi=0.1),
                                         H=H, Hk=HK)}[kind]()
    e = jnp.array([[-1, 3, 0], [3, -1, 0], [0, 0, -1.0]]) * 5 * c / E
    S0 = jax.jit(lambda e, st: m0.stress(e, st))
    sig0, st0 = S0(e, ZERO)
    assert st0[1] > 0
    for m in (M.Delayed(m0, 0.0, 0.1), M.Delayed(m0, 1.0)):
        for a, b in zip(jax.tree.leaves(jax.jit(m.stress)(e, ZERO)),
                        jax.tree.leaves((sig0, st0))):
            assert jnp.array_equal(a, b)
    D0 = jax.jacfwd(lambda e: m0.stress(e, ZERO)[0])(e)
    tau = 1.0
    for dt in (0.01, 100.0):
        m = M.Delayed(m0, tau, dt)
        f = jax.jit(lambda e: m.stress(e, ZERO)[0])
        D, w = jax.jacfwd(f)(e), dt / (tau + dt)
        assert allc(D, _fd_tangent(f, e), atol=1e-5)
        assert allc(D, (1 - w) * C + w * D0, atol=1e-10 * E)
        if kind in ("dp psi=0", "mc dp potential"):  # (perfect)
            assert _min_eig(D0) < -1e-3 * E
            assert (_min_eig(D) > 0) == (dt == 0.01)
    dt = 0.1
    m = M.Delayed(m0, tau, dt)
    S = jax.jit(lambda st: m.stress(e, st))
    st, over = ZERO, [float(jnp.linalg.norm(T.ddot(C, e) - sig0))]
    for n in range(1, 51):
        sig, st = S(st)
        over.append(float(jnp.linalg.norm(sig - sig0)))
        if kind != "hardening":     # (a fixed return: geometric decay)
            assert allc(over[n] / over[0], (1 + dt / tau) ** -n, rtol=1e-8)
    assert all(np.diff(over) < 0)
    m = M.Delayed(m0, tau, 10.0)
    S = jax.jit(lambda st: m.stress(e, st))
    for n in range(20):
        sig, st = S(st)
    assert allc(sig, sig0, atol=1e-10 * c)
    assert all(allc(a, b, atol=1e-10) for a, b in zip(st, st0))


def test_stress_at():
    """The laws with internal variables: stress_at(eps, the new state) =
    stress(eps, state), the records alike (the stress at the updated
    internal variables); at the initial state the elastic stress;
    Damage's d clipped to [0, dmax]."""
    C = M.isotropic(E, NU)
    e = jnp.array([[-1, 3, 0], [3, -1, 0], [0, 0, -1.0]]) * 5 * 0.1 / E
    zero6 = (jnp.array(0.0),) * 6
    for law, st0 in (
            (M.Plastic(C, M.DruckerPrager(0.1, np.radians(30)),
                       M.DruckerPrager(phi=0.1), H=H, Hk=HK), ZERO),
            (M.Damage(C, 1e-3, beta=300.0), zero6),
            (M.AnisotropicDamage(C, 1e-3, beta=300.0),
             tuple(jnp.zeros(s) for s in M.AnisotropicDamage.state_shapes))):
        sig, st = law.stress(e, st0)
        i = law.state_names.index(law.internal[0])
        assert float(jnp.abs(st[i]).max()) > 1e-3
        sig2, st2 = law.stress_at(e, st)
        assert allc(sig2, sig, rtol=1e-12, atol=1e-14)
        assert all(allc(a, b, rtol=1e-12, atol=1e-14)
                   for a, b in zip(st2, st))
        assert allc(law.stress_at(e, st0)[0], T.ddot(C, e), atol=1e-14)
    law = M.Damage(C, 1e-3, dmax=0.99)
    for d, dc in ((1.5, 0.99), (-0.5, 0.0)):
        st = zero6[:4] + (jnp.array(d), jnp.array(0.0))
        assert allc(law.stress_at(e, st)[0], (1 - dc) * T.ddot(C, e))


def test_delayed_needs_internal_variables():
    """Delayed wraps a solid law with internal variables: others (Elastic,
    Viscoelastic, KelvinVoigt, a Delayed one) are a TypeError."""
    C = M.isotropic(E, NU)
    for law in (M.Elastic(C), M.Viscoelastic(C, [(C, 1.0)], 0.1),
                M.KelvinVoigt(M.Plastic(C, M.Mises(SY)), C),
                M.Delayed(M.Plastic(C, M.Mises(SY)), 1.0), M.Fourier(1.0)):
        with pytest.raises(TypeError, match="internal variables"):
            M.Delayed(law, 1.0)


@pytest.mark.parametrize("kind", ["dp", "dp psi=0", "mc dp potential",
                                  "hardening"])
def test_implex(kind):
    """Implex(Plastic): the state the rate-independent return's (and the
    step's increments of the internal variables, its length); the stress
    C : (eps - ep0 - r d_ep), r = dt / dt_last clipped to [0, 2] (0 on
    the first step: no increment yet; dt None: 1); the tangent C
    exactly; a failed return: a NaN state, the stress of equilibrium
    finite (it does not depend on the return); _state_stress; neither
    of Delayed nor Delayed of it."""
    c, phi = 0.1, np.radians(30)
    C = M.isotropic(E, NU)
    dp = M.DruckerPrager(c, phi)
    mk = {"dp": lambda: M.Plastic(C, dp),
          "dp psi=0": lambda: M.Plastic(C, dp, M.DruckerPrager(phi=0.0)),
          "mc dp potential": lambda: M.Plastic(
              C, M.MohrCoulomb(c, phi), M.DruckerPrager(phi=phi)),
          "hardening": lambda: M.Plastic(C, dp, M.DruckerPrager(phi=0.1),
                                         H=H, Hk=HK)}[kind]
    ri = mk()
    ix = M.Implex(ri)
    assert ix.linearity == "affine" and ix.internal is None
    assert ix.state_names == ri.state_names + (
        "plastic_strain_increment", "kappa_increment",
        "backstress_increment", "last_dt")
    assert ix.state_shapes == ri.state_shapes + ((3, 3), (), (3, 3), ())
    e1 = jnp.array([[-1, 3, 0], [3, -1, 0], [0, 0, -1.0]]) * 5 * c / E
    e2 = 1.5 * e1 + jnp.diag(jnp.array([-1.0, 0.5, 0.0])) * c / E
    zero = ZERO + ZERO + (jnp.array(0.0),)
    sig, st = jax.jit(ix.replace(dt=0.2).stress)(e1, zero)
    sig_r, st_r = ri.stress(e1, ZERO)
    assert allc(sig, T.ddot(C, e1), atol=1e-14)        # (r = 0)
    assert all(allc(a, b, atol=1e-14) for a, b in zip(st[:3], st_r))
    assert allc(st[3], st_r[0]) and st[6] == 0.2 and st_r[1] > 0
    assert allc(st[4], st_r[1]) and allc(st[5], st_r[2])
    for dt, r in ((0.1, 0.5), (0.2, 1.0), (1.0, 2.0), (None, 5.0)):
        m = ix.replace(dt=dt)
        sig2, st2 = jax.jit(m.stress)(e2, st)
        sig_r2, st_r2 = ri.stress(e2, st_r)
        assert all(allc(a, b, atol=1e-14) for a, b in zip(st2[:3], st_r2))
        assert allc(st2[3], st_r2[0] - st_r[0], atol=1e-14)
        assert st2[6] == (1.0 if dt is None else dt)
        assert allc(sig2, T.ddot(C, e2 - st[0] - min(r, 2.0) * st[3]),
                    atol=1e-12)
        D = jax.jacfwd(lambda e: m.stress(e, st)[0])(e2)
        assert allc(D, C, atol=1e-12 * E)
        s1, s0 = m._state_stress(e2, st2)
        assert allc(s1, T.ddot(C, e2 - st2[0]), atol=1e-12)
        assert allc(s0, T.ddot(C, e2 - st2[0] + st2[3]), atol=1e-12)
    bad = M.Implex(M.Plastic(C, Steep(SY), H=H))
    dev = jnp.diag(jnp.array([1.0, -0.5, -0.5])) * SY / E
    for f, finite in ((1.5, True), (20.0, False)):
        sig, st = bad.stress(f * dev, zero)
        assert bool(jnp.all(jnp.isfinite(sig)))
        assert all(bool(jnp.all(jnp.isfinite(a))) == finite for a in st[:4])
    with pytest.raises(TypeError, match="internal variables"):
        M.Delayed(ix, 1.0)
    with pytest.raises(TypeError, match="internal variables"):
        M.Implex(M.Delayed(ri, 1.0))
    with pytest.raises(TypeError, match="internal variables"):
        M.Implex(M.Elastic(C))


def test_return_failure_is_nan():
    """Where the local return does not converge, the stress and the state
    are NaN (before: the last iterate, outside the yield surface, no
    error); elastic points and converged returns are finite."""
    mat = M.Plastic(M.isotropic(E, NU), Steep(SY), H=H)
    dev = jnp.diag(jnp.array([1.0, -0.5, -0.5])) * SY / E
    for f, finite in ((0.5, True), (1.5, True), (20.0, False)):
        sig, state = mat.stress(f * dev, ZERO)
        for a in (sig, *state):
            assert bool(jnp.all(jnp.isfinite(a))) == finite
    sig = mat.stress(1.5 * dev, ZERO)[0]        # (on the surface)
    kappa = mat.stress(1.5 * dev, ZERO)[1][1]
    assert allc(Steep(SY).equivalent(sig), SY + H * kappa) and kappa > 0
    D = jax.jacfwd(lambda e: mat.stress(e, ZERO)[0])(20.0 * dev)
    assert bool(jnp.all(jnp.isfinite(D)))       # (no NaN in derivatives)


# ### Plasticity in assembly: load steps
def _plate_system(u, state, mat, d):
    return M.residual(d, mat, u, state), M.tangent(d, mat, u, state)


_PLATE = {}
_internal = jax.jit(M.residual)


def plate_steps(sy, steps=3, n=4):
    """A plate pulled at its right edge in plane strain, J2 with hardening:
    the reaction after the steps (and the last state). The system is
    one function, the state passed in args (no recompilation per
    step)."""
    if n not in _PLATE:             # one mesh: compiled once
        _PLATE[n] = shapes.rectangle(1, 1, n, n, "quad4")
    d = _PLATE[n]
    mat = M.Plastic(M.isotropic(E, NU), M.Mises(sy), H=H, Hk=HK)
    u = nField(d, [0.0, 0.0])
    left, right = dofs(u, "left", comps=[0]), dofs(u, "right", comps=[0])
    fixed = np.r_[left, right, dofs(u, "bottom", comps=[1])]
    state = M.initial_state(d, mat)
    for k in range(1, steps + 1):
        u = u._new(u.data.at[np.asarray(right) // 2, 0].set(2e-3 * k))
        u = newton(_plate_system, u, fixed, args=(state, mat, d))
        r = _internal(d, mat, u, state)
        state = M.update(d, mat, u, state)
    return jnp.sum(r.data.reshape(-1)[right]), state


def test_plastic_load_steps():
    """The plate yields; the reaction's derivative with respect to sy
    through the load path (jax.grad, jax.jacfwd) vs finite
    differences."""
    R, state = plate_steps(SY)
    assert float(jnp.max(state[1].data)) > 0       # yielded

    def f(sy):
        return plate_steps(sy)[0]
    h = 1e-6
    fd = (f(SY + h) - f(SY - h)) / (2 * h)
    assert allc(jax.grad(f)(SY), fd, rtol=1e-5)
    assert allc(jax.jacfwd(f)(SY), fd, rtol=1e-5)


def test_dirichlet_lifting_large_step():
    """A necked bar pulled to 10 x the yield strain in one step: newton
    applies the Dirichlet values by a linear step from the previous
    solution (writing them into u first, newton diverges); the result
    is near that of small steps (proportional loading)."""
    from fempy import Dirichlet
    neck = lambda x: x * np.c_[np.ones(len(x)),
                               1 - 0.2 * np.exp(-(x[:, 0] - 5) ** 2)]
    d = shapes.rectangle(10, 1, nx=20, ny=3, etype="quad8", map=neck)
    mat = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0), H=2e3)
    pull = Dirichlet("right", comps=0)
    bcs = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1), pull]

    def system(u, state, mat):
        return M.residual(d, mat, u, state), M.tangent(d, mat, u, state)

    def run(values):
        u, state = d.x * 0.0, M.initial_state(d, mat)
        for pull.value in values:
            u = newton(system, u, constraints=bcs, args=(state, mat))
            state = M.update(d, mat, u, state)
        return u, state, pull.reaction.sum()
    u1, s1, R1 = run([0.02])
    assert allc(u1.data[d.ngroup("right"), 0], 0.02)
    assert float(jnp.max(s1[1].data)) > 0.004       # strong plastic flow
    u8, s8, R8 = run(np.linspace(0, 0.02, 9)[1:])
    assert allc(R1, R8, rtol=5e-3)                 # (0.15 %)
    assert allc(u1.data, u8.data, atol=2e-4)       # (4e-5)
    u0 = d.x * 0.0                                   # the old way fails
    u0 = nField(d, u0.data.at[d.ngroup("right"), 0].set(0.02))
    with pytest.raises(RuntimeError, match="no convergence"):
        newton(system, u0, np.r_[dofs(u0, "left", 0), dofs(u0, "bottom", 1),
                                 dofs(u0, "right", 0)],
               args=(M.initial_state(d, mat), mat))


def test_macro_strain_lifting_plastic_rve():
    """A periodic cell with a soft (lower yield) inclusion, macro strain
    to 40 x the yield strain in one step: newton brings in the jump of
    the tie offsets by the linear step (before: no convergence even in
    10 steps); the macro stress is near that of 10 steps."""
    from fempy import Macro, Periodic
    d = shapes.rectangle(1, 1, 6, 6, etype="quad8")
    x = np.asarray(d.coors)
    xc = np.asarray(d.xg.data).mean(1)
    sy = eField(d, np.where(np.hypot(*(xc - 0.5).T) < 0.3, 150.0, 250.0))
    mat = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(sy), H=2e3)
    corner = np.flatnonzero(np.all(x == 0.0, axis=1))
    eps = np.array([[1.0, 0.3], [0.3, -0.2]]) * 0.01

    def system(u, state, mat):
        return M.residual(d, mat, u, state), M.tangent(d, mat, u, state)

    def run(n):
        E = Macro(strain=0 * eps)
        ties = [Periodic("left", "right", macro=E),
                Periodic("bottom", "top", macro=E)]
        u, state = nField(d, [0.0, 0.0]), M.initial_state(d, mat)
        for t in np.linspace(0, 1, n + 1)[1:]:
            E.strain = t * eps
            u = newton(system, u, dofs(u, corner), constraints=ties,
                       args=(state, mat))
            state = M.update(d, mat, u, state)
        return np.array(E.stress), state
    s1, state = run(1)
    assert float(jnp.min(state[1].data)) > 0.004    # all yielded
    s10, _ = run(10)
    assert allc(s1, s10, rtol=1e-3, atol=1e-3 * np.abs(s10).max())


# ### Viscoelasticity
def test_viscoelastic_relaxation():
    """A strain ramped over the first step and held: the analytic
    relaxation (exact for the exponential rule); d/dtau vs finite
    differences."""
    Ci, Cs, Cb = M.isotropic(1.0, NU), M.shear(2.0), M.bulk(1.5)
    dt, taus = 0.1, (0.5, 2.0)
    eps = jnp.diag(jnp.array([1e-3, 0.0, 0.0]))

    def history(tau0):
        mat = M.Viscoelastic(Ci, [(Cs, tau0), (Cb, taus[1])], dt)
        st, out = (jnp.zeros((3, 3)),) * 3, []
        for _ in range(30):
            sig, st = mat.stress(eps, st)
            out.append(sig[0, 0])
        return jnp.array(out)
    t = dt * np.arange(1, 31)
    ana = (Ci[0, 0, 0, 0] + sum(
        C[0, 0, 0, 0] * tau / dt * (1 - np.exp(-dt / tau))
        * np.exp(-(t - dt) / tau) for C, tau in zip((Cs, Cb), taus))) * 1e-3
    assert allc(history(taus[0]), ana, rtol=1e-12)
    h = 1e-6
    fd = (history(taus[0] + h) - history(taus[0] - h)) / (2 * h)
    assert allc(jax.jacfwd(history)(taus[0]), fd, rtol=1e-6, atol=1e-12)


def test_state_checks():
    d, u0, fixed, f = cantilever()
    mat = M.Plastic(M.isotropic(E, NU), M.Mises(SY))
    st = M.initial_state(d, mat)
    assert [s.data.shape for s in st] == [(d.nelem, d.ngauss, 3, 3),
                                          (d.nelem, d.ngauss),
                                          (d.nelem, d.ngauss, 3, 3)]
    with pytest.raises(ValueError, match="state of 3"):
        M.residual(d, mat, u0)


def _solid_laws():
    """An instance of every Solid law of fempy.materials (a new law: add
    it here), wrappers of affine and of nonlinear laws."""
    C = M.isotropic(10.0, 0.3)
    D = 0.1 * M.isotropic(1.0, 0.3)
    pl = M.Plastic(C, M.Mises(0.5), H=1.0)
    dm = M.Damage(C, 0.01)
    ve = M.Viscoelastic(C, [(2.0 * C, 0.3), (C, 3.0)], dt=0.1)
    return [M.Elastic(C), pl, dm, M.AnisotropicDamage(C, 0.01), ve,
            M.KelvinVoigt(C, D), M.KelvinVoigt(ve, D),
            M.KelvinVoigt(pl, D), M.Delayed(pl, 0.5, dt=0.1),
            M.Implex(pl, dt=0.1), M.Implex(dm, dt=0.1),
            M.Burgers(C, D, 2.0 * C, D, dt=0.1), M.Maxwell(C, D, dt=0.1)]


def _diffusive_laws():
    """An instance of every Diffusive law of fempy (a new law: add it
    here)."""
    from fempy.freezing import Freezing
    return [M.Fourier(2.0), M.Fourier(jnp.diag(jnp.array([1.0, 2.0, 3.0]))),
            M.Darcy(1e-3, 2.0, [0.0, -9.81]), M.Fick(0.1),
            M.VanGenuchten(1.0, 1.0, 2.0), Freezing(2.0, 2e6, 1e8, dT=0.5)]


def test_linearity():
    """Every law's declared linearity holds numerically (linearity.check
    at random strains and states: 'affine' the stress at a fixed state
    affine in eps - stress_at for laws with internal variables, the flux
    in (g, phi); 'constant' the tangent the same everywhere): a level
    above the truth (e.g. inherited by a nonlinear subclass) makes
    newton's linear steps and Analysis's K assembled once silently
    wrong. The expected levels named; a bad level a TypeError at class
    definition, a wrong one an AssertionError of check."""
    from fempy import freezing
    from fempy.linearity import check

    def subclasses(c):
        for s in c.__subclasses__():
            yield s
            yield from subclasses(s)
    laws = _solid_laws() + _diffusive_laws()
    known = {type(law) for law in laws} | {M.BoundSolid, M.BoundDiffusive}
    missing = [c.__name__ for base in (M.Solid, M.Diffusive)
               for c in subclasses(base)
               if c.__module__ in (M.__name__, freezing.__name__)
               and c not in known]
    assert not missing, f"add instances of {missing} to the law lists"
    levels = {}
    for law in laws:
        check(law)
        levels.setdefault(type(law).__name__, law.linearity)
    assert levels == {
        "Elastic": "constant", "Plastic": "affine", "Damage": "affine",
        "AnisotropicDamage": "affine", "Viscoelastic": "constant",
        "KelvinVoigt": "constant", "Delayed": "nonlinear",
        "Implex": "affine", "Burgers": "constant", "Maxwell": "constant",
        "Fourier": "constant", "Darcy": "constant", "Fick": "constant",
        "VanGenuchten": "nonlinear", "Freezing": "nonlinear"}
    C = M.isotropic(10.0, 0.3)
    assert M.KelvinVoigt(M.Plastic(C, M.Mises(0.5)), C).linearity == \
        "nonlinear"                     # (its plastic law's state)
    assert M.Implex(M.Plastic(C, M.Mises(0.5))).linearity == "affine"
    # a wrong level: caught by check, an unknown one at definition
    class Cubic(M.Solid):
        linearity = "constant"

        def stress(self, eps, state):
            return eps + eps @ eps @ eps, state
    with pytest.raises(AssertionError, match="not affine"):
        check(Cubic())

    class Softening(M.Elastic):         # (affine, not constant)
        linearity = "constant"
        state_shapes = ((),)

        def stress(self, eps, state):
            return (1 - state[0]) * eps, state
    with pytest.raises(AssertionError, match="tangent changes"):
        check(Softening(C))
    with pytest.raises(TypeError, match="not 'nonlinear'"):
        class Bad(M.Solid):
            linearity = "linear"
    with pytest.raises(TypeError, match="a Solid or Diffusive"):
        check(M.of("x", lambda x: M.Elastic(C)))
