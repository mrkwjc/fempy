"""
Derivatives through load paths of history-dependent materials (state at
the Gauss points, passed to newton in args): a periodic two-phase cell,
one phase J2-elastoplastic (plane strain, linear isotropic hardening,
radial return) or viscoelastic (standard linear solid, implicit Euler),
under macro strain steps. Checked against finite differences: the
consistent (algorithmic) tangent C of the last step, the derivatives of
the final stress with respect to the material parameters through the
whole path, and of C (second order).
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import shapes, tensor as T
from fempy.assembly import residual, tangent, weak
from fempy.constraints import Macro, Periodic
from fempy.fields import gField, grad, nField
from fempy.solvers import dofs, newton

I3 = jnp.eye(3)
NU = 0.3
EPS = jnp.array([[0.004, 0.003], [0.003, -0.001]])
STEPS = 3


def embed(e2):
    """Plane strain: the 3D strain of an in-plane one."""
    return jnp.zeros((3, 3)).at[:2, :2].set(e2)


def j2(e2, ep, a, active, E, sy, H):
    """Radial return: (in-plane stress, plastic strain, hardening
    variable); elastic (E = 1, never yielding) where not 'active'."""
    E = jnp.where(active > 0.5, E, 1.0)
    K, mu = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
    e = embed(e2)
    s = 2 * mu * T.dev(e - ep)
    norm = jnp.sqrt(jnp.sum(s * s) + 1e-30)
    f = jnp.sqrt(1.5) * norm - (sy + H * a)
    dg = jnp.where((f > 0) & (active > 0.5), f / (3 * mu + H), 0.0)
    ep = ep + jnp.sqrt(1.5) * dg * s / norm
    return (K * T.tr(e) * I3 + 2 * mu * T.dev(e - ep))[:2, :2], ep, a + dg


def sls(e2, ev, dummy, active, Einf, Ev, tau, dt=0.1):
    """Standard linear solid (spring Einf parallel to a Maxwell branch
    Ev, tau), implicit Euler: (stress, viscous strain, unused)."""
    e = embed(e2)
    r = dt / tau
    ev = (ev + r * e) / (1 + r)
    Einf = jnp.where(active > 0.5, Einf, 1.0)
    Ev = jnp.where(active > 0.5, Ev, 0.0)

    def C(E, x):
        K, mu = E / (3 * (1 - 2 * NU)), E / (2 * (1 + NU))
        return K * T.tr(x) * I3 + 2 * mu * T.dev(x)
    return (C(Einf, e) + C(Ev, e - ev))[:2, :2], ev, dummy


def cell(material, n=4):
    """step(u, state, eps, theta) -> (u, state, macro stress), the
    initial (u, state)."""
    d = shapes.rectangle(1, 1, n, n, "quad4")
    x = np.asarray(d.coors)
    two = x[np.asarray(d.conec)].mean(1)[:, 0] > 0.5
    active = gField(d, np.broadcast_to(two[:, None], (d.nelem, d.ngauss))
                    .astype(float))

    def f(v, gv, u, gu, x, s1, s2, act, *th):
        return T.ddot(material(T.sym(gu), s1, s2, act, *th)[0], T.sym(gv))
    kern = weak(f, method="point")

    def system(u, s1, s2, *th):
        return (residual(d, kern, u, s1, s2, active, *th),
                tangent(d, kern, u, s1, s2, active, *th))
    u0 = nField(d, [0.0, 0.0])
    fixed = dofs(u0, np.flatnonzero(np.all(x == 0, axis=1)))
    M = Macro(strain=np.zeros((2, 2)))
    ties = [Periodic("left", "right", macro=M),
            Periodic("bottom", "top", macro=M)]
    update = jax.vmap(jax.vmap(lambda e, s1, s2, act, th: material(
        e, s1, s2, act, *th)[1:], (0, 0, 0, 0, None)), (0, 0, 0, 0, None))

    def step(u, state, eps, th):
        s1, s2 = state
        M.strain = eps
        u, out = newton(system, u, fixed, constraints=ties,
                        args=(s1, s2) + tuple(th), return_macro=True,
                        tol=1e-12)
        g = grad(u).ongauss.data
        n1, n2 = update(0.5 * (g + jnp.swapaxes(g, -1, -2)), s1.data,
                        s2.data, active.data, tuple(th))
        return u, (gField(d, n1), gField(d, n2)), out[M][1]
    state = (gField(d, jnp.zeros((d.nelem, d.ngauss, 3, 3))),
             gField(d, jnp.zeros((d.nelem, d.ngauss))))
    return step, (u0, state)


def path(step, start, th, last=None, steps=STEPS):
    """The macro stress after 'steps' strain steps EPS k / STEPS (the last
    one 'last' if given), and the state before the last step."""
    u, state = start
    for k in range(1, steps + 1):
        before = (u, state)
        eps = last if (last is not None and k == steps) else EPS * k / STEPS
        u, state, sig = step(u, state, eps, th)
    return sig, before


def fd(f, x, h):
    """Central differences of f at the vector x, the last axis."""
    x = jnp.asarray(x)
    return np.stack([(f(x + h * e) - f(x - h * e)) / (2 * h)
                     for e in np.eye(x.size)], -1)


MATERIALS = {"plastic": (j2, (2.0, 0.003, 0.2)),
             "viscoelastic": (sls, (1.5, 2.0, 0.3))}


@pytest.mark.parametrize("name", MATERIALS)
def test_consistent_tangent(name):
    """C of the last step (state before it fixed) by jax.jacfwd: finite
    differences, minor symmetry; plastic: the points of the plastic phase
    yield."""
    material, th = MATERIALS[name]
    step, start = cell(material)
    sig, (u, state) = path(step, start, th)
    if name == "plastic":               # yielding before the last step
        assert int((state[1].data > 0).sum()) > 0

    def last(e):
        return step(u, state, e, th)[2]
    C = np.asarray(jax.jacfwd(last)(EPS))
    h = 1e-7
    Cfd = np.zeros((2, 2, 2, 2))
    for k in range(2):
        for m in range(2):
            E = np.zeros((2, 2))
            E[k, m] += 0.5
            E[m, k] += 0.5
            Cfd[..., k, m] = (last(EPS + h * E) - last(EPS - h * E)) / (2 * h)
    assert np.allclose(C, Cfd, rtol=1e-6, atol=1e-6 * np.abs(C).max())
    assert np.allclose(C, C.transpose(0, 1, 3, 2))


@pytest.mark.parametrize("name", MATERIALS)
def test_path_derivatives(name):
    """d sigma / d theta through the whole path (jax.jacfwd and
    jax.jacrev agree) and d C / d theta (second order) vs finite
    differences."""
    material, th = MATERIALS[name]
    step, start = cell(material)

    def S(t):
        return path(step, start, tuple(t))[0]
    t0 = jnp.array(th)
    dS = np.asarray(jax.jacfwd(S)(t0))
    assert np.allclose(jax.jacrev(S)(t0), dS, atol=1e-10 * np.abs(dS).max())
    # (the path's solutions vary between runs at the level of newton's
    # tolerance, multithreaded sums: ~1e-8 relative in the differences)
    assert np.allclose(dS, fd(S, t0, 1e-6), rtol=1e-6,
                       atol=1e-6 * np.abs(dS).max())

    def Calg(t):
        sig, (u, state) = path(step, start, tuple(t))
        return jax.jacfwd(lambda e: step(u, state, e, tuple(t))[2])(EPS)
    dC = np.asarray(jax.jacfwd(Calg)(t0))
    assert np.allclose(dC, fd(Calg, t0, 1e-6), rtol=1e-5,
                       atol=1e-6 * np.abs(dC).max())
