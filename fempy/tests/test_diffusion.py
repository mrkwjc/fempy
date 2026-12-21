"""Diffusion laws (Fourier, Darcy, Fick): assembly, exact solutions, type
separation from the solid laws."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import materials as M
from fempy import shapes
from fempy.assembly import load
from fempy.fields import nField
from fempy.solvers import dofs, newton


def steady(d, law, T0, fixed, f=0.0, axisym=False):
    return newton(lambda T: (M.residual(d, law, T, axisym=axisym) - f,
                             M.tangent(d, law, T, axisym=axisym)), T0, fixed)


def bar(n=8, etype="quad4", L=2.0):
    return shapes.rectangle(L, 0.5, n, 2, etype)


def with_ends(d, left, right):
    x = np.asarray(d.coors)[:, 0]
    T = np.zeros(d.nnode)
    T[np.asarray(d.ngroup("left"))] = left
    T[np.asarray(d.ngroup("right"))] = right
    T0 = nField(d, jnp.asarray(T))
    return T0, np.concatenate([dofs(T0, "left"), dofs(T0, "right")]), x


def test_linear_profile_and_flux():
    """T = 0 left, 1 right: linear T, flux -k / L everywhere."""
    d = bar()
    law = M.Fourier(3.0)
    T0, fixed, x = with_ends(d, 0.0, 1.0)
    T = steady(d, law, T0, fixed)
    np.testing.assert_allclose(T.data, x / 2.0, atol=1e-12)
    q = M.flux(d, law, T).data
    np.testing.assert_allclose(q[..., 0], -3.0 / 2.0, rtol=1e-12)
    np.testing.assert_allclose(q[..., 1:], 0.0, atol=1e-12)
    g = M.gradient(T).data
    assert g.shape[-1] == 3
    np.testing.assert_allclose(g[..., 0], 0.5, rtol=1e-12)


def test_source_quadratic_profile():
    """-k T'' = s, T = 0 at both ends: T = s x (L - x) / (2 k), exact with
    quadratic elements."""
    d = bar(4, "quad8")
    k, s, L = 2.0, 5.0, 2.0
    T0, fixed, x = with_ends(d, 0.0, 0.0)
    T = steady(d, M.Fourier(k), T0, fixed, f=load(d, s).data)
    np.testing.assert_allclose(T.data, s * x * (L - x) / (2 * k), atol=1e-11)


def test_anisotropic_rotated_conductivity():
    """T = a . x on the boundary: the linear field is the solution for
    any constant k tensor (2 x 2 or 3 x 3), the flux -k a."""
    d = shapes.rectangle(1.0, 1.0, 4, 4)
    Q = np.asarray(M.rotation(0.4))
    k3 = Q @ np.diag([4.0, 1.0, 2.0]) @ Q.T
    a = np.array([1.0, -2.0])
    x = np.asarray(d.coors)
    bnd = np.unique(np.concatenate([d.ngroup(s) for s in
                                    ("left", "right", "bottom", "top")]))
    T0 = nField(d, jnp.asarray(np.where(np.isin(np.arange(d.nnode), bnd),
                                        x @ a, 0.0)))
    for k in (k3, k3[:2, :2]):
        law = M.Fourier(k)
        T = steady(d, law, T0, dofs(T0, bnd))
        np.testing.assert_allclose(T.data, x @ a, atol=1e-12)
        q = M.flux(d, law, T).data
        np.testing.assert_allclose(q, np.broadcast_to(
            -k3 @ np.r_[a, 0.0], q.shape), atol=1e-12)


def test_axisymmetric_hollow_cylinder():
    """Radial conduction T(a) = 1, T(b) = 0: T = ln(b / r) / ln(b / a);
    the heat flow over the full circle 2 pi k / ln(b / a) per height."""
    a, b, h, k = 1.0, 3.0, 0.5, 2.0
    d = shapes.rectangle(b - a, h, 16, 1, "quad8", origin=(a, 0.0))
    T0, fixed, r = with_ends(d, 1.0, 0.0)
    law = M.Fourier(k)
    T = steady(d, law, T0, fixed, axisym=True)
    exact = np.log(b / r) / np.log(b / a)
    np.testing.assert_allclose(T.data, exact, atol=2e-5)
    # the reaction at the inner face: the heat flow out of the cylinder
    R = M.residual(d, law, T, axisym=True).data
    flow = R[np.asarray(d.ngroup("left"))].sum()
    np.testing.assert_allclose(flow, 2 * np.pi * k * h / np.log(b / a),
                               rtol=1e-4)


def test_darcy_hydrostatic():
    """p = 0 on top, no flow elsewhere, gravity: hydrostatic p = rho g
    (H - y), no flux."""
    H, rg = 2.0, 9.81e3
    d = shapes.rectangle(1.0, H, 2, 6)
    p0 = nField(d, 0.0)
    law = M.Darcy(1e-3, mu=2.0, weight=[0.0, -rg])
    p = steady(d, law, p0, dofs(p0, "top"))
    y = np.asarray(d.coors)[:, 1]
    np.testing.assert_allclose(p.data, rg * (H - y), rtol=1e-10, atol=1e-8)
    np.testing.assert_allclose(M.flux(d, law, p).data, 0.0, atol=1e-10)


def test_laws_of_one_form():
    """Fourier, Fick, Darcy (mu, no gravity) with one coefficient: the same
    residual and tangent."""
    d = shapes.rectangle(1.0, 1.0, 3, 3)
    T = nField(d, jnp.asarray(np.sin(np.asarray(d.coors).sum(1))))
    ref = M.residual(d, M.Fourier(1.5), T).data
    for law in (M.Fick(1.5), M.Darcy(3.0, mu=2.0)):
        np.testing.assert_allclose(M.residual(d, law, T).data, ref,
                                   rtol=1e-13, atol=1e-14)
    K1 = M.tangent(d, M.Fourier(1.5), T).todense()
    np.testing.assert_allclose(M.tangent(d, M.Fick(1.5), T).todense(), K1,
                               rtol=1e-13)


class Kirchhoff(M.Diffusive):
    """k(T) = k0 (1 + beta T): a nonlinear law (tangent by AD)."""

    def __init__(self, k0, beta):
        self.k0, self.beta = k0, beta

    def flux(self, g, phi, state):
        return -self.k0 * (1 + self.beta * phi) * g, state


def test_nonlinear_law():
    """k(T) = k0 (1 + beta T), T(0) = 0, T(L) = 1: T + beta T^2 / 2 is
    linear in x (Kirchhoff transform)."""
    beta = 2.0
    d = bar(32, "quad8")
    T0, fixed, x = with_ends(d, 0.0, 1.0)
    T = steady(d, Kirchhoff(1.0, beta), T0, fixed)
    theta = (1 + beta / 2) * x / 2.0
    exact = (np.sqrt(1 + 2 * beta * theta) - 1) / beta
    np.testing.assert_allclose(T.data, exact, atol=1e-6)


def test_derivative_wrt_conductivity():
    """T = 0 left, flux q0 into the right end: T(L) = q0 L / k, dT(L)/dk =
    -q0 L / k^2 (through newton)."""
    d = bar()
    q0, L = 3.0, 2.0
    T0 = nField(d, 0.0)
    fixed = dofs(T0, "left")
    f = load(d.boundary["right"], q0).data              # per unit area
    right = np.asarray(d.ngroup("right"))

    def tip(k):
        T = steady(d, M.Fourier(k), T0, fixed, f=f)
        return T.data[right].mean()

    k = 1.5
    np.testing.assert_allclose(tip(k), q0 * L / k, rtol=1e-10)
    np.testing.assert_allclose(jax.grad(tip)(k), -q0 * L / k ** 2,
                               rtol=1e-8)


def test_kinds_are_separated():
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    T = nField(d, 0.0)
    u = nField(d, [0.0, 0.0])
    with pytest.raises(TypeError, match="solid law"):
        M.KelvinVoigt(M.Fourier(1.0), M.isotropic(1.0, 0.3))
    M.KelvinVoigt(M.isotropic(1.0, 0.3), M.isotropic(0.1, 0.3))  # tensors
    with pytest.raises(TypeError, match="flux"):
        M.stress(d, M.Fourier(1.0), T)
    with pytest.raises(TypeError, match="stress"):
        M.flux(d, M.Elastic(M.isotropic(1.0, 0.3)), u)
    with pytest.raises(ValueError, match="scalar"):
        M.residual(d, M.Fourier(1.0), u)
    with pytest.raises(TypeError, match="Solid or Diffusive"):
        M.residual(d, M.Mises(), u)
    assert isinstance(M.Elastic(M.isotropic(1.0, 0.3)), M.Solid)
    assert isinstance(M.Darcy(1.0), M.Diffusive)


def test_model_takes_solid_laws():
    """Model (mechanics) points diffusion laws to their physics."""
    from fempy import Model
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    with pytest.raises(TypeError, match="diffusion laws: Heat"):
        Model(d, M.Fourier(1.0))
