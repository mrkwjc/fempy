"""Storage laws (a content m(phi, state) of a diffusion law): freezing
with latent heat (Neumann's solution, hysteresis), unsaturated flow (van
Genuchten), conservation of the content by BDF, newton's line search."""

import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq
from scipy.special import erf, erfc

from fempy import (BDF, Analysis, Coupled, Dirichlet, Flow, Heat, Material,
                   Mechanics, Model, Newmark, Static, integrate, nField, of,
                   shapes, weak)
from fempy import freezing as F
from fempy import materials as M
from fempy.solvers import newton

K_ICE, C_ICE, L_ICE = 2.0, 2e6, 1e8         # W/m/K, J/m^3/K, J/m^3


def strip(n=80, L=1.0):
    return shapes.rectangle(L, 0.02, n, 1, "quad4")


class Linear(M.Diffusive):
    """m = c phi: the storage law of a constant capacity."""

    def __init__(self, k, c):
        self.k, self.c = k, c

    def content(self, phi, state):
        return self.c * phi, state

    def flux(self, g, phi, state):
        return -self.k * g, state


@pytest.mark.parametrize("order", [1, 2])
def test_linear_content_is_the_capacity(order):
    d = strip(16)
    x = np.asarray(d.coors)[:, 0]
    T0 = nField(d, jnp.asarray(np.sin(np.pi * x)))
    bc = [Dirichlet("left", 0.0), Dirichlet("right", 0.0)]
    times = [0.01, 0.03, 0.04, 0.07]
    out = []
    for m in (Heat(d, Material(rho=1.0, c=3.0, heat=M.Fourier(1.0)),
                   constraints=bc),
              Heat(d, Linear(1.0, 3.0), constraints=bc)):
        a = Analysis(m, u=T0, integrator=BDF(order))
        a.run(times, record=["u"])
        out.append(a.u.data)
    assert Heat(d, Linear(1.0, 3.0))._storing == (True,)
    np.testing.assert_allclose(out[1], out[0], rtol=1e-10, atol=1e-13)


def neumann(x, t, Ts, Ti, Tf=0.0):
    """Two-phase Stefan problem, equal properties of ice and water:
    the front at 2 lam sqrt(a t)."""
    a = K_ICE / C_ICE
    Ss, Sl = C_ICE * (Tf - Ts) / L_ICE, C_ICE * (Ti - Tf) / L_ICE
    e = np.exp
    lam = brentq(lambda q: (Ss / erf(q) - Sl / erfc(q)) * e(-q * q)
                 / np.sqrt(np.pi) - q, 1e-6, 3.0)
    eta = x / (2 * np.sqrt(a * t))
    T = np.where(eta < lam, Ts + (Tf - Ts) * erf(eta) / erf(lam),
                 Ti - (Ti - Tf) * erfc(eta) / erfc(lam))
    return T, 2 * lam * np.sqrt(a * t)


@pytest.mark.parametrize("order", [1, 2])
def test_freezing_front(order):
    """A slab at 5 C, its face held at -10 C for a day: T and the front
    (ice saturation 1/2) as Neumann's solution (narrow freezing range;
    newton needs the line search: Analysis turns it on)."""
    d = strip()
    m = Heat(d, F.Freezing(K_ICE, C_ICE, L_ICE, dT=0.1),
             constraints=[Dirichlet("left", -10.0)])
    a = Analysis(m, u=nField(d, 5.0), integrator=BDF(order))
    a.run(np.linspace(0, 86400.0, 25)[1:], record=[])
    x = np.asarray(d.coors)[:, 0]
    T, X = neumann(x, 86400.0, -10.0, 5.0)
    near = x < 0.5                          # (the slab is finite)
    assert abs(a.u.data - T)[near].max() < 0.1
    ice = np.asarray(a.field("ice").data).mean(1)
    xc = np.asarray(d.xe.data)[:, 0]
    front = np.interp(0.5, ice[::-1], xc[::-1])
    assert abs(front - X) < 2e-3


@pytest.mark.parametrize("order", [1, 2])
def test_enthalpy_conserved(order):
    """An insulated slab, half frozen, half warm: the total enthalpy is
    kept to round-off (BDF on the content), through freezing with
    hysteresis."""
    d = strip(40)
    x = np.asarray(d.coors)[:, 0]
    m = Heat(d, F.Freezing(K_ICE, C_ICE, L_ICE, dT=0.5, supercool=1.0,
                           k_f=3.0, C_f=1.8e6))
    a = Analysis(m, u=nField(d, jnp.asarray(np.where(x < 0.5, -5.0, 5.0))),
                 integrator=BDF(order))
    a.step(1.0)                     # (the initial ice: from no ice)
    H0 = float(integrate(m.content(a.u, a._states)))
    a.run(np.linspace(0, 86400.0, 13)[1:], record=[])
    H1 = float(integrate(m.content(a.u, a._states)))
    assert abs(H1 - H0) < 1e-9 * L_ICE * 0.02
    assert float(a.field("ice").data.max()) > 0.5


def test_ice_hysteresis():
    law = F.Freezing(K_ICE, C_ICE, L_ICE, dT=1.0, supercool=2.0)
    S = 0.0
    seen = []
    for T in (-1.0, -4.0, -1.0, -0.5, 1.0):
        S = float(law.ice(T, S))
        seen.append(S)
    # supercooled water at -1; frozen at -4; ice kept at -1; melting
    np.testing.assert_allclose(seen, [0.0, 1.0, 1.0, 0.5, 0.0], atol=1e-14)


def vg(K=1e-5):
    """A loam (pressure heads in m, K in m/s, gravity along -y)."""
    return M.VanGenuchten(K, alpha=3.6, n=1.56, theta_r=0.078,
                          theta_s=0.43, weight=[0.0, -1.0])


def test_richards_hydrostatic():
    """Water table at y = 1 (p = 0 there, fixed at the bottom), no flow at
    the top: hydrostatic p = 1 - y above and below the table, by the
    steady (Static) solve; the saturation readable."""
    d = shapes.rectangle(0.1, 2.0, 1, 20, "quad8")
    m = Flow(d, vg(), constraints=[Dirichlet("bottom", 1.0)])
    a = Analysis(m, u=nField(d, -0.5), integrator=Static())
    a.step(1.0)
    y = np.asarray(d.coors)[:, 1]
    np.testing.assert_allclose(a.u.data, 1.0 - y, atol=1e-9)
    Se = np.asarray(a.field("saturation").data)
    assert Se.max() == 1.0 and 0.2 < Se.min() < 0.9


@pytest.mark.parametrize("order", [1, 2])
def test_richards_redistribution_conserves_water(order):
    """A closed column, wet top over dry bottom: water moves down, the
    total stays; in physical units (K = 1e-5 m/s, s) as with K = 1 and
    the times scaled (newton's test is relative to the force scale)."""
    d = shapes.rectangle(0.1, 1.0, 1, 20, "quad8")
    y = np.asarray(d.coors)[:, 1]
    p0 = nField(d, jnp.asarray(np.where(y > 0.5, -0.1, -2.0)))
    out = []
    for K in (1e-5, 1.0):
        m = Flow(d, vg(K))
        a = Analysis(m, u=p0, integrator=BDF(order))
        W0 = float(integrate(m.content(a.u, m.initial_state())))
        a.run(np.geomspace(1e-3, 1.0, 16) / K, record=[])
        W1 = float(integrate(m.content(a.u, a._states)))
        assert abs(W1 - W0) < 1e-10 * W0
        out.append(np.asarray(a.u.data))
    np.testing.assert_allclose(out[0], out[1], atol=1e-8)
    top, bottom = out[0][np.argmax(y)], out[0][np.argmin(y)]
    assert -2.0 < bottom and top < -0.1        # (redistributed)


def test_storage_laws_and_the_integrators():
    d = strip(8)
    m = Heat(d, F.Freezing(K_ICE, C_ICE, L_ICE), constraints=[
        Dirichlet("left", -5.0)])
    a = Analysis(m, u=nField(d, 5.0))
    a.step(3600.0)
    assert type(a.integrator).__name__ == "BDF"
    # Static: the steady state (the content ignored): T = -5
    s = Analysis(m, u=nField(d, 5.0), integrator=Static())
    s.step(1.0)
    np.testing.assert_allclose(s.u.data, -5.0, atol=1e-10)
    with pytest.raises(ValueError, match="needs the density"):
        Analysis(m, u=nField(d, 5.0), integrator=Newmark())
    with pytest.raises(TypeError, match="storage law"):
        M.content(d, M.Fourier(1.0), nField(d, 0.0))


def test_storage_law_replaces_the_capacity():
    """Materials with rho, c in all groups; a storage law in one: its
    content there (not rho c); a group with neither: an error."""
    d = strip(8)
    left = np.asarray(d.xe.data)[:, 0] < 0.5
    two = d.with_groups(egroups={"a": left, "b": ~left})
    law = Linear(1.0, 5.0)
    m = Heat(two, {"a": Material(rho=1.0, c=2.0, heat=law),
                   "b": Material(rho=1.0, c=5.0, heat=M.Fourier(1.0))})
    assert m._storing == (True, False)
    ref = Heat(two, {"a": law, "b": Linear(1.0, 5.0)})
    T0 = nField(two, jnp.asarray(np.asarray(two.coors)[:, 0]))
    out = []
    for mm in (m, ref):
        a = Analysis(mm, u=T0, integrator=BDF(1))
        a.run([0.1, 0.2], record=[])
        out.append(a.u.data)
    np.testing.assert_allclose(out[0], out[1], rtol=1e-12)
    # an `of` giving a plain law where the capacity is missing
    with pytest.raises(ValueError, match="missing in group 'a'"):
        Heat(two, {"a": of("x", lambda x: M.Fourier(1.0)),
                   "b": Material(rho=1.0, c=5.0, heat=M.Fourier(1.0))})
    ok = Heat(two, {"a": of("x", lambda x: Linear(1.0, 2.0 + x[0])),
                    "b": Material(rho=1.0, c=5.0, heat=M.Fourier(1.0))})
    assert ok._storing == (True, False)


def test_mechanics_reads_the_ice():
    """A solid twice as stiff when frozen: E (1 + S) of 'T.ice'."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    E, nu, e = 10.0, 0.3, 0.01
    heat = Heat(d, F.Freezing(K_ICE, C_ICE, L_ICE, dT=1.0),
                constraints=[Dirichlet(np.arange(d.nnode), -5.0)])
    bc = [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
          Dirichlet("right", e, comps=0)]
    mech = Mechanics(d, of("T.ice", lambda s: M.Elastic(
        M.isotropic(E * (1 + s), nu))), constraints=bc)
    a = Analysis(Coupled({"T": heat, "u": mech}), u={"T": nField(d, 5.0)},
                 integrator={"T": BDF(1), "u": Static()})
    a.run([3600.0, 7200.0], record=[])
    stiff = Mechanics(d, M.Elastic(M.isotropic(2 * E, nu)), constraints=bc)
    u = stiff.solve(stiff.zero(), stiff.initial_state())
    np.testing.assert_allclose(a["u"].u.data, u.data, rtol=1e-8, atol=1e-14)


# ### newton's line search
def test_newton_line_search():
    """r = int atan(u) v: Newton from u = 2 overshoots and diverges; with
    the line search it converges to 0."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    m = Model(d, weak(lambda v, gv, u, gu, x: jnp.arctan(u) * v),
              vshape=())
    u0 = nField(d, 2.0)
    with pytest.raises(RuntimeError):
        newton(m.system, u0, args=(m.initial_state(), 0.0), maxiter=10)
    u = newton(m.system, u0, args=(m.initial_state(), 0.0),
               linesearch=True)
    np.testing.assert_allclose(u.data, 0.0, atol=1e-12)


def test_line_search_default_with_lagrange():
    """Storage laws turn the line search on by default, except with a
    Lagrange constraint, which newton's line search does not take: a
    model with both is solved (was: ValueError from newton); the summary
    says so; an explicit linesearch=True still raises."""
    from fempy.constraints import Lagrange
    d = strip(8)
    left = d.boundary["left"]
    mean = Lagrange(lambda T: T.integrate() / 0.02 - 0.5)
    m = Heat(d, Linear(1.0, 3.0), constraints=[Dirichlet(left, 0.0), mean])
    a = Analysis(m, u=nField(d, 0.0), integrator=BDF(1))
    a.run([0.01, 0.02])
    np.testing.assert_allclose(float(a.u.integrate()) / 0.02, 0.5,
                               rtol=1e-10)
    assert "line search" not in a.summary()
    b = Analysis(Heat(d, Linear(1.0, 3.0),
                      constraints=[Dirichlet(left, 0.0)]),
                 u=nField(d, 0.0), integrator=BDF(1))
    assert "line search" in b.summary()
    c = Analysis(m, u=nField(d, 0.0), integrator=BDF(1), linesearch=True)
    with pytest.raises(ValueError, match="linesearch"):
        c.step(0.01)
