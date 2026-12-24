"""Materials (substances) and the physics models of fields: Mechanics,
Heat, Flow, Diffusion; capacity, Convection, Radiation, Springs."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from scipy.optimize import brentq

from fempy import (BDF, Analysis, Convection, Dirichlet, Flow, Heat, Load,
                   Material, Mechanics, Model, Radiation, Diffusion, Springs,
                   shapes)
from fempy import materials as M
from fempy.fields import nField


def strip(n=8, L=2.0, etype="quad8"):
    return shapes.rectangle(L, 0.25, n, 1, etype)


def ends(T0, T1=None):
    c = [Dirichlet("left", T0)]
    return c if T1 is None else c + [Dirichlet("right", T1)]


def x_of(d):
    return np.asarray(d.coors)[:, 0]


# ### Material
def test_material_slots_and_parameters():
    m = Material(rho=2400.0, c=900.0, heat=M.Fourier(1.2),
                 solid=M.Elastic(M.isotropic(1.0, 0.3)))
    assert m.get("rho") == 2400.0 and m.get("alpha") is None
    assert "heat=Fourier" in repr(m)
    with pytest.raises(TypeError, match="heat= takes a Diffusive"):
        Material(heat=M.Elastic(M.isotropic(1.0, 0.3)))
    with pytest.raises(TypeError, match="solid= takes a Solid"):
        Material(solid=M.Fourier(1.0))
    leaves = jax.tree_util.tree_leaves(m)
    assert 2400.0 in leaves and 900.0 in leaves


# ### Heat, steady
def test_layers_in_series():
    """Two materials along x: T piecewise linear, one flux q = dT / sum
    L_i / k_i."""
    d = strip(8)
    left = np.asarray(d.xe.data)[:, 0] < 1.0
    d = d.with_groups(egroups={"a": left, "b": ~left})
    k1, k2 = 2.0, 0.5
    m = Heat(d, {"a": Material(heat=M.Fourier(k1)),
                 "b": Material(heat=M.Fourier(k2))},
             constraints=ends(10.0, 0.0))
    T = m.solve(m.zero(), m.initial_state())
    q = 10.0 / (1.0 / k1 + 1.0 / k2)
    x = x_of(d)
    exact = np.where(x <= 1.0, 10.0 - q * x / k1,
                     10.0 - q / k1 - q * (x - 1.0) / k2)
    np.testing.assert_allclose(T.data, exact, atol=1e-10)
    fl = m.flux(T, m.initial_state()).data
    np.testing.assert_allclose(fl[..., 0], q, rtol=1e-10)


def test_convection_end():
    """T(0) = T0, h (T - T_inf) out at x = L: T(L) = (k T0 / L + h T_inf)
    / (k / L + h), T linear."""
    d = strip(4)
    k, h, T0, Ti, L = 2.0, 5.0, 100.0, 20.0, 2.0
    m = Heat(d, M.Fourier(k), constraints=ends(T0),
             loads=[Convection("right", h, Ti)])
    T = m.solve(m.zero(), m.initial_state())
    TL = (k * T0 / L + h * Ti) / (k / L + h)
    np.testing.assert_allclose(T.data, T0 + (TL - T0) * x_of(d) / L,
                               rtol=1e-12)


def test_convection_derivative():
    """d T(L) / d h through Model.solve, the model built inside."""
    d = strip(4)
    k, T0, Ti, L = 2.0, 100.0, 20.0, 2.0
    right = np.asarray(d.ngroup("right"))

    def TL(h):
        m = Heat(d, M.Fourier(k), constraints=ends(T0),
                 loads=[Convection("right", h, Ti)])
        return m.solve(m.zero(), m.initial_state()).data[right].mean()

    h = 5.0
    exact = -(T0 - Ti) * (k / L) / (k / L + h) ** 2
    np.testing.assert_allclose(jax.grad(TL)(h), exact, rtol=1e-8)


def test_float32_parameter_derivative():
    """A float32 conductivity per element, held constant, while the
    derivative is taken in a float64 source: its zero tangent is float32
    (a float64 one was rejected by jax.jvp); the same derivative as with
    a float64 conductivity, and the one in the float32 field itself."""
    from fempy import eField
    d = strip(4)
    s = jnp.ones(d.nelem)

    def total(s, k):
        m = Heat(d, M.Fourier(eField(d, jnp.asarray(k))),
                 constraints=ends(0.0), loads=[Load(d, eField(d, s))])
        return m.solve(m.zero(), m.initial_state()).data.sum()

    k32 = np.full(d.nelem, 2.0, np.float32)
    ref = jax.grad(total)(s, k32.astype(float))
    np.testing.assert_allclose(jax.grad(total)(s, k32), ref, rtol=1e-12)
    gk = jax.grad(total, 1)(s, jnp.asarray(k32))
    assert gk.dtype == jnp.float32
    np.testing.assert_allclose(gk, jax.grad(total, 1)(s, k32.astype(float)),
                               rtol=1e-5)


def test_linear_rule_forward_tangent(monkeypatch):
    """An affine system solved with linear=True: the derivative rule takes
    K of the forward solve (_tangent_K not evaluated) for concrete
    primals, the same gradient as with K evaluated (linear=False); under
    an outer derivative (forward over reverse) K is the rule's, traced:
    the same second order."""
    import fempy.solvers as S
    from fempy import eField
    d = strip(8)

    def total(k, linear, jit=True):
        m = Heat(d, M.Fourier(eField(d, k)), constraints=ends(0.0),
                 loads=[Load(d, 1.0)])
        return m.solve(m.zero(), m.initial_state(), linear=linear,
                       jit=jit).data.sum()

    k = jnp.linspace(1.0, 2.0, d.nelem)
    ref = jax.grad(total)(k, False)
    np.testing.assert_allclose(jax.grad(total)(k, True), ref, rtol=1e-12)
    calls = []
    orig = S._tangent_K
    monkeypatch.setattr(S, "_tangent_K",
                        lambda *a: calls.append(1) or orig(*a))
    g = jax.grad(total)(k, True, False)
    assert not calls
    np.testing.assert_allclose(g, ref, rtol=1e-12)
    jax.grad(total)(k, False, False)
    assert calls
    v = jnp.cos(jnp.arange(d.nelem))
    h = [jax.jvp(jax.grad(lambda x: total(x, lin)), (k,), (v,))[1]
         for lin in (True, False)]
    np.testing.assert_allclose(h[0], h[1], rtol=1e-10)


def test_convection_reaction_affine():
    """Convection (a time-varying ambient value) and Reaction: bilinear
    terms, the residual affine, K once per dt (the summary's tier); a
    transient run equal to the general path's (newton iterations, K each
    step); its derivative in h (traced: the step matrix not kept) that
    of finite differences."""
    from fempy import Diffusion, Reaction
    d = strip(8)

    def run(h=5.0, fastest="constant"):
        m = Heat(d, Material(rho=1.0, c=1.0, heat=M.Fourier(2.0)),
                 constraints=ends(100.0),
                 loads=[Convection("right", h, 20.0,
                                   amplitude=lambda t: 1 + t)])
        a = Analysis(m, integrator=BDF(2), fastest=fastest)
        a.run([0.1, 0.2, 0.3, 0.4], record=())
        return a
    a = run()
    assert "linear, constant stiffness" in a.summary()
    r = Analysis(Diffusion(d, M.Fick(0.01), loads=[Reaction(1.0, 3.0)]))
    assert "linear, constant stiffness" in r.summary()
    r.step(1.0)
    np.testing.assert_allclose(r.u.data, 3.0, rtol=1e-12)
    b = run(fastest="nonlinear")
    np.testing.assert_allclose(a.u.data, b.u.data, rtol=1e-12)
    right = np.asarray(d.ngroup("right"))

    def TL(h):
        return run(h).u.data[right].mean()
    g = jax.grad(TL)(5.0)
    fd = (TL(5.0 + 1e-4) - TL(5.0 - 1e-4)) / 2e-4
    np.testing.assert_allclose(g, fd, rtol=1e-6)


def test_radiation_end():
    """T(0) = T0 (deg C), radiation to T_sky at x = L: k (T0 - T_L) / L =
    eps sigma ((T_L + 273.15)^4 - (T_sky + 273.15)^4)."""
    d = strip(4)
    k, eps, T0, Ts, L = 0.5, 0.9, 200.0, -10.0, 2.0
    m = Heat(d, M.Fourier(k), constraints=ends(T0),
             loads=[Radiation("right", eps, Ts)])
    T = m.solve(m.zero(), m.initial_state())
    sig, off = 5.670374419e-8, 273.15
    TL = brentq(lambda t: k * (T0 - t) / L
                - eps * sig * ((t + off) ** 4 - (Ts + off) ** 4), Ts, T0)
    np.testing.assert_allclose(T.data, T0 + (TL - T0) * x_of(d) / L,
                               rtol=1e-10)


def test_axisymmetric_solid_cylinder_with_source():
    """-k (1/r) (r T')' = s, T(R) = 0: T = s (R^2 - r^2) / (4 k), exact
    with quad8; no axis constraint for a scalar field."""
    R, k, s = 1.0, 2.0, 8.0
    d = shapes.rectangle(R, 0.5, 6, 1, "quad8")
    m = Heat(d, M.Fourier(k), axisymmetric=True,
             constraints=[Dirichlet("right", 0.0)], loads=[Load(d, s)])
    assert m.axis is None
    T = m.solve(m.zero(), m.initial_state())
    r = x_of(d)
    np.testing.assert_allclose(T.data, s * (R ** 2 - r ** 2) / (4 * k),
                               atol=1e-12)


# ### Heat, transient
def decay(order, steps, n=16):
    """A slab, T = 0 at both ends, T = sin(pi x) at t = 0: T = exp(-kappa
    pi^2 t) sin(pi x); the error at the middle at t = 0.5."""
    d = strip(n, L=1.0)
    rho, c, k = 2.0, 3.0, 6.0 / np.pi ** 2          # kappa pi^2 = 1
    m = Heat(d, Material(rho=rho, c=c, heat=M.Fourier(k)),
             constraints=ends(0.0, 0.0))
    x = x_of(d)
    a = Analysis(m, u=nField(d, jnp.asarray(np.sin(np.pi * x))),
                 integrator=BDF(order))
    a.run(np.linspace(0, 0.5, steps + 1)[1:])
    mid = np.argmin(abs(x - 0.5) + abs(np.asarray(d.coors)[:, 1]))
    return abs(float(a.u.data[mid]) - np.exp(-0.5))


def test_transient_orders():
    e1 = [decay(1, s) for s in (10, 20)]
    e2 = [decay(2, s) for s in (10, 20)]
    assert 1.8 < e1[0] / e1[1] < 2.2
    assert 3.5 < e2[0] / e2[1] < 4.5
    assert e2[1] < e1[1] / 10


def test_transient_constant_stiffness(monkeypatch):
    """Fourier with BDF(2): constant K (the summary's tier), the step
    matrix K + c0 C kept over equal steps (c0 off by an ulp too: the
    times of a linspace), one factorization for them; the solution that
    of the general path (K and K + c0 C each step), compiled (the steps
    after the first, fempy._scan) or eager."""
    from fempy import _scan, analysis as A

    def run(fastest="constant"):
        d = strip(16, L=1.0)
        m = Heat(d, Material(rho=2.0, c=3.0, heat=M.Fourier(0.6)),
                 constraints=ends(0.0, 1.0), loads=[Load(d, 2.0)])
        x = x_of(d)
        a = Analysis(m, u=nField(d, jnp.asarray(np.sin(np.pi * x))),
                     integrator=BDF(2), fastest=fastest)
        a.run(np.linspace(0, 0.5, 11)[1:], record=())
        return a
    a = run()
    assert "linear, constant stiffness" in a.summary()
    b = run(fastest="linear")
    np.testing.assert_allclose(a.u.data, b.u.data, rtol=1e-12, atol=1e-14)
    monkeypatch.setattr(_scan, "_ENABLED", False)
    e = run()
    # eager: steps 1 (BDF(1)), 2 (BDF(2)) at dt: two step matrices
    assert e.options["solver"].factorizations == 2
    assert A._STEP_MATRIX[0][1][1] is e.matrices()[1]
    np.testing.assert_allclose(e.u.data, b.u.data, rtol=1e-12, atol=1e-14)


def test_transient_default_integrator_and_results():
    d = strip(4, L=1.0)
    m = Heat(d, Material(rho=1.0, c=1.0, heat=M.Fourier(1.0)),
             constraints=ends(1.0))
    a = Analysis(m)
    a.run([0.1, 0.2], record=["u", "flux", "gradient"])
    assert type(a.integrator).__name__ == "BDF"
    assert a.results["flux"][0].data.shape[-1] == 3
    with pytest.raises(KeyError, match="no result 'stress'"):
        a.field("stress")
    with pytest.raises(TypeError, match="result of solid laws"):
        m.field("stress", a.u, a._states)
    with pytest.raises(KeyError, match="flux"):
        a.field("nothing")
    steady = Heat(d, M.Fourier(1.0), constraints=ends(1.0))
    assert steady.damping() is None


def test_capacity_matrices():
    """Heat: rho c; Flow: storage; Diffusion: capacity."""
    d = strip(2)
    z = nField(d, 0.0)
    from fempy.model import _jtangent, _mass_kernel
    unit = _jtangent(d, _mass_kernel(), z, 1.0).todense()
    cases = [Heat(d, Material(rho=2.0, c=3.0, heat=M.Fourier(1.0))),
             Flow(d, Material(storage=6.0, flow=M.Darcy(1.0))),
             Diffusion(d, Material(capacity=6.0, diffusion=M.Fick(1.0)))]
    for m in cases:
        np.testing.assert_allclose(m.damping().todense(), 6.0 * unit,
                                   rtol=1e-13)


# ### Mechanics
def test_mechanics_with_materials():
    """Material(rho, solid): the mass of rho (its total, per component:
    rho times the area); none without rho."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    law = M.Elastic(M.isotropic(10.0, 0.3))
    a = Mechanics(d, Material(rho=3.0, solid=law))
    np.testing.assert_allclose(a.mass().todense().sum(), 2 * 3.0)
    assert Model(d, Material(solid=law)).densities is None
    with pytest.raises(TypeError, match="a law, a Material"):
        Mechanics(d, lambda *a: 0.0)


def test_springs_foundation():
    """A block on normal springs under a top pressure (plane strain,
    laterally free): bottom u_y = -p / k_n, top u_y - p (1 - nu^2) H / E
    more."""
    E, nu, p, kn, H = 100.0, 0.3, 2.0, 50.0, 1.0
    d = shapes.rectangle(1.0, H, 2, 2)
    m = Mechanics(d, M.Elastic(M.isotropic(E, nu)),
                  constraints=[Dirichlet("left", comps=0)],
                  loads=[Springs("bottom", kn), Load("top", [0.0, -p])])
    u = m.solve(m.zero(), m.initial_state())
    y = np.asarray(d.coors)[:, 1]
    exact = -p / kn - p * (1 - nu ** 2) / E * y
    np.testing.assert_allclose(u.data[:, 1], exact, rtol=1e-10)


# ### Errors
def test_physics_errors():
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    two = d.with_groups(egroups={"a": np.asarray(d.xe.data)[:, 0] < 0.5,
                                 "b": np.asarray(d.xe.data)[:, 0] > 0.5})
    el = M.Elastic(M.isotropic(1.0, 0.3))
    with pytest.raises(TypeError, match="a diffusion law .* expected"):
        Heat(d, el)
    with pytest.raises(ValueError, match="has no heat= law"):
        Heat(d, Material(solid=el))
    with pytest.raises(ValueError, match="Rayleigh"):
        Heat(d, M.Fourier(1.0), rayleigh=(0.0, 0.1))
    with pytest.raises(ValueError, match="Convection needs a scalar"):
        Mechanics(d, el, loads=[Convection("top", 1.0)])
    with pytest.raises(ValueError, match="Springs needs a vector"):
        Heat(d, M.Fourier(1.0), loads=[Springs("top", 1.0)])
    with pytest.raises(ValueError, match="missing in group 'b'"):
        Heat(two, {"a": Material(rho=1.0, c=1.0, heat=M.Fourier(1.0)),
                   "b": Material(rho=1.0, heat=M.Fourier(1.0))})
    with pytest.raises(TypeError, match="loads are Load"):
        Heat(d, M.Fourier(1.0), loads=["top"])
