import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import Analysis, Dirichlet, Load, Material, Model, shapes
from fempy import materials as M
from fempy.analysis import GeneralizedAlpha

allc = np.allclose


def bar(E=200.0, P=2.0, **kw):
    """A plane strain bar 4 x 1 fixed at the left, pulled at the right."""
    d = shapes.rectangle(4.0, 1.0, nx=8, ny=2, etype="quad8")
    m = Model(d, M.Elastic(M.isotropic(E, 0.25)),
              constraints=[Dirichlet("left")],
              loads=[Load("right", [P, 0.0])], **kw)
    return d, m


def tip(u, d):
    """The mean x displacement of the right end (nodes from the concrete
    domain d: the model's coordinates are traced under jax.grad)."""
    x = np.asarray(d.coors)
    return jnp.mean(u.data[np.isclose(x[:, 0], 4.0), 0])


def test_pure_functions():
    """solve, update, field, residual of a model: the solution of
    Analysis; the residual vanishes at the free dofs."""
    d, m = bar()
    st = m.initial_state()
    u = m.solve(m.zero(), st, t=1.0)
    a = Analysis(m)
    a.step(1.0)
    assert allc(u.data, a.u.data)
    assert allc(m.field("mises", u, st).data, a.field("mises").data)
    r = np.asarray(m.residual(u, st, 1.0).data).reshape(-1)
    free = np.ones(r.size, bool)
    free[np.ravel(m.constraints[0].resolve(u)[1])] = False
    assert np.abs(r[free]).max() < 1e-8 * np.abs(r).max()
    assert m.update(u, st) is not None and m.zero().shape == u.shape
    assert float(m.external(0.5).data.sum()) == pytest.approx(2.0 * 1.0)


def test_solve_defaults():
    """solve() starts from the zero unknown and the initial state; with a
    state given, only the missing argument is the default."""
    d = shapes.rectangle(1.0, 0.1, 4, 1)
    m = Model(d, M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0)),
              constraints=[Dirichlet("left", comps=0),
                           Dirichlet("bottom", comps=1),
                           Dirichlet("right", 0.002, comps=0)])
    s0 = m.initial_state()
    u = m.solve(m.zero(), s0)
    assert np.array_equal(m.solve().data, u.data)
    assert np.array_equal(m.solve(state=s0).data, u.data)
    assert allc(m.solve(u).data, u.data)
    # after the plastic step the initial state is another problem
    s1 = m.update(u, s0)
    back = [c for c in m.constraints if c.nodes == "right"][0]
    back.value = 0.0
    m.solve(u, s1)
    assert back.reaction.sum() < -1.0
    m.solve(u)
    assert abs(back.reaction.sum()) < 1e-8


def test_analysis_of_a_model_equals_shortcut():
    """Analysis(model, ...) and Analysis(d, physics, ...) are the same
    (a dynamic step load); physics arguments with a model: an error."""
    d = shapes.rectangle(10.0, 1.0, nx=10, ny=1, etype="quad8")
    kw = dict(constraints=[Dirichlet("left", comps=0),
                           Dirichlet("bottom", comps=1)],
              loads=[Load("right", [1.0, 0.0])])
    mat = Material(rho=1.0, solid=M.Elastic(M.isotropic(1.0, 0.0)))
    a1 = Analysis(Model(d, mat, **kw), integrator=GeneralizedAlpha(0.8))
    a2 = Analysis(d, mat, integrator=GeneralizedAlpha(0.8), **kw)
    for t in (0.5, 1.0, 1.5):
        a1.step(t)
        a2.step(t)
    assert allc(a1.u.data, a2.u.data) and allc(a1.v.data, a2.v.data)
    with pytest.raises(TypeError, match="belong to the Model"):
        Analysis(Model(d, mat), rayleigh=(0.1, 0.0))
    with pytest.raises(ValueError, match="needs vshape"):
        Model(d, lambda *a: 0.0)


def test_grad_with_respect_to_a_model():
    """jax.grad of an objective of the solution with respect to the
    model: a Model-shaped gradient. The tip displacement scales as P / E:
    the derivatives along C and along the load values are -tip and tip."""
    d, m = bar()

    def objective(m):
        return tip(m.solve(m.zero(), m.initial_state(), t=1.0), d)
    J = objective(m)
    g = jax.grad(objective)(m)
    assert isinstance(g, Model)
    C = m.materials[0].C
    assert float(jnp.sum(g.materials[0].C * C)) == pytest.approx(
        -float(J), rel=1e-8)
    gf = jnp.asarray(g.load_f[0])
    assert float(jnp.sum(gf * jnp.asarray(m.load_f[0]))) == pytest.approx(
        float(J), rel=1e-8)


def test_rebuilt_model_shares_static_structure():
    """Models built again with the same structure have equal static data
    (jax caches hit, e.g. inside a differentiated function); a different
    structure does not."""
    _, m1 = bar()
    _, m2 = bar(E=300.0)
    _, m3 = bar(axisymmetric=True)
    assert m1._s == m2._s and hash(m1._s) == hash(m2._s)
    assert m1._s != m3._s
    assert m3.axis is not None and m1.axis is None


def test_at_dt_and_groups():
    """at_dt sets the materials' dt (viscoelastic), groups list the
    element groups, matrices of a model."""
    d = shapes.rectangle(2.0, 1.0, nx=4, ny=2, etype="quad8")
    xc = np.asarray(d.xe.data)[:, 0]
    d = d.with_groups(egroups={"a": xc < 1.0, "b": xc > 1.0})
    ve = M.Viscoelastic(M.isotropic(1.0, 0.3),
                        [(M.isotropic(2.0, 0.3), 0.5)], dt=1.0)
    m = Model(d, {"a": Material(rho=1.0, solid=ve),
                  "b": Material(rho=2.0,
                                solid=M.Elastic(M.isotropic(3.0, 0.3)))})
    assert [k for k, *_ in m.groups] == ["a", "b"]
    assert m.at_dt(0.1).materials[0].dt == 0.1
    assert m.at_dt(0.0) is m
    Mm = m.mass()
    total = float(Mm.to_scipy().sum()) / 2      # sum over both components
    assert total == pytest.approx(1.0 * 1.0 + 2.0 * 1.0)
    assert m.damping() is None


def test_gravity_is_the_weight():
    """Gravity(g) on the materials' rho is the Load rho g; Gravity() is
    9.81 down the last axis (y in 2D, z in 3D), a number g its
    magnitude; Acceleration(a) is Gravity(-a); the amplitude scales
    it."""
    from fempy import Acceleration, Gravity
    d = shapes.rectangle(2.0, 1.0, nx=4, ny=2, etype="quad8")
    law = M.Elastic(M.isotropic(100.0, 0.3))
    g = [0.0, -9.81]
    ref = Model(d, law, loads=[Load(d, [0.0, -2.0 * 9.81])]).external(1.0)
    m1 = Model(d, Material(rho=2.0, solid=law), loads=[Gravity(g)])
    heavy = Material(rho=2.0, solid=law)
    m2 = Model(d, heavy, loads=[Acceleration([0.0, 9.81])])
    m3 = Model(d, heavy,
               loads=[Gravity(g, amplitude=([0.0, 1.0], [0.0, 1.0]))])
    assert allc(m1.external(1.0).data, ref.data)
    assert allc(m2.external(1.0).data, ref.data)
    assert allc(m3.external(0.25).data, 0.25 * ref.data)
    m4 = Model(d, Material(rho=2.0, solid=law), loads=[Gravity()])
    assert allc(m4.external(1.0).data, ref.data)
    b = shapes.box(1.0, 2.0, 0.5, nx=1, etype="hexa8")
    f = Model(b, Material(rho=2.0, solid=law),
              loads=[Gravity(10.0)]).external(1.0).data
    assert allc(np.asarray(f).sum(0), [0.0, 0.0, -2.0 * 10.0 * 1.0])
    assert allc(ref.data.sum(0), [0.0, -2.0 * 9.81 * 2.0])
    assert [type(ld).__name__ for ld in m1.loads] == ["Gravity"]


def test_gravity_of_element_groups():
    """Each element group weighs by its own density (the materials'
    rho)."""
    from fempy import Gravity
    d = shapes.rectangle(2.0, 1.0, nx=4, ny=2, etype="quad8")
    xc = np.asarray(d.xe.data)[:, 0]
    d = d.with_groups(egroups={"a": xc < 1.0, "b": xc > 1.0})
    law = M.Elastic(M.isotropic(100.0, 0.3))
    m = Model(d, {"a": Material(rho=1.0, solid=law),
                  "b": Material(rho=3.0, solid=law)},
              loads=[Gravity([0.0, -10.0])])
    da, db = m.gdomains
    ref = Model(d, {"a": law, "b": law}, loads=[
        Load(da, [0.0, -10.0]), Load(db, [0.0, -30.0])]).external(1.0)
    assert allc(m.external(1.0).data, ref.data)


def test_acceleration_axisymmetric_and_centripetal():
    """Axisymmetric (over the full circle): the weight of a ring, rho g
    pi (r2^2 - r1^2) h, and the centrifugal force of a spinning one (the
    frame's centripetal acceleration -omega^2 r, an `of` of the
    position): its radial resultant rho omega^2 2 pi (r2^3 - r1^3) h / 3;
    a field of the acceleration the same."""
    from fempy import Acceleration, Gravity, of, nField
    d = shapes.rectangle(1.0, 0.5, nx=4, ny=2, origin=(1.0, 0.0),
                         etype="quad8")
    law = M.Elastic(M.isotropic(100.0, 0.3))
    rho, w = 2.0, 3.0
    mat = Material(rho=rho, solid=law)
    m = Model(d, mat, axisymmetric=True, loads=[Gravity()])
    f = np.asarray(m.external(1.0).data).sum(0)
    assert allc(f, [0.0, -rho * 9.81 * np.pi * (4.0 - 1.0) * 0.5])
    spin = of("x", lambda x: -w ** 2 * x[0] * jnp.array([1.0, 0.0]))
    m = Model(d, mat, axisymmetric=True, loads=[Acceleration(spin)])
    f = np.asarray(m.external(1.0).data)
    exact = rho * w ** 2 * 2 * np.pi * (8.0 - 1.0) / 3 * 0.5
    assert allc(f.sum(0), [exact, 0.0])
    x = np.asarray(d.coors)
    a = nField(d, -w ** 2 * x * np.array([1.0, 0.0]))
    m = Model(d, mat, axisymmetric=True, loads=[Acceleration(a)])
    assert allc(np.asarray(m.external(1.0).data), f)   # (quad8: exact)


def test_acceleration_of_time_and_rigid_motion():
    """A free body in a frame accelerating by a(t) = [t, 0] (an `of` of
    the time, rebuilt each step) moves rigidly by u = -t^3 / 6 (Newmark,
    the linear acceleration method beta = 1/6: exact here)."""
    from fempy import Acceleration, of
    from fempy.analysis import Newmark
    d = shapes.rectangle(2.0, 1.0, nx=2, ny=1, etype="quad8")
    a = Acceleration(of("t", lambda t: jnp.array([t, 0.0])))
    an = Analysis(d, Material(rho=1.5,
                              solid=M.Elastic(M.isotropic(100.0, 0.3))),
                  loads=[a], integrator=Newmark(beta=1 / 6))
    assert an.model._varying_loads
    for k in range(1, 6):
        an.step(0.1 * k)
    t = 0.5
    assert allc(an.u.data[:, 0], -t ** 3 / 6, atol=1e-12)
    assert allc(an.u.data[:, 1], 0.0, atol=1e-12)
    assert allc(an.a.data[:, 0], -t, atol=1e-10)


def test_gravity_derivative_by_the_density():
    """A hanging column's sag is linear in rho: its derivative with
    respect to the materials' rho (through the weight) is sag / rho."""
    from fempy import Gravity
    d = shapes.rectangle(1.0, 4.0, nx=1, ny=4, etype="quad8")
    law = M.Elastic(M.isotropic(100.0, 0.3))

    def sag(rho):
        m = Model(d, Material(rho=rho, solid=law),
                  constraints=[Dirichlet("top")],
                  loads=[Gravity([0.0, -9.81])])
        return -jnp.sum(m.solve(m.zero(), m.initial_state(), 1.0).data[:, 1])
    s, ds = jax.value_and_grad(sag)(2.0)
    assert float(s) > 0
    assert allc(ds, s / 2.0, rtol=1e-10)


def test_acceleration_errors():
    """No density, a diffusion physics, a wrong vector: errors."""
    from fempy import Gravity, Heat
    d = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
    law = M.Elastic(M.isotropic(100.0, 0.3))
    with pytest.raises(ValueError, match="needs the density"):
        Model(d, law, loads=[Gravity([0.0, -9.81])])
    with pytest.raises(ValueError, match="body force of a solid"):
        Heat(d, M.Fourier(1.0), loads=[Gravity([0.0, -9.81])])
    with pytest.raises(ValueError, match="a vector of 2"):
        Model(d, Material(rho=1.0, solid=law),
              loads=[Gravity([0.0, 0.0, -9.81])])


def test_preview_fields(monkeypatch):
    """Model.preview: the element groups (indices, keys in the name), the
    moduli (solids C_1111 and C_1212, conduction k_11: also given as a
    field), the fixed components per node (fixed dofs and Dirichlet
    constraints), the fields given; a kernel model has no moduli; the
    fields go to fempy.mesh.preview."""
    from fempy import Heat, eField
    from fempy.assembly import energy
    import fempy.mesh
    d = shapes.rectangle(2.0, 1.0, 4, 2)
    X = np.asarray(d.xe.data)[:, 0]
    dg = d.with_groups(egroups={"a": X < 1, "b": X > 1})
    C1, C2 = M.isotropic(1.0, 0.25), M.isotropic(4.0, 0.25)
    m = Model(dg, {"a": M.Elastic(C1), "b": M.Elastic(C2)}, fixed=[0, 1])
    f = m._preview_fields()
    assert sorted(f) == ["C_1111", "C_1212", "fixed", "group (0 a, 1 b)"]
    np.testing.assert_array_equal(f["group (0 a, 1 b)"].data, X > 1)
    np.testing.assert_allclose(f["C_1111"].data,
                               np.where(X > 1, C2[0, 0, 0, 0],
                                        C1[0, 0, 0, 0]))
    np.testing.assert_allclose(f["C_1212"].data,
                               np.where(X > 1, C2[0, 1, 0, 1],
                                        C1[0, 1, 0, 1]))
    assert f["fixed"].data[0] == 2 and f["fixed"].data[1:].sum() == 0
    k = np.arange(8.0) + 1
    h = Heat(d, M.Fourier(eField(d, k)),
             constraints=[Dirichlet("left", 0.0)])
    extra = eField(d, np.ones(8))
    f = h._preview_fields({"extra": extra})
    assert sorted(f) == ["extra", "fixed", "k_11"]
    np.testing.assert_allclose(f["k_11"].data, k)
    left = np.asarray(d.coors)[:, 0] == 0
    np.testing.assert_array_equal(f["fixed"].data, left)
    assert f["extra"] is extra

    def psi(u, gu, x):
        return 0.5 * gu @ gu
    assert Model(d, energy(psi), vshape=())._preview_fields() == {}
    got = []
    monkeypatch.setattr(fempy.mesh, "preview",
                        lambda dom, fields: got.append((dom, fields)))
    h.preview({"extra": extra})
    assert got[0][0] is h.domain and sorted(got[0][1]) == sorted(f)
