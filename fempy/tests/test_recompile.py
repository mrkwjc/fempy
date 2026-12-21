"""No recompilation when a model is built and run again with other
parameter values (the same structure): no new program lowered to XLA in
the second build and run (the persistent cache cannot hide it: lowering
comes before it). Cases where caches were keyed by object identity:
subdomains (element groups), Lagrange constraints, the solver objects of
an Analysis in newton's derivative rule, a monolithic block, the
constraints of a cell (Macro, Lagrange, MacroEnergy)."""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, BiotStorage, Coupled, Dirichlet,
                   EffectiveStress, Flow, Heat, Lagrange, Load, Material,
                   Mechanics, of, shapes)
from fempy import materials as M
from fempy.application import Application, Output, Parameter
from fempy.tests.test_application import Rod, conductivity

monitoring = pytest.importorskip("jax._src.monitoring")
LOWER = "/jax/core/compile/jaxpr_to_mlir_module_duration"


class Lowerings:
    """Counts the programs lowered to XLA while active."""

    def __enter__(self):
        self.n = 0

        def listener(event, duration, **kw):
            if event == LOWER:
                self.n += 1
        self._listener = listener
        monitoring.register_event_duration_secs_listener(listener)
        return self

    def __exit__(self, *exc):
        monitoring.unregister_event_duration_listener(self._listener)


def ramp(t):
    return t


def mean_x(u):
    return u.data[:, 0].mean() - 1e-3


D = shapes.rectangle(2.0, 1.0, nx=4, ny=2)
X = np.asarray(D.xe.data)[:, 0]
DG = D.with_groups(egroups={"a": X < 1, "b": X > 1})
D8 = shapes.rectangle(1.0, 1.0, nx=2, ny=2, etype="quad8")


def supports():
    return [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]


def groups(E):
    return Analysis(DG, {"a": M.Plastic(M.isotropic(E, 0.3), M.Mises(E / 1e3)),
                         "b": M.Elastic(M.isotropic(E, 0.3))},
                    constraints=supports() + [
                        Dirichlet("right", 2e-3, comps=0, amplitude=ramp)])


def lagrange(E):
    return Analysis(D, M.Elastic(M.isotropic(E, 0.3)),
                    constraints=supports() + [Lagrange(mean_x)])


def monolithic(E):
    m = Material(biot=0.8, storage=1e-6, flow=M.Darcy(1e-3),
                 solid=M.Elastic(M.isotropic(E, 0.3)))
    return Analysis(Coupled({
        "p": Flow(D8, m, constraints=[Dirichlet("top", 0.0)]),
        "u": Mechanics(D8, m, constraints=supports(), loads=[
            Load("top", [0.0, -1.0], amplitude=ramp)])},
        effects=[BiotStorage(), EffectiveStress()], scheme="monolithic"))


@pytest.mark.parametrize("build, record", [
    (groups, ["u", "mises", "reaction"]), (lagrange, ["u"]),
    (monolithic, ["p", "u", "stress"])], ids=["groups", "lagrange",
                                              "monolithic"])
def test_built_again_not_compiled(build, record):
    build(200e3).run([0.5, 1.0], record=record)
    with Lowerings() as c:
        build(210e3).run([0.5, 1.0], record=record)
    assert c.n == 0


def test_derivatives_not_compiled_again():
    """The derivative rule of newton is keyed by the solver's settings, not
    by the solver object of each Analysis."""
    app = Rod()
    for mode in ("forward", "reverse"):
        app.jacobian("flow", mode=mode)
        with Lowerings() as c:
            app.jacobian("flow", mode=mode, k0=1.1)
        assert c.n == 0, mode


@pytest.mark.parametrize("bc", ["periodic", "generalized"])
def test_cells_built_again_not_compiled(bc):
    """A cell built again (its own Macro, Tie, Lagrange and MacroEnergy
    objects, Generalized's closures made again): its apparent tensor and
    the derivatives compile nothing new (the constraints keyed by value,
    the Macro by its structure)."""
    import jax
    from fempy.homogenization import apparent
    from fempy.tests.test_homogenization import cell, zero_strain

    def f(E2):
        return apparent(cell(bc, zero_strain(), E2))
    C0, dC0 = f(10.0), jax.jacfwd(f)(10.0)
    with Lowerings() as c:
        C1, dC1 = f(11.0), jax.jacfwd(f)(10.0)
    assert c.n == 0
    assert not np.allclose(C0, C1)
    np.testing.assert_allclose(dC1, dC0, rtol=1e-12, atol=1e-14)


class LongRod(Rod):
    """The rod's length a parameter: its coordinates are traced."""

    parameters = Rod.parameters + [Parameter("L", 1.0, (0.5, 2.0))]

    def build(self, p):
        d = self.domain
        d = d.replace(coors=d.coors * jnp.array([p["L"], 1.0]))
        law = of("T", conductivity, p["k0"], p["k1"])
        return Analysis(Heat(d, Material(heat=law), constraints=[
            Dirichlet("left", 0.0),
            Dirichlet("right", 100.0, amplitude=ramp)]))


def test_coordinates_as_parameters_not_compiled_again():
    """The coordinates enter the rule's key only for AMG solvers (their
    near-nullspace): a geometry parameter keeps one compiled rule; the
    derivative with respect to it as finite differences."""
    app = LongRod()
    v, d = app.jacobian("flow", ["L"], mode="reverse")
    with Lowerings() as c:
        app.jacobian("flow", ["L"], mode="reverse", L=1.2)
    assert c.n == 0
    h = 1e-6
    fd = (app.run(L=1 + h).outputs["flow"][-1] -
          app.run(L=1 - h).outputs["flow"][-1]) / (2 * h)
    np.testing.assert_allclose(d["L"], fd, rtol=1e-6)


class Cylinder(Application):
    """A solid cylinder under a pressure on its top, its height L a
    parameter (axisymmetric: its coordinates traced, the axis given;
    optional: found from their value under jax.grad, jax.jvp, jax.jacfwd,
    needed only under jax.jit or jax.vmap)."""

    name = "cylinder"
    parameters = [Parameter("E", 100.0, (50.0, 200.0)),
                  Parameter("L", 1.0, (0.5, 2.0))]
    outputs = [Output("top", per="step")]

    def setup(self):
        self.domain = shapes.rectangle(0.5, 1.0, nx=2, ny=3, etype="quad8")
        x = np.asarray(self.domain.coors)
        self.top = np.flatnonzero(np.isclose(x[:, 1], 1.0))
        self.times = [1.0]

    def build(self, p):
        d = self.domain
        d = d.replace(coors=d.coors * jnp.array([1.0, p["L"]]))
        return Analysis(Mechanics(
            d, M.Elastic(M.isotropic(p["E"], 0.25)), axisymmetric=True,
            axis="left",                # (optional, see above)
            constraints=[Dirichlet("bottom", comps=1)],
            loads=[Load("top", [0.0, -2.0], amplitude=ramp)]))

    def record(self, an):
        return {"top": an.u.data[self.top, 1].mean()}


def test_axisymmetric_geometry_not_compiled_again():
    """An axisymmetric solid with a geometry parameter (the axis given:
    the coordinates traced): check() passes, the jacobian at another
    height lowers no new program; u_top = -q L / E and its derivatives."""
    app = Cylinder().check()
    v, d = app.jacobian("top", ["L", "E"])
    np.testing.assert_allclose(v, -2.0 / 100.0, rtol=1e-10)
    with Lowerings() as c:
        v, d = app.jacobian("top", ["L", "E"], L=1.3)
    assert c.n == 0
    np.testing.assert_allclose(d["L"], -2.0 / 100.0, rtol=1e-10)
    np.testing.assert_allclose(d["E"], 2.0 * 1.3 / 100.0 ** 2, rtol=1e-10)


class Pull(Application):
    """A plane strain bar (2 x 1, on rollers) pulled by a prescribed
    displacement s of its right end (a parameter: traced values)."""

    name = "pull"
    parameters = [Parameter("E", 100.0, (50.0, 200.0)),
                  Parameter("s", 0.01, (0.0, 0.1))]
    outputs = [Output("corner", per="step")]

    def setup(self):
        self.domain = shapes.rectangle(2.0, 1.0, nx=2, ny=2, etype="quad8")
        x = np.asarray(self.domain.coors)
        self.corner = np.flatnonzero(np.isclose(x[:, 0], 2.0) &
                                     np.isclose(x[:, 1], 1.0))
        self.times = [1.0]

    def build(self, p):
        return Analysis(Mechanics(
            self.domain, M.Elastic(M.isotropic(p["E"], 0.25)),
            constraints=supports() + [
                Dirichlet("right", p["s"], comps=0, amplitude=ramp)]))

    def record(self, an):
        return {"corner": an.u.data[self.corner, 1].sum()}


def test_dirichlet_value_not_compiled_again():
    """A prescribed displacement as a parameter: the jacobian at another
    value lowers no new program; u_y = -nu / (1 - nu) s H / L, its
    derivative in s that factor, none in E."""
    app = Pull().check()
    k = -0.25 / 0.75 / 2.0
    v, d = app.jacobian("corner", ["s", "E"])
    np.testing.assert_allclose(v, k * 0.01, rtol=1e-10)
    with Lowerings() as c:
        v, d = app.jacobian("corner", ["s", "E"], s=0.02)
    assert c.n == 0
    np.testing.assert_allclose(v, k * 0.02, rtol=1e-10)
    np.testing.assert_allclose(d["s"], k, rtol=1e-10)
    np.testing.assert_allclose(d["E"], 0.0, atol=1e-12)


def test_steps_compile_once(monkeypatch):
    """A transient heat analysis from a field of a Python number (T0 =
    20): the step's system compiles once (the number's weak type made
    strong: no second compilation once the solution replaces it, nor a
    third once the BDF2 history does; the tests' tier check off: it
    compiles the general system)."""
    import logging

    import jax
    import fempy.analysis
    from fempy import BDF, nField
    monkeypatch.setattr(fempy.analysis, "_CHECK_TIERS", False)
    T0 = nField(D, 20.0)
    assert not T0.data.weak_type
    names = []

    class Names(logging.Handler):
        def emit(self, record):
            m = record.getMessage()
            if m.startswith("Compiling jit("):
                names.append(m[len("Compiling jit("):].split(")")[0])
    log = logging.getLogger("jax")
    h = Names()
    log.addHandler(h)
    try:
        with jax.log_compiles():
            a = Analysis(Heat(D, Material(rho=1.0, c=1.0,
                                          heat=M.Fourier(1.0)),
                              constraints=[Dirichlet("left", 0.0)]),
                         u=T0, integrator=BDF(2))
            for t in (0.1, 0.2, 0.3, 0.4):
                a.step(t)
    finally:
        log.removeHandler(h)
    # (Fourier: a constant stiffness, the step's system _affine_first_parts)
    assert names.count("_affine_first_parts") == 1
    assert names.count("system") == 0


def test_setup_compiles_whole_programs():
    """The geometry of a new domain (Gauss points, volumes, boundary
    normals) and a sum of matrices of different patterns compile as one
    program each (domain._mapped, _gathered, assembly._union_sum), not
    operation by operation (each compiled again for every new shape: the
    first step of a model of several groups spent seconds in them)."""
    import logging

    import jax
    from fempy import shapes as S
    names = []

    class Names(logging.Handler):
        def emit(self, record):
            m = record.getMessage()
            if m.startswith("Compiling jit("):
                names.append(m[len("Compiling jit("):].split(")")[0])
    log = logging.getLogger("jax")
    h = Names()
    log.addHandler(h)
    d = S.rectangle(1.3, 0.7, nx=7, ny=3, etype="quad8")   # (new shapes)
    b = d.boundary["right"]
    try:
        with jax.log_compiles():
            d._gcoors, d._gvol, d._ecoors, b._normal
            x = np.asarray(d.xe.data)[:, 0]
            mat = Material(rho=1.0, solid=M.Elastic(M.isotropic(1.0, 0.3)))
            m = Mechanics(d.with_groups(egroups={"a": x < 0.6,
                                                 "b": x > 0.6}),
                          {"a": mat, "b": mat})
            m.mass()
    finally:
        log.removeHandler(h)
    assert "_union_sum" in names and "_mapped" in names
    for op in ("less", "select_n", "scatter-add", "gather"):
        assert op not in names, (op, names)


def test_load_compiled_per_shape():
    """A load on a new domain of the same shapes (a new mesh object) is
    not compiled again: _load_arrays is a jit of the arrays, cached by
    shape (a jit of the domain would compile per domain object: its
    topology is static aux data compared by identity)."""
    from fempy import shapes as S
    from fempy.assembly import load
    d1 = S.rectangle(1.1, 0.9, nx=5, ny=2, etype="quad8")
    d2 = S.rectangle(1.7, 0.4, nx=5, ny=2, etype="quad8")
    load(d1.boundary["top"], [0.0, -1.0])
    load(d1, [0.5, 0.0])
    with Lowerings() as c:
        load(d2.boundary["top"], [0.0, -2.0])
        load(d2, [0.1, 0.2])
    assert c.n == 0
