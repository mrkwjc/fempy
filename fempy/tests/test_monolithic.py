"""Monolithic coupling (stage 2): Coupled(..., scheme="monolithic") solves
each cycle of the dependencies as one system (fempy._monolithic): the
same solutions as the staggered iterations, in one newton, through
softening where the sweeps do not converge, derivatives through it."""

import contextlib
import io

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Coupled, Diffusion,
                   Dirichlet, EffectiveStress, Flow, Heat, Load, Material,
                   Mechanics, Newmark, Reaction, Static, ThermalExpansion,
                   Tie, nField, of, shapes)
from fempy import materials as M
from fempy.tests.test_poro import H, Q, column, terzaghi


def consolidation(scheme, n=20, steps=48, verbose=False):
    d, mech, flow, Moed = column(n=n)
    c = Coupled({"u": mech, "p": flow}, scheme=scheme, effects=[
        BiotStorage(fixed_stress=1.0 / Moed), EffectiveStress()])
    a = Analysis(c, u={"p": nField(d, Q)}, verbose=verbose,
                 integrator={"p": BDF(2), "u": Static()})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        for t in np.geomspace(1e-3, 0.5, steps):
            a.step(t)
    return d, a, Moed, buf.getvalue().count("newton")


def test_terzaghi_as_staggered():
    """One block (u, p): Terzaghi's series as the staggered split, the
    results by field; a linear step is one newton iteration."""
    d, mono, Moed, n_mono = consolidation("monolithic", verbose=True)
    _, stag, _, n_stag = consolidation("staggered", verbose=True)
    assert mono.coupled.units == [("u", "p")]
    for name in ("p", "u", "stress", "flux", "u.reaction", "p.reaction"):
        np.testing.assert_allclose(mono.field(name).data,
                                   stag.field(name).data, atol=1e-6)
    y = np.asarray(d.coors)[:, 1]
    p, _ = terzaghi(mono.t, H - y, Moed)
    assert abs(mono.field("p").data - p).max() < 3e-3
    assert n_mono < n_stag / 4          # (newton lines: ~2 per step)


def bar(n, steps, umax=4e-4):
    """The gradient damage bar of test_damage (a weaker middle element),
    monolithic: the end forces."""
    d = shapes.rectangle(1.0, 0.05, n, 1, "quad8")
    weak = np.arange(n) == n // 2
    d = d.with_groups(egroups={"weak": weak, "rest": ~weak})
    C1, K0 = M.isotropic(1.0, 0.0), 1e-4

    def law(k0):
        return of("e", lambda e: M.Damage(C1, k0, beta=300.0, e=e))
    mech = Mechanics(d, {"weak": law(0.9 * K0), "rest": law(K0)},
                     constraints=[Dirichlet("left", comps=0),
                                  Dirichlet(np.array([0]), comps=1),
                                  Dirichlet("right", 1.0, comps=0,
                                            amplitude=lambda t: t)])
    nl = Diffusion(d, M.Fick(0.1 ** 2), loads=[
        Reaction(1.0, of("u.strain", M.equivalent_strain))])
    a = Analysis(Coupled({"u": mech, "e": nl}, scheme="monolithic"),
                 integrator={"u": Static(), "e": Static()}, maxiter=60)
    right = np.flatnonzero(np.isclose(np.asarray(d.coors)[:, 0], 1.0))
    F = []
    for t in np.linspace(0, umax, steps + 1)[1:]:
        a.step(t)
        F.append(float(np.asarray(a.field("u.reaction").data)[right, 0]
                       .sum()))
    return np.array(F)


def test_gradient_damage_past_the_peak():
    """Softening past the peak (the staggered sweeps need thousands
    there): converged, mesh objective."""
    F20, F40 = bar(20, 8), bar(40, 8)
    assert F20[-1] < 0.93 * F20.max()           # (past the peak)
    np.testing.assert_allclose(F40, F20, rtol=1e-2)


def test_derivative_through_a_monolithic_step():
    """jax.grad of the settlement by the permeability through two
    monolithic steps = finite differences."""
    def settlement(k):
        d = shapes.rectangle(0.1, 1.0, 1, 6, "quad8")
        mat = Material(biot=1.0, solid=M.Elastic(M.isotropic(1.0, 0.3)),
                       flow=M.Darcy(k))
        mech = Mechanics(d, mat, constraints=[
            Dirichlet("left", comps=0), Dirichlet("right", comps=0),
            Dirichlet("bottom")], loads=[Load("top", [0.0, -1.0])])
        flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)])
        a = Analysis(Coupled({"u": mech, "p": flow}, scheme="monolithic",
                             effects=[BiotStorage(), EffectiveStress()]),
                     u={"p": nField(d, 1.0)},
                     integrator={"p": BDF(1), "u": Static()})
        a.step(0.02)
        a.step(0.05)
        top = int(np.argmax(np.asarray(d.coors)[:, 1]))
        return a.field("u").data[top, 1]
    k, h = 1.0, 1e-5
    fd = (settlement(k + h) - settlement(k - h)) / (2 * h)
    np.testing.assert_allclose(jax.grad(settlement)(k), fd, rtol=1e-6)


def test_units_and_errors():
    """The units: fields ahead of a cycle and after it solved alone, the
    cycle one block; what a block does not take."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    mat = Material(biot=1.0, alpha=1e-5, storage=1e-2,
                   solid=M.Elastic(M.isotropic(1.0, 0.3)),
                   flow=M.Darcy(1.0), heat=M.Fourier(1.0))
    heat = Heat(d, Material(rho=1.0, c=1.0, alpha=1e-5, heat=M.Fourier(1.0)),
                constraints=[Dirichlet("left", 1.0)])
    mech = Mechanics(d, mat, constraints=[Dirichlet("left"),
                                          Dirichlet("bottom")])
    flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)])
    late = Diffusion(d, Material(capacity=1.0, diffusion=of(
        "u.strain", lambda e: M.Fick(1.0 + 0.0 * e[0, 0]))))
    fields = {"T": heat, "p": flow, "u": mech, "q": late}
    effects = [ThermalExpansion(T0=0.0), BiotStorage(fixed_stress=True),
               EffectiveStress()]
    c = Coupled(fields, effects=effects, scheme="monolithic")
    assert c.units == [("T",), ("p", "u"), ("q",)]
    a = Analysis(c, integrator={"T": BDF(1), "p": BDF(1), "u": Static(),
                                "q": BDF(1)})
    a.step(0.1)
    ref = Analysis(Coupled(fields, effects=effects, tol=1e-10,
                           maxiter=300, relax="aitken"),
                   integrator={"T": BDF(1), "p": BDF(1), "u": Static(),
                               "q": BDF(1)}).step(0.1)
    for name in ("T", "p", "u", "q"):
        np.testing.assert_allclose(a.field(name).data, ref.field(name).data,
                                   rtol=1e-6, atol=1e-9)
    with pytest.raises(ValueError, match="scheme"):
        Coupled(fields, effects=effects, scheme="newton")
    with pytest.raises(ValueError, match="orders"):
        Analysis(c, integrator={"p": BDF(1), "u": BDF(2)})
    with pytest.raises(ValueError, match="dynamics"):
        Analysis(c, integrator={"p": BDF(1), "u": Newmark()})
    tied = Mechanics(d, mat, constraints=[Dirichlet("left"),
                                          Tie("bottom", "top")])
    with pytest.raises(TypeError, match="Dirichlet only"):
        Analysis(Coupled({**fields, "u": tied}, effects=effects,
                         scheme="monolithic"))


def test_affine_laws_effects_blocks():
    """Affine at a fixed state (newton's linear: one evaluation a step):
    Fourier, Darcy; an `of` law of x; effects of coefficients of no
    fields; Biot's block (BiotStorage, EffectiveStress). Not: a law of
    its own field, a storage law, effects with coefficients of fields, a
    Content of an `of`. Biot's block from rest the same as evaluated
    (newton's test at the scale of u)."""
    from fempy import Content
    from fempy import linearity as L

    def linear(model):
        return L.tier(model)[0] != "nonlinear"
    d = shapes.rectangle(1.0, 1.0, 2, 2, "quad8")
    C = M.isotropic(1.0, 0.3)
    assert linear(Heat(d, M.Fourier(1.0)))
    assert not linear(Heat(d, of("T", lambda T: M.Fourier(1 + T))))
    assert not linear(Flow(d, M.VanGenuchten(1.0, 1.0, 2.0)))
    graded = of("x", lambda x: M.Implex(M.Plastic(C, M.Mises(1 + x[1]))))
    assert linear(Mechanics(d, graded))
    f = of("T", lambda T: 1e-5 * (1 + T))
    assert M.Eigenstrain("T", 1e-5, 0.0).affine
    assert not M.Eigenstrain("T", f, 0.0).affine
    assert M.PoreStress(("p",), (1.0,), 1.0).affine
    assert not M.PoreStress(("p",), (f,), 1.0).affine
    assert not M.PoreStress((f,), (1.0,), 1.0).affine
    assert M.Prestress(of("x", lambda x: x[1] * jnp.eye(3)), C).affine

    def block(effects, fastest="constant"):
        _, mech, flow, _ = column(n=4)
        a = Analysis(Coupled({"u": mech, "p": flow}, scheme="monolithic",
                             effects=effects),
                     integrator={"p": BDF(1), "u": Static()}, fastest=fastest)
        return a, a._runs[("u", "p")]
    biot = [BiotStorage(), EffectiveStress()]
    assert linear(block(biot)[1].model)
    more = Content("p", of("u.strain", lambda e: 0.1 * jnp.trace(e)))
    assert not linear(block(biot + [more])[1].model)
    # the reasons (summary): the first law or effect against it

    def why(model):
        return L.tier(model)[1]
    assert why(Heat(d, of("T", lambda T: M.Fourier(1 + T)))) \
        .endswith("reads T (the law changes with the solution)")
    assert why(Flow(d, M.VanGenuchten(1.0, 1.0, 2.0))) == \
        "VanGenuchten has a content (a storage law)"
    assert why(block(biot + [more])[1].model) == \
        "field 'p': the effect ContentTerm('content', of('u.strain', " \
        "<lambda>)) is not affine"
    a, blk = block(biot)
    s = " ".join(a.summary().split())
    for part in ("scheme monolithic", "order: (u, p)",
                 "block (u, p): one system", "Mechanics 'u'", "Flow 'p'",
                 "effects: BiotStorage", "integrator: BDF(1)",
                 "one solve a step (K each step: storage terms)"):
        assert part in s, part
    runs = []
    for fastest in ("constant", "nonlinear"):
        a, blk = block(biot, fastest)
        a.step(0.01)
        a.step(0.02)
        runs.append((a.field("u").data, a.field("p").data))
    for x, y in zip(*runs):
        np.testing.assert_allclose(x, y, atol=1e-12 * float(
            np.abs(y).max()))
