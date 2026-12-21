"""The initial state of the materials: Model.initial_state(values) and
Analysis(..., state=...) by entry name (a number, an array of the entry's
shape or a field; per element group), CoupledAnalysis by "field.entry",
the other fields bound to it, monolithic blocks, derivatives by it."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (BDF, Analysis, BiotStorage, Coupled, Dirichlet,
                   EffectiveStress, Flow, Heat, Load, Material, Mechanics,
                   Static, gField, nField, of, shapes)
from fempy import freezing as F
from fempy import materials as M

C = M.isotropic(200e3, 0.3)
EP = jnp.zeros((3, 3)).at[0, 0].set(1e-3)


def plastic():
    return M.Plastic(C, M.Mises(1e9))


def test_values_by_name_and_group():
    """A number, an array of the entry's shape and a field (cut to the
    groups); zero elsewhere and in a group whose law lacks the entry."""
    d = shapes.rectangle(2.0, 1.0, 4, 2)
    left = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)[:, 0] < 1.0
    d = d.with_groups(egroups={"a": left, "b": ~left})
    m = Mechanics(d, {"a": plastic(), "b": M.Elastic(C)})
    kappa = gField(d, jnp.arange(d.nelem, dtype=float)[:, None]
                   * jnp.ones(d.ngauss))
    st = m.initial_state({"plastic_strain": EP, "kappa": kappa})
    a, b = st
    names = plastic().state_names
    np.testing.assert_array_equal(a[names.index("plastic_strain")].data,
                                  np.broadcast_to(EP, (4, 4, 3, 3)))
    np.testing.assert_array_equal(a[names.index("kappa")].data[:, 0],
                                  np.flatnonzero(left))
    assert not np.any(a[names.index("backstress")].data)
    assert b == ()
    full = m.state_field("kappa", st).data[:, 0]
    np.testing.assert_array_equal(full, np.where(left, np.arange(8), 0.0))
    one = Mechanics(d, plastic()).initial_state({"kappa": 2.0})
    assert one[0][1].data.shape == (8, 4) and np.all(one[0][1].data == 2.0)


def test_errors():
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    m = Mechanics(d, plastic())
    with pytest.raises(KeyError, match="'ice'.*plastic_strain"):
        m.initial_state({"ice": 1.0})
    with pytest.raises(ValueError, match="'kappa'.*shape \\(2,\\)"):
        m.initial_state({"kappa": jnp.ones(2)})
    with pytest.raises(ValueError, match="another domain"):
        m.initial_state({"kappa": gField(shapes.rectangle(1.0, 1.0, 2, 2),
                                         1.0)})
    with pytest.raises(TypeError, match="dict"):
        Analysis(m, state=m.initial_state())
    with pytest.raises(KeyError, match="no material state"):
        Analysis(d, lambda u, v, x: 0.0 * u, u=nField(d, 0.0),
                 state={"kappa": 1.0})


def test_plastic_strain_of_a_clamped_body():
    """A body clamped all round with an initial plastic strain: u = 0,
    the stress -C : eps_p, from the start and after a step."""
    d = shapes.rectangle(1.0, 1.0, 3, 3)
    m = Mechanics(d, plastic(), constraints=[
        Dirichlet(s) for s in ("left", "right", "top", "bottom")])
    an = Analysis(m, state={"plastic_strain": EP})
    an.step(1.0)
    want = -jnp.einsum("ijkl,kl->ij", C, EP)
    np.testing.assert_allclose(an.field("stress").data,
                               np.broadcast_to(want, (9, 4, 3, 3)),
                               atol=1e-9)
    assert np.allclose(an.u.data, 0.0)
    np.testing.assert_array_equal(an.field("plastic_strain").data[0, 0],
                                  EP)


def heated(S0, n=20):
    """An insulated body frozen to -5 (undercooling 10: the ice of S0
    kept), heated by 1e8 J/m^3; (T at the end, the ice left)."""
    d = shapes.rectangle(1.0, 1.0, 2, 2)
    law = F.Freezing(2.0, 2e6, 1e8, dT=10.0, supercool=10.0)
    an = Analysis(Heat(d, law, loads=[Load(d, 1e6)]), u=nField(d, -5.0),
                  state=None if S0 is None else {"ice": S0})
    an.run(np.linspace(0.0, 100.0, n + 1)[1:])
    return an.u.data.mean(), an.field("ice").data.max()


def test_latent_heat_of_the_initial_ice():
    """The ice melts on heating, its latent heat L S0 taken: T rises by
    (Q - L S0) / C; dT/dS0 = -L / C by AD."""
    T, S = heated(None)
    np.testing.assert_allclose(T, 45.0, rtol=1e-9)
    T, S = heated(0.4)
    np.testing.assert_allclose(T, 25.0, rtol=1e-9)
    assert S == 0.0
    np.testing.assert_allclose(jax.grad(lambda s: heated(s, 5)[0])(0.4),
                               -50.0, rtol=1e-9)


def frozen_bar(state, field="u"):
    """A bar at -5 C (T prescribed; undercooling 10: the given ice kept)
    whose stiffness grows with the ice, pulled at its end: the end
    displacement."""
    d = shapes.rectangle(4.0, 1.0, 4, 1)
    heat = Heat(d, F.Freezing(2.0, 2e6, 1e8, dT=10.0, supercool=10.0),
                constraints=[Dirichlet(np.arange(d.nnode), -5.0)])
    law = of("T.ice", lambda s: M.Elastic(M.isotropic(1e3 * (1 + 9 * s),
                                                      0.0)))
    mech = Mechanics(d, law, constraints=[Dirichlet("left")],
                     loads=[Load("right", [1.0, 0.0])])
    an = Analysis(Coupled({"T": heat, field: mech}), state=state)
    an.step(1.0)
    return float(an.field(field).data[:, 0].max())


def test_coupled_by_field_and_entry():
    """'T.ice' (or 'ice': one field has it) read by the solid: the
    stiffness of the ice from the start."""
    u0 = frozen_bar(None)
    np.testing.assert_allclose(frozen_bar({"T.ice": 0.4}), u0 / 4.6,
                               rtol=1e-9)
    np.testing.assert_allclose(frozen_bar({"ice": 0.4}), u0 / 4.6,
                               rtol=1e-9)
    with pytest.raises(KeyError, match="of no field.*T.ice"):
        frozen_bar({"damage": 0.4})
    with pytest.raises(KeyError, match="no state entries \\['crack'\\]"):
        frozen_bar({"T.crack": 0.4})


def test_monolithic_block():
    """An initial plastic strain in a consolidating column: the
    monolithic block (u, p) and the staggered iterations (fixed stress)
    agree."""
    Moed = 200e3 * 0.7 / (1.3 * 0.4)

    def run(scheme):
        d = shapes.rectangle(0.1, 1.0, 1, 6, "quad8")
        mat = Material(biot=1.0, solid=plastic(), flow=M.Darcy(1e-5))
        mech = Mechanics(d, mat, constraints=[
            Dirichlet("left", comps=0), Dirichlet("right", comps=0),
            Dirichlet("bottom")])
        flow = Flow(d, mat, constraints=[Dirichlet("top", 0.0)])
        an = Analysis(Coupled({"u": mech, "p": flow}, scheme=scheme,
                              effects=[BiotStorage(fixed_stress=1 / Moed),
                                       EffectiveStress()],
                              tol=1e-12),
                      state={"u.plastic_strain": 1e-4 * jnp.eye(3)},
                      integrator={"p": BDF(1), "u": Static()})
        an.step(0.01)
        return an.field("u").data, an.field("p").data
    um, pm = run("monolithic")
    us, ps = run("staggered")
    assert np.abs(pm).max() > 0.0
    np.testing.assert_allclose(um, us, rtol=1e-6, atol=1e-12)
    np.testing.assert_allclose(pm, ps, rtol=1e-6, atol=1e-9)
