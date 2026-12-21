"""Analysis.save / load (restart): a run stopped, saved, loaded into the
analysis built again and continued = the run without the stop (the
material state, the integrators' carry, Macro and multipliers, the
out-of-plane values, the recorded results; of a CoupledAnalysis each
field's or block's analysis with its bound model)."""

import jax
import numpy as np
import pytest

import fempy.io
from fempy import (Analysis, Coupled, Dirichlet, Domain, Heat, Macro,
                   Material, Mechanics, OutOfPlane, Periodic,
                   ThermalExpansion, element, nField, shapes)
from fempy import materials as M
from fempy.analysis import BDF, Newmark, Static, _Start
from fempy.fields import Field
from fempy.tests.test_analysis import bar, wave_bar
from fempy.tests.test_generalized_plane import elastic, pin, rect
from fempy.tests.test_storage import Linear, strip

nan = np.nan


def same(a, b, rtol=1e-12):
    """Equal pytrees of fields and arrays (numbers: to round-off)."""
    la = jax.tree_util.tree_leaves(a, is_leaf=lambda x: isinstance(x, Field))
    lb = jax.tree_util.tree_leaves(b, is_leaf=lambda x: isinstance(x, Field))
    assert len(la) == len(lb)
    for x, y in zip(la, lb):
        assert type(x) is type(y)
        x = x.data if isinstance(x, Field) else x
        y = y.data if isinstance(y, Field) else y
        np.testing.assert_allclose(np.asarray(y), np.asarray(x), rtol=rtol,
                                   atol=rtol * (1 + np.abs(x).max()))


def core(an):
    """What the next step starts from: u, v, a, the material state and
    the integrator's carry (of each field's or block's analysis)."""
    runs = an._runs.values() if hasattr(an, "_runs") else [an]
    return [(r.u, r.v, r.a, r._states,
             {k: v for k, v in r._carry.items()
              if not isinstance(v, _Start)}) for r in runs]


def split(make, times, k, path, record, go=None):
    """(whole, first, then): the run of make() to 'times', and the same
    stopped after k steps, saved, loaded into make() and continued."""
    go = go or (lambda a, ts: a.run(ts, record=record))
    whole = make()
    go(whole, times)
    first = make()
    go(first, times[:k])
    first.save(path)
    then = make().load(path)
    assert then.t == first.t and then.times == first.times
    same(then.results, first.results)
    same(core(then), core(first))
    for name in record:                 # results right after the load
        same(then.field(name), first.field(name))
    go(then, times[k:])
    assert then.times == whole.times
    same(then.results, whole.results)
    same(core(then), core(whole))
    return whole, first, then


def test_plastic(tmp_path):
    path = tmp_path / "bar.npz"
    whole, first, then = split(lambda: bar(n=4)[0], [0.25, 0.5, 0.75, 1.0],
                               2, path, ["u", "kappa", "stress", "reaction"])
    same(then.reaction, whole.reaction)
    # the results without the script
    d, f, t = fempy.io.load(path, fields=True, times=True)
    assert fempy.io._domain_diff(fempy.io._domain_plain(first.domain),
                                 d) is None
    assert t == {k: [0.25, 0.5] for k in first.results}
    same(f, first.results)


@pytest.mark.parametrize("k", [0, 2])
def test_bdf2_storage(tmp_path, k):
    """BDF(2): u_old and the contents of the storage law carried (k = 0:
    saved before the first step, the start of the content kept)."""
    d = strip(16)
    T0 = nField(d, np.sin(np.pi * np.asarray(d.coors)[:, 0]))

    def make():
        return Analysis(Heat(d, Linear(1.0, 3.0), constraints=[
            Dirichlet("left", 0.0), Dirichlet("right", 0.0)]), u=T0,
            integrator=BDF(2))
    split(make, [0.01, 0.03, 0.04, 0.07], k, tmp_path / "heat.npz", ["u"])


def test_newmark(tmp_path):
    whole, _, then = split(lambda: wave_bar(Newmark()),
                           [0.5, 1.0, 1.5, 2.0], 2, tmp_path / "wave.npz",
                           ["u"])
    same(then._carry["rn"], whole._carry["rn"])


def test_out_of_plane(tmp_path):
    def make():
        return Analysis(rect(), elastic(), constraints=pin(rect()),
                        plane=OutOfPlane(force=1000.0,
                                         amplitude=lambda t: t ** 2))
    whole, _, then = split(make, [0.5, 1.0, 1.5], 1, tmp_path / "oop.npz",
                           ["u"])
    same(then.model.out_of_plane, whole.model.out_of_plane)
    np.testing.assert_allclose(then.out_of_plane.strain,
                               whole.out_of_plane.strain, rtol=1e-12)


def test_macro(tmp_path):
    """A plastic periodic cell under macro strain steps (set between the
    steps): the Macro's gradient, flux and solution carried."""
    macros = []

    def make():
        d = shapes.rectangle(1.0, 1.0, 3, 3, "quad4").with_groups(
            ngroups={"corner": [0]})
        E = Macro(strain=[[0.0, nan], [nan, nan]],
                  stress=[[nan, 0.0], [0.0, 0.0]])
        macros.append(E)
        return Analysis(d, M.Plastic(M.isotropic(200.0, 0.3),
                                     M.Mises(0.3)),
                        constraints=[Periodic("left", "right", macro=E),
                                     Periodic("bottom", "top", macro=E),
                                     Dirichlet("corner")])

    def go(a, ts):
        E = next(m for m in macros if a.model.constraints[0].macro is m)
        for t in ts:
            E.strain = [[0.001 * t, nan], [nan, nan]]
            a.step(t)
            a._record(a._recorder(["u", "stress"]))
    whole, _, then = split(make, [1.0, 2.0, 3.0, 4.0], 2,
                           tmp_path / "cell.npz", ["u", "stress"], go)
    E0 = whole.model.constraints[0].macro
    E1 = then.model.constraints[0].macro
    for k in ("grad", "flux", "_z"):
        same(getattr(E1, k), getattr(E0, k))
    assert float(np.asarray(E0.flux)[0, 0]) > 0.3     # (plastic)


def test_tie_before_the_first_step(tmp_path):
    """An analysis with a tie saved before its first solve (no tie forces
    yet), then loaded and stepped as the whole one."""
    def make():
        d = shapes.rectangle(1.0, 1.0, 2, 2)
        return Analysis(d, M.Elastic(M.isotropic(200.0, 0.3)), constraints=[
            Periodic("left", "right", jump=[0.01, 0.0]),
            Dirichlet("bottom", comps=1), Dirichlet([0], comps=0)])
    an = make()
    an.save(tmp_path / "tie.npz")
    then = make()
    then.load(tmp_path / "tie.npz")
    assert then.model.constraints[0].lam is None
    an.step(1.0)
    then.step(1.0)
    same(then.u, an.u)
    same(then.model.constraints[0].lam, an.model.constraints[0].lam)


def test_errors(tmp_path):
    path = tmp_path / "bar.npz"
    a = bar(n=4)[0]
    a.run([0.5], record={"u": None, "note": lambda an: "text"})
    with pytest.warns(UserWarning, match="'note'"):
        a.save(path)
    b = bar(n=4)[0].load(path)
    assert set(b.results) == {"u"}
    with pytest.raises(ValueError, match="another mesh"):
        bar(n=6)[0].load(path)
    # the domain: element, groups, measure

    def plastic(d):
        return Analysis(d, M.Plastic(M.isotropic(200e3, 0.3),
                                     M.Mises(250.0), H=2e3),
                        constraints=[Dirichlet("left", comps=0),
                                     Dirichlet("bottom", comps=1),
                                     Dirichlet("right", 0.02, comps=0,
                                               amplitude=lambda t: t)])
    d = a.domain
    assert plastic(d).load(path).t == 0.5
    with pytest.raises(ValueError, match="another measure"):
        plastic(d.with_measure(thickness=0.1)).load(path)
    with pytest.raises(ValueError, match="other egroups"):
        plastic(d.with_groups(egroups={"a": [0]})).load(path)
    with pytest.raises(ValueError, match="another element"):
        plastic(Domain(d.coors, d.conec, element(
            "quad8", degree=d.etype.degree + 2))).load(path)
    with pytest.raises(ValueError, match="another material state"):
        bar(n=4, mat=M.Elastic(M.isotropic(200e3, 0.3)))[0].load(path)
    with pytest.raises(ValueError, match="other constraints"):
        Analysis(bar(n=4)[0].model.with_constraints(
            [Dirichlet("top", comps=1)])).load(path)
    with pytest.raises(ValueError, match="another time integration"):
        bar(n=4, integrator=BDF(1))[0].load(path)
    import fempy.io
    fempy.io.save(tmp_path / "fields.npz", a.domain)
    with pytest.raises(ValueError, match="holds 'fempy.fields'"):
        bar(n=4)[0].load(tmp_path / "fields.npz")


@pytest.mark.parametrize("scheme", ["staggered", "monolithic"])
def test_coupled_consolidation(tmp_path, scheme):
    """A plastic (Drucker-Prager) sample consolidating: p and u iterated
    (Aitken) or one block."""
    from fempy.tests.test_consolidation import triaxial
    d = shapes.rectangle(0.5, 1.0, 1, 1, "quad8")

    def make():
        return Analysis(triaxial(d, "dp", scheme),
                        integrator={"p": BDF(1), "u": Static()})
    path = tmp_path / "triaxial.npz"
    whole, first, then = split(make, list(np.geomspace(1e-4, 1.0, 6)), 3,
                               path, ["u", "p", "u.stress"])
    d2, f, t = fempy.io.load(path, fields=True, times=True)
    same(f, first.results)
    assert t["p"] == first.times


def test_coupled_one_way(tmp_path):
    """Transient heat -> mechanics (thermal expansion), in order: the
    stress right after the load from the model bound at the last step."""
    from fempy.tests.test_coupling import point_supports, solid
    d = shapes.rectangle(1.0, 1.0, 3, 3, "quad8")

    def make():
        heat = Heat(d, Material(rho=1.0, c=1.0, heat=M.Fourier(2.0)),
                    constraints=[Dirichlet("left", 5.0),
                                 Dirichlet("right", 35.0,
                                           amplitude=lambda t: t)])
        mech = Mechanics(d, solid(T0=5.0), constraints=point_supports(d))
        return Analysis(Coupled({"u": mech, "T": heat},
                                effects=[ThermalExpansion()]))
    path = tmp_path / "thermal.npz"
    split(make, [0.1, 0.2, 0.3, 0.4], 2, path, ["T", "u", "stress"])
    # errors: an Analysis' file and back, other fields, read by gmsh
    with pytest.raises(ValueError, match="holds 'fempy.coupled'"):
        bar(n=4)[0].load(path)
    heat = Heat(d, Material(rho=1.0, c=1.0, heat=M.Fourier(2.0)))
    with pytest.raises(ValueError, match="other fields"):
        Analysis(Coupled({"T": heat})).load(path)
    other = tmp_path / "thermal.restart"            # any extension
    path.rename(other)
    assert make().load(other).t == 0.2
    with pytest.raises(ValueError, match="fempy.io.load"):
        fempy.io.read(other)
