"""
Generalized boundary conditions with the springs' stiffness from a Model
(D10 step 2b): Model.moduli, Generalized(C=model), Model.with_constraints;
conduction against old fempy's PoissonSVE.solve_generalized; the thermal
expansion of a two-phase cell; a staggered thermoelastic Coupled cell.
"""

import os

import numpy as np
import pytest

from fempy import (Analysis, Coupled, Heat, Material, Mechanics,
                   ThermalExpansion, eField, nField, shapes, tensor as T)
from fempy import materials as M
from fempy.constraints import Generalized, Macro
from fempy.domain import Domain

EPS = np.array([[0.01, 0.003], [0.003, -0.002]])
PH = {"one": (1.0, 0.3, 1e-3), "two": (10.0, 0.2, 2e-4)}  # E, nu, alpha


def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


def laminate(n=4, frac=0.4, etype="quad4"):
    """[0, 2] x [0, 1], phase 'one' below y = frac."""
    d = shapes.rectangle(2, 1, 2 * n, n, etype)
    yc = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)[:, 1]
    return d.with_groups(egroups={"one": np.flatnonzero(yc < frac),
                                  "two": np.flatnonzero(yc >= frac)})


def mechanics(d, thermal=False, **kw):
    mats = {k: Material(solid=M.Elastic(M.isotropic(E, nu)), alpha=a,
                        T0=0.0) for k, (E, nu, a) in PH.items()}
    m = Mechanics(d, mats, **kw)
    return m.with_effects([ThermalExpansion()]) if thermal else m


def solve(m, macro, ell=0.3, C=None):
    """The cell m under 'macro' with Generalized(C=m) conditions."""
    g = Generalized(m.domain.boundary, macro=macro, C=m if C is None else C,
                    ell=ell)
    c = m.with_constraints([g])
    return c.solve(c.zero(), c.initial_state()), g


# ### Model.moduli
def test_moduli():
    """Solids: the isotropic C (3D), condensed in plane stress, per
    group; diffusion: the conductivity."""
    d = laminate(2)
    C = np.asarray(mechanics(d).moduli().data)
    ids = d.egroups
    for k, (E, nu, _) in PH.items():
        assert np.allclose(C[ids[k]], T.isotropic(*lame(E, nu), 3))
    ps = Mechanics(d, M.Elastic(M.isotropic(1.0, 0.3)), plane="stress")
    Cp = np.asarray(ps.moduli().data)[..., :2, :2, :2, :2]
    lam = 0.3 / (1 - 0.3 ** 2)
    assert np.allclose(Cp, T.isotropic(lam, 1 / 2.6, 2))
    a = np.array([[2.0, 0.5], [0.5, 1.0]])
    k = np.asarray(Heat(d, M.Fourier(a)).moduli().data)
    assert k.shape == (d.nelem, d.ngauss, 3, 3)
    assert np.allclose(k[..., :2, :2], a) and np.allclose(k[..., 2], 0.0)
    m = mechanics(d, thermal=True)
    with pytest.raises(ValueError, match="with_fields"):
        m.moduli()
    assert np.allclose(m.with_fields(T=nField(d, 30.0)).moduli().data, C)


# ### C from a Model
def test_C_from_model():
    """C=model: the springs of each face from its parent element's
    moduli; the same as C a field of the cell, and as D given by hand
    on the faces; Model.solve with the conditions added equals newton
    of the bare system."""
    d = laminate()
    m = mechanics(d)
    E0 = Macro(strain=EPS)
    u0, g0 = solve(m, E0)
    b = d.boundary
    one = np.isin(np.asarray(b.pelem), d.egroups["one"])
    Cb = np.where(one[:, None, None, None, None],
                  T.isotropic(*lame(*PH["one"][:2]), 2),
                  T.isotropic(*lame(*PH["two"][:2]), 2))
    for C in (m.moduli(), m.moduli().onelems, eField(b, Cb)):
        E1 = Macro(strain=EPS)
        u1, _ = solve(m, E1, C=C)
        assert np.allclose(E1.stress, E0.stress, rtol=1e-13, atol=1e-15)
        assert np.allclose(u1.data, u0.data, atol=1e-14)
    # the springs differ between the phases (faces of both on the sides)
    D = np.asarray(g0.springs.params[0].data)
    assert one.any() and (~one).any()
    assert not np.allclose(D[one], D[~one])
    # no anchors under stress control, the same strain back
    E2 = Macro(stress=E0.stress)
    u2, _ = solve(m, E2)
    assert np.allclose(E2.strain, EPS, atol=1e-11)
    assert np.allclose(u2.data, u0.data, atol=1e-11)


def test_with_constraints():
    d = laminate(2)
    m = mechanics(d)
    g = Generalized(d.boundary, macro=EPS, C=m, ell=0.3)
    c = m.with_constraints([g])
    assert c.constraints == [g] and m.constraints == []
    ax = Mechanics(d, M.Elastic(M.isotropic(1.0, 0.3)), axisymmetric=True)
    c = ax.with_constraints([g])
    assert c.constraints[0] is g and c.constraints[-1] is ax._s.axis


def test_errors():
    d = laminate(2)
    with pytest.raises(ValueError, match="cell whose boundary"):
        Generalized(d.boundary, macro=EPS, C=mechanics(laminate(1)), ell=0.3)


# ### Conduction: old fempy's PoissonSVE.solve_generalized
def test_conduction_against_old_fempy():
    """A tria3 cell with a circular anisotropic inclusion (old fempy's
    example rve_poisson, its mesh): the apparent conductivity of
    kappa = n . a . n / ell, a of the parent element, against
    PoissonSVE.solve_generalized (branch refactoring; its closed form,
    eq. 27 of the 2022 paper, the faces' quadrature raised to two points
    as here). Old fempy moves the cell to its centroid: a gauge."""
    S = np.load(os.path.join(os.path.dirname(__file__), "data",
                             "old_poisson_sve.npz"))
    d = Domain(S["coors"], S["conec"], "tria3")
    h = Heat(d, M.Fourier(eField(d, S["aij"])))
    for ell, ref in zip(S["ell"], S["A"]):
        A = []
        for G in np.eye(2):
            Mc = Macro(grad=G, sym=False)
            solve(h, Mc, ell=ell)
            A.append(Mc.flux)
        assert np.allclose(np.transpose(A), ref, rtol=1e-12, atol=1e-14)


# ### Thermal expansion of a two-phase cell
def stiffness(m, ell):
    """The apparent C (2, 2, 2, 2) of the cell by strain control."""
    C = np.zeros((2, 2, 2, 2))
    for i, j in ((0, 0), (1, 1), (0, 1)):
        e = np.zeros((2, 2))
        e[i, j] = e[j, i] = 1.0
        E = Macro(strain=e)
        solve(m, E, ell=ell)
        C[..., i, j] = C[..., j, i] = E.stress
    return C


@pytest.mark.parametrize("ell", [0.05, 0.3, 3.0])
def test_thermal_expansion(ell):
    """A uniform dT. Homogeneous: Sigma = 0 gives H = (1 + nu) alpha dT
    I (plane strain), u = H x. Two phases: the strain e I at which both
    phases have the same stress s I is a solution (u = e x: the springs
    unloaded), so Sigma(e I) = s I; with the apparent C of the cell
    (Levin), Sigma = 0 gives H = e I - C^-1 : s I."""
    d = laminate()
    dT = 50.0
    E1, nu1, a1 = PH["one"]
    hom = Mechanics(d, Material(solid=M.Elastic(M.isotropic(E1, nu1)),
                                alpha=a1, T0=0.0))
    hom = hom.with_effects([ThermalExpansion()]).with_fields(
        T=nField(d, dT))
    E = Macro(stress=np.zeros((2, 2)))
    u, _ = solve(hom, E, ell=ell)
    H = (1 + nu1) * a1 * dT * np.eye(2)
    assert np.allclose(E.strain, H, rtol=1e-11, atol=1e-13)
    assert np.allclose(u.data, np.asarray(d.coors) @ H.T, atol=1e-13)
    m = mechanics(d, thermal=True).with_fields(T=nField(d, dT))
    (l1, m1), (l2, m2) = (lame(*PH[k][:2]) for k in ("one", "two"))
    b1, b2 = (3 * lm + 2 * mu for lm, mu in ((l1, m1), (l2, m2)))
    a2 = PH["two"][2]
    e = (b1 * a1 - b2 * a2) * dT / (2 * (l1 + m1) - 2 * (l2 + m2))
    s = 2 * (l1 + m1) * e - b1 * a1 * dT
    E = Macro(strain=e * np.eye(2))
    u, _ = solve(m, E, ell=ell)
    assert np.allclose(E.stress, s * np.eye(2), rtol=1e-11, atol=1e-13)
    assert np.allclose(u.data, e * np.asarray(d.coors), atol=1e-13)
    C = stiffness(mechanics(d), ell)
    Cv = np.array([[C[0, 0, 0, 0], C[0, 0, 1, 1], 2 * C[0, 0, 0, 1]],
                   [C[1, 1, 0, 0], C[1, 1, 1, 1], 2 * C[1, 1, 0, 1]],
                   [C[0, 1, 0, 0], C[0, 1, 1, 1], 2 * C[0, 1, 0, 1]]])
    x = np.linalg.solve(Cv, [s, s, 0.0])            # (xx, yy, xy)
    H = e * np.eye(2) - np.array([[x[0], x[2]], [x[2], x[1]]])
    E = Macro(stress=np.zeros((2, 2)))
    solve(m, E, ell=ell)
    assert np.allclose(E.strain, H, rtol=1e-10, atol=1e-13)


# ### A staggered thermoelastic Coupled cell
def test_coupled_cell():
    """Heat and mechanics on one cell, each with its Macro and
    generalized conditions (the gradient G given; the stress Sigma = 0):
    a staggered Coupled step equals the heat cell solved first and the
    mechanics cell with its temperature after."""
    d = laminate()
    G = np.array([20.0, -10.0])
    heat = Heat(d, {"one": Material(heat=M.Fourier(1.0)),
                    "two": Material(heat=M.Fourier(5.0))})
    mech = mechanics(d)
    Mh, Mm = Macro(grad=G, sym=False), Macro(stress=np.zeros((2, 2)))
    hc = heat.with_constraints([Generalized(d.boundary, macro=Mh, C=heat,
                                            ell=0.3, value=40.0)])
    mc = mech.with_constraints([Generalized(d.boundary, macro=Mm, C=mech,
                                            ell=0.3)])
    a = Analysis(Coupled({"T": hc, "u": mc}, effects=[ThermalExpansion()]))
    a.step(1.0)
    flux, strain = Mh.flux.copy(), Mm.strain.copy()
    # by hand
    Mh2, Mm2 = Macro(grad=G, sym=False), Macro(stress=np.zeros((2, 2)))
    hc2 = heat.with_constraints([Generalized(d.boundary, macro=Mh2, C=heat,
                                             ell=0.3, value=40.0)])
    T_ = hc2.solve(hc2.zero(), hc2.initial_state())
    m2 = mech.with_effects([ThermalExpansion()]).with_fields(T=T_)
    u2, _ = solve(m2, Mm2, C=mech)
    assert np.allclose(a.field("T").data, T_.data, rtol=1e-10)
    assert np.allclose(a.field("u").data, u2.data, rtol=1e-9, atol=1e-14)
    assert np.allclose(flux, Mh2.flux, rtol=1e-10)
    assert np.allclose(strain, Mm2.strain, rtol=1e-9, atol=1e-14)
    assert abs(strain).max() > 1e-3                 # the cell expanded
