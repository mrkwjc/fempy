"""
Generalized boundary conditions of a cell with voids (D10 step 2c): a
hole cut by the cell's boundary leaves the outer solid boundary Gamma_o
open; the average then holds for the fluctuation, int_Gamma_o sym(w (x)
n) dS = 0 (avg = sym(H G), G = (1/V) int x~ (x) n dS), V the gross
cell's. Also Lagrange's macro_map, and holes inside the cell.
"""

import os

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import Mechanics, materials as M, shapes, tensor as T
from fempy.assembly import average_stress, energy, functional, residual, \
    tangent
from fempy.constraints import Affine, Generalized, Lagrange, Macro, \
    _springs_psi
from fempy.domain import Domain
from fempy.fields import nField
from fempy.solvers import newton

nan = np.nan
EPS = np.array([[0.01, 0.003], [0.003, -0.002]])
LX, LY = 2.0, 1.0
VBOX = LX * LY


def lame(E, nu):
    return E * nu / ((1 + nu) * (1 - 2 * nu)), E / (2 * (1 + nu))


L1, M1 = lame(1.0, 0.3)
L2, M2 = lame(10.0, 0.2)
C1 = np.asarray(T.isotropic(L1, M1, 2))


def psi(u, gu, x):
    one = x[1] < 0.4
    lam, mu = jnp.where(one, L1, L2), jnp.where(one, M1, M2)
    e = T.sym(gu)
    return 0.5 * lam * T.tr(e) ** 2 + mu * T.ddot(e, e)


KERN = energy(psi)


def cell(center=(LX, 0.5), r=0.3, n=8, etype="quad4"):
    """[0, 2] x [0, 1] without the elements whose centres are in the
    circle (a staircase hole; at x = 2: cut by the boundary); the outer
    solid boundary Gamma_o: the faces on the box's sides."""
    d = shapes.rectangle(LX, LY, 2 * n, n, etype)
    xc = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)
    d = d.subdomain(np.linalg.norm(xc - center, axis=1) >= r)
    b = d.boundary
    fc = np.asarray(b.coors)[np.asarray(b.conec)].mean(1)
    on = (np.isclose(fc[:, 0], 0) | np.isclose(fc[:, 0], LX)
          | np.isclose(fc[:, 1], 0) | np.isclose(fc[:, 1], LY))
    return d, b.subdomain(on)


def system(d):
    def f(u):
        return residual(d, KERN, u), tangent(d, KERN, u)
    return f


def solve(E, outer, d, bc="generalized", ell=0.3, **kw):
    u0 = nField(d, [0.0, 0.0])
    if bc == "affine":
        g = Affine(outer, macro=E)
    else:
        g = Generalized(outer, macro=E, C=C1, ell=ell, **kw)
    return newton(system(d), u0, (), constraints=[g]), g


def test_against_old_fempy():
    """The cell of test_affine_limit (tria3, 12 x 6, the hole cut at x =
    2, the phases of psi) in old fempy's PlaneStrainSVE (branch
    refactoring): its multipliers' right-hand side EPS VOL_outer (the
    sym(H G) here), its springs on the outer group 'OUT' only (patched:
    its dik_update assumes the outer group is the whole boundary) with
    two Gauss points per face, x_c its solid's centroid XC, VOL = 2
    given. u to round-off; E.stress the box average of the stress of
    its u; its multipliers (rows xx, xy, yy, without the 1/V) = ours /
    V."""
    S = np.load(os.path.join(os.path.dirname(__file__), "data",
                             "old_elastic_sve.npz"))
    d = Domain(S["coors"], S["conec"], "tria3")
    two = np.setdiff1d(np.arange(d.nelem), S["one"])
    d = d.with_groups(egroups={"one": S["one"], "two": two})
    m = Mechanics(d, {"one": M.Elastic(M.isotropic(1.0, 0.3)),
                      "two": M.Elastic(M.isotropic(10.0, 0.2))})
    b = d.boundary
    outer = b.subdomain(np.all(np.isin(np.asarray(b.conec), S["outer"]),
                               axis=1))
    assert np.allclose(d.centroid, S["XC"], rtol=1e-14)
    for ell, uo, lo in zip(S["ell"], S["u"], S["lam"]):
        E = Macro(strain=EPS, volume=VBOX)
        g = Generalized(outer, macro=E, C=m, ell=ell, center=S["XC"])
        c = m.with_constraints([g])
        u = c.solve(c.zero(), c.initial_state())
        assert np.allclose(u.data, uo, rtol=1e-12, atol=1e-15)
        r = m.residual(nField(d, uo), m.initial_state())
        assert np.allclose(E.stress, average_stress(r, volume=VBOX),
                           rtol=1e-12, atol=1e-15)
        lam = np.asarray(g.lam)
        assert np.allclose(lam[[0, 0, 1], [0, 1, 1]] / VBOX, lo,
                           rtol=1e-11, atol=1e-15)


def test_open_boundary_volume_and_G():
    """Gamma_o is open: the gross volume is required (from the Macro or
    volume=, the two agreeing); G = I on a closed boundary, not on the
    open one; a Macro without a volume gets that of the conditions."""
    d, outer = cell()
    g = Generalized(d.boundary, macro=EPS, D=1.0)
    assert g.closed and np.allclose(g.G, np.eye(2), atol=1e-13)
    with pytest.raises(ValueError, match="gross cell's volume"):
        Generalized(outer, macro=EPS, D=1.0)
    with pytest.raises(ValueError, match="differ"):
        Generalized(outer, macro=Macro(strain=EPS, volume=VBOX), D=1.0,
                    volume=1.5)
    E = Macro(strain=EPS)
    g = Generalized(outer, macro=E, D=1.0, volume=VBOX)
    assert not g.closed and E.volume == VBOX and g.volume == VBOX
    assert not np.allclose(g.G, np.eye(2), atol=1e-3)
    g2 = Generalized(outer, macro=Macro(strain=EPS, volume=VBOX), D=1.0)
    assert g2.volume == VBOX and np.allclose(g2.G, g.G)
    # the chord c the hole cuts from x = 2 (about 0.6, centred at y =
    # 1/2): G_xx = 1 - c, G_yx = -c / 4; y untouched
    c = 1 - g.G[0, 0]
    assert 0.4 < c < 0.8
    assert np.allclose(g.G[1], [-c / 4, 1.0], atol=1e-13)
    assert np.isclose(g.G[0, 1], 0.0, atol=1e-13)


@pytest.mark.parametrize("etype", ["quad4", "quad8", "tria3"])
def test_affine_limit(etype):
    """ell -> 0: u = H x on Gamma_o, as Affine there (the open hole's
    walls free); the same Sigma."""
    d, outer = cell(n=6, etype=etype)
    Ea, Eg = (Macro(strain=EPS, volume=VBOX) for _ in range(2))
    ua, _ = solve(Ea, outer, d, "affine")
    ug, _ = solve(Eg, outer, d, ell=1e-9)
    assert np.allclose(ug.data, ua.data, atol=1e-9)
    assert np.allclose(Eg.stress, Ea.stress, rtol=1e-7)


def test_hill_mandel_and_average_stress():
    """V Sigma : H = int sigma : eps dV + int w . D . w dS (linear: twice
    the energies), V the gross volume; E.stress the gross average of the
    stress (the solid's integral over V: the voids carry none), from the
    forces on Gamma_o."""
    d, outer = cell()
    E = Macro(strain=EPS, volume=VBOX)
    u, g = solve(E, outer, d)
    W = functional(d, psi, u)
    Es = functional(g.where, _springs_psi, u, jnp.asarray(EPS),
                    *g.springs.params)
    assert Es > 0
    assert np.isclose(VBOX * np.sum(E.stress * EPS), 2 * (W + Es),
                      rtol=1e-12)
    r = system(d)(u)[0]
    assert np.allclose(E.stress, average_stress(r, volume=VBOX), atol=1e-14)
    # the fluctuation's average vanishes over Gamma_o
    w = u.data - np.asarray(u.domain.coors) @ EPS.T
    avg = functional(g.where, lambda u, gu, x, n: T.sym(T.outer(u, n)),
                     nField(d, w), g.where.normal)
    assert np.allclose(avg, 0.0, atol=1e-14)


def test_center_is_a_gauge():
    """x_c moves u by - H x_c only, also on an open boundary."""
    d, outer = cell()
    xc = np.array([1.0, 0.5])
    E0, E1 = (Macro(strain=EPS, volume=VBOX) for _ in range(2))
    u0, _ = solve(E0, outer, d)
    u1, _ = solve(E1, outer, d, center=xc)
    assert np.allclose(E1.stress, E0.stress, rtol=1e-10, atol=1e-13)
    used = np.asarray(d.nodes)
    assert np.allclose(u1.data[used], (u0.data - EPS @ xc)[used],
                       atol=1e-12)


def test_stress_mixed_control_and_ordering():
    """Strain -> stress -> the same strain and u (no anchors); mixed
    likewise; H : Sigma decreasing in ell, below the affine value."""
    d, outer = cell()
    E1 = Macro(strain=EPS, volume=VBOX)
    u1, _ = solve(E1, outer, d)
    E2 = Macro(stress=E1.stress, volume=VBOX)
    u2, _ = solve(E2, outer, d)
    assert np.allclose(E2.strain, EPS, atol=1e-11)
    assert np.allclose(u2.data, u1.data, atol=1e-11)
    s = E1.stress
    E3 = Macro(strain=[[EPS[0, 0], nan], [nan, nan]],
               stress=[[nan, s[0, 1]], [s[1, 0], s[1, 1]]], volume=VBOX)
    u3, _ = solve(E3, outer, d)
    assert np.allclose(E3.strain, EPS, atol=1e-11)
    assert np.allclose(u3.data, u1.data, atol=1e-11)
    Ea = Macro(strain=EPS, volume=VBOX)
    solve(Ea, outer, d, "affine")
    w = []
    for ell in (1e-3, 0.1, 1.0, 10.0, 1e3):
        E = Macro(strain=EPS, volume=VBOX)
        solve(E, outer, d, ell=ell)
        w.append(np.sum(E.stress * EPS))
    assert np.all(np.diff(w) < 0) and w[0] < np.sum(Ea.stress * EPS)


def test_scalar_field_open():
    """Conduction with the hole cut: the gradient back from its flux;
    the level 'value' (now in the average: int n dS != 0) does not
    change the flux."""
    d, outer = cell()
    G = np.array([1.0, -0.5])

    def run(M, value=0.0):
        def phi(u, gu, x):
            k = jnp.where(x[1] < 0.4, 2.0, 7.0)
            return 0.5 * k * gu @ gu
        kern = energy(phi)
        g = Generalized(outer, macro=M, C=2.0, ell=0.3, value=value)
        return newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
                      nField(d, 0.0), (), constraints=[g])
    M1 = Macro(grad=G, sym=False, volume=VBOX)
    u1 = run(M1)
    M2 = Macro(grad=G, sym=False, volume=VBOX)
    u2 = run(M2, value=5.0)
    assert np.allclose(M2.flux, M1.flux, rtol=1e-11)
    used = np.asarray(d.nodes)
    assert np.allclose(u2.data[used], u1.data[used] + 5.0, atol=1e-11)
    M3 = Macro(flux=M1.flux, sym=False, volume=VBOX)
    run(M3, value=5.0)
    assert np.allclose(M3.grad, G, atol=1e-11)


def test_inner_hole_gross_average():
    """A hole inside the cell: 'where' the closed outer boundary (its
    walls left out), V from it the gross volume, and the Macro gets it:
    E.stress the gross average."""
    d, _ = cell(center=(1.0, 0.5), r=0.25)
    b = d.boundary
    fc = np.asarray(b.coors)[np.asarray(b.conec)].mean(1)
    on = (np.isclose(fc[:, 0], 0) | np.isclose(fc[:, 0], LX)
          | np.isclose(fc[:, 1], 0) | np.isclose(fc[:, 1], LY))
    outer = b.subdomain(on)
    E = Macro(strain=EPS)
    u, g = solve(E, outer, d)
    assert g.closed and np.isclose(g.volume, VBOX) and E.volume == g.volume
    r = system(d)(u)[0]
    assert np.allclose(E.stress, average_stress(r, volume=VBOX), atol=1e-14)


def test_lagrange_macro_map():
    """g = h(u) - macro_map(H): the identity map as without it; a
    scaled map scales the constraint."""
    d = shapes.rectangle(LX, LY, 4, 2)

    def mean_strain(u):
        return T.sym(T.outer(u.onboundary, u.domain.boundary.normal)
                     ).integrate() / VBOX
    x = np.asarray(d.coors)
    corner = np.flatnonzero(np.all(x == 0, axis=1))
    from fempy.solvers import dofs
    u0 = nField(d, [0.0, 0.0])
    fixed = np.r_[dofs(u0, corner),
                  dofs(u0, np.flatnonzero(np.all(x == [0, 1], axis=1)),
                       comps=[0])]
    out = []
    for f in (None, lambda H: H, lambda H: 2.0 * H):
        E = Macro(strain=EPS)
        u = newton(system(d), u0, fixed,
                   constraints=[Lagrange(mean_strain, macro=E, macro_map=f)])
        out.append((E.stress, np.asarray(mean_strain(u))))
    assert np.allclose(out[1][0], out[0][0], atol=1e-14)
    assert np.allclose(out[2][1], 2 * EPS, atol=1e-13)
    assert np.allclose(out[2][0], 4 * out[0][0], atol=1e-13)
    with pytest.raises(ValueError, match="needs a macro"):
        Lagrange(mean_strain, macro_map=lambda H: H)
