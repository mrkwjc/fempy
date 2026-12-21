"""
Minimal kinematic conditions of a cell (Minimal: the average gradient
only, the rigid motions it leaves free fixed by Lagrange rows), the
closedness test of a cell's boundary, and the volume of Affine.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from fempy import grad, shapes, tensor as T
from fempy.assembly import average_stress, energy, residual, tangent
from fempy.constraints import (Affine, Generalized, Lagrange, Macro,
                               Minimal, _closed)
from fempy.fields import eField, nField
from fempy.solvers import dofs, newton
from fempy.tests.test_generalized_holes import (C1, EPS, LX, LY, VBOX,
                                                cell, system)

nan = np.nan


def solve(cons, d, u0=None, fixed=()):
    u0 = nField(d, [0.0, 0.0]) if u0 is None else u0
    return newton(system(d), u0, fixed, constraints=cons)


def anchors(d):
    """The minimal kinematic case by hand: the corner fixed, x of (0, 1)."""
    x = np.asarray(d.coors)
    u0 = nField(d, [0.0, 0.0])
    return np.r_[dofs(u0, np.flatnonzero(np.all(x == 0, axis=1))),
                 dofs(u0, np.flatnonzero(np.all(x == [0, LY], axis=1)),
                      comps=[0])]


# ### Closed boundaries
def test_closed():
    """From the topology: closed with holes inside (their walls too),
    quadratic faces, an axisymmetric measure (int n dS != 0 there), 3D;
    open with a hole cut by the boundary or a face missing."""
    d = shapes.rectangle(LX, LY, 4, 2)
    assert _closed(d.boundary)
    assert _closed(shapes.rectangle(LX, LY, 4, 2, "quad8").boundary)
    ax = d.with_measure(axisymmetric=True).boundary
    assert np.linalg.norm(np.asarray(ax.normal.integrate())) > 1
    assert _closed(ax)
    dh, outer = cell()
    assert not _closed(outer) and _closed(dh.boundary)
    di, _ = cell(center=(1.0, 0.5), r=0.25)
    assert _closed(di.boundary)
    b3 = shapes.box(1, 1, 1, 2, 2, 2).boundary
    assert _closed(b3)
    fc = np.asarray(b3.coors)[np.asarray(b3.conec)].mean(1)
    assert not _closed(b3.subdomain(~np.isclose(fc[:, 2], 1.0)))


# ### Minimal
def test_closed_equals_lagrange_with_anchors():
    """A closed cell: Minimal (no anchors) gives the stress and strains
    of the average constraint with anchor dofs (as the 'lagrange' cell
    of test_homogenization); all three rigid motions pinned, their
    multipliers zero."""
    d = shapes.rectangle(LX, LY, 8, 4)

    def mean_strain(u):
        b = u.domain.boundary
        return T.sym(T.outer(u.onboundary, b.normal)).integrate() / VBOX
    E0 = Macro(strain=EPS)
    u0 = solve([Lagrange(mean_strain, macro=E0)], d, fixed=anchors(d))
    E1 = Macro(strain=EPS)
    c = Minimal(d.boundary, E1)
    u1 = solve([c], d)
    assert c.closed and E1.volume == VBOX
    assert np.allclose(E1.stress, E0.stress, rtol=1e-12, atol=1e-15)
    g0, g1 = (np.asarray(T.sym(grad(u)).data) for u in (u0, u1))
    assert np.allclose(g1, g0, atol=1e-13)
    assert c.rigid is not None and np.asarray(c.rigid.lam).shape == (3,)
    assert np.allclose(c.rigid.lam, 0.0, atol=1e-13)
    assert np.allclose(c.lam, -VBOX * E1.stress, rtol=1e-12)
    # stress and mixed control: the same strains back
    E2 = Macro(stress=E1.stress)
    u2 = solve([Minimal(d.boundary, E2)], d)
    assert np.allclose(E2.strain, EPS, atol=1e-11)
    E3 = Macro(strain=[[EPS[0, 0], nan], [nan, nan]],
               stress=[[nan, E1.stress[0, 1]], [E1.stress[1, 0],
                                                E1.stress[1, 1]]])
    solve([Minimal(d.boundary, E3)], d)
    assert np.allclose(E3.strain, EPS, atol=1e-11)
    assert np.allclose(u2.data, u1.data, atol=1e-11)


@pytest.mark.parametrize("hole", ["none", "inside", "cut"])
def test_limit_of_generalized(hole):
    """Generalized for ell -> inf: the same Sigma and strains, the rows'
    multipliers zero. With the hole cut the average fixes two of the
    three rigid motions itself (they all act on xx and xy only: one row
    left), and the uniform traction -Lam n / V must balance on the open
    boundary: Lam . int n dS = 0, int n dS = (-c, 0) (the chord missing
    at x = 2), so Sigma_xx = Sigma_xy = 0 (the static conditions carry no
    load across a cut void; flux control of those components singular)."""
    if hole == "none":
        d = shapes.rectangle(LX, LY, 8, 4)
        where = d.boundary
    elif hole == "inside":
        d, _ = cell(center=(1.0, 0.5), r=0.25)
        b = d.boundary
        fc = np.asarray(b.coors)[np.asarray(b.conec)].mean(1)
        where = b.subdomain(np.isclose(fc[:, 0], 0)
                            | np.isclose(fc[:, 0], LX)
                            | np.isclose(fc[:, 1], 0)
                            | np.isclose(fc[:, 1], LY))
    else:
        d, where = cell()
    Em, Eg = (Macro(strain=EPS, volume=VBOX) for _ in range(2))
    c = Minimal(where, Em)
    um = solve([c], d)
    ug = solve([Generalized(where, macro=Eg, C=C1, ell=1e9)], d)
    assert np.allclose(Em.stress, Eg.stress, rtol=1e-7, atol=1e-9)
    r = system(d)(um)[0]
    assert np.allclose(Em.stress, average_stress(r, volume=VBOX),
                       atol=1e-14)
    em, eg = (np.asarray(T.sym(grad(u)).data) for u in (um, ug))
    assert np.allclose(em, eg, atol=1e-8)
    assert np.allclose(c.rigid.lam, 0.0, atol=1e-13)
    if hole == "cut":
        assert not c.closed and np.asarray(c.rigid.lam).shape == (1,)
        assert np.allclose(Em.stress[0], 0.0, atol=1e-14)
        assert abs(Em.stress[1, 1]) > 1e-3
    else:
        assert c.closed and np.asarray(c.rigid.lam).shape == (3,)


def test_ordering():
    """Minimal <= Generalized <= Affine in H : Sigma (the cut cell)."""
    d, where = cell()
    w = {}
    for name, make in (("minimal", lambda E: Minimal(where, E)),
                       ("generalized",
                        lambda E: Generalized(where, macro=E, C=C1, ell=0.3)),
                       ("affine", lambda E: Affine(where, E))):
        E = Macro(strain=EPS, volume=VBOX)
        solve([make(E)], d)
        w[name] = np.sum(E.stress * EPS)
    assert w["minimal"] < w["generalized"] < w["affine"]


def test_scalar_field():
    """Conduction: the level pinned to 'value' (the mean over the
    boundary), the flux that of Generalized for ell -> inf."""
    d = shapes.rectangle(LX, LY, 8, 4)
    G = np.array([1.0, -0.5])

    def phi(u, gu, x):
        k = jnp.where(x[1] < 0.4, 2.0, 7.0)
        return 0.5 * k * gu @ gu
    kern = energy(phi)

    def run(c):
        return newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
                      nField(d, 0.0), (), constraints=[c])
    M1 = Macro(grad=G, sym=False)
    c = Minimal(d.boundary, M1, value=3.0)
    u = run(c)
    b = d.boundary
    mean = float(u.onboundary.integrate()) / float(
        nField(d, 1.0).onboundary.integrate())
    assert np.isclose(mean, 3.0, atol=1e-12)
    assert np.asarray(c.rigid.lam).shape == (1,)
    M2 = Macro(grad=G, sym=False)
    run(Generalized(b, macro=M2, C=2.0, ell=1e9))
    assert np.allclose(M1.flux, M2.flux, rtol=1e-7)


def test_unsymmetric_gradient():
    """sym=False: the average fixes the rotation, only translations are
    pinned; a symmetric H gives the stress of sym=True."""
    d = shapes.rectangle(LX, LY, 8, 4)
    E1 = Macro(strain=EPS)
    solve([Minimal(d.boundary, E1)], d)
    E2 = Macro(grad=EPS, sym=False)
    c = Minimal(d.boundary, E2)
    solve([c], d)
    assert np.asarray(c.rigid.lam).shape == (2,)
    assert np.allclose(E2.flux, E1.stress, rtol=1e-11, atol=1e-15)


def test_3d_patch():
    """A homogeneous 3D cell: u = H x up to a rigid motion, Sigma = C :
    H; six rigid motions pinned."""
    from fempy.tests.test_generalized import L1, M1
    d = shapes.box(1, 1, 1, 2, 2, 2)
    C3 = np.asarray(T.isotropic(L1, M1, 3))
    eps = np.array([[0.01, 0.002, 0.0], [0.002, -0.003, 0.001],
                    [0.0, 0.001, 0.004]])

    def psi(u, gu, x):
        e = T.sym(gu)
        return 0.5 * L1 * T.tr(e) ** 2 + M1 * T.ddot(e, e)
    kern = energy(psi)
    E = Macro(strain=eps)
    c = Minimal(d.boundary, E)
    newton(lambda u: (residual(d, kern, u), tangent(d, kern, u)),
           nField(d, [0.0, 0.0, 0.0]), (), constraints=[c])
    assert np.asarray(c.rigid.lam).shape == (6,)
    assert np.allclose(E.stress, np.tensordot(C3, eps), atol=1e-12)


def test_errors():
    d, where = cell()
    with pytest.raises(ValueError, match="gross cell's volume"):
        Minimal(where, EPS)


# ### Affine and the volume
def test_affine_volume():
    """Affine on a boundary domain: the gross volume from the outer
    boundary (a hole inside), required for one left open by a cut hole,
    the solid's with the holes' walls (as before); given to the Macro;
    other node selections unchanged unless volume= is given."""
    d, outer = cell()
    with pytest.raises(ValueError, match="gross cell's volume"):
        Affine(outer, Macro(strain=EPS))
    Affine(outer, EPS)                          # an array: no flux, no V
    E = Macro(strain=EPS)
    a = Affine(outer, E, volume=VBOX)
    assert a.volume == VBOX and E.volume == VBOX
    u = solve([a], d)
    r = system(d)(u)[0]
    assert np.allclose(E.stress, average_stress(r, volume=VBOX), atol=1e-14)
    di, _ = cell(center=(1.0, 0.5), r=0.25)
    b = di.boundary
    fc = np.asarray(b.coors)[np.asarray(b.conec)].mean(1)
    oi = b.subdomain(np.isclose(fc[:, 0], 0) | np.isclose(fc[:, 0], LX)
                     | np.isclose(fc[:, 1], 0) | np.isclose(fc[:, 1], LY))
    E = Macro(strain=EPS)
    u = solve([Affine(oi, E)], di)
    assert np.isclose(E.volume, VBOX)
    assert np.allclose(E.stress, average_stress(system(di)(u)[0],
                                                volume=VBOX), atol=1e-14)
    E = Macro(strain=EPS)
    Affine(di.boundary, E)                      # holes' walls held too
    solid = float(eField(di, 1.0).ongauss.integrate())
    assert np.isclose(E.volume, solid) and solid < VBOX
    E = Macro(strain=EPS)
    Affine("left", E)
    assert E.volume is None
    Affine("left", E, volume=3.0)
    assert E.volume == 3.0
    with pytest.raises(ValueError, match="differ"):
        Affine("left", E, volume=2.0)


# ### A hole inside and one cut at the same time
def test_hole_inside_and_cut():
    """Holes inside and cut by the boundary together: 'where' the outer
    rim (open: the gross volume given), the inner hole's walls free.
    Every condition gives Sigma = the box average of the reactions;
    Minimal is Generalized for ell -> inf (Sigma_xx = Sigma_xy = 0 across
    the cut void, one rigid row); Minimal < Generalized < Affine."""
    n = 16
    d = shapes.rectangle(LX, LY, 2 * n, n)
    xc = np.asarray(d.coors)[np.asarray(d.conec)].mean(1)
    d = d.subdomain((np.linalg.norm(xc - (LX, 0.5), axis=1) >= 0.3)
                    & (np.linalg.norm(xc - (0.7, 0.5), axis=1) >= 0.25))
    b = d.boundary
    fc = np.asarray(b.coors)[np.asarray(b.conec)].mean(1)
    outer = b.subdomain(np.isclose(fc[:, 0], 0) | np.isclose(fc[:, 0], LX)
                        | np.isclose(fc[:, 1], 0) | np.isclose(fc[:, 1], LY))
    assert not _closed(outer) and _closed(b)
    with pytest.raises(ValueError, match="gross cell's volume"):
        Minimal(outer, Macro(strain=EPS))
    makes = {"minimal": lambda E: Minimal(outer, E),
             "generalized": lambda E: Generalized(outer, macro=E, C=C1,
                                                  ell=0.3),
             "limit": lambda E: Generalized(outer, macro=E, C=C1, ell=1e9),
             "affine": lambda E: Affine(outer, E)}
    S, e, c = {}, {}, {}
    for name, make in makes.items():
        E = Macro(strain=EPS, volume=VBOX)
        c[name] = make(E)
        u = solve([c[name]], d)
        assert np.allclose(E.stress, average_stress(system(d)(u)[0],
                                                    volume=VBOX), atol=1e-13)
        S[name] = np.asarray(E.stress)
        e[name] = np.asarray(T.sym(grad(u)).data)
    assert np.allclose(S["minimal"], S["limit"], rtol=1e-7, atol=1e-9)
    assert np.allclose(e["minimal"], e["limit"], atol=1e-8)
    assert np.allclose(S["minimal"][0], 0.0, atol=1e-14)
    assert np.asarray(c["minimal"].rigid.lam).shape == (1,)
    assert np.allclose(c["minimal"].rigid.lam, 0.0, atol=1e-13)
    w = {k: np.sum(S[k] * EPS) for k in S}
    assert w["minimal"] < w["generalized"] < w["affine"]
