"""Generalized plane strain: eps_zz = e0 + kx (x - x0) + ky (y - y0)
with the global unknowns z = (e0, kx, ky) in newton (fempy.Global) and
their conjugates, the section's resultants (N, Mx, My):
Mechanics(plane="generalized" or an OutOfPlane)."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, Coupled, Dirichlet, Domain, GeneralizedAlpha,
                   Global, Heat, Load, Material, Mechanics, OutOfPlane,
                   ThermalExpansion, eField, energy, nField, newton, of,
                   residual, shapes, tangent)
from fempy import materials as M

E, NU, ALPHA = 200e3, 0.3, 1e-5


def elastic(E=E, nu=NU):
    return M.Elastic(M.isotropic(E, nu))


def rect(lx=2.0, ly=1.0, nx=4, ny=2):
    """A rectangle of quad8 (quadratic displacements: the Poisson
    contraction of a linear eps_zz exact)."""
    return shapes.rectangle(lx, ly, nx, ny, "quad8")


def node_at(d, x, y):
    c = np.asarray(d.coors)
    return np.array([int(np.argmin(np.abs(c[:, 0] - x) +
                                   np.abs(c[:, 1] - y)))])


def pin(d, lx=2.0):
    """The in-plane rigid modes held, nothing else."""
    return [Dirichlet(node_at(d, 0.0, 0.0), comps=None),
            Dirichlet(node_at(d, lx, 0.0), comps=1)]


def inertia(d, c):
    """(Ixx, Iyy, Ixy) of the section about c (Gauss quadrature)."""
    x = np.asarray(d.xg.data) - np.asarray(c)
    w = np.asarray(d._gvol0)
    return ((w * x[..., 0] ** 2).sum(), (w * x[..., 1] ** 2).sum(),
            (w * x[..., 0] * x[..., 1]).sum())


def test_centroid():
    d = shapes.rectangle(2.0, 1.0, 4, 2, origin=(1.0, -1.0))
    np.testing.assert_allclose(d.centroid, [2.0, -0.5], rtol=1e-14)
    np.testing.assert_allclose(d.with_measure(thickness=0.1).centroid,
                               [2.0, -0.5], rtol=1e-14)


def test_global_unknown_in_newton():
    """newton with a Global: E(u, z) = int k/2 (u - z)^2 - s u dV + c/2
    z^2 - N z, R = dE/dz; u = z + s/k, z = (N + s V) / c, and the
    derivatives (reverse and forward) through the solution."""
    d = shapes.rectangle(2.0, 1.0, 4, 2)
    V = float(eField(d, 1.0).ongauss.integrate())
    kern = energy(lambda u, gu, x, z, k, s: 0.5 * gu @ gu
                  + 0.5 * k * (u - z) ** 2 - s * u)

    def system(u, z, k, s, c, N):
        return residual(d, kern, u, z[0], k, s), tangent(d, kern, u, z[0],
                                                         k, s)

    def rows(u, z, k, s, c, N):
        R = jnp.sum(-k * (u.ongauss.data - z[0]) * d._gvol) + c * z[0] - N
        return R[None], jnp.abs(c * z[0]) + abs(N) + 1.0, R[None] + N

    def solve(N, k, s=1.5, c=3.0):
        G = Global(lambda a: a[0], lambda a, z: (z,) + tuple(a[1:]), rows,
                   [True])
        u = newton(system, nField(d, np.zeros(d.nnode)), (),
                   args=(jnp.zeros(1), k, s, c, N), constraints=[G])
        return G.z[0], u.data.mean()

    z, um = solve(0.7, 2.0)
    np.testing.assert_allclose(z, (0.7 + 1.5 * V) / 3.0, rtol=1e-12)
    np.testing.assert_allclose(um, z + 1.5 / 2.0, rtol=1e-12)

    def f(N, k):
        return sum(solve(N, k))
    want = (2 / 3.0, -1.5 / 2.0 ** 2)
    np.testing.assert_allclose(jax.grad(f, (0, 1))(0.7, 2.0), want,
                               rtol=1e-10)
    np.testing.assert_allclose(jax.jacfwd(f, (0, 1))(0.7, 2.0), want,
                               rtol=1e-10)


def test_axial_force():
    """e0 = N / (E A), sigma_zz = N / A, no in-plane stress, eps_xx =
    -nu e0; the curvatures fixed at 0, the moments about the centroid
    zero."""
    d = rect()
    N = 1000.0
    an = Analysis(d, elastic(), constraints=pin(d),
                  plane=OutOfPlane(force=N)).step(1.0)
    o = an.out_of_plane
    np.testing.assert_allclose(o.strain, N / (E * 2.0), rtol=1e-12)
    np.testing.assert_allclose(o.force, N, rtol=1e-12)
    np.testing.assert_allclose(o.curvature, 0.0, atol=0)
    np.testing.assert_allclose(o.moment, 0.0, atol=1e-9)
    s, e = np.asarray(an.stress.data), np.asarray(an.strain.data)
    np.testing.assert_allclose(s[..., 2, 2], N / 2.0, rtol=1e-12)
    np.testing.assert_allclose(s[..., :2, :2], 0.0, atol=1e-9)
    np.testing.assert_allclose(e[..., 2, 2], o.strain, rtol=1e-12)
    np.testing.assert_allclose(e[..., 0, 0], -NU * o.strain, rtol=1e-12)
    assert "out_of_plane" in str(pytest.raises(KeyError, an.field,
                                               "nothing").value)
    assert an.field("out_of_plane") is o


def test_axial_force_two_materials():
    """Two materials side by side (the same nu: no in-plane stress): e0
    = N / (E1 A1 + E2 A2), N split by stiffness."""
    d = rect()
    xe = np.asarray(d.xe.data)
    d = d.with_groups(egroups={"a": np.flatnonzero(xe[:, 0] < 1.0),
                               "b": np.flatnonzero(xe[:, 0] > 1.0)})
    N, E2 = 1000.0, 70e3
    an = Analysis(d, {"a": elastic(), "b": elastic(E2)},
                  constraints=pin(d), plane=OutOfPlane(force=N))
    an.step(1.0)
    o = an.out_of_plane
    np.testing.assert_allclose(o.strain, N / (E + E2), rtol=1e-12)
    # bending free: N at the geometric centroid bends the section; at the
    # elastic centroid (the neutral axis) it does not
    an = Analysis(d, {"a": elastic(), "b": elastic(E2)},
                  constraints=pin(d), plane=OutOfPlane(
                      force=N, moment=(0.0, None))).step(1.0)
    assert an.out_of_plane.curvature[0] > 0.1 * N / (E + E2)
    xc = (E * 0.5 + E2 * 1.5) / (E + E2)
    an = Analysis(d, {"a": elastic(), "b": elastic(E2)},
                  constraints=pin(d), plane=OutOfPlane(
                      force=N, moment=(0.0, None), origin=(xc, 0.5)))
    an.step(1.0)
    np.testing.assert_allclose(an.out_of_plane.curvature, 0.0, atol=1e-14)
    s = np.asarray(an.stress.data)[..., 2, 2]
    for g, Eg in (("a", E), ("b", E2)):
        np.testing.assert_allclose(s[d.egroup(g)], Eg * N / (E + E2),
                                   rtol=1e-10)


def test_free_thermal_expansion():
    """A long body heated uniformly, free (N = 0): no stress, e0 = alpha
    dT; in plane strain sigma_zz = -E alpha dT."""
    d = rect()
    mat = Material(solid=elastic(), alpha=ALPHA, T0=0.0)
    dT = 40.0
    mech = Mechanics(d, mat, plane="generalized", constraints=pin(d))
    a = Analysis(Coupled({"u": mech, "T": dT},
                         effects=[ThermalExpansion()])).step(1.0)
    np.testing.assert_allclose(a.field("stress").data, 0.0, atol=1e-9)
    e = np.asarray(a.field("strain").data)
    for i in range(3):
        np.testing.assert_allclose(e[..., i, i], ALPHA * dT, rtol=1e-10)
    np.testing.assert_allclose(a.analyses["u"].out_of_plane.strain,
                               ALPHA * dT, rtol=1e-10)
    a.step(2.0)                     # (z carried over the rebinding)
    np.testing.assert_allclose(a.analyses["u"].out_of_plane.strain,
                               ALPHA * dT, rtol=1e-10)


def test_pure_bending():
    """M = E I kx, N = 0: sigma_zz = E kx (x - x0), no in-plane stress;
    My = 0 (ky fixed at 0, a symmetric section)."""
    d = rect()
    M0 = 1000.0
    an = Analysis(d, elastic(), constraints=pin(d),
                  plane=OutOfPlane(moment=(M0, None))).step(1.0)
    o = an.out_of_plane
    Ixx = 1.0 * 2.0 ** 3 / 12
    np.testing.assert_allclose(o.curvature, [M0 / (E * Ixx), 0.0],
                               rtol=1e-12, atol=1e-18)
    np.testing.assert_allclose(o.strain, 0.0, atol=1e-16)
    np.testing.assert_allclose(o.resultant, [0.0, M0, 0.0], atol=1e-9)
    s = np.asarray(an.stress.data)
    x = np.asarray(d.xg.data)[..., 0] - 1.0
    np.testing.assert_allclose(s[..., 2, 2], E * o.curvature[0] * x,
                               rtol=1e-10, atol=1e-9)
    np.testing.assert_allclose(s[..., :2, :2], 0.0, atol=1e-9)


def test_linear_temperature():
    """T linear through the depth y: bending free (My = 0) - no stress,
    ky = alpha dT/dy; restrained (ky = 0) - sigma_zz = -E alpha (T -
    mean T)."""
    d = rect()
    mat = Material(solid=elastic(), alpha=ALPHA, T0=0.0)
    g = 30.0
    T = nField(d, g * (d.coors[:, 1] - 0.5))
    y = np.asarray(d.xg.data)[..., 1] - 0.5
    for oop in (OutOfPlane(moment=(None, 0.0)), OutOfPlane()):
        mech = Mechanics(d, mat, plane=oop, constraints=pin(d))
        a = Analysis(Coupled({"u": mech, "T": T},
                             effects=[ThermalExpansion()])).step(1.0)
        s = np.asarray(a.field("stress").data)
        o = a.analyses["u"].out_of_plane
        np.testing.assert_allclose(o.strain, 0.0, atol=1e-16)
        if oop.free[2]:
            np.testing.assert_allclose(o.curvature, [0.0, ALPHA * g],
                                       rtol=1e-10, atol=1e-18)
            np.testing.assert_allclose(s, 0.0, atol=1e-9)
        else:
            np.testing.assert_allclose(s[..., 2, 2], -E * ALPHA * g * y,
                                       rtol=1e-10, atol=1e-9)
            np.testing.assert_allclose(o.moment[1],
                                       -E * ALPHA * g * 2.0 / 12,
                                       rtol=1e-10)


def test_unsymmetric_section():
    """An L section under My alone (Mx = 0, N = 0): biaxial bending,
    E [[Ixx, Ixy], [Ixy, Iyy]] k = (Mx, My) about the centroid."""
    r = shapes.rectangle(2.0, 2.0, 4, 4, "quad8")
    xe = np.asarray(r.xe.data)
    conec = np.asarray(r._topo.conec)[~((xe[:, 0] > 0.5) &
                                        (xe[:, 1] > 0.5))]
    used = np.unique(conec)
    new = np.full(r.nnode, -1)
    new[used] = np.arange(used.size)
    d = Domain(np.asarray(r.coors)[used], new[conec], "quad8")
    c = (1.0 * np.array([1.0, 0.25]) + 0.75 * np.array([0.25, 1.25])) / 1.75
    np.testing.assert_allclose(d.centroid, c, rtol=1e-13)
    M0 = 500.0
    an = Analysis(d, elastic(), constraints=pin(d),
                  plane=OutOfPlane(moment=(0.0, M0))).step(1.0)
    o = an.out_of_plane
    Ixx, Iyy, Ixy = inertia(d, c)
    assert abs(Ixy) > 0.1 * Ixx
    k = np.linalg.solve(E * np.array([[Ixx, Ixy], [Ixy, Iyy]]), [0.0, M0])
    np.testing.assert_allclose(o.curvature, k, rtol=1e-10)
    np.testing.assert_allclose(o.strain, 0.0, atol=1e-16)


def test_elastoplastic_moment_curvature():
    """A Mises rectangle bent by a growing curvature (N = 0): M(k) of
    beam theory, E I k up to k_y, then M_p (1 - (k_y / k)^2 / 3), M_p =
    1.5 M_y (the in-plane stresses of the plastic flow small)."""
    sy, h, b = 250.0, 2.0, 1.0
    d = rect(h, b, 8, 2)
    ky = 2 * sy / E / h
    an = Analysis(d, M.Plastic(M.isotropic(E, NU), M.Mises(sy)),
                  constraints=pin(d, h),
                  plane=OutOfPlane(curvature=(ky, None),
                                   amplitude=lambda t: t))
    My = sy * b * h ** 2 / 6
    for t in (0.5, 1.0, 1.5, 2.0, 3.0, 5.0):
        an.step(t)
        o = an.out_of_plane
        np.testing.assert_allclose(o.curvature[0], t * ky, rtol=1e-14)
        want = My * t if t <= 1 else 1.5 * My * (1 - 1 / (3 * t ** 2))
        np.testing.assert_allclose(o.moment[0], want, rtol=2e-3)
        assert abs(o.force) < 1e-8 * My


def test_prism_mid_section():
    """A free prism of two materials heated uniformly (3D, half its
    length by symmetry): its mid-section's stresses are those of
    generalized plane strain with N = Mx = My = 0 (Saint-Venant)."""
    mats = {"a": Material(solid=elastic(), alpha=ALPHA, T0=0.0),
            "b": Material(solid=elastic(70e3, 0.25), alpha=2.3e-5,
                          T0=0.0)}
    dT, L = 50.0, 6.0

    def groups(d):
        xe = np.asarray(d.xe.data)
        return d.with_groups(egroups={"a": np.flatnonzero(xe[:, 0] < 1),
                                      "b": np.flatnonzero(xe[:, 0] > 1)})
    d2 = groups(rect())
    m2 = Mechanics(d2, mats, plane=OutOfPlane(moment=(0.0, 0.0)),
                   constraints=pin(d2))
    a2 = Analysis(Coupled({"u": m2, "T": dT},
                          effects=[ThermalExpansion()])).step(1.0)
    d3 = groups(shapes.box(2.0, 1.0, L / 2, 4, 2, 6, "hexa20"))
    c = np.asarray(d3.coors)
    sup = [Dirichlet("back", comps=2),
           Dirichlet(np.array([int(np.argmin(np.abs(c).sum(1)))]),
                     comps=(0, 1)),
           Dirichlet(np.array([int(np.argmin(np.abs(c - [2, 0, 0])
                                             .sum(1)))]), comps=1)]
    a3 = Analysis(Coupled({"u": Mechanics(d3, mats, constraints=sup),
                           "T": dT}, effects=[ThermalExpansion()]))
    a3.step(1.0)
    s2 = np.asarray(a2.field("stress").data).mean(1)[:, 2, 2]
    s3 = np.asarray(a3.field("stress").data).mean(1)[:, 2, 2]
    xe2, xe3 = np.asarray(d2.xe.data), np.asarray(d3.xe.data)
    mid = np.flatnonzero(xe3[:, 2] < 0.5)          # (the first layer)
    j = [int(np.argmin(np.abs(xe2 - xe3[k, :2]).sum(1))) for k in mid]
    np.testing.assert_allclose(s3[mid], s2[j], atol=0.01 * abs(s2).max())


def test_derivatives():
    """d(e0 + kx)/dN and d/dE through Model.solve and Analysis steps
    (grad, jacfwd); dN/de0 and dN/dE of a given strain."""
    d = rect()
    A, Ixx = 2.0, 8.0 / 12

    def make(N, E):
        return dict(constraints=pin(d), plane=OutOfPlane(
            force=N, moment=(2 * N, None)))

    def by_solve(N, E):
        m = Mechanics(d, elastic(E), **make(N, E))
        m.solve(m.zero(), m.initial_state())
        return m.out_of_plane.z[0] + m.out_of_plane.z[1]

    def by_analysis(N, E):
        an = Analysis(d, elastic(E), **make(N, E))
        an.step(1.0)
        an.step(2.0)
        return an.out_of_plane.z[0] + an.out_of_plane.z[1]
    N = 1000.0
    v = N / (E * A) + 2 * N / (E * Ixx)
    for f in (by_solve, by_analysis):
        np.testing.assert_allclose(f(N, E), v, rtol=1e-12)
        for D in (jax.grad, jax.jacfwd):
            np.testing.assert_allclose(D(f, (0, 1))(N, E), (v / N, -v / E),
                                       rtol=1e-10)

    def force(e0, E):
        an = Analysis(d, elastic(E), constraints=pin(d),
                      plane=OutOfPlane(strain=e0)).step(1.0)
        return an.out_of_plane.force
    np.testing.assert_allclose(jax.grad(force, (0, 1))(1e-3, E),
                               (E * A, A * 1e-3), rtol=1e-10)


def test_thickness_and_steps():
    """A thickness changes neither z nor the resultants (in-plane loads
    per area); several steps with an amplitude, dynamics (z algebraic)."""
    d = rect()
    out = []
    for dd in (d, d.with_measure(thickness=0.1)):
        an = Analysis(dd, elastic(), constraints=pin(d),
                      plane=OutOfPlane(force=1e3, moment=(500.0, None)),
                      loads=[Load("right", [10.0, 0.0])]).step(1.0)
        o = an.out_of_plane
        out.append(np.r_[o.z, o.resultant, an.u.data.ravel()])
    np.testing.assert_allclose(out[0], out[1], rtol=1e-10, atol=1e-14)
    np.testing.assert_allclose(out[0][3:5], [1e3, 500.0], rtol=1e-12)
    an = Analysis(d, Material(solid=elastic(), rho=7.8e-9),
                  constraints=pin(d), integrator=GeneralizedAlpha(0.8),
                  plane=OutOfPlane(force=1e3, amplitude=lambda t: t))
    for t in (0.1, 0.2, 0.3):
        an.step(t)
        np.testing.assert_allclose(an.out_of_plane.strain,
                                   1e3 * t / (E * 2.0), rtol=1e-9)
    # the strain rate in-plane only (not eps_zz of z)
    np.testing.assert_allclose(an.strain_rate.data[..., 2, 2], 0.0,
                               atol=0)


def test_model_solve_keeps():
    """Model.solve keeps the solved z and resultants on the model (the
    start of the next solve); a given strain only: no unknown, N
    reported."""
    d = rect()
    m = Mechanics(d, elastic(), constraints=pin(d),
                  plane=OutOfPlane(force=1e3))
    m.solve(m.zero(), m.initial_state())
    np.testing.assert_allclose(m.out_of_plane.strain, 1e3 / (E * 2.0),
                               rtol=1e-12)
    assert m.materials[0].oop is m.out_of_plane
    m = Mechanics(d, elastic(), constraints=pin(d),
                  plane=OutOfPlane(strain=1e-3))
    m.solve(m.zero(), m.initial_state())
    np.testing.assert_allclose(m.out_of_plane.force, E * 2.0 * 1e-3,
                               rtol=1e-12)


def test_errors():
    d = rect()
    with pytest.raises(ValueError, match="one side of the pair"):
        OutOfPlane(strain=1.0, force=2.0)
    with pytest.raises(ValueError, match="2 values expected"):
        OutOfPlane(moment=(1.0,))
    with pytest.raises(ValueError, match="2D domain, not axisymmetric"):
        Mechanics(d, elastic(), plane="generalized", axisymmetric=True)
    with pytest.raises(ValueError, match="2D domain, not axisymmetric"):
        Heat(d, M.Fourier(1.0), plane="generalized")
    with pytest.raises(ValueError, match="constant thickness"):
        Mechanics(d.with_measure(thickness=np.ones(d.nnode)), elastic(),
                  plane="generalized")
    with pytest.raises(ValueError, match="Kelvin-Voigt"):
        Mechanics(d, M.KelvinVoigt(elastic(), M.bulk(1.0)),
                  plane="generalized")
    mech = Mechanics(d, elastic(), plane="generalized")
    heat = Heat(d, of("u.strain", lambda e: M.Fourier(1.0 + jnp.trace(e))))
    with pytest.raises(ValueError, match="generalized plane strain"):
        Coupled({"u": mech, "T": heat})
    with pytest.raises(ValueError, match="not in generalized"):
        Mechanics(d, elastic()).with_out_of_plane(OutOfPlane())
