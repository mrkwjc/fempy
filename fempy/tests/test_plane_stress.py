"""Plane stress (sigma_zz = sigma_yz = sigma_xz = 0) of any solid law:
Mechanics(plane="stress")."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import (Analysis, Coupled, Dirichlet, Heat, Load, Material,
                   Mechanics, ThermalExpansion, of, shapes)
from fempy import materials as M

E, NU, ALPHA = 200.0, 0.3, 1e-5


def elastic():
    return M.Elastic(M.isotropic(E, NU))


def sym_supports():
    return [Dirichlet("left", comps=0), Dirichlet("bottom", comps=1)]


def plane_stress(law):
    """The law as a plane stress model binds it (a point's law)."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    return Mechanics(d, law, plane="stress").materials[0]


def zeros(law):
    return tuple(jnp.zeros(s) for s in law.state_shapes)


def test_elastic_closed_form():
    """Biaxial tractions on a quarter plate: u = the plane stress
    compliance (E, nu), eps_zz = -nu (sx + sy) / E, sigma_zz = 0, for any
    thickness; K once (the linear tier)."""
    L, H, sx, sy = 2.0, 1.0, 3.0, -1.0
    d = shapes.rectangle(L, H, 4, 2, "quad8")
    for dom in (d, d.with_measure(thickness=0.01)):
        an = Analysis(dom, elastic(), plane="stress",
                      constraints=sym_supports(),
                      loads=[Load("right", [sx, 0.0]),
                             Load("top", [0.0, sy])])
        an.step(1.0)
        x = np.asarray(d.coors)
        u = np.asarray(an.u.data)
        np.testing.assert_allclose(u[:, 0], x[:, 0] * (sx - NU * sy) / E,
                                   atol=1e-14)
        np.testing.assert_allclose(u[:, 1], x[:, 1] * (sy - NU * sx) / E,
                                   atol=1e-14)
        e = np.asarray(an.strain.data)
        np.testing.assert_allclose(e[..., 2, 2], -NU * (sx + sy) / E,
                                   rtol=1e-12)
        np.testing.assert_allclose(an.field("out_of_plane_strain")
                                   .data[..., 0], -NU * (sx + sy) / E,
                                   rtol=1e-12)
        s = np.asarray(an.stress.data)
        np.testing.assert_allclose(s[..., 0, 0], sx, rtol=1e-12)
        np.testing.assert_allclose(s[..., 1, 1], sy, rtol=1e-12)
        np.testing.assert_allclose(s[..., 2, :], 0.0, atol=1e-14)
    assert "plane stress" in an.model.summary()
    assert "constant stiffness" in an.summary()


def test_constant_tier_keeps_r0():
    """An affine law in plane stress, nothing else bound: r(0) assembled
    once with K (the warm start unused); a ramped load gives t times the
    closed form at every step. Kept not for internal variables, inputs
    (an `of` of the time) or generalized plane strain."""
    sx = 3.0
    d = shapes.rectangle(2.0, 1.0, 4, 2, "quad8")
    an = Analysis(d, elastic(), plane="stress", constraints=sym_supports(),
                  loads=[Load("right", [sx, 0.0], amplitude=lambda t: t)])
    x = np.asarray(d.coors)[:, 0]
    for k in range(1, 4):
        an.step(0.5 * k)
        r0 = an._stiff[3]
        assert r0 is not None
        np.testing.assert_allclose(np.asarray(an.u.data)[:, 0],
                                   0.5 * k * x * sx / E, atol=1e-14)
    assert an._stiff[3] is r0                   # (the same array)
    assert plane_stress(elastic())._stateless
    assert not plane_stress(M.Plastic(M.isotropic(E, NU), M.Mises(0.25),
                                      H=20.0))._stateless
    assert not Mechanics(d, of("t", lambda t: elastic()), plane="stress") \
        .materials[0]._stateless
    assert not Mechanics(d, elastic(), plane="generalized") \
        .materials[0]._stateless


def test_out_of_plane_strain_stored_where_read():
    """The out-of-plane strain is in the state where the law reads it (a
    warm start: internal variables, inputs) or another physics does
    (Coupled), not for an affine law alone (the result computed from
    u): the same strain, results and state update either way."""
    d = shapes.rectangle(2.0, 1.0, 4, 2, "quad4")
    sx, sy = 3.0, -1.0
    loads = [Load("right", [sx, 0.0]), Load("top", [0.0, sy])]
    m = Mechanics(d, elastic(), plane="stress", constraints=sym_supports(),
                  loads=loads)
    assert m.initial_state() == ((),)
    assert "out_of_plane_strain" in m.state_names()
    k = m._keeping_out_of_plane()
    assert k.materials[0].stored and k.initial_state()[0][0].shape[-1] == 3
    assert Mechanics(d, M.Plastic(M.isotropic(E, NU), M.Mises(0.25)),
                     plane="stress").materials[0].stored
    ref = -NU * (sx + sy) / E
    for mm in (m, k):
        s0 = mm.initial_state()
        u = mm.solve(mm.zero(), s0)
        new = mm.update(u, s0)
        np.testing.assert_allclose(mm.field("out_of_plane_strain", u, new)
                                   .data[..., 0], ref, rtol=1e-12)
        np.testing.assert_allclose(mm.strain(u, s0).data[..., 2, 2], ref,
                                   rtol=1e-12)
    with pytest.raises(ValueError, match="pass u"):
        m.state_field("out_of_plane_strain", m.initial_state())
    # another physics reads it: stored (Coupled), the result the same
    heat = Heat(d, of("u.out_of_plane_strain",
                      lambda e: M.Fourier(1.0 - 100 * e[0])),
                constraints=[Dirichlet("left", 0.0),
                             Dirichlet("right", 1.0)])
    c = Coupled({"u": m, "T": heat})
    assert c.models["u"].materials[0].stored
    a = Analysis(c).step(1.0)
    np.testing.assert_allclose(a.field("u.out_of_plane_strain")
                               .data[..., 0], ref, rtol=1e-10)
    np.testing.assert_allclose(a.field("flux").data[..., 0],
                               -(1.0 - 100 * ref) / 2.0, rtol=1e-10)


def test_grad_of_out_of_plane_strain():
    """d eps_zz / d E through Model.solve, eps_zz = -nu s / E of a bar:
    computed from u (not stored) and stored alike."""
    s = 3.0
    d = shapes.rectangle(2.0, 0.5, 4, 1, "quad4")

    def ezz(E, keep):
        m = Mechanics(d, M.Elastic(M.isotropic(E, NU)), plane="stress",
                      constraints=sym_supports(),
                      loads=[Load("right", [s, 0.0])])
        m = m._keeping_out_of_plane() if keep else m
        s0 = m.initial_state()
        u = m.solve(m.zero(), s0)
        return m.field("out_of_plane_strain", u, m.update(u, s0)) \
            .data[..., 0].mean()

    for keep in (False, True):
        np.testing.assert_allclose(jax.grad(ezz)(E, keep), NU * s / E ** 2,
                                   rtol=1e-10)


def test_rotated_orthotropic_condensed():
    """An orthotropic C rotated about an axis out of the plane (sigma_yz,
    sigma_xz couple to the in-plane strains): the stress against C_pp -
    C_pz C_zz^-1 C_zp written out, the out-of-plane strains (not in the
    state: computed from the strain)."""
    C = M.orthotropic(150.0, 10.0, 8.0, 0.3, 0.25, 0.4, 5.0, 4.0, 3.0)
    n = jnp.asarray([1.0, 2.0, 0.5]) / jnp.sqrt(5.25)
    C = M.rotate(C, M.rotation(0.7, n))
    law = plane_stress(M.Elastic(C))
    eps = jnp.asarray([[1e-3, 4e-4, 0.0], [4e-4, -6e-4, 0.0],
                       [0.0, 0.0, 0.0]])
    sig, new = law.stress(eps, zeros(law))
    Z = []
    for i, j in ((2, 2), (1, 2), (0, 2)):
        b = jnp.zeros((3, 3)).at[i, j].set(1.0).at[j, i].set(1.0)
        Z.append(b)
    A = jnp.asarray([[jnp.einsum("ij,ijkl,kl", a, C, b) for b in Z]
                     for a in Z])
    rhs = jnp.asarray([jnp.einsum("ij,ijkl,kl", a, C, eps) for a in Z])
    e = -jnp.linalg.solve(A, rhs)
    full = eps + sum(ek * b for ek, b in zip(e, Z))
    ref = jnp.einsum("ijkl,kl->ij", C, full)
    np.testing.assert_allclose(sig, ref.at[2, :].set(0).at[:, 2].set(0),
                               rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(ref[2, :], 0.0, atol=1e-14)
    assert new == () and not law.stored
    np.testing.assert_allclose(law.out_of_plane_strain(eps, ())[0], e,
                               rtol=1e-12)
    assert np.abs(np.asarray(e[1:])).max() > 1e-5     # (shear coupled)


def test_free_thermal_expansion():
    """Free expansion of a plate (a prescribed temperature rise): no
    stress, eps_zz = eps_xx = alpha dT; in plane strain sigma_zz = -E
    alpha dT."""
    d = shapes.rectangle(2.0, 1.0, 4, 2, "quad4")
    dT = 40.0
    mat = Material(solid=elastic(), alpha=ALPHA, T0=0.0)
    for plane in ("stress", "strain"):
        mech = Mechanics(d, mat, plane=plane, constraints=sym_supports())
        a = Analysis(Coupled({"u": mech, "T": dT},
                             effects=[ThermalExpansion()])).step(1.0)
        s = np.asarray(a.field("stress").data)
        e = np.asarray(a.field("strain").data)
        if plane == "stress":
            np.testing.assert_allclose(s, 0.0, atol=1e-12)
            np.testing.assert_allclose(e[..., 2, 2], ALPHA * dT, rtol=1e-10)
            np.testing.assert_allclose(e[..., 0, 0], ALPHA * dT, rtol=1e-10)
        else:
            np.testing.assert_allclose(s[..., 2, 2], -E * ALPHA * dT,
                                       rtol=1e-10)


def test_mises_plate_against_thin_slab():
    """A Mises plate with hardening under non-proportional biaxial
    tractions (homogeneous): plane stress equals a 3D slab with free
    faces (z = 0 a symmetry plane), stress, plastic strain and eps_zz."""
    law = M.Plastic(M.isotropic(E, NU), M.Mises(0.25), H=20.0)
    times = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
    ax, ay = ([0, 1, 2], [0, 1, 1]), ([0, 1, 2], [0, 0.2, 1])
    sx, sy = 0.4, -0.3
    d2 = shapes.rectangle(1.0, 1.0, 1, 1, "quad4")
    a2 = Analysis(d2, law, plane="stress", constraints=sym_supports(),
                  loads=[Load("right", [sx, 0.0], amplitude=ax),
                         Load("top", [0.0, sy], amplitude=ay)])
    a2.run(times)
    d3 = shapes.box(1.0, 1.0, 0.1, 1, 1, 1, "hexa8")
    a3 = Analysis(d3, law, constraints=sym_supports()
                  + [Dirichlet("back", comps=2)],
                  loads=[Load("right", [sx, 0.0, 0.0], amplitude=ax),
                         Load("top", [0.0, sy, 0.0], amplitude=ay)])
    a3.run(times)
    s2, s3 = (np.asarray(a.stress.data)[0, 0] for a in (a2, a3))
    np.testing.assert_allclose(s2, s3, atol=1e-9)
    p2, p3 = (np.asarray(a.field("plastic_strain").data)[0, 0]
              for a in (a2, a3))
    assert np.abs(p3).max() > 1e-3                     # (plastic)
    np.testing.assert_allclose(p2, p3, atol=1e-10)
    np.testing.assert_allclose(np.asarray(a2.strain.data)[0, 0],
                               np.asarray(a3.strain.data)[0, 0], atol=1e-10)


def test_condensed_tangent_finite_differences():
    """The tangent of a plastic law in plane stress (implicit
    differentiation of the local solve) against central differences."""
    law = plane_stress(M.Plastic(M.isotropic(E, NU), M.Mises(0.2),
                                 H=10.0))
    st = zeros(law)
    eps = jnp.asarray([[3e-3, 6e-4, 0.0], [6e-4, -1e-3, 0.0],
                       [0.0, 0.0, 0.0]])
    sig, new = law.stress(eps, st)
    assert float(new[1]) > 0                            # (yielded)
    Ct = jax.jacfwd(lambda e: law.stress(e, st)[0])(eps)
    h = 1e-7
    for i, j in ((0, 0), (1, 1), (0, 1)):
        de = jnp.zeros((3, 3)).at[i, j].set(h).at[j, i].set(h)
        fd = (law.stress(eps + de, st)[0] - law.stress(eps - de, st)[0]) \
            / (2 * h)
        an = jnp.einsum("ijkl,kl->ij", Ct, de / h)
        np.testing.assert_allclose(an, fd, atol=2e-6 * E)


def test_grad_wrt_E():
    """u_x(L) = L s / E of a bar in plane stress (plane strain: (1 -
    nu^2) L s / E), its derivative in E through Model.solve."""
    L, s = 2.0, 3.0
    d = shapes.rectangle(L, 0.5, 4, 1, "quad4")
    right = np.asarray(d.ngroup("right"))

    def ux(E, plane):
        m = Mechanics(d, M.Elastic(M.isotropic(E, NU)), plane=plane,
                      constraints=sym_supports(),
                      loads=[Load("right", [s, 0.0])])
        return m.solve(m.zero(), m.initial_state()).data[right, 0].mean()

    np.testing.assert_allclose(jax.grad(ux)(E, "stress"), -L * s / E ** 2,
                               rtol=1e-10)
    np.testing.assert_allclose(jax.grad(ux)(E, "strain"),
                               -(1 - NU ** 2) * L * s / E ** 2, rtol=1e-10)


def test_of_law_and_groups():
    """Element groups (one an `of` of the time) are each condensed:
    eps_zz = -nu (s_xx + s_yy) / E of the group at every point."""
    d = shapes.rectangle(2.0, 1.0, 2, 1, "quad4").with_groups(
        egroups={"a": [0], "b": [1]})
    an = Analysis(d, {"a": elastic(),
                      "b": of("t", lambda t: M.Elastic(M.isotropic(
                          2 * E, NU)))}, plane="stress",
                  constraints=sym_supports(),
                  loads=[Load("top", [0.0, 1.0])])
    an.step(1.0)
    s = np.asarray(an.stress.data)
    np.testing.assert_allclose(s[..., 2, 2], 0.0, atol=1e-12)
    e = np.asarray(an.strain.data)
    for g, Eg in ((0, E), (1, 2 * E)):
        np.testing.assert_allclose(
            e[g, :, 2, 2], -NU * (s[g, :, 0, 0] + s[g, :, 1, 1]) / Eg,
            rtol=1e-10)


def test_plane_stress_errors():
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    with pytest.raises(ValueError, match="not 'strain', 'stress'"):
        Mechanics(d, elastic(), plane="generalised")
    with pytest.raises(ValueError, match="2D domain, not axisymmetric"):
        Mechanics(d, elastic(), plane="stress", axisymmetric=True)
    with pytest.raises(ValueError, match="2D domain, not axisymmetric"):
        Mechanics(shapes.box(1, 1, 1, 1), elastic(), plane="stress")
    with pytest.raises(ValueError, match="2D domain, not axisymmetric"):
        Heat(d, M.Fourier(1.0), plane="stress")
    with pytest.raises(ValueError, match="Kelvin-Voigt"):
        Mechanics(d, M.KelvinVoigt(elastic(), M.bulk(1.0)), plane="stress")
    with pytest.raises(TypeError, match="physics arguments"):
        Analysis(Mechanics(d, elastic()), plane="stress")
    mech = Mechanics(d, elastic(), plane="stress")
    heat = Heat(d, of("u.strain", lambda e: M.Fourier(1.0 + jnp.trace(e))))
    with pytest.raises(ValueError, match="plane-stress body"):
        Coupled({"u": mech, "T": heat})
