"""The crack strain 'u.crack' (the volume the damage opens) read by other
effects: a content term of the liquid (water-filled cracks, their ice
expelling water) and the weights of the pore pressures (the ice
pressure relieved by the cracks), as in a freeze-thaw model of
saturated concrete."""

import jax.numpy as jnp
import numpy as np

from fempy import (Analysis, BiotStorage, Content, Coupled, Dirichlet,
                   EffectiveStress, Flow, Material, Mechanics, nField, of,
                   shapes)
from fempy import freezing as F
from fempy import materials as M

C1 = M.isotropic(1.0, 0.0)
K0, E = 1e-4, 3e-4
B, S = 0.6, 1e-2
EXPEL = (1 - F.RHO_ICE / F.RHO_WATER) * 0.12


def strained(mat):
    """One element in uniaxial strain E (damaged: E > K0)."""
    d = shapes.rectangle(1.0, 1.0, 1, 1)
    return d, Mechanics(d, mat, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("top", comps=1), Dirichlet("right", E, comps=0)])


def crack_ice(T, dT=0.5):
    """The cracks' ice saturation: 0 at 0 C, 1 at -dT (smooth)."""
    s = jnp.clip(-T / dT, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


def ice_relief(crack, phi_r):
    """The share of the ice keeping its pressure: 1 / (1 + crack /
    phi_r)."""
    return 1.0 / (1.0 + jnp.maximum(crack, 0.0) / phi_r)


def test_helpers():
    np.testing.assert_allclose(crack_ice(np.array([0.5, 0.0, -0.25,
                                                   -0.5, -3.0])),
                               [0.0, 0.0, 0.5, 1.0, 1.0])
    np.testing.assert_allclose(ice_relief(np.array([0.0, 1e-3, -1.0]),
                                          1e-3), [1.0, 0.5, 1.0])


def test_undrained_content_of_the_cracks():
    """A cracked element, frozen, no drainage: S p + b tr eps + (1 - b)
    crack - expel crack S_c = 0 (the cracks are pores filled with water,
    their ice expels it): p in closed form."""
    law = M.Damage(C1, K0, beta=300.0)
    d, mech = strained(Material(biot=B, solid=law))
    flow = Flow(d, Material(biot=B, storage=S, flow=M.Darcy(1e-9)))
    content = of(("u.crack", "T"), lambda c, T: (1 - B) * c
                 - EXPEL * c * crack_ice(T))
    a = Analysis(Coupled({"u": mech, "p": flow, "T": -5.0}, effects=[
        BiotStorage(), Content("p", content)]))
    a.step(1.0)
    crack = float(law.softening(E)) * E
    np.testing.assert_allclose(np.asarray(a.field("crack").data), crack,
                               rtol=1e-10)
    exact = -(B * E + (1 - B) * crack - EXPEL * crack) / S
    np.testing.assert_allclose(np.asarray(a.field("p").data), exact,
                               rtol=1e-9)


def test_relieved_ice_pressure():
    """The pore ice keeps its crystallization pressure on the share
    r = 1 / (1 + crack / phi_r), the rest carries the liquid pressure:
    sigma_yy = -b (P + S_i r ds dT) (no lateral strain, nu = 0); the
    limits r = 1 (no cracks) and r -> 0 (wide cracks)."""
    P, Si, dT = 0.02, 0.4, 5.0
    law = M.Damage(C1, K0, beta=300.0)
    crack = float(law.softening(E)) * E

    def sigma_yy(phi_r):
        d, mech = strained(Material(biot=B, solid=law))
        eff = EffectiveStress(p=[
            ("p", of("u.crack", lambda c: 1 - Si * ice_relief(c, phi_r))),
            (of(("p", "T"), lambda p, T: F.ice_pressure(p, T, ds=1e-3)),
             of("u.crack", lambda c: Si * ice_relief(c, phi_r)))])
        m = mech.named("u").with_effects([eff]).with_fields(
            p=nField(d, P), T=nField(d, -dT))
        u = nField(d, np.c_[E * np.asarray(d.coors)[:, 0],
                            0 * np.asarray(d.coors)[:, 0]])
        return float(np.asarray(m.field("stress", u, m.initial_state())
                                .data)[..., 1, 1].mean())
    for phi_r in (1e-6, 1e-4, 1e2):
        r = 1.0 / (1.0 + crack / phi_r)
        np.testing.assert_allclose(sigma_yy(phi_r),
                                   -B * (P + Si * r * 1e-3 * dT),
                                   rtol=1e-10)
    np.testing.assert_allclose(sigma_yy(1e2), -B * (P + Si * 1e-3 * dT),
                               rtol=1e-5)                    # (r -> 1)
    np.testing.assert_allclose(sigma_yy(1e-9), -B * P, rtol=1e-4)  # (-> 0)
