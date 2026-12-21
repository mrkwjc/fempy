"""Exact coupling blocks through another physics' state in a monolithic
block (6.6f): p's permeability of the damage of u, the damage of the
nonlocal strain e: the block tangent against central differences, also
in the p rows (by u and e through the damage)."""

import numpy as np

from fempy import (Analysis, BiotStorage, Coupled, Diffusion, Dirichlet,
                   EffectiveStress, Flow, Material, Mechanics, Reaction,
                   Static, BDF, nField, of, shapes)
from fempy import materials as M


def block(law):
    d = shapes.rectangle(1.0, 0.2, 6, 2, "quad8")
    C = M.isotropic(1.0, 0.2)
    mat = Material(biot=0.8, storage=1e-2, solid=of(
        "e", lambda e: law(C, 1e-4, beta=300.0, e=e)),
        flow=of("u.damage", lambda D: M.Darcy(
            1.0 + 50.0 * D if np.ndim(D) == 0 else np.eye(3) + 50.0 * D)))
    mech = Mechanics(d, mat, constraints=[Dirichlet("left", comps=0),
                                          Dirichlet(np.array([0]), comps=1)])
    flow = Flow(d, mat, constraints=[Dirichlet("left", 0.0)])
    nl = Diffusion(d, M.Fick(0.01), loads=[
        Reaction(1.0, of("u.strain", M.equivalent_strain))])
    c = Coupled({"u": mech, "p": flow, "e": nl}, scheme="monolithic",
                effects=[BiotStorage(), EffectiveStress()])
    a = Analysis(c, integrator={"p": BDF(1), "u": Static(), "e": Static()})
    blk = a._runs[c.units[0]]
    return d, blk.model


def check(law):
    d, mono = block(law)
    x = np.asarray(d.coors)
    fields = {"u": nField(d, np.c_[2e-4 * x[:, 0] + 2e-5 * np.sin(4 * x[:, 0]),
                                   1e-5 * x[:, 1]]),
              "p": nField(d, 0.1 * np.cos(2 * x[:, 0])),
              "e": nField(d, 2e-4 + 2e-5 * np.cos(3 * x[:, 0]))}
    U = mono.join(fields)
    st, F = mono.initial_state(), mono.zero()
    r, K = mono.system(U, st, F)
    rng = np.random.default_rng(0)
    scale = np.abs(np.asarray(U.data)).max(0)
    for c in range(U.data.shape[1]):
        dU = np.zeros(U.data.shape)
        dU[:, c] = rng.standard_normal(U.data.shape[0]) * scale[c]
        h = 1e-6
        fd = (np.asarray(mono.system(U._new(U.data + h * dU), st, F)[0].data)
              - np.asarray(mono.system(U._new(U.data - h * dU), st, F)[0]
                           .data)) / (2 * h)
        Kd = np.asarray(K @ dU.reshape(-1)).reshape(U.data.shape)
        for i in range(U.data.shape[1]):
            np.testing.assert_allclose(
                Kd[:, i], fd[:, i], atol=1e-6 * np.abs(fd[:, i]).max()
                + 1e-14, err_msg=f"block ({i}, {c})")


def test_exact_blocks_through_the_damage():
    check(M.Damage)


def test_exact_blocks_through_the_damage_tensor():
    check(M.AnisotropicDamage)
