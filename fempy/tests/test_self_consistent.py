"""
Self-consistent generalized conditions (fempy.homogenization.
self_consistent, D10 step 3c): against old fempy's
PoissonSVE.solve_self_consistent, Newton and the fixed-point iteration,
a homogeneous cell, lists of cells and reduce, the derivatives (the
implicit function theorem: forward = reverse = finite differences, also
through an Application), the errors.
"""

import os

import jax
import numpy as np
import pytest

from fempy import Heat
from fempy import materials as M
from fempy.application import Application, Output, Parameter
from fempy.constraints import Generalized, Macro
from fempy.domain import Domain
from fempy.fields import eField
from fempy.homogenization import apparent, self_consistent
from fempy.solvers import ConvergenceError
from fempy.tests.test_homogenization import (D, cell, lame, mechanics,
                                             zero_strain)
from fempy import tensor as T


def laminates(E2=10.0, ell=0.3, scales=(0.5, 1.0)):
    return [cell("generalized", zero_strain(), E2 * s, ell=ell)
            for s in scales]


def test_against_old_fempy():
    """A tria3 conduction cell with an anisotropic inclusion: C_app = C_s
    of old fempy's fixed-point iteration (its faces patched to two Gauss
    points, as test_generalized_model's fixture; iterated to 1e-14) for
    three ell; Newton in at most 3 iterations, the fixed-point iteration
    to the same tensor."""
    S = np.load(os.path.join(os.path.dirname(__file__), "data",
                             "old_poisson_sve.npz"))
    d = Domain(S["coors"], S["conec"], "tria3")
    h = Heat(d, M.Fourier(eField(d, S["aij"])))
    for ell, ref in zip(S["ell"], S["A_sc"]):
        E = Macro(grad=np.zeros(2), sym=False)
        c = h.with_constraints([Generalized(d.boundary, E, C=h, ell=ell)])
        info = {}
        C, Cs = self_consistent(c, info=info)
        assert np.allclose(C, ref, rtol=1e-12, atol=1e-14)
        assert np.allclose(Cs, ref, rtol=1e-11, atol=1e-13)
        assert 1 <= info["iterations"] <= 3
        fx = {}
        C2, _ = self_consistent(c, method="fixed", info=fx)
        assert np.allclose(C2, ref, rtol=1e-11, atol=1e-13)
        assert fx["iterations"] > info["iterations"]


def test_newton_and_fixed_point():
    """Two laminates: the same C_s by Newton (quadratic: the residuals
    fall faster than linearly) and by the fixed-point iteration; C_s the
    mean of the returned C_app (to tol); C_app of each cell = apparent
    of the cell with the springs of C_s; reduce another estimator."""
    info, fx = {}, {}
    C, Cs = self_consistent(laminates(), info=info, tol=1e-12)
    C2, Cs2 = self_consistent(laminates(), method="fixed", info=fx,
                              tol=1e-12)
    assert C.shape == (2, 2, 2, 2, 2) and Cs.shape == (2, 2, 2, 2)
    assert np.allclose(Cs, Cs2, rtol=1e-10, atol=1e-12)
    assert np.allclose(C, C2, rtol=1e-10, atol=1e-12)
    assert info["iterations"] <= 4 < fx["iterations"]
    r = info["residuals"]
    assert r[-1] < 1e-12 and r[-2] < r[-3] ** 1.5
    assert np.allclose(C.mean(0), Cs, rtol=1e-11, atol=1e-12)
    assert np.allclose(Cs, Cs.transpose(2, 3, 0, 1), atol=1e-14)
    g = Generalized(D.boundary, zero_strain(), C=Cs, ell=0.3)
    assert np.allclose(apparent(mechanics(5.0).with_constraints([g])),
                       C[0], rtol=1e-12, atol=1e-13)
    C0, Cs0 = self_consistent(laminates(), reduce=lambda C: C[0])
    assert np.allclose(C0[0], Cs0, rtol=1e-10, atol=1e-12)
    assert not np.allclose(C0[1], Cs0)


def test_homogeneous_and_lists():
    """A homogeneous cell: C_s = C_app = its C at the start (0
    iterations); a list of one cell = the cell; a list of equal cells =
    one of them."""
    h = cell("generalized", zero_strain(), E2=1.0, nu2=0.3)
    info = {}
    C, Cs = self_consistent(h, info=info)
    ref = T.isotropic(*lame(1.0, 0.3), 2)
    assert info["iterations"] == 0
    assert np.allclose(C, ref, atol=1e-12) and np.allclose(Cs, ref,
                                                           atol=1e-12)
    c1, s1 = self_consistent(laminates(scales=(1.0,))[0])
    cl, sl = self_consistent(laminates(scales=(1.0,)))
    assert cl.shape == (1,) + c1.shape
    assert np.allclose(cl[0], c1, atol=1e-14) and np.allclose(sl, s1,
                                                              atol=1e-14)
    c2, s2 = self_consistent(laminates(scales=(1.0, 1.0)))
    assert np.allclose(c2, c1, rtol=1e-11) and np.allclose(s2, s1,
                                                           rtol=1e-11)


def test_derivatives():
    """d (C_app, C_s) / d (E2, ell) of two laminates: forward = reverse
    = central differences."""
    def f(E2, ell):
        return self_consistent(laminates(E2, ell), tol=1e-12)
    dF = jax.jacfwd(f, (0, 1))(10.0, 0.3)
    dR = jax.jacrev(f, (0, 1))(10.0, 0.3)
    h = 1e-5
    for k, (p, q) in enumerate([((10.0 + h, 0.3), (10.0 - h, 0.3)),
                                ((10.0, 0.3 + h), (10.0, 0.3 - h))]):
        a, b = f(*p), f(*q)
        for o in range(2):
            fd = (a[o] - b[o]) / (2 * h)
            assert np.allclose(dF[o][k], dR[o][k], rtol=1e-12, atol=1e-13)
            assert np.allclose(dF[o][k], fd, rtol=1e-7, atol=1e-8)
            assert np.abs(fd).max() > 0.1


class SelfConsistent(Application):
    """Two laminates under self-consistent conditions: C_app and C_s
    (one mesh: compiled once)."""

    name = "self-consistent"
    parameters = [Parameter("E2", 10.0, (2.0, 20.0)),
                  Parameter("ell", 0.3, (0.1, 1.0))]
    outputs = [Output("C_app"), Output("C_s")]

    def build(self, p):
        return laminates(p["E2"], p["ell"])

    def final(self, cells, result):
        C, Cs = self_consistent(cells, tol=1e-12)
        return {"C_app": C, "C_s": Cs}


def test_through_an_application():
    """An application without steps: jacobian of C_s with respect to E2
    and ell, forward = reverse = central differences; of C_app (n, ...)
    forward = reverse."""
    app = SelfConsistent()
    wrt = ["E2", "ell"]
    v, dF = app.jacobian("C_s", wrt)
    _, dR = app.jacobian("C_s", wrt, mode="reverse")
    p, h = app.values(), 1e-5
    for n in wrt:
        fd = (app.run({**p, n: p[n] + h}).outputs["C_s"]
              - app.run({**p, n: p[n] - h}).outputs["C_s"]) / (2 * h)
        assert np.allclose(dR[n], dF[n], rtol=1e-11, atol=1e-13)
        assert np.allclose(dF[n], fd, rtol=1e-6, atol=1e-8)
    v, dF = app.jacobian("C_app", ["E2"])
    _, dR = app.jacobian("C_app", ["E2"], mode="reverse")
    assert v.shape == (2, 2, 2, 2, 2)
    assert np.allclose(dR["E2"], dF["E2"], rtol=1e-11, atol=1e-13)
    assert app.run().status == "ok"


def test_errors():
    """Cells without a Generalized of C and ell, an unknown method, no
    convergence, under jax.jit."""
    with pytest.raises(ValueError, match="one Generalized"):
        self_consistent(cell("periodic", zero_strain()))
    g = Generalized(D.boundary, zero_strain(), D=1.0)
    with pytest.raises(ValueError, match="needs C and ell"):
        self_consistent(mechanics().with_constraints([g]))
    with pytest.raises(ValueError, match="method"):
        self_consistent(laminates(), method="picard")
    with pytest.raises(ValueError, match="no cells"):
        self_consistent([])
    with pytest.raises(ConvergenceError, match="no convergence in 1"):
        self_consistent(laminates(), method="fixed", maxiter=1)
    with pytest.raises(ValueError, match="concrete values"):
        jax.jit(lambda cs: self_consistent(cs)[1])(laminates())
