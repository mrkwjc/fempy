"""newton's convergence test relative to the force scale of a Model's
terms: independent of the units, per dof with local=True, round-off when
all terms vanish."""

import numpy as np
import pytest

from fempy import Dirichlet, Heat, newton, shapes
from fempy import materials as M


class Kirchhoff(M.Diffusive):
    """k = k0 (1 + beta T)."""

    def __init__(self, k0, beta):
        self.k0, self.beta = k0, beta

    def flux(self, g, phi, state):
        return -self.k0 * (1 + self.beta * phi) * g, state


def bar(n=8):
    return shapes.rectangle(1.0, 0.1, n, 1, "quad8")


def ends(d, x=None):
    x = np.asarray(d.coors)[:, 0]
    return [Dirichlet(np.flatnonzero(np.isclose(x, 0.0)), 0.0),
            Dirichlet(np.flatnonzero(np.isclose(x, 1.0)), 1.0)]


def test_independent_of_the_units():
    """k0 = 1e-8 (a residual far below 1) or 1: the same solution (the
    former test, tol * max(1, |r0|), stopped at a relative 1e-3 here)."""
    d = bar()
    out = []
    for k0 in (1.0, 1e-8):
        m = Heat(d, Kirchhoff(k0, 5.0), constraints=ends(d))
        out.append(np.asarray(m.solve(m.zero(), m.initial_state()).data))
    np.testing.assert_allclose(out[1], out[0], atol=1e-12)


def test_local_check():
    """Two unconnected blocks: a linear one, and a strongly nonlinear one
    with fluxes 1e-6 smaller. The global test stops when the first is
    solved; local=True also solves the second."""
    a = shapes.rectangle(1.0, 0.1, 8, 1, "quad8")
    b = shapes.rectangle(1.0, 0.1, 8, 1, "quad8", origin=(0.0, 1.0))
    d = shapes.join(a, b)
    yc = np.asarray(d.xe.data)[:, 1]
    d = d.with_groups(egroups={"a": yc < 0.5, "b": yc > 0.5})
    m = Heat(d, {"a": Kirchhoff(1.0, 0.0), "b": Kirchhoff(1e-6, 20.0)},
             constraints=ends(d))
    inb = np.asarray(d.coors)[:, 1] > 0.5
    sol = {}
    for local, tol in ((False, 1e-10), (True, 1e-10), (True, 1e-14)):
        u = m.solve(m.zero(), m.initial_state(), local=local, tol=tol)
        sol[local, tol] = np.asarray(u.data)
    ref = sol[True, 1e-14]
    assert abs(sol[False, 1e-10] - ref)[inb].max() > 1e-9
    assert abs(sol[True, 1e-10] - ref)[inb].max() < 1e-12
    np.testing.assert_allclose(sol[False, 1e-10][~inb], ref[~inb],
                               atol=1e-14)


def test_round_off_when_nothing_flows():
    """Equal end temperatures: every term vanishes at the solution; the
    test falls back to the round-off of K u."""
    d = bar()
    x = np.asarray(d.coors)[:, 0]
    bc = [Dirichlet(np.flatnonzero(np.isclose(x, v)), -5.0)
          for v in (0.0, 1.0)]
    m = Heat(d, Kirchhoff(2.0, 0.1), constraints=bc)
    u = m.solve(m.zero() + 273.15, m.initial_state())
    np.testing.assert_allclose(u.data, -5.0, atol=1e-12)
    u = m.solve(u, m.initial_state(), maxiter=0)    # (already solved)
    np.testing.assert_allclose(u.data, -5.0, atol=1e-12)


def test_plain_systems_keep_the_former_test():
    """A system returning (r, K): tol * max(1, |r0|), as before."""
    d = bar()
    m = Heat(d, Kirchhoff(1e-8, 5.0), constraints=ends(d))
    loose = newton(m.system, m.zero(), args=(m.initial_state(), 0.0),
                   constraints=ends(d))
    tight = m.solve(m.zero(), m.initial_state())
    err = abs(np.asarray(loose.data) - np.asarray(tight.data)).max()
    assert err > 1e-8                       # (absolute 1e-10 on r ~ 1e-8)
    with pytest.raises(RuntimeError):
        newton(m._scaled_system, m.zero(), args=(m.initial_state(), 0.0),
               constraints=ends(d), maxiter=1)


@pytest.mark.parametrize("plastic", [False, True])
def test_local_from_rest(plastic):
    """local=True from rest, a block in uniaxial compression: the forces
    of the free horizontal dofs all vanish (round-off; the limit for it
    was that of the start, zero, and no step converged)."""
    from fempy import Analysis, Dirichlet, Load, shapes
    from fempy import materials as Ma
    d = shapes.rectangle(1.0, 1.0, 4, 4, "quad8")
    C = Ma.isotropic(1000.0, 0.3)
    a = Analysis(d, Ma.Plastic(C, Ma.Mises(10.0)) if plastic else
                 Ma.Elastic(C), local=True, cutback=0, constraints=[
                     Dirichlet("left", comps=0),
                     Dirichlet("bottom", comps=1)],
                 loads=[Load("top", [0.0, -1.0], amplitude=lambda t: t)])
    for t in (2.0, 5.0, 8.0):
        a.step(t)
        np.testing.assert_allclose(a.stress.data[..., 1, 1], -t, rtol=1e-9)
