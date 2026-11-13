# -*- coding: utf-8 -*-
"""
Regression test for the viscoelastic model (BDF time integration).

Regenerate the reference with:

    python -c "from fempy.tests.models import test_viscoelastic as t; t.regenerate()"
"""
import numpy
from scipy.spatial import cKDTree
from fempy.models.viscoelastic import ViscoElastic
from fempy.tests import testdata

FNAME = testdata + 'viscoelastic/pulse.npz'


class Visco(ViscoElastic):
    def rhs_update(self):
        t = self.time
        self._elastic.p['top'] = 10*t if t < 0.1 else 0.


def solve(time1=0.15):
    from fempy.geometry.shapes import Rectangle
    d = Rectangle().gmsh.domain()
    m = Visco(d)
    m.ev(20000, 0.2, 0.001, 0.001)  # E, v, tauK, tauG
    m.rho(2.)
    m.bcsv['bottom'] = True
    m.bcsu['bottom'] = True
    m.time1 = time1
    m.solve(atol=1e-4, max_step=0.005)
    return m


def snapshot(m):
    """Nodal coordinates and solution at a few times of the dense output."""
    times = numpy.array([0.05, 0.1, 0.15])
    u = []
    for t in times:
        m.sol(t)
        u.append(numpy.asarray(m.u, dtype=float).copy())
    return dict(coors=numpy.asarray(m.domain.coors), times=times,
                u=numpy.array(u))


def test_pulse():
    m = solve()
    s = snapshot(m)
    ref = numpy.load(FNAME)
    numpy.testing.assert_allclose(s['times'], ref['times'])
    # match nodes by coordinates (independent of mesher numbering)
    dist, idx = cKDTree(ref['coors']).query(s['coors'])
    assert dist.max() < 1e-8 * numpy.ptp(s['coors'], axis=0).max()
    assert len(numpy.unique(idx)) == len(idx)
    uref = ref['u'][:, idx]
    numpy.testing.assert_allclose(s['u'], uref, rtol=1e-5,
                                  atol=1e-5*numpy.abs(uref).max())


def test_bottom_fixed():
    m = solve(time1=0.05)
    assert numpy.allclose(numpy.asarray(m.u['bottom']), 0.)


def regenerate():
    numpy.savez(FNAME, **snapshot(solve()))
