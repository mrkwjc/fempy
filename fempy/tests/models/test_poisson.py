# -*- coding: utf-8 -*-
"""
Created on Wed May 18 12:07:58 2016

@author: mwojc
"""
from fempy.backends import np
from fempy.models.poisson import Poisson
from fempy.geometry import Rectangle
from fempy.tests import testdata
from scipy.spatial import cKDTree


def assert_allclose_by_coors(m, fname, regenerate=False):
    """Compare nodal field m.p with reference data matching nodes by their
    coordinates, so the test does not depend on mesher node numbering."""
    coors = np.asarray(m.domain.coors)
    p = np.asarray(m.p)
    fname = testdata + '/poisson/' + fname
    if regenerate:
        np.savez(fname, coors=coors, p=p)
    ref = np.load(fname)
    dist, idx = cKDTree(ref['coors']).query(coors)
    tol = 1e-8 * np.ptp(coors, axis=0).max()
    assert dist.max() < tol, "mesh nodes differ from reference mesh"
    assert len(np.unique(idx)) == len(idx), "node mapping is not one-to-one"
    assert np.allclose(p, ref['p'][idx])


class TestPoisson:
    def test_2D_lin(self):
        d = Rectangle(0.3, 0.1, elsize_factor=0.5).gmsh.domain(order=1)

        class MyPoisson(Poisson):
            def setup(self):
                self.p[:] = 50
                # self.bcs['left + bottom'] = True
                # self.alpha['top + right'] = 8
                self.pext['top + right'] = 20
                # self.alpha['left + bottom'] = 25.
                self.pext['left + bottom'] = 1000
                self.set_aij(2)
                self.alpha[:] = 1

        m = MyPoisson(d)
        m.solve(verbose=False)
        # m.preview()
        assert_allclose_by_coors(m, 'plin.npz')

    def test_2D_nonlin(self):
        d = Rectangle(0.3, 0.1, elsize_factor=0.5).gmsh.domain(order=1)

        class MyPoisson(Poisson):
            def setup(self):
                self.p[:] = 50
                # self.bcs['left + bottom'] = True
                # self.alpha['top + right'] = 8
                self.pext['top + right'] = 20
                # self.alpha['left + bottom'] = 25.
                self.pext['left + bottom'] = 1000
                self.set_aij(2)

            def alpha_update(self):
                pb = self.p.onboundary.ongauss
                self.alpha[:] = np.sqrt((self.pext - pb)**2)

        m = MyPoisson(d)
        m.solve(verbose=False)
        # m.preview()
        assert_allclose_by_coors(m, 'pnonlin.npz')


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
