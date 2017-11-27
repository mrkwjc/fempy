# -*- coding: utf-8 -*-
import os
import pytest
import tempfile
import numpy as np
from fempy.geometry import *
from fempy.testing import testdata

tempdir = tempfile.gettempdir()


# WRITE BETTER TESTS PLEASE!
class TestGmsh:
    def test_save_read(self):
        #from fempy.geometry import Rectangle
        R = Rectangle()
        R.gmsh.save(tempdir + '/rectangle')
        GR = Gmsh((tempdir + '/rectangle.geo', tempdir + '/rectangle.msh'))
        # GR.preview()
        GR = Gmsh(tempdir + '/rectangle.geo')
        # GR.preview()
        GR = Gmsh(tempdir + '/rectangle.msh')
        # GR.preview()
        GR.domain()

    def test_geo_input(self):
        for name in os.listdir(testdata + '/gmsh'):
            n = testdata + '/gmsh/' + name
            if name.endswith('.geo'):
                gm = Gmsh(n)
                d = gm.domain()
                assert d.nelem > 0

    def test_msh_input(self):
        for name in os.listdir(testdata + '/gmsh'):
            n = testdata + '/gmsh/' + name
            if name.endswith('.geo'):
                gm = Gmsh(n)
                d1 = gm.domain()
                mn = tempdir + '/' + name[:-4] + '.msh'
                gm.save(mn)
                # re-read msh and test
                gm = Gmsh(mn)
                d2 = gm.domain()
                assert np.allclose(d1.conec, d2.conec)
            elif name.endswith('.msh'):
                gm = Gmsh(n)
                d = gm.domain()
                assert d.nelem > 0

    def test_brep_input(self):
        for name in os.listdir(testdata + '/gmsh'):
            n = testdata + '/gmsh/' + name
            if name.endswith('.brep'):
                gm = Gmsh(n)
                d = gm.domain()
                assert d.nelem > 0

    def test_iges_input(self):
        for name in os.listdir(testdata + '/gmsh'):
            n = testdata + '/gmsh/' + name
            if name.endswith('.iges'):
                gm = Gmsh(n)
                d = gm.domain()
                assert d.nelem > 0

    def test_geometry_input(self):
        R = Rectangle()
        gm = Gmsh(R)
        d = gm.domain()
        assert d.nelem > 0

    def test_multiple_physical_names(self):
        R = Rectangle(lb=(-0.5, -0.5))
        R.add_to_groups('r')
        C = Circle(r=0.25, center=(0, 0.))
        C.add_to_groups('c')
        R.add_hole(C)
        G = R + C  # now we have C in 'c, domain', R in 'r, domain'
        gm = Gmsh(G)
        d = gm.domain()
        assert np.allclose(d.vol, 1.)
        assert np.allclose(d.boundary.vol, 4.)
        assert d['r'].nelem + d['c'].nelem == d.nelem
        assert d['domain'].nelem == d.nelem


if __name__ == '__main__':
    pytest.main([str(__file__), '-v'])  # Run tests from current file
