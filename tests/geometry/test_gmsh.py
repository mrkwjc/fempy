# -*- coding: utf-8 -*-

import pytest
from fempy.geometry.gmsh import *


# WRITE TESTS PLEASE!
class TestGMSH:
    def test_save_read(self):
        from fempy.geometry import Rectangle
        R = Rectangle()
        R.gmsh.save('/tmp/rectangle')
        GR = Gmsh(('/tmp/rectangle.geo', '/tmp/rectangle.msh'))
        # GR.preview()
        GR = Gmsh('/tmp/rectangle.geo')
        # GR.preview()
        GR = Gmsh('/tmp/rectangle.msh')
        # GR.preview()
        GR.domain()


if __name__ == '__main__':
    pytest.main([str(__file__), '-v'])  # Run tests from current file
