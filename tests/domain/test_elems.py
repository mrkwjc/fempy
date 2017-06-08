# -*- coding: utf-8 -*-
"""
Created on Sat Nov 22 22:47:46 2014

@author: mwojc
"""

# import numpy as np
import fempy.domain.elems as elems


class TestElements(object):
    def test_attributes(self):
        for k, v in elems.__dict__.iteritems():
            if isinstance(v, type) and issubclass(v, elems.Element) and \
                    v is not elems.Element:
                e = v()
                e.ncoors
                e.gcoors
                e.gweights
                e.shp
                e.shpd
                e.shpd2
                e.gshp
                e.gshpd
                e.gshpd2
                e.ngauss
                e.nnode
                e.ndime

                e.faces
                e.btype
                e.bncoors
                e.bgcoors
                e.bgshp
                e.bgshpd
                e.bgshpd2
                e.nfaces

    def test_line21(self):
        pass


if __name__ == '__main__':
    import pytest
    pytest.main([str(__file__), '-v'])  # Run tests from current file
