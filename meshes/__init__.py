# -*- coding: utf-8 -*-

from fempy.pycalfem.pycalfem_GeoData import GeoData
from fempy.pycalfem.pycalfem_mesh import GmshMesher

from rve2D import rve2D
from shapes import rectangle, circle, Rectangle, Circle

if __name__ == '__main__':
    rve2D()
    rectangle()
    circle()
