# -*- coding: utf-8 -*-

from pycalfem.pycalfem_GeoData import GeoData
from pycalfem.pycalfem_mesh import GmshMesher

from rve2D import rve2D
from shapes import rectangle, circle, Rectangle, Circle

if __name__ == '__main__':
    rve2D(elSizeFactor=0.05)
    rectangle()
    circle()
