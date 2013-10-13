# -*- coding: utf-8 -*-
"""
Created on Mon Jun 24 21:58:54 2013

@author: mwojc
"""

from fempy.meshes import GeoData
from fempy.meshes import GmshMesher


def rectangle(a=1., b=1., lb=(0, 0), **kwargs):
    x0, y0 = lb
    g = GeoData()
    g.addPoint([x0, y0], ID=0)
    g.addPoint([x0+a, y0], ID=1)
    g.addPoint([x0+a, y0+b], ID=2)
    g.addPoint([x0, y0+b], ID=3)

    #g.addSpline([0,1], elOnCurve=10, elDistribType="bump", elDistribVal=0.2)
    g.addSpline([0, 1], ID=0, marker='bottom')  # bottom
    g.addSpline([1, 2], ID=1, marker='right')  # right
    g.addSpline([2, 3], ID=2, marker='top')  # top
    g.addSpline([3, 0], ID=3, marker='left')  # left
    #g.addLine([0, 2], ID=4, marker=25)

    loop = [0, 1, 2, 3]

    g.addSurface(loop, ID=0, marker='domain')
  
    m = GmshMesher(geoData=g, **kwargs)
    return m
Rectangle = rectangle

def circle(r=1., center=(0, 0), **kwargs):
    x0, y0 = center
    g = GeoData()
    g.addPoint([x0, y0], ID=0)
    g.addPoint([x0+r, y0], ID=1)
    g.addPoint([x0, y0+r], ID=2)
    g.addPoint([x0-r, y0], ID=3)
    g.addPoint([x0, y0-r], ID=4)

    #g.addSpline([0,1], elOnCurve=10, elDistribType="bump", elDistribVal=0.2)
    g.addCircle([1, 0, 2], ID=0, marker=21)  # 1 quarter
    g.addCircle([2, 0, 3], ID=1, marker=22)  # 2 quarter
    g.addCircle([3, 0, 4], ID=2, marker=23)  # 3 quarter
    g.addCircle([4, 0, 1], ID=3, marker=24)  # 4 quarter

    loop = [0, 1, 2, 3]

    g.addSurface(loop, ID=0, marker=31)

    m = GmshMesher(geoData=g, **kwargs)
    return m
Circle = circle

if __name__ == '__main__':
    from fempy.view import FempyView
    m = rectangle(elSizeFactor=0.05, elType=2, dofsPerNode=2)
    view = FempyView(m.coors, m.conec)
