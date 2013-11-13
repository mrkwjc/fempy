# -*- coding: utf-8 -*-
"""
Created on Mon Jun 24 21:58:54 2013

@author: mwojc
"""

import numpy as np
from fempy.meshes import GeoData
from fempy.meshes import GmshMesher


def rve2D(r=1., h=0.1, **kwargs):
    #ri = -0.585786437626905*h + 0.414213562373095*r
    h = h/2.    
    ri = np.sqrt(2)*(r+h)-r-2*h

    g = GeoData()
    g.addPoint([-r-h, -h], ID=0)
    g.addPoint([-h, -r-h], ID=1)
    g.addPoint([h, -r-h], ID=2)
    g.addPoint([r+h, -h], ID=3)
    g.addPoint([r+h, h], ID=4)
    g.addPoint([h, r+h], ID=5)
    g.addPoint([-h, r+h], ID=6)
    g.addPoint([-r-h, h], ID=7)
    g.addPoint([-r-h, -r-h], ID=8)
    g.addPoint([r+h, -r-h], ID=9)
    g.addPoint([r+h, +r+h], ID=10)
    g.addPoint([-r-h, +r+h], ID=11)

    g.addCircle([6, 11, 7], ID=0, marker='outer, fixed, upper-left')
    g.addCircle([0, 8, 1], ID=1, marker='outer, fixed, lower-left')
    g.addCircle([2, 9, 3], ID=2, marker='outer, fixed, lower-right')
    g.addCircle([4, 10, 5], ID=3, marker='outer, fixed, upper-right')
    g.addSpline([5, 6], ID=4, marker='outer, flow, top')
    g.addSpline([7, 0], ID=5, marker='outer, flow, left')
    g.addSpline([1, 2], ID=6, marker='outer, flow, bottom')
    g.addSpline([3, 4], ID=7, marker='outer, flow, right')

    g.addPoint([0, 0], ID=12)
    g.addPoint([ri, 0], ID=13)
    g.addPoint([0, ri], ID=14)
    g.addPoint([-ri, 0], ID=15)
    g.addPoint([0, -ri], ID=16)

    g.addCircle([13, 12, 14], ID=8, marker='inner')
    g.addCircle([14, 12, 15], ID=9, marker='inner')
    g.addCircle([15, 12, 16], ID=10, marker='inner')
    g.addCircle([16, 12, 13], ID=11, marker='inner')

    outerloop = [0, 5, 1, 6, 2, 7, 3, 4]
    innerloop = [9, 10, 11, 8]

    g.addSurface(outerloop, holes=[innerloop], ID=0, marker='domain')

    m = GmshMesher(geoData=g, **kwargs)
    return m

if __name__ == '__main__':
    from fempy.view import FempyView
    m = rve2D(r=1., h=0.1, elSizeFactor=0.05, elType=2, dofsPerNode=2)
    view = FempyView(m.coors, m.conec)
