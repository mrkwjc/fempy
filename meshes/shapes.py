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
    g.addSpline([0, 1], ID=0, marker='boundary, bottom')  # bottom
    g.addSpline([1, 2], ID=1, marker='boundary, right')  # right
    g.addSpline([2, 3], ID=2, marker='boundary, top')  # top
    g.addSpline([3, 0], ID=3, marker='boundary, left')  # left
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
    g.addCircle([1, 0, 2], ID=0, marker='boundary, quarter1')  # 1 quarter
    g.addCircle([2, 0, 3], ID=1, marker='boundary, quarter2')  # 2 quarter
    g.addCircle([3, 0, 4], ID=2, marker='boundary, quarter3')  # 3 quarter
    g.addCircle([4, 0, 1], ID=3, marker='boundary, quarter4')  # 4 quarter

    loop = [0, 1, 2, 3]

    g.addSurface(loop, ID=0, marker='domain')

    m = GmshMesher(geoData=g, **kwargs)
    return m
Circle = circle


def circles(r=[1.0, 0.5], center=(0, 0), hole=False, **kwargs):
    pc = 0
    lc = 0
    sc = 0
    x0, y0 = center
    radii = r
    eloop = None
    iloop = None
    g = GeoData()
    for i, r in enumerate(radii):
        g.addPoint([x0, y0],   ID=pc+1)
        g.addPoint([x0+r, y0], ID=pc+2)
        g.addPoint([x0, y0+r], ID=pc+3)
        g.addPoint([x0-r, y0], ID=pc+4)
        g.addPoint([x0, y0-r], ID=pc+5)

        g.addCircle([pc+2, pc+1, pc+3], ID=lc+1, marker='B%s' % (i,))
        g.addCircle([pc+3, pc+1, pc+4], ID=lc+2, marker='B%s' % (i,))
        g.addCircle([pc+4, pc+1, pc+5], ID=lc+3, marker='B%s' % (i,))
        g.addCircle([pc+5, pc+1, pc+2], ID=lc+4, marker='B%s' % (i,))

        if eloop is None and iloop is None:
            eloop = [lc+1, lc+2, lc+3, lc+4]
        elif eloop is not None and iloop is None:
            iloop = [lc+1, lc+2, lc+3, lc+4]
            g.addSurface(eloop, holes=[iloop], ID=sc+1,
                         marker='domain, D%s' % (i-1,))
            sc += 1
            eloop = iloop
            iloop = None
        pc += 5
        lc += 4
    if not hole:
        g.addSurface(eloop, ID=sc+1, marker='domain, D%s' % (i,))

    m = GmshMesher(geoData=g, **kwargs)
    return m


def ellipse(r=(1., 0.5), center=(0, 0), **kwargs):
    x0, y0 = center
    rx, ry = r
    g = GeoData()
    g.addPoint([x0, y0], ID=0)
    g.addPoint([x0+rx, y0], ID=1)
    g.addPoint([x0, y0+ry], ID=2)
    g.addPoint([x0-rx, y0], ID=3)
    g.addPoint([x0, y0-ry], ID=4)

    #g.addSpline([0,1], elOnCurve=10, elDistribType="bump", elDistribVal=0.2)
    g.addEllipse([1, 0, 1, 2], ID=0, marker='boundary, quarter1')
    g.addEllipse([2, 0, 2, 3], ID=1, marker='boundary, quarter2')
    g.addEllipse([3, 0, 3, 4], ID=2, marker='boundary, quarter3')
    g.addEllipse([4, 0, 4, 1], ID=3, marker='boundary, quarter4')

    loop = [0, 1, 2, 3]

    g.addSurface(loop, ID=0, marker='domain')

    m = GmshMesher(geoData=g, **kwargs)
    return m


def ellipses(r=[(1.0, 0.5), (0.5, 0.25)], center=(0, 0), hole=False, **kwargs):
    pc = 0
    lc = 0
    sc = 0
    x0, y0 = center
    radii = r
    eloop = None
    iloop = None
    g = GeoData()
    for i, r in enumerate(radii):
        rx, ry = r
        g.addPoint([x0, y0],    ID=pc+1)
        g.addPoint([x0+rx, y0], ID=pc+2)
        g.addPoint([x0, y0+ry], ID=pc+3)
        g.addPoint([x0-rx, y0], ID=pc+4)
        g.addPoint([x0, y0-ry], ID=pc+5)

        g.addEllipse([pc+2, pc+1, pc+2, pc+3], ID=lc+1, marker='B%s' % (i,))
        g.addEllipse([pc+3, pc+1, pc+3, pc+4], ID=lc+2, marker='B%s' % (i,))
        g.addEllipse([pc+4, pc+1, pc+4, pc+5], ID=lc+3, marker='B%s' % (i,))
        g.addEllipse([pc+5, pc+1, pc+5, pc+2], ID=lc+4, marker='B%s' % (i,))

        if eloop is None and iloop is None:
            eloop = [lc+1, lc+2, lc+3, lc+4]
        elif eloop is not None and iloop is None:
            iloop = [lc+1, lc+2, lc+3, lc+4]
            g.addSurface(eloop, holes=[iloop], ID=sc+1,
                         marker='domain, D%s' % (i-1,))
            sc += 1
            eloop = iloop
            iloop = None
        pc += 5
        lc += 4
    if not hole:
        g.addSurface(eloop, ID=sc+1, marker='domain, D%s' % (i,))

    m = GmshMesher(geoData=g, **kwargs)
    return m


def ellipses_in_rectangle(r=[(1.0, 0.5), (0.5, 0.25)], center=(0, 0),
                          hole=False, rect=None, **kwargs):
    pc = 0
    lc = 0
    sc = 0
    x0, y0 = center
    radii = r
    g = GeoData()

    # Create rectangle loop
    if rect is None:
        rect = r[0]
        a, b = rect[0]*2.2, rect[1]*2.2  # diameter + 20%
    else:
        a, b = rect
    xr, yr = x0-a/2., y0-b/2.

    g.addPoint([xr, yr],     ID=pc+1)
    g.addPoint([xr+a, yr],   ID=pc+2)
    g.addPoint([xr+a, yr+b], ID=pc+3)
    g.addPoint([xr, yr+b],   ID=pc+4)

    g.addSpline([pc+1, pc+2], ID=lc+1, marker='B0, bottom')
    g.addSpline([pc+2, pc+3], ID=lc+2, marker='B0, right')
    g.addSpline([pc+3, pc+4], ID=lc+3, marker='B0, top')
    g.addSpline([pc+4, pc+1], ID=lc+4, marker='B0, left')

    eloop = [lc+1, lc+2, lc+3, lc+4]
    pc += 4
    lc += 4
    iloop = None
    for i, r in enumerate(radii):
        rx, ry = r
        g.addPoint([x0, y0],    ID=pc+1)
        g.addPoint([x0+rx, y0], ID=pc+2)
        g.addPoint([x0, y0+ry], ID=pc+3)
        g.addPoint([x0-rx, y0], ID=pc+4)
        g.addPoint([x0, y0-ry], ID=pc+5)

        g.addEllipse([pc+2, pc+1, pc+2, pc+3], ID=lc+1, marker='B%s' % (i+1,))
        g.addEllipse([pc+3, pc+1, pc+3, pc+4], ID=lc+2, marker='B%s' % (i+1,))
        g.addEllipse([pc+4, pc+1, pc+4, pc+5], ID=lc+3, marker='B%s' % (i+1,))
        g.addEllipse([pc+5, pc+1, pc+5, pc+2], ID=lc+4, marker='B%s' % (i+1,))

        if eloop is None and iloop is None:
            eloop = [lc+1, lc+2, lc+3, lc+4]
        elif eloop is not None and iloop is None:
            iloop = [lc+1, lc+2, lc+3, lc+4]
            g.addSurface(eloop, holes=[iloop], ID=sc+1,
                         marker='domain, D%s' % (i,))
            sc += 1
            eloop = iloop
            iloop = None
        pc += 5
        lc += 4
    if not hole:
        g.addSurface(eloop, ID=sc+1, marker='domain, D%s' % (i+1,))

    m = GmshMesher(geoData=g, **kwargs)
    return m


if __name__ == '__main__':
    from fempy.view import FempyView
    #m = rectangle(elSizeFactor=0.05, elType=2, dofsPerNode=2)
    #m = circle(elSizeFactor=0.05, elType=2, dofsPerNode=2)
    m = circles(elSizeFactor=0.05, elType=2)
    #m = ellipse((0.7, 0.02), elSizeFactor=0.01, elType=2)
    #m = ellipses([(1., 0.1), (0.7, 0.02)], elSizeFactor=0.02, elType=2)
    #m = ellipses_in_rectangle([(1., 0.1), (0.7, 0.02)], hole=True,
    #                          elSizeFactor=0.02, elType=2)
    view = FempyView(m.coors, m.conec)
