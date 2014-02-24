# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 07:14:03 2014

@author: mwojc
"""
import numpy as np
import geometry as g


def Rectangle(a=1., b=1., lb=None, **kwargs):
    if lb is None:
        lb = -a/2., -b/2.
    x0, y0 = lb
    A = g.Point([x0, y0])
    B = g.Point([x0+a, y0])
    C = g.Point([x0+a, y0+b])
    D = g.Point([x0, y0+b])

    AB = g.Line(A, B, 'bottom')
    BC = g.Line(B, C, 'right')
    CD = g.Line(C, D, 'top')
    DA = g.Line(D, A, 'left')

    ABCD = g.PlaneSurface([AB, BC, CD, DA], 'domain', **kwargs)
    if 'elsize' not in kwargs:
        ABCD.elsize = min([a, b])/10.
    return ABCD


def Circles(r=[1.0, 0.5], center=(0, 0), hole=False, **kwargs):
    # kwargs are passed to surface
    if isinstance(r, (int, float)):
        r = [r]
    xc, yc = center
    O = g.Point(center)
    AOA = None
    G = g.Geometry()
    for i, ri in enumerate(r):
        A = g.Point((xc+ri, yc))
        B = g.Point((xc, yc+ri))
        C = g.Point((xc-ri, yc))
        D = g.Point((xc, yc-ri))
        AOB = g.CircularArc(A, O, B, 'q1, B%i' % i)
        BOC = g.CircularArc(B, O, C, 'q2, B%i' % i)
        COD = g.CircularArc(C, O, D, 'q3, B%i' % i)
        DOA = g.CircularArc(D, O, A, 'q4, B%i' % i)
        if 'elsize' not in kwargs:
            kwargs['elsize'] = ri/5.
        aoa = g.PlaneSurface([AOB, BOC, COD, DOA], 'D%i' % i, **kwargs)
        G = G + aoa
        if i > 0:
            AOA.add_holes([aoa])
        AOA = aoa
    if hole and AOA is not None:
        G = G - AOA
    return G


def RandomHull(r=1., n=5, center=(0, 0), res=200, clcurve=0, **kwargs):
    from scipy.spatial import ConvexHull
    from shapely.geometry import LinearRing
    def hull():
        R = np.random.uniform(0, r, n)
        theta = np.random.uniform(0, 2*np.pi, n)
        x0, y0 = center
        x = R * np.cos(theta)
        y = R * np.sin(theta)
        coors = np.asarray([x, y]).T
        hull = ConvexHull(coors)
        hcoors = coors[hull.vertices]
        points = [g.Point(hc) for hc in hcoors]
        points = points + [points[0]]
        return points
    spline = g.Spline(hull(), groups='boundary')
    vertices = spline.vertices(resolution=res)
    while not LinearRing(vertices).is_simple:
        spline = g.Spline(hull(), groups='boundary')
        vertices = spline.vertices(resolution=res)        
    if 'elsize' not in kwargs:
        radii = np.linalg.norm((vertices - vertices.mean(axis=0)), axis=1)
        elsize = radii.mean()/5.
        kwargs['elsize'] = elsize #r/5.
    surface = g.PlaneSurface([spline], groups='domain', **kwargs)
    surface.gmsh.options.Mesh.CharacteristicLengthFromCurvature=clcurve
    return surface


def FlowRVE(r=1., h=0.1, elsize_factor=1., **kwargs):
    #ri = -0.585786437626905*h + 0.414213562373095*r
    h = h/2.
    ri = np.sqrt(2)*(r+h)-r-2*h
    mid = (h+r) - r*np.sqrt(2)/2.

    p0 = g.Point([-r-h, -h])
    p1 = g.Point([-h, -r-h])
    p2 = g.Point([h, -r-h])
    p3 = g.Point([r+h, -h])
    p4 = g.Point([r+h, h])
    p5 = g.Point([h, r+h])
    p6 = g.Point([-h, r+h])
    p7 = g.Point([-r-h, h])
    p8 = g.Point([-r-h, -r-h])
    p9 = g.Point([r+h, -r-h])
    p10 = g.Point([r+h, +r+h])
    p11 = g.Point([-r-h, +r+h])

    p6x = g.Point([-mid, mid], elsize=r/10.)
    p0x = g.Point([-mid, -mid], elsize=r/10.)
    p2x = g.Point([mid, -mid], elsize=r/10.)
    p4x = g.Point([mid, mid], elsize=r/10.)

    c0 = g.CircularArc(p6, p11, p6x, 'outer, fixed, upper-left')
    c0x = g.CircularArc(p6x, p11, p7, 'outer, fixed, upper-left')
    c1 = g.CircularArc(p0, p8, p0x, 'outer, fixed, lower-left')
    c1x = g.CircularArc(p0x, p8, p1, 'outer, fixed, lower-left')
    c2 = g.CircularArc(p2, p9, p2x, 'outer, fixed, lower-right')
    c2x = g.CircularArc(p2x, p9, p3, 'outer, fixed, lower-right')
    c3 = g.CircularArc(p4, p10, p4x, 'outer, fixed, upper-right')
    c3x = g.CircularArc(p4x, p10, p5, 'outer, fixed, upper-right')
    c4 = g.Line(p5, p6, 'outer, flow, top', elsize=h/3.)
    c5 = g.Line(p7, p0, 'outer, flow, left', elsize=h/3.)
    c6 = g.Line(p1, p2, 'outer, flow, bottom', elsize=h/3.)
    c7 = g.Line(p3, p4, 'outer, flow, right', elsize=h/3.)

    srf = g.PlaneSurface([c0, c0x, c5, c1, c1x, c6, c2, c2x, c7, c3, c3x, c4],
                         'domain')
    hole = Circles(ri)  # , elsize=ri/5. Should be possible!
    for c in hole.curves:
        c.add_to_groups(['inner'])
        c.elsize = ri/5.
    srf.add_holes(hole.surfaces)
    srf.elsize_factor = elsize_factor

    return srf


if __name__ == '__main__':
    #A = Point([0, 0, 0], elsize=0.1, groups=['A', 'corners'])
    #B = Point([1, 0, 0], elsize=0.2, groups=['B', 'corners'])
    #C = Point([0, 1, 0], elsize=0.5, groups=['C', 'corners'])
    #L = Point([-2., 0, 0], groups=['L'])
    #F = Point([1+np.sqrt(2), 0, 0], elsize=0.5, groups=['F'])
    #J = Point([0, 0, 1], groups=['J', 'corners'])  # out of plane
    #
    #AB = Line(A, B, groups=['AB', 'boundary'])
    #BC = Line(B, C, groups=['BC', 'boundary'])
    #CA = Line(C, A, groups=['CA', 'boundary'])
    #AC = Line(A, C, groups=['AC', 'boundary'])
    #AL = Line(A, L, groups=['AL'])
    #LC = Line(L, C, groups=['LC'])
    #BCJ = CircularArc(B, C, J)
    #FBC = CircularArc(F, B, C)
    #CBF = CircularArc(F, B, C)
    #ABCA = Spline([A, B, C, A], 'spline')

    #AOA = circles([1, 0.8, 0.5, 0.3, 0.2], hole=True, elsize_factor=0.5)
    #AOA.gmsh.options.Mesh.CharacteristicLengthFactor = 0.5
    #AOA.gmsh.preview()
    #Rectangle().gmsh.preview()
#    fr = FlowRVE()
#    fr.gmsh.preview()
#    R = Rectangle(3., 3.)
#    C = Circles([0.3, 0.25])
#    RC = R-C
#    (RC+C).gmsh.preview()
    RH = RandomHull()
    RH.gmsh.preview()
    #pass
