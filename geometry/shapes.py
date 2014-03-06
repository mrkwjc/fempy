# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 07:14:03 2014

@author: mwojc
"""
import numpy as np
import geometry as g


def _group_prefix(group):
    if group == '':
        prefix = ''
        group = 'domain'
    else:
        prefix = str(group) + '_'
        group = group
    return group, prefix


def Rectangle(a=1., b=1., lb=None, group='', **kwargs):
    if lb is None:
        lb = -a/2., -b/2.
    group, prefix = _group_prefix(group)
    x0, y0 = lb
    A = g.Point([x0, y0])
    B = g.Point([x0+a, y0])
    C = g.Point([x0+a, y0+b])
    D = g.Point([x0, y0+b])

    AB = g.Line(A, B, [prefix + 'bottom', prefix + 'boundary'])
    BC = g.Line(B, C, [prefix + 'right', prefix + 'boundary'])
    CD = g.Line(C, D, [prefix + 'top', prefix + 'boundary'])
    DA = g.Line(D, A, [prefix + 'left', prefix + 'boundary'])

    ABCD = g.PlaneSurface([AB, BC, CD, DA], group, **kwargs)
    if 'elsize' not in kwargs:
        ABCD.elsize = min([a, b])/8.
    return ABCD


def Rectangles(a=[1., 0.5], b=[1., 0.5], lb=None, hole=False, **kwargs):
    assert len(a) == len(b)     # a and b have to be of the same length
    assert a == sorted(a, reverse=True)  # a have to be in descending order
    assert b == sorted(b, reverse=True)  # b have to be in descending order
    rectangles = [Rectangle(a[0], b[0], group='D0', **kwargs)]
    for i in range(1, len(a)):
        rec = Rectangle(a[i], b[i], group='D'+str(i), **kwargs)
        rectangles[-1].add_hole(rec)
        rectangles.append(rec)
    if hole is True:
        rectangles = rectangles[:-1]
    G = g.Geometry(rectangles)
    if lb is not None:
        vec = (lb[0]+a[0]/2., lb[1]+b[0]/2.)
        G.move(vec)

    if len(rectangles) == 1:
        return rectangles[0]  # if single circle with hole
    else:
        return G


def Circle(r=1., center=(0, 0), group='', **kwargs):
    xc, yc = center
    group, prefix = _group_prefix(group)  # default group is 'domain'
    O = g.Point(center)
    A = g.Point((xc+r, yc))
    B = g.Point((xc, yc+r))
    C = g.Point((xc-r, yc))
    D = g.Point((xc, yc-r))
    AOB = g.CircularArc(A, O, B, [prefix+'q1', prefix+'boundary'])
    BOC = g.CircularArc(B, O, C, [prefix+'q2', prefix+'boundary'])
    COD = g.CircularArc(C, O, D, [prefix+'q3', prefix+'boundary'])
    DOA = g.CircularArc(D, O, A, [prefix+'q4', prefix+'boundary'])
    if 'elsize' not in kwargs:
        kwargs['elsize'] = r/5.
    AOA = g.PlaneSurface([AOB, BOC, COD, DOA], group, **kwargs)
    return AOA


def Circles(r=[1.0, 0.5], center=(0, 0), hole=False, **kwargs):
    assert r == sorted(r, reverse=True)  # r have to be in descending order
    circles = [Circle(r[0], center=center, group='D0', **kwargs)]
    for i in range(1, len(r)):
        circ = Circle(r[i], center=center, group='D'+str(i), **kwargs)
        circles[-1].add_hole(circ)
        circles.append(circ)
    if hole is True:
        circles = circles[:-1]

    if len(circles) == 1:
        return circles[0]  # if single circle with hole
    else:
        return g.Geometry(circles)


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
    vertices = spline.poly(res=res)
    while not LinearRing(vertices).is_simple:
        spline = g.Spline(hull(), groups='boundary')
        vertices = spline.poly(res=res)
    if 'elsize' not in kwargs:
        radii = np.linalg.norm((vertices - vertices.mean(axis=0)), axis=1)
        elsize = radii.mean()/3.
        kwargs['elsize'] = elsize
    surface = g.PlaneSurface([spline], groups='domain', **kwargs)
    surface.gmsh.options.Mesh.CharacteristicLengthFromCurvature = clcurve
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

    c0 = g.CircularArc(p6, p11, p6x, 'outer_boundary, fixed, upper-left')
    c0x = g.CircularArc(p6x, p11, p7, 'outer_boundary, fixed, upper-left')
    c1 = g.CircularArc(p0, p8, p0x, 'outer_boundary, fixed, lower-left')
    c1x = g.CircularArc(p0x, p8, p1, 'outer_boundary, fixed, lower-left')
    c2 = g.CircularArc(p2, p9, p2x, 'outer_boundary, fixed, lower-right')
    c2x = g.CircularArc(p2x, p9, p3, 'outer_boundary, fixed, lower-right')
    c3 = g.CircularArc(p4, p10, p4x, 'outer_boundary, fixed, upper-right')
    c3x = g.CircularArc(p4x, p10, p5, 'outer_boundary, fixed, upper-right')
    c4 = g.Line(p5, p6, 'outer_boundary, flow, top', elsize=h/3.)
    c5 = g.Line(p7, p0, 'outer_boundary, flow, left', elsize=h/3.)
    c6 = g.Line(p1, p2, 'outer_boundary, flow, bottom', elsize=h/3.)
    c7 = g.Line(p3, p4, 'outer_boundary, flow, right', elsize=h/3.)

    srf = g.PlaneSurface([c0, c0x, c5, c1, c1x, c6, c2, c2x, c7, c3, c3x, c4],
                         'domain')

    hole = Circle(ri, group='inner')
    srf.add_hole(hole)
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
    fr = FlowRVE()
    fr.gmsh.preview()
#    R = Rectangle(3., 3.)
#    C = Circles([0.3, 0.25])
#    RC = R-C
#    (RC+C).gmsh.preview()
    #RH = RandomHull()
    #RH.gmsh.preview()
#    R = Rectangles([1, 0.5], [1, 0.5], lb=(-3,-3), hole=True)
#    R.gmsh.preview()
#    C = Circles([1, 0.5, 0.25], hole=False)
#    C.gmsh.preview()
    #pass
