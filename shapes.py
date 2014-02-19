# -*- coding: utf-8 -*-
"""
Created on Wed Feb 19 07:14:03 2014

@author: mwojc
"""
# import numpy as np
import geometry as g


def Rectangle(a=1., b=1., lb=(0, 0), elsize_factor=1., **kwargs):
    x0, y0 = lb
    G = g.Geometry()
    A = g.Point([x0, y0])
    B = g.Point([x0+a, y0])
    C = g.Point([x0+a, y0+b])
    D = g.Point([x0, y0+b])

    AB = g.Line(A, B, 'bottom')
    BC = g.Line(B, C, 'right')
    CD = g.Line(C, D, 'top')
    DA = g.Line(D, A, 'left')

    ABCD = g.PlaneSurface([AB, BC, CD, DA], 'domain')

    G.add_entity(ABCD)
    G.elsize = min([a, b])/10.
    G.elsize_factor = elsize_factor
    return G


def Circles(r=[1.0, 0.5], center=(0, 0), hole=False, elsize_factor=1.):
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
        AOB = g.CircularArc(A, O, B, 'q1, B%i, q1_B%i' % (i, i))
        BOC = g.CircularArc(B, O, C, 'q2, B%i, q2_B%i' % (i, i))
        COD = g.CircularArc(C, O, D, 'q3, B%i, q3_B%i' % (i, i))
        DOA = g.CircularArc(D, O, A, 'q4, B%i, q4_B%i' % (i, i))
        aoa = g.PlaneSurface([AOB, BOC, COD, DOA], 'D%i' % i,
                             elsize=ri/5.)
        G.add_entity(aoa)
        if i > 0:
            AOA.add_holes([aoa])
        AOA = aoa
    if hole and AOA is not None:
        G.remove_entity(AOA)
    G.elsize_factor = elsize_factor
    return G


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
