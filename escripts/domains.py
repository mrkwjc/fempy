# -*- coding: utf-8 -*-
import esys.pycad as pycad
import numpy as np


def Rectangle(a=1., b=1., lb=(0, 0), **kwargs):
    if 'element_size' not in kwargs:
        kwargs['element_size'] = np.sqrt(a*b)/5.

    x0, y0 = lb
    p0 = pycad.Point(x0, y0, 0.)
    p1 = pycad.Point(x0+a, y0, 0.)
    p2 = pycad.Point(x0+a, y0+b, 0.)
    p3 = pycad.Point(x0, y0+a, 0.)
    l01 = pycad.Line(p0, p1)
    l12 = pycad.Line(p1, p2)
    l23 = pycad.Line(p2, p3)
    l30 = pycad.Line(p3, p0)
    c = pycad.CurveLoop(l01, l12, l23, l30)
    s = pycad.PlaneSurface(c)

    d = pycad.gmsh.Design(dim=2, element_size=0.05)
    d.setScriptFileName("quad.geo")
    d.setMeshFileName("quad.msh")
    d.addItems(s)

    pl1 = pycad.PropertySet("bottom", l01)
    pl2 = pycad.PropertySet("right", l12)
    pl3 = pycad.PropertySet("top", l23)
    pl4 = pycad.PropertySet("left", l30)
    d.addItems(pl1, pl2, pl3, pl4)

    return d
    #dom=MakeDomain(d)
    #dom.write("quad.fly")


def Cylinder(r, h, **kwargs):
    '''
    Creates cylinder design
    '''
    if 'element_size' not in kwargs: kwargs['element_size'] = r/5.
    # Bottom
    p0b = pycad.Point(0., 0., 0.)
    p1b = pycad.Point(r, 0., 0.)
    p2b = pycad.Point(0., r, 0.)
    p3b = pycad.Point(-r, 0., 0.)
    p4b = pycad.Point(0., -r, 0.)
    a1b = pycad.Arc(p0b, p1b, p2b)
    a2b = pycad.Arc(p0b, p2b, p3b)
    a3b = pycad.Arc(p0b, p3b, p4b)
    a4b = pycad.Arc(p0b, p4b, p1b)
    c1b = pycad.CurveLoop([a1b, a2b, a3b, a4b])
    bottom = pycad.PlaneSurface(-c1b)

    # Top
    p0t = pycad.Point(0., 0., h)
    p1t = pycad.Point(r, 0., h)
    p2t = pycad.Point(0., r, h)
    p3t = pycad.Point(-r, 0., h)
    p4t = pycad.Point(0., -r, h)
    a1t = pycad.Arc(p0t, p1t, p2t)
    a2t = pycad.Arc(p0t, p2t, p3t)
    a3t = pycad.Arc(p0t, p3t, p4t)
    a4t = pycad.Arc(p0t, p4t, p1t)
    c1t = pycad.CurveLoop([a1t, a2t, a3t, a4t])
    top = pycad.PlaneSurface(c1t)

    # Sides
    l1 = pycad.Line(p1b, p1t)
    l2 = pycad.Line(p2b, p2t)
    l3 = pycad.Line(p3b, p3t)
    l4 = pycad.Line(p4b, p4t)
    curve1 = pycad.CurveLoop([a1b, l2, -a1t, -l1])
    curve2 = pycad.CurveLoop([a2b, l3, -a2t, -l2])
    curve3 = pycad.CurveLoop([a3b, l4, -a3t, -l3])
    curve4 = pycad.CurveLoop([a4b, l1, -a4t, -l4])
    side1 = pycad.RuledSurface(curve1)
    side2 = pycad.RuledSurface(curve2)
    side3 = pycad.RuledSurface(curve3)
    side4 = pycad.RuledSurface(curve4)
        
    # Volume
    sloop = pycad.SurfaceLoop([bottom, top, side1, side2, side3, side4])
    volume = pycad.Volume(sloop)

    # Design
    d = pycad.gmsh.Design(dim=3, **kwargs)
    d.addItems(volume)
    d.addItems(pycad.PropertySet("bottom", bottom))
    d.addItems(pycad.PropertySet("top",    top))
    d.addItems(pycad.PropertySet("side",   side1, side2, side3, side4))

    return d

