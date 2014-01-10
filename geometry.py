# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np


class Primitive(object):
    label = -1
    groups = ['primitive']

    def __repr__(self):
        return '%s: %s' % (self.__class__.__name__, self.groups)


class Point(Primitive):
    def __init__(self, coors, elsize=1., groups=[], **kwargs):
        self.groups = groups
        self.coors = np.array(coors, dtype='float')
        self.__dict__.update(kwargs)


class Line(Primitive):
    def __init__(self, points, groups=[], **kwargs):
        self.groups = groups
        self.points = points
        self.__dict__.update(kwargs)


class Surface(Primitive):
    def __init__(self, curves, holes=[[]], groups=[], **kwargs):
        self.groups = groups
        self.curves = curves
        self.holes = holes
        self.curves_all = curves + sum(holes, [])
        self.__dict__.update(kwargs)


class Volume(Primitive):
    def __init__(self, surfaces, holes=[[]], groups=[], **kwargs):
        self.groups = groups
        self.surfaces = surfaces
        self.holes = holes
        self.surfaces_all = surfaces + sum(holes, [])
        self.__dict__.update(kwargs)


class Geometry(object):
    def __init__(self):
        self.pcounter = 1
        self.ccounter = 1
        self.scounter = 1
        self.vcounter = 1
        self.clcounter = 1
        self.slcounter = 1
        self.points = {}
        self.curves = {}
        self.surfaces = {}
        self.volumes = {}
        self.cloops = {}
        self.sloops = {}

    def add_point(self, point):
        if point not in self.points.itervalues():
            label = self.pcounter
            point.label = label
            self.points[label] = point
            self.pcounter += 1
            return label

    def add_curve(self, curve):
        if curve not in self.curves.itervalues():
            for point in curve.points:  # first add points
                self.add_point(point)
            label = self.ccounter
            curve.label = label
            self.curves[label] = curve
            self.ccounter += 1
            return label
    
#    def add_curve_loop(self, curve_loop):
#        if curve_loop not in self.curve_loops.itervalues():
            

    def add_surface(self, surface):
        if surface not in self.surfaces.itervalues():
            # first add curves
            for curve in surface.curves_all:
                self.add_curve(curve)
            # then add curve_loops
#            for loop in [surface.curves] + surface.holes:
#                self.add_curve_loop(loop)
                
            label = self.scounter
            surface.label = label
            self.surfaces[label] = surface
            self.scounter += 1
            return label

    def add_volume(self, volume):
        if volume not in self.volumes.itervalues():
            for surface in volume.surfaces_all:  # first add surfaces
                self.add_surface(surface)
            label = self.vcounter
            volume.label = label
            self.volumes[label] = volume
            self.vcounter += 1
            return label

    def gmsh_geo(self):
        def point_string(p):
            return 'Point(%i) = {%s, %s};\n' \
                % (p.label, p.coors.__str__()[1:-1], p.elsize)

        def line_string(l):
            return 'Line(%i) = {%i, %i}' \
                % (l.label, l.points[0].label, l.points[1].label)
        
#        def surface_string(s):
#            return 'Plane Surface(%i) = {%i}


if __name__ == '__main__':
    A = Point([0, 0, 0], elsize=0.1, groups=['A', 'corners'])
    B = Point([1, 0, 0], elsize=0.2, groups=['B', 'corners'])
    C = Point([0, 1, 0], elsize=0.5, groups=['C', 'corners'])
    
    AB = Line([A, B], groups=['AB', 'boundary'])
    BC = Line([B, C], groups=['BC', 'boundary'])
    CA = Line([C, A], groups=['CA', 'boundary'])

    ABC = Surface([AB, BC, CA], groups=['ABC'])
    g = Geometry()
    g.add_surface(ABC)
