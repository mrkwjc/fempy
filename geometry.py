# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

#import numpy as np


class Primitive(object):
    label = -1
    groups = ['primitive']

    def __repr__(self):
        return '%s: %s' % (self.__class__.__name__, self.groups)


class Point(Primitive):
    def __init__(self, coors, elsize=1., groups=[], **kwargs):
        self.coors = list(coors)  # np.array(coors, dtype='float')
        self.elsize = elsize
        self.groups = groups
        self.__dict__.update(kwargs)


class Curve(Primitive):
    orient = 1   # orientation

    def __neg__(self):
        self.orient = -1
        return self

    def __pos__(self):
        self.orient = 1
        return self


class Line(Curve):
    def __init__(self, points, groups=[], **kwargs):
        self.groups = groups
        self.points = points
        self.__dict__.update(kwargs)


class Surface(Primitive):
    orient = 1  # orintation

    def __neg__(self):
        self.orient = -1
        return self

    def __pos__(self):
        self.orient = 1
        return self


class PlaneSurface(Surface):
    def __init__(self, curves, holes=[[]], groups=[], **kwargs):
        self.groups = groups
        self.curves = curves
        self.corient = [c.orient for c in curves]
        self.holes = holes
        self.horient = [[h.orient for h in hole] for hole in holes]
        self.__dict__.update(kwargs)


#class Volume(Primitive):
#    def __init__(self, surfaces, holes=[[]], groups=[], **kwargs):
#        self.groups = groups
#        self.surfaces = surfaces
#        self.holes = holes
#        self.surfaces_all = surfaces + sum(holes, [])
#        self.__dict__.update(kwargs)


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

    def _add_curve_loop(self, curves, orientations):
        for curve in curves:  # first add curves
            self.add_curve(curve)
        loop_label = self.clcounter
        cloop = []
        for curve, ort in zip(curves, orientations):
            cloop.append(curve.label * ort)
        self.cloops[loop_label] = cloop
        self.clcounter += 1
        return loop_label

    def add_surface(self, surface):
        if surface not in self.surfaces.itervalues():
            # first generate oriented loops for surface
            surface.loops = \
                [self._add_curve_loop(surface.curves, surface.corient)]
            for hole, orient in zip(surface.holes, surface.horient):
                if hole:
                    hole_loop = self._add_curve_loop(hole, orient)
                    surface.loops.append(hole_loop)
            # then add surface itself
            label = self.scounter
            surface.label = label
            self.surfaces[label] = surface
            self.scounter += 1
            return label

#    def add_volume(self, volume):
#        if volume not in self.volumes.itervalues():
#            for surface in volume.surfaces_all:  # first add surfaces
#                self.add_surface(surface)
#            label = self.vcounter
#            volume.label = label
#            self.volumes[label] = volume
#            self.vcounter += 1
#            return label

    def dump_gmsh_geo_file(self, filename):
        def point_string(p):
            return 'Point(%i) = {%s, %s};\n' \
                % (p.label, p.coors.__str__()[1:-1], p.elsize)

        def curve_string(c):
            name = c.__class__.__name__
            if name == 'Line':
                return 'Line(%i) = {%i, %i};\n' \
                    % (c.label, c.points[0].label, c.points[1].label)
            else:
                raise ValueError('Unknown curve type')

        def curve_loop_string(cl):
            return 'Line Loop(%i) = {%s};\n' \
                % (cl, self.cloops[cl].__str__()[1:-1])

        def surface_string(s):
            return 'Plane Surface(%i) = {%s};\n' \
                % (s.label, s.loops.__str__()[1:-1])

        f = open(filename, 'w')
        for p in self.points.itervalues():
            f.write(point_string(p))
        for c in self.curves.itervalues():
            f.write(curve_string(c))
        for s in self.surfaces.itervalues():
            for cl in s.loops:
                f.write(curve_loop_string(cl))
            f.write(surface_string(s))
        f.close()


if __name__ == '__main__':
    A = Point([0, 0, 0], elsize=0.1, groups=['A', 'corners'])
    B = Point([1, 0, 0], elsize=0.2, groups=['B', 'corners'])
    C = Point([0, 1, 0], elsize=0.5, groups=['C', 'corners'])

    AB = Line([A, B], groups=['AB', 'boundary'])
    BC = Line([B, C], groups=['BC', 'boundary'])
    CA = Line([C, A], groups=['CA', 'boundary'])

    ABC = PlaneSurface([+AB, +BC, +CA], groups=['ABC'])
    g = Geometry()
    g.add_surface(ABC)
    g.dump_gmsh_geo_file('trial.geo')
