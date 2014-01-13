# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np


class Primitive(object):
    def __repr__(self):
        return '%s: %s' % (self.__class__.__name__, self.groups)


class Point(Primitive):
    def __init__(self, coors, groups=[], elsize=1., tol=1e-7, **kwargs):
        self.__coors = np.array(coors, dtype='float')
        self.groups = groups
        self.elsize = elsize
        self.tol = tol
        self.__dict__.update(kwargs)

    def __eq__(self, other):
        tol = min(self.tol, other.tol)
        return (abs(self.coors - other.coors) < tol).all()

    def __ne__(self, other):
        return not self.__eq__(other)

    @property
    def coors(self):
        return self.__coors

    def distance(self, other):
        return np.linalg.norm(self.coors-other.coors)

    def merge(self, other):
        self.tol = min(self.tol, other.tol)
        self.elsize = min(self.elsize, other.elsize)
        for g in other.groups:
            if g not in self.groups:
                self.groups.append(g)


class Curve(Primitive):
    def __eq__(self, other):
        c1 = self.__class__.__name__ == other.__class__.__name__
        c2 = self.points == other.points
        return c1 and c2

    def __ne__(self, other):
        return not self.__eq__(other)

    def is_reversed(self, other):
        c1 = self.__class__.__name__ == other.__class__.__name__
        c2 = self.points == other.points[::-1]
        return c1 and c2

    def merge(self, other):
        for g in other.groups:
            if g not in self.groups:
                self.groups.append(g)


class Line(Curve):
    def __init__(self, start, end, groups=[], **kwargs):
        assert start != end
        self.__start = start
        self.__end = end
        self.groups = groups
        self.__dict__.update(kwargs)

    @property
    def start(self):
        return self.__start

    @property
    def end(self):
        return self.__end

    @property
    def points(self):
        return [self.start, self.end]

    @property
    def length(self):
        return np.linalg.norm(self.start.coors-self.end.coors)


class CircularArc(Curve):
    def __init__(self, start, center, end, groups=[], **kwargs):
        assert start != center
        assert start != end
        assert center != end
        radius1 = center.distance(start)
        radius2 = center.distance(end)
        chord = start.distance(end)
        tol = min(start.tol, center.tol, end.tol)
        assert abs(radius1 - radius2) <= tol  # cocircular?
        assert radius1 - chord/2. >= tol  # half circle?
        self.__start = start
        self.__center = center
        self.__end = end
        self.groups = groups
        self.__dict__.update(kwargs)

    @property
    def start(self):
        return self.__start

    @property
    def center(self):
        return self.__center

    @property
    def end(self):
        return self.__end

    @property
    def points(self):
        return [self.start, self.center, self.end]  #TODO - tuple

    @property
    def radius(self):
        return self.center.distance(self.start)

    @property
    def chord(self):
        return self.start.distance(self.end)

    @property
    def angle(self):
        return 2 * np.arccos((self.chord/2)/self.radius) # TODO

    @property
    def length(self):
        return self.angle*self.radius
        

class Surface(Primitive):
    pass


class PlaneSurface(Surface):
    def __init__(self, curves, holes=[], groups=[], ort='+xy', **kwargs):
        curves, corient = self.__analyze_curves(curves, ort)
        self.__curves = curves
        self.__corient = corient
        if holes:        
            hlist = [self.__analyze_curves(h, ort) for h in holes]
            holes, horient = zip(*hlist)
        else:
            horient = []
        self.__holes = holes
        self.__horient = horient
        self.__ort = ort        
        self.groups = groups
        self.__dict__.update(kwargs)
    
    @property
    def curves(self):
        return self.__curves

    @property
    def corient(self):
        return self.__corient

    @property
    def holes(self):
        return self.__holes

    @property
    def horient(self):
        return self.__horient
        
    @property
    def ort(self):
        return self.__ort

    def __analyze_curves(self, curves, ort):
        # Remove possible repeating lines
        ccurves = []
        for ci in curves:
            remove = False
            for cj in ccurves:
                if ci == cj or ci.is_reversed(cj):
                    remove = True
                    break
            if not remove:
                ccurves += [ci]
        # ccurves = list(set(curves))  # Does not handle is_reversed
        assert len(ccurves) >= 2  # less then two unique lines?

        # Remove not connected lines
        starts = [c.start for c in ccurves]
        ends = [c.end for c in ccurves]
        stends = starts + ends
        nc = len(ccurves)
        rccurves = []
        for i, s, e in zip(range(nc), starts, ends):
            ci = ccurves[i]
            ns = stends.count(s)
            ne = stends.count(e)
            if ns == 1 or ne == 1:
                print "Ignoring line: %s" % ci
            else:
                rccurves.append(ci)
        assert len(rccurves) >= 2  # less then two unique connected lines?

        # Check over-connected lines
        starts = [c.start for c in rccurves]
        ends = [c.end for c in rccurves]
        stends = starts + ends
        nc = len(rccurves)
        for i, s, e in zip(range(len(ends)), starts, ends):
            ci = ccurves[i]
            ns = stends.count(s)
            ne = stends.count(e)
            if ns > 2 or ne > 2:
                raise ValueError("Over-connected line: %s" % ci)

        # Now we have proper list of curves: rccurves to sort
        # First deal with orientations - assume first line points correctly
        orient = [1]*nc
        ostarts = starts[:]
        oends = ends[:]
        for i, s, e in zip(range(1, nc), starts[1:], ends[1:]):
            if s not in oends or e not in ostarts:
                ostarts[i] = e
                oends[i] = s
                orient[i] = -1

        # Now rearrange curves
        fcurves = [rccurves[0]]
        forient = [orient[0]]
        idx = 0
        for i in range(nc-1):
            idx = ostarts.index(oends[idx])
            fcurves += [rccurves[idx]]
            forient += [orient[idx]]
        print fcurves

        # And finally check if the curves loop is counterclockwise
        if ort in ['+xy', '-xy']:
            idx = [0, 1]
            sign = ort[0]
        elif ort in ['+xz', '-xz']:
            idx = [0, 2]
            sign = ort[0]
        elif ort == ['+yz', '-yz']:
            idx = [1, 2]
            sign = ort[0]
        else:
            print "Wrong plane for setting orientation, assuming +xy"
            idx = [0, 1]
            sign = '+'

        segments = []
        for o, ci in zip(forient, fcurves):
            seg = (tuple(ci.start.coors[idx]), tuple(ci.end.coors[idx]))
            if o == -1:
                seg = seg[::-1]
            segments += [seg]
        area = sum(x0*y1 - x1*y0 for ((x0, y0), (x1, y1)) in segments)
        if area < 0:  # is clockwise
            if sign == '+':  # should be counter-clockwise
                forient = [-o for o in forient]
        elif area > 0:   # is counter-clockwise
                if sign == '-':  # should be clockwise
                    forient = [-o for o in forient]
        else:  # TODO - what here?
            print 'Orientation cannot be specified, left "as is": %s' % fcurves

        # TODO - what about colinear,  covering lines?

        return fcurves, forient



#class Volume(Primitive):
#    def __init__(self, surfaces, holes=[[]], groups=[], **kwargs):
#        self.groups = groups
#        self.surfaces = surfaces
#        self.holes = holes
#        self.surfaces_all = surfaces + sum(holes, [])
#        self.__dict__.update(kwargs)


class Geometry(object):
    def __init__(self, tol=1e-7):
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
        self.tol = tol

    def add_point(self, point):
        """
        Adds point to the geometry.

        If the point already exists, ie. there is a point with the same
        coordinates (within given tolerance), then new point is not created,
        but merged to existing one (only groups are merged
        and tolerance is set to the lower value).

        Returns label of the added (merged) point
        """
        # Check if point exists        
        for l, p in self.points.iteritems():
            if point == p:
                print "Using existing point: %s" % p
                p.merge(point)
                return l
        # Create new point
        label = self.pcounter
        point.label = label
        point.tol = self.tol  # setting geometry tolerance
        self.points[label] = point
        self.pcounter += 1
        return label

    def add_curve(self, curve):
        """
        Adds curve to the geometry.

        If the curve already exists, ie. there is a curve defined by the same
        points (both in direct or reverse order), then the new curve is not
        created, but merged to existing one (only groups are merged).

        Returns label of the added (merged) curve. If curve existed and points
        were in reversed order returned label will be negative.
        """
        # First add curve points
        for i in range(len(curve.points)):
            point = curve.points[i]
            l = self.add_point(point)
            curve.points[i] = self.points[l]  # will replace point in curve
                                              # if it already exists
        for l, c in self.curves.iteritems():
            if curve == c or curve.is_reversed(c):
                if curve.is_reversed(c):
                    l = -l
                print "Using existing curve: %s" % c
                c.merge(curve)
                return l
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
                % (p.label, p.coors.tolist().__str__()[1:-1], p.elsize)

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


####################### Tests
import pytest


class TestPrimitivies:
    # Points
    A = Point([0, 0, 0], elsize=0.2, groups=['A', 'corners'])
    B = Point([1, 0, 0], elsize=0.1, groups=['B', 'corners'])
    C = Point([0, 1, 0], elsize=0.1, groups=['C', 'corners'])
    D = Point([0, -1e-8, 0], elsize=0.5, groups=['D', 'corners'])
    E = Point([2, 0, 0], elsize=0.5, groups=['E'])
    F = Point([1+np.sqrt(2), 0, 0], elsize=0.5, groups=['F'])

#    C
#    o
#    |\
#    | \
#    |  \
#    |   \
#    |    \
#    |     \
#    o______o______o___o
#    A,D    B      E   F

    # Lines
    AB = Line(A, B, groups=['AB', 'boundary'])
    BC = Line(B, C, groups=['BC', 'boundary'])
    CA = Line(C, A, groups=['CA', 'boundary'])

    BD = Line(B, D, groups=['BD', 'boundary'])
    DC = Line(D, C, groups=['DC', 'boundary'])
    CD = Line(C, D, groups=['CD', 'boundary'])
    AC = Line(A, C, groups=['AC', 'boundary'])
    CB = Line(C, B, groups=['CB', 'boundary'])
    AE = Line(A, E, groups=['AE', 'boundary'])
    BE = Line(B, E, groups=['BE', 'boundary'])
    CE = Line(C, E, groups=['CE', 'boundary'])
    CF = Line(C, F, groups=['CF', 'boundary'])

    # Circular Arcs
    BAC = CircularArc(B, A, C, groups=['BAC'])
    BDC = CircularArc(B, D, C, groups=['BDC'])
    CAB = CircularArc(C, A, B, groups=['CAB'])
    CDB = CircularArc(C, D, B, groups=['CDB'])
    FBC = CircularArc(F, B, C, groups=['FBC'])
    
    # Plane surfaces
    ABC = PlaneSurface([AB, BC, CA], groups=['domain'])


class TestPoint(TestPrimitivies):
    def test_eq_ne(self):
        assert self.A == self.D
        assert not (self.A != self.D)
        assert self.A != self.B

    def test_merge(self):
        self.A.merge(self.B)
        assert self.A.elsize == 0.1
        assert self.A.groups == ['A', 'corners', 'B']


class TestLine(TestPrimitivies):
    def test_degenerated_line(self):
        with pytest.raises(AssertionError):
            Line(self.D, self.A)
        with pytest.raises(AssertionError):
            Line(self.A, self.D)

    def test_eq_ne(self):
        assert self.DC == self.AC
        assert self.DC != self.AB

    def test_is_reversed(self):
        assert self.DC.is_reversed(self.CD)
        assert self.DC.is_reversed(self.CA)

    def test_length(self):
        np.testing.assert_almost_equal(self.BC.length, np.sqrt(2))

    def test_merge(self):
        self.DC.merge(self.AC)
        self.DC.groups = ['DC', 'boundary', 'AC']


class TestCircularArc(TestPrimitivies):
    def test_degenerated_arc(self):
        with pytest.raises(AssertionError):
            CircularArc(self.D, self.B, self.E)  # 180 degree
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.C, self.B)  # not co-circular
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.D, self.B)  # start == center
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.B, self.D)  # start == end
        with pytest.raises(AssertionError):
            CircularArc(self.B, self.A, self.D)  # center == end

    def test_eq_ne(self):
        assert self.BAC == self.BDC
        assert self.BAC != self.FBC

    def test_is_reversed(self):
        assert self.BAC.is_reversed(self.CDB)

    def test_radius(self):
        assert round(self.BAC.radius - 1., 7) == 0
        assert round(self.FBC.radius - np.sqrt(2), 7) == 0

    def test_angle(self):
        assert round(self.BAC.angle - np.pi/2., 7) == 0

    def test_chord(self):
        assert round(self.BAC.chord - np.sqrt(2), 7) == 0

    def test_length(self):
        assert round(self.BAC.length - 1*np.pi/2., 7) == 0


class TestPlaneSurface(TestPrimitivies):
#    def test_degenerated_arc(self):
#        with pytest.raises(AssertionError):
#            CircularArc(self.D, self.B, self.E)  # 180 degree

    def test_ideal_definition(self):
        ABC = PlaneSurface([self.AB, self.BC, self.CA])
        assert ABC.curves == [self.AB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1]

    def test_repeating_lines(self):
        ABC = PlaneSurface([self.AB, self.BC, self.CA, self.CD, self.CA])
        assert ABC.curves == [self.AB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1]

    def test_not_connected_lines(self):
        ABC = PlaneSurface([self.AB, self.BC, self.CA, self.BE])
        assert ABC.curves == [self.AB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1]

    def test_overconnected_lines(self):
        with pytest.raises(ValueError):        
            PlaneSurface([self.AB, self.BC, self.CA, self.BE, self.CE])

    def test_reorient_line(self):
        ABC = PlaneSurface([self.AB, self.CB, self.CA])
        assert ABC.curves == [self.AB, self.CB, self.CA]
        assert ABC.corient == [1, -1, 1]
    
    def test_reorganize_lines(self):
        ABC = PlaneSurface([self.AB, self.CE, self.BE, self.AC])
        assert ABC.curves == [self.AB, self.BE, self.CE, self.AC]
        assert ABC.corient == [1, 1, -1, -1]

#    def test_mixed_lines(self):
#        AB = Line(self.A, self.B, ['AB'])
#        EB = Line(self.E, self.B, ['EB'])
#        CE = Line(self.C, self.E, ['CE'])
#        CA = Line(self.C, self.A, ['CA'])
#        ABC = PlaneSurface([AB, CB, CA])
#        assert ABC.curves == [AB, CB, CA]
#        assert ABC.corient == [1, -1, 1]


if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file

#    A = Point([0, 0, 0], elsize=0.1, groups=['A', 'corners'])
#    B = Point([1, 0, 0], elsize=0.2, groups=['B', 'corners'])
#    C = Point([0, 1, 0], elsize=0.5, groups=['C', 'corners'])
#
#    AB = Line(A, B, groups=['AB', 'boundary'])
#    BC = Line(B, C, groups=['BC', 'boundary'])
#    CA = Line(C, A, groups=['CA', 'boundary'])
#
#
#    ABC = PlaneSurface([AB, BC, CA], groups=['ABC'])
#    g = Geometry()
#    g.add_surface(ABC)
#    g.dump_gmsh_geo_file('trial.geo')
