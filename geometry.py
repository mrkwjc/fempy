# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np
import networkx as nx
import itertools
from datetime import datetime

class Primitive(object):
    tol = 1e-7
    __header = 'Created by fempy (http://fempy.org) '

    def __repr__(self):
        #return '%s: %s' % (self.__class__.__name__, self.groups)
        return self.__str__()

    def eq(self, other):
        return self == other

    def ne(self, other):
        return not self.eq(other)

#    def __eq__(self, other):
#        return self.eq(other)
#
#    def __ne__(self, other):
#        return self.ne(other)
#
#    def merge_groups(self, other):
#        for g in other.groups:
#            if g not in self.groups:
#                self.groups.append(g)


class Point(Primitive):
    __counter = itertools.count(1)    

    def __init__(self, coors, groups=[], **kwargs):
        self.__dict__.update(kwargs)  # tol might be in kwargs
        coors = list(coors)
        if len(coors) == 0 or len(coors) > 3:
            raise ValueError('Wrong number of coordinates')
        if len(coors) == 1:
            coors += [0., 0.]
        if len(coors) == 2:
            coors += [0.]
        self.__coors = np.array(coors, dtype='float')
        self.groups = groups
        self.label = self.__counter.next()

    @property
    def coors(self):
        return self.__coors
    
    def __str__(self):
        label = self.label
        coors = self.coors.tolist().__str__()[1:-1]
        if not hasattr(self, 'elsize'):
            s = 'Point(%i) = {%s}' % (label, coors)
        else:
            elsize = self.elsize
            s = 'Point(%i) = {%s, %s}' % (label, coors, elsize)
        return s

    def eq(self, other):
        if type(self) == type(other):
            tol = min(self.tol, other.tol)
            return (abs(self.coors - other.coors) < tol).all()
        return False

    def distance(self, other):
        return np.linalg.norm(self.coors-other.coors)

    def geo(self):
        s = '// Created by fempy (http://fempy.org)\n'
        s += str(datetime.now()) + '\n'
        s += str(self) + ';\n'
        for i, g in enumerate(self.groups):
            s += 'Physical Point(%i) = {%i}\n' % (i+1, self.label)
        return s


class Curve(Primitive):
    __counter = itertools.count(1)
    
    def eq(self, other):
        if type(self) == type(other):
            sp = self.points
            op = other.points
            check = [p1.eq(p2) for p1, p2 in zip(sp, op)]
            if False not in check:
                return True
        return False

    def is_reversed(self, other):
        if type(self) == type(other):
            sp = self.points
            op = other.points[::-1]
            check = [p1.eq(p2) for p1, p2 in zip(sp, op)]
            if False not in check:
                return True
        return False

    def geo(self):
        s = '// ' + self._Primitive__header + str(datetime.now()) + '\n'
        for p in self.points:
            s += str(p) + ';\n'
        s += str(self) + ';\n'
        return s


class Line(Curve):
    def __init__(self, start, end, groups=[], **kwargs):
        self.__dict__.update(kwargs)  # tol might be in kwargs
        assert start.ne(end)
        self.__start = start
        self.__end = end
        self.groups = groups
        self.label = self._Curve__counter.next()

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
    def coors(self):
        np.array([self.start.coors, self.end.coors])

    @property
    def length(self):
        return np.linalg.norm(self.start.coors-self.end.coors)

    def __str__(self):
        s = 'Line(%i) = {%i, %i}' \
            % (self.label, self.start.label, self.end.label)
        return s


class CircularArc(Curve):
    def __init__(self, start, center, end, groups=[], **kwargs):
        self.__dict__.update(kwargs)  # tol might be in kwargs
        assert start.ne(center)
        assert start.ne(end)
        assert center.ne(end)
        radius1 = center.distance(start)
        radius2 = center.distance(end)
        chord = start.distance(end)
        assert abs(radius1 - radius2) <= self.tol  # cocircular?
        assert radius1 - chord/2. >= self.tol  # half circle?
        self.__start = start
        self.__center = center
        self.__end = end
        self.__plane = self.__get_plane()
        self.__midpoint = self.__get_midpoint()
        self.groups = groups
        self.label = self._Curve__counter.next()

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
    def midpoint(self):
        return self.__midpoint

    @property
    def plane(self):
        return self.__plane

    @property
    def points(self):
        return [self.start, self.center, self.end]  # TODO - tuple

    @property
    def coors(self):
        np.array([self.start.coors, self.center.coors, self.end.coors])

    @property
    def radius(self):
        return self.center.distance(self.start)

    @property
    def chord(self):
        return self.start.distance(self.end)

    @property
    def angle(self):
        return 2 * np.arcsin((self.chord/2.)/self.radius)

    @property
    def length(self):
        return self.angle*self.radius

    def __get_plane(self):
        c = self.center.coors
        sc = self.start.coors - c
        ec = self.end.coors - c
        u = sc/np.linalg.norm(sc)
        n = np.cross(sc, ec)
        n = n/np.linalg.norm(n)
        v = np.cross(n, u)
        return u, v, n

    def __get_midpoint(self):
        c = self.center.coors
        r = self.radius
        a = self.angle
        u, v = self.plane[:-1]
        mcoors = r*np.cos(a/2.)*u + r*np.sin(a/2.)*v + c
        return Point(mcoors)

    def __str__(self):
        s = 'Circle(%i) = {%i, %i, %i}' \
            % (self.label, self.start.label, self.center.label, self.end.label)
        return s


class Surface(Primitive):
    __counter = itertools.count(1)
    #__counter_line_loops = itertools.count()


class PlaneSurface(Surface):
    def __init__(self, curves, holes=[], groups=[], orientation=1, **kwargs):
        #curves, corient = self.__analyze_curves(curves, ort)
        self.__dict__.update(kwargs)  # tol might be in kwargs
        self.__graph, self.__curves, self.__corient = self.__arrange(curves)
        if not self.__coplanar_curves():
            raise ValueError("Curves are not coplanar")
        self.__holes = holes   # TODO: check if coplanar, check if inside
        self.groups = groups
        self.orientation = orientation  # see __setattr__
        # TODO: what about covering lines?
        self.label = self._Surface__counter.next()
        #self.label_line_loop  = self._Surface__counter_line_loops.next()

    @property
    def curves(self):
        return self.__curves

    @property
    def corient(self):
        return self.__corient

    @property
    def graph(self):
        return self.__graph

    @property
    def holes(self):
        return self.__holes

    @property
    def points(self):  # in current orientation order, no repetitions
        points = []
        for c, o in zip(self.curves, self.corient):
            if o == 1:
                pts = c.points
            else:
                pts = c.points[::-1]
            for p in pts:
                if p not in points:
                    points += [p]
        return points

    @property
    def coors(self):
        coors = []
        for p in self.points:
            coors.append(p.coors)
        return np.array(coors)

    @property
    def center(self):
        return self.coors.mean(axis=0)

    @property
    def polygon_points(self):  # only ends, repeated point at start and end
        points = []
        for c, o in zip(self.curves, self.corient):
            if o == 1:
                points += [c.start]
            else:
                points += [c.end]
        return points + [points[0]]

    @property
    def polygon_coors(self):
        coors = []
        for p in self.polygon_points:
            coors.append(p.coors)
        return np.array(coors)

    @property
    def polygon_center(self):
        return self.polygon_coors[:-1].mean(axis=0)

    def __arrange(self, curves):
        # Create graph
        g = nx.Graph()
        U = [c.start for c in curves]
        V = [c.end for c in curves]
        D = [{'curve': c} for c in curves]  # if curve is repeated, the last
        uvd = zip(U, V, D)
        ### HACK FOR CIRCLES AND ELLIPSES
        uvd2 = []
        for i, c in enumerate(curves):
            if hasattr(c, 'midpoint'):  # circle arc or ellipse arc or ...
                mp = c.midpoint
                uvd2 += [(c.start, mp, {'curve': c})]
                uvd2 += [(mp, c.end, {'curve': c})]
            else:
                uvd2 += [uvd[i]]
        uvd = uvd2
        ###
        g.add_edges_from(uvd)
        # Recreate graph with cycles only
        cycles = nx.cycle_basis(g)
        g = g.subgraph(sum(cycles, []))
        # Check if proper graph
        if len(cycles) == 0:
            raise ValueError('No line loops found')
        if len(cycles) > 1:
            for n, deg in g.degree().iteritems():
                if deg > 2:
                    raise ValueError("To many lines in point: %s" % n)
        # Make some efforts to get predictible order of curves
        for u, v, d in uvd:
            if u in g:
                root = u
                after_root = v
                break
        cycle = nx.cycle_basis(g, root=root)[0][::-1]  # only one cycle exists
        if cycle[-1] == after_root:
            cycle = [cycle[0]] + cycle[1:][::-1]  #
        # The above can be replaces by simple:
        #   cycle = nx.cycle_basis(g)[0][::-1]
        # but then we will get curves in random order
        # Now get list of curves and orientations
        circuit = cycle + [cycle[0]]
        curves = []
        corient = []
        for i in range(len(cycle)):
            u = circuit[i]
            v = circuit[i+1]
            c = g[u][v]['curve']
            if c not in curves:  # This 'if' is for circle hack
                curves += [c]
                if c.start == u:
                    corient += [1]
                else:
                    corient += [-1]
        return g, curves, corient

    def __coplanar_curves(self):
        # coors computed twice here
        rank = np.linalg.matrix_rank(self.coors - self.center, tol=self.tol)
        if rank == 2:
            return True
        return False

    def __get_orientation(self):
        vectors = self.polygon_coors - self.polygon_center
        lengths = np.sqrt((vectors**2).sum(1))
        slengths = lengths[0:-1] * lengths[1:]
        dots = (vectors[0:-1] * vectors[1:]).sum(1)
        cross = np.cross(vectors[0:-1], vectors[1:])
        angles = np.arccos(dots/slengths)
        signs = np.sign(cross.sum(1))  # cross.sum(1): dot product with [1,1,1]
        if (angles*signs).sum() < 0:  # is possible = 0 here?
            return -1  # clockwise
        return 1  # counter-clockwise

    def __setattr__(self, name, value):
        if name == 'orientation':
            if not hasattr(self, 'orientation'):
                current_orientation = self.__get_orientation()
            else:
                current_orientation = self.orientation

            if value not in [1, 'ccw', 'counterclockwise',
                             -1, 'cw', 'clockwise']:
                raise AttributeError('Wrong orientation name')

            curves = self.__curves
            corient = self.__corient
            c1 = value in [1, 'ccw', 'counterclockwise'] and \
                current_orientation in [-1, 'cw', 'clockwise']
            c2 = value in [-1, 'cw', 'clockwise'] and \
                current_orientation in [1, 'ccw', 'counterclockwise']
            if c1 or c2:
                    self.__curves = [curves[0]] + curves[1:][::-1]
                    self.__corient = [corient[0]] + corient[1:][::-1]
                    self.__corient = [-o for o in self.__corient]
        object.__setattr__(self, name, value)

    def __str__(self):
        s = 'Plane Surface(%i) = {%i' % (self.label, self.label)
        for h in self.holes:
            s += ', %i' % h.label
        s += '}'
        return s

    def geo(self):
        s = '// ' + self._Primitive__header + '\n'
        s += '// ' + str(datetime.now())[:-7]+ '\n'
        for p in self.points:
            s += str(p) + ';\n'
        for c in self.curves:
            s += str(c) + ';\n'
        cloop = [c.label * o for c, o in zip(self.curves, self.corient)]
        s += 'Line Loop(%i) = {%s};\n' % (self.label, str(cloop)[1:-1])
        for h in self.holes:
            hloop = [c.label * o for c, o in zip(h.curves, h.corient)]
            s += 'Line Loop(%i) = {%s};\n' % (h.label, str(hloop)[1:-1])
        s += str(self) + ';\n'
        return s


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
    G = Point([0.5, 0.5, 0], elsize=0.2, groups=['G', 'corners'])
    H = Point([0.25, 0.25, 0], elsize=0.2, groups=['H', 'corners'])    
    I = Point([0, 0, 1e-6], groups=['I', 'corners'])  # out of plane
    J = Point([0, 0, 1], groups=['J', 'corners'])  # out of plane
    K = Point([0.0001, 0.9999, 0], groups=['K', 'corners'])
    L = Point([-2., 0, 0], groups=['L'])

#               C
#              o
#              |\
#              | \
#              |  \
#              |   o G
#              | H  \
#              |  o  \
#    o_________o______o______o___o
#    L         A,D    B      E   F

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
    CJ = Line(C, J, groups=['CJ'])
    JB = Line(J, B, groups=['JB'])
    AJ = Line(A, J, groups=['AJ'])
    AH = Line(A, H, groups=['AH'])
    HB = Line(H, B, groups=['HB'])
    AK = Line(A, K, groups=['AK'])
    KB = Line(K, B, groups=['KB'])
    IH = Line(I, H, groups=['IH'])
    IC = Line(I, C, groups=['IC'])
    AL = Line(A, L, groups=['AL'])
    LC = Line(L, C, groups=['LC'])

    # Circular Arcs
    BAC = CircularArc(B, A, C, groups=['BAC'])
    BDC = CircularArc(B, D, C, groups=['BDC'])
    CAB = CircularArc(C, A, B, groups=['CAB'])
    CDB = CircularArc(C, D, B, groups=['CDB'])
    FBC = CircularArc(F, B, C, groups=['FBC'])
    BCJ = CircularArc(B, C, J, groups=['BCJ'])
    # Plane surfaces
#    ABC = PlaneSurface([AB, BC, CA], groups=['domain'])


class TestPoint(TestPrimitivies):
    def test_eq_ne(self):
        assert self.A != self.D
        assert self.A.eq(self.D)
        assert self.A.ne(self.B)
        class Pseudo:
            coors = np.array([0,0,0])
        P = Pseudo()
        assert not self.A.eq(P)


class TestLine(TestPrimitivies):
    def test_degenerated_line(self):
        with pytest.raises(AssertionError):
            Line(self.D, self.A)
        with pytest.raises(AssertionError):
            Line(self.A, self.D)

    def test_eq_ne(self):
        assert self.DC.eq(self.AC)
        assert self.DC.ne(self.AB)

    def test_is_reversed(self):
        assert self.DC.is_reversed(self.CD)
        assert self.DC.is_reversed(self.CA)

    def test_length(self):
        np.testing.assert_almost_equal(self.BC.length, np.sqrt(2))


class TestCircularArc(TestPrimitivies):
    def test_degenerated_arc(self):
        with pytest.raises(AssertionError):
            CircularArc(self.D, self.B, self.E)  # 180 degree
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.C, self.B)  # not co-circular
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.D, self.B)  # start eq center
        with pytest.raises(AssertionError):
            CircularArc(self.A, self.B, self.D)  # start eq end
        with pytest.raises(AssertionError):
            CircularArc(self.B, self.A, self.D)  # center eq end

    def test_eq_ne(self):
        assert self.BAC.eq(self.BDC)
        assert self.BAC.ne(self.FBC)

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

    def test_midpoint(self):
        target = np.array([ 0.57735027, -0.15470054,  0.57735027])
        check = abs(self.BCJ.midpoint.coors - target) < 1e-7
        assert check.all() == True


class TestPlaneSurface(TestPrimitivies):
    def test_proper_definition(self):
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

    def test_reorient_single_curve(self):
        ABC = PlaneSurface([self.AB, self.CB, self.CA])
        assert ABC.curves == [self.AB, self.CB, self.CA]
        assert ABC.corient == [1, -1, 1]

    def test_reorganize_curves(self):
        ABC = PlaneSurface([self.AB, self.CE, self.BE, self.AC])
        assert ABC.curves == [self.AB, self.BE, self.CE, self.AC]
        assert ABC.corient == [1, 1, -1, -1]

    def test_reorient_curve_loop(self):
        ABC = PlaneSurface([self.AB, self.CE, self.BE, self.AC],
                           orientation=-1)
        assert ABC.curves == [self.AB, self.AC, self.CE, self.BE]
        assert ABC.corient == [-1, 1, 1, -1]

    def test_cw_ccw_xy(self):
        ABC = PlaneSurface([self.DC, self.BD, self.BC], orientation='cw')
        assert ABC._PlaneSurface__get_orientation() == -1
        assert ABC.curves == [self.DC, self.BC, self.BD]
        assert ABC.corient == [1, -1, 1]
        ABC.orientation = 'counterclockwise'
        assert ABC.curves == [self.DC, self.BD, self.BC]
        assert ABC.corient == [-1, -1, 1]

    def test_cw_ccw_xz(self):
        ABC = PlaneSurface([self.JB, self.AB, self.AJ])
        assert ABC._PlaneSurface__get_orientation() == 1
        assert ABC.curves == [self.JB, self.AB, self.AJ]
        assert ABC.corient == [1, -1, 1]
        ABC.orientation = 'counterclockwise'
        assert ABC.curves == [self.JB, self.AB, self.AJ]
        assert ABC.corient == [1, -1, 1]

    def test_cw_ccw_yz(self):
        ABC = PlaneSurface([self.CA, self.CJ, self.AJ], orientation=-1)
        assert ABC._PlaneSurface__get_orientation() == -1
        assert ABC.curves == [self.CA, self.AJ, self.CJ]
        assert ABC.corient == [1, 1, -1]
        ABC.orientation = 'ccw'
        assert ABC.curves == [self.CA, self.CJ, self.AJ]
        assert ABC.corient == [-1, 1, -1]

    def test_cw_ccw_xyz(self):
        ABC = PlaneSurface([self.BC, self.CJ, self.JB])
        assert ABC._PlaneSurface__get_orientation() == 1
        assert ABC.curves == [self.BC, self.CJ, self.JB]
        assert ABC.corient == [1, 1, 1]
        ABC.orientation = 'cw'
        assert ABC.curves == [self.BC, self.JB, self.CJ]
        assert ABC.corient == [-1, -1, -1]

    def test_cw_ccw_negative(self):
        ABC = PlaneSurface([self.AL, self.LC, self.CA], orientation=-1)
        assert ABC._PlaneSurface__get_orientation() == -1
        ABC = PlaneSurface([self.AC, self.AL, self.LC])
        assert ABC._PlaneSurface__get_orientation() == 1

    def test_cw_ccw_concave(self):
        ABC = PlaneSurface([self.AH, self.HB, self.BC, self.CA])
        assert ABC.curves == [self.AH, self.HB, self.BC, self.CA]
        assert ABC.corient == [1, 1, 1, 1]

    def test_cw_ccw_very_concave(self):
        ABC = PlaneSurface([self.AK, self.KB, self.BC, self.CA],
                           orientation=-1)
        assert ABC.curves == [self.AK, self.CA, self.BC, self.KB]
        assert ABC.corient == [-1, -1, -1, -1]

    def test_non_coplanar(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.AH, self.HB, self.JB, self.AJ])

    def test_almost_coplanar(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.IH, self.HB, self.BC, self.IC])
        PlaneSurface([self.IH, self.HB, self.BC, self.IC], tol=1e-6)

    def test_non_coplanar_arc(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.BAC, self.CJ, self.JB])

    def test_no_curve_loops(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.BAC, self.CJ, self.AB, self.HB])

    def test_two_curves(self):
        ABC = PlaneSurface([self.BAC, self.BC])
        assert ABC.curves == [self.BAC, self.BC]
        assert ABC.corient == [1, -1]
        ABC = PlaneSurface([self.BC, self.BAC])
        assert ABC.curves == [self.BC, self.BAC]
        assert ABC.corient == [1, -1]

    def test_colinear_lines(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.AB, self.BE, self.AE])


if __name__ == '__main__':
#    pytest.main(str(__file__))  # Run tests from current file

    A = Point([0, 0, 0], elsize=0.1, groups=['A', 'corners'])
    B = Point([1, 0, 0], elsize=0.2, groups=['B', 'corners'])
    C = Point([0, 1, 0], elsize=0.5, groups=['C', 'corners'])
    L = Point([-2., 0, 0], groups=['L'])
    F = Point([1+np.sqrt(2), 0, 0], elsize=0.5, groups=['F'])
    J = Point([0, 0, 1], groups=['J', 'corners'])  # out of plane


    AB = Line(A, B, groups=['AB', 'boundary'])
    BC = Line(B, C, groups=['BC', 'boundary'])
    CA = Line(C, A, groups=['CA', 'boundary'])
    AC = Line(A, C, groups=['AC', 'boundary'])
    AL = Line(A, L, groups=['AL'])
    LC = Line(L, C, groups=['LC'])
    BCJ = CircularArc(B, C, J)
    FBC = CircularArc(F, B, C)
    CBF = CircularArc(F, B, C)

#    ABC = PlaneSurface([AL, LC, CA])
    #ABC.preview()

    def circle2D(r=1.0, center=(0, 0), **kwargs):
        # kwargs are passed to curves
        xc, yc = center
        O = Point(center)
        A = Point((xc+r, yc))
        B = Point((xc, yc+r))
        C = Point((xc-r, yc))
        D = Point((xc, yc-r))
        AOB = CircularArc(A, O, B)
        BOC = CircularArc(B, O, C)
        COD = CircularArc(C, O, D)
        DOA = CircularArc(D, O, A)

        AOA = PlaneSurface([AOB, BOC, COD, DOA])
        return AOA

    AOA = circle2D()
#    AOA.geo()


#    ABC = PlaneSurface([AB, BC, CA], groups=['ABC'])
#    ABC = PlaneSurface([AC, BC, AB], groups=['ABC'])


#    g = Geometry()
#    g.add_surface(ABC)
#    g.dump_gmsh_geo_file('trial.geo')
