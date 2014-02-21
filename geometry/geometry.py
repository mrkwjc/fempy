# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np
import networkx as nx
from gmsh import Gmsh
import tools


class Geometry(object):
    tol = 1e-7

    def __init__(self, entities=[], **kwargs):
        self.__entities = set(entities)
        for (k, v) in kwargs.iteritems():
            setattr(self, k, v)

    def __iter__(self):
        for entity in self.__entities:
            yield entity

    def __repr__(self):
        return '%s: %s' % (self.__class__.__name__, self.groups)

    def __add__(self, other):
        if not isinstance(other, Geometry):
            raise TypeError('Cannot add %s to %s'
                            % (other.__class__.__name, self.__class__.__name__)
                            )
        entities = self.entities.union(other.entities)
        return Geometry(entities)

    def __sub__(self, other):
        if not isinstance(other, Geometry):
            raise TypeError('Cannot add %s to %s'
                            % (other.__class__.__name, self.__class__.__name__)
                            )
        # Treating holes in surfaces
        test = tools.contains_points
        for ss in self.surfaces:  
            for os in other.surfaces:  # candidate holes
                print os
                if isinstance(ss, PlaneSurface) and \
                   isinstance(os, PlaneSurface):
                    polygon = ss.polygon_coors
                    points = os.polygon_coors
                    if test(polygon, points, self.tol).all():
                        add_hole = True
                        for h in ss.holes:
                            hpolygon = h.polygon_coors
                            # Check if candidate hole crosses existing holes
                            if test(hpolygon, points, self.tol).any():
                                add_hole = False
                            # Check if candidate hole contain existing hole
                            if test(points, hpolygon, self.tol).all():
                                print 'aaaaa'
                                add_hole = True
                                ss.remove_holes([h])
                                try:
                                    self.__entities.remove(h)
                                except:
                                    pass
                                for os2 in other.surfaces:                                    
                                    try:
                                        os2.remove_holes([h])
                                    except:
                                        pass
                        if add_hole:
                            ss.add_holes([os])
        # Remove from entities        
        entities = self.entities.difference(other.entities)
        return Geometry(entities)

    def __setattr__(self, name, value):
        if name == 'elsize':
            for p in self.points:
                p.elsize = value
        if name == 'elsize_factor':
            for p in self.points:
                p.elsize_factor = value
        object.__setattr__(self, name, value)

    def eq(self, other):
        return self == other

    def ne(self, other):
        return not self.eq(other)

    @property
    def entities(self):
        return self.__entities

    @property
    def gmsh(self):
        if not hasattr(self, '__gmsh'):
            self.__gmsh = Gmsh(self)
        return self.__gmsh

    @property
    def points(self):
        pts = []
        for entity in self:
            if isinstance(entity, Point):  # infinite reccurency otherwise
                pts += [entity]
            else:
                pts += entity.points
        return list(set(pts))   # TODO: order is lost!

    @property
    def curves(self):
        crv = []
        for entity in self:
            if isinstance(entity, Point):
                pass
            elif isinstance(entity, Curve):
                crv += [entity]
            else:
                crv += entity.curves
        return list(set(crv))

    @property
    def surfaces(self):
        srf = []
        for entity in self:
            if isinstance(entity, (Point, Curve)):
                pass
            elif isinstance(entity, Surface):
                srf += [entity]
            else:
                srf += entity.surfaces
        hsrf = []
        for s in srf:
            for h in s.holes:
                if hasattr(h, 'remove'):
                    if not h.remove:
                        hsrf += [h]
        return list(set(srf + hsrf))

    @property
    def coors(self):
        coors = []
        for p in self.points:
            coors.append(p.coors)
        return np.array(coors)

    @property
    def groups(self):
        try:
            return sorted(list(self.__groups))
        except AttributeError:
            return []

    def add_to_groups(self, groups):
        if isinstance(groups, str):
            groups = groups.split(',')
            groups = [g.strip() for g in groups]
        groups = [str(g) for g in groups]
        try:
            self.__groups.update(groups)
        except:
            self.__groups = set(groups)

    def remove_from_groups(self, groups):
        if isinstance(groups, str):
            groups = groups.split(',')
            groups = [g.strip() for g in groups]
        self.__groups.difference_update(groups)

    def clear_groups(self):
        self.groups.clear()


class Point(Geometry):
    def __init__(self, coors, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        self.__coors = tools.coors3D(coors)
        self.add_to_groups(groups)
        Geometry.__init__(self, [self], **kwargs)

    def __setattr__(self, name, value):
        if name == 'elsize_factor':
            if not hasattr(self, 'elsize'):
                self.elsize = 1.
        object.__setattr__(self, name, value)

    @property
    def coors(self):
        return self.__coors

    def eq(self, other):
        if type(self) == type(other):
            tol = min(self.tol, other.tol)
            return (abs(self.coors - other.coors) < tol).all()
        return False

    def distance(self, other):
        return np.linalg.norm(self.coors-other.coors)


class Curve(Geometry):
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


class Line(Curve):
    def __init__(self, start, end, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        assert start.ne(end)
        self.__start = start
        self.__end = end
        self.add_to_groups(groups)
#        for (k, v) in kwargs.iteritems():
#            setattr(self, k, v)
        Geometry.__init__(self, [self], **kwargs)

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

    @property
    def _poly(self):
        return [self]


class Spline(Curve):
    def __init__(self, points, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        if len(points) == 2:
            assert points[0].ne(points[1])
        self.__points = points  # List of points
        self.add_to_groups(groups)
#        for (k, v) in kwargs.iteritems():
#            setattr(self, k, v)
        Geometry.__init__(self, [self], **kwargs)

    @property
    def start(self):
        return self.__points[0]

    @property
    def end(self):
        return self.__points[-1]

    @property
    def points(self):
        return self.__points

    @property
    def coors(self):
        coors = []
        for p in self.points:
            coors.append(p.coors)
        return np.array(coors)

    @property
    def closed(self):
        c = False
        if self.start.eq(self.end):
            c = True
        return c

    @property
    def colinear(self):
        return self.__colinear_points()

    @property
    def _poly(self):
        p = self.points
        return [Line(p[i], p[i+1]) for i in range(len(p)-1)]

    # def length(self):  #AND SO ON...

    def __colinear_points(self):
        # coors computed twice here
        c = self.coors
        M = c - c.mean(axis=0)
        rank = np.linalg.matrix_rank(M, tol=self.tol)
        if rank == 1:
            return True
        return False


class CircularArc(Curve):
    def __init__(self, start, center, end, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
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
        self.add_to_groups(groups)
#        for (k, v) in kwargs.iteritems():
#            setattr(self, k, v)
        Geometry.__init__(self, [self], **kwargs)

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

    @property
    def _poly(self):
        return [Line(self.start, self.midpoint), Line(self.midpoint, self.end)]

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


class Surface(Geometry):
    pass


class PlaneSurface(Surface):
    def __init__(self, curves, groups=[], holes=[], orientation=1, **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        self.__graph, self.__curves, self.__corient = self.__arrange(curves)
        self.__holes = holes   # TODO: check if inside ???
        if not self.__coplanar_curves():
            raise ValueError("Curves are not coplanar")
        self.add_to_groups(groups)
        self.orientation = orientation  # see __setattr__
#        for (k, v) in kwargs.iteritems():
#            setattr(self, k, v)
        Geometry.__init__(self, [self], **kwargs)
        # TODO: what about covering lines?

    @property
    def curves(self):
        curves = [c for c in self.__curves]  # new list
        for h in self.holes:
            curves += h.curves  # recursive
        return curves

    @property
    def corient(self):
        corient = [o for o in self.__corient]  # new list
        for h in self.holes:
            corient += h.corient  # recursive, negative orients not work
        return corient

    @property
    def loops(self):
        loops = [(self.__curves, self.__corient)]
        loops += sum([h.loops for h in self.holes], [])  # recursive
        return loops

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
    def polygon_points(self):  # repeated point at start and end
        points = []
        for c, o in zip(self.__curves, self.__corient): #only exterior boundary
            pts = []
            poly = c._poly
            if o == -1:
                poly = poly[::-1]
            for p in poly:
                if o == 1:
                    pts += [p.start]
                else:
                    pts += [p.end]
            points += pts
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
        U = [p.start for c in curves for p in c._poly]
        V = [p.end for c in curves for p in c._poly]
        D = [{'curve': c} for c in curves for p in c._poly]
        uvd = zip(U, V, D)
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
        #if cycle[-1] == after_root:
        if cycle[1] != after_root:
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
                if c.start == u:  # This is always true for closed spline!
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
        Geometry.__setattr__(self, name, value)

    def add_holes(self, holes):
        self.__holes = self.__holes + holes  # not working +=   WTF???
        if not self.__coplanar_curves():
            raise ValueError("Curves are not coplanar")

    def remove_holes(self, holes):
        for h in holes:
            idx = self.__holes.index(h)
            del self.__holes[idx]



####################### Tests
import pytest


class TestPrimitivies:
    # Points
    A = Point([0, 0, 0], elsize=0.2, groups='A, corners')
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
    M = Point([0., -2., 0], groups=['M'])

#               C, ~K
#              o
#              |\
#              | \
#              |  \
#              |   o G
#              | H  \
#              |  o  \
#    o_________o______o______o___o
#    L         |A,D   B      E   F
#              |
#              |
#              o M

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

    # Splines
    ABCA = Spline([A, B, C, A], groups='closed, spline')
    ABCD = Spline([A, B, C, D], groups='closed, spline')
    ACBA = Spline([A, C, B, A], groups='closed, spline')
    ABC = Spline([A, B, C], groups='open, spline')
    ABEF = Spline([A, B, E, F], groups='open, spline')
    MFCLM = Spline([M, F, C, L, M], groups='boundary')
    ABGA = Spline([A, B, G, A], groups='hole')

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
            coors = np.array([0, 0, 0])
        P = Pseudo()
        assert not self.A.eq(P)

    def test_groups(self):
        assert self.A.groups == ['A', 'corners']
        self.A.remove_from_groups('corners')
        assert self.A.groups == ['A']
        self.A.add_to_groups('boundary')
        assert self.A.groups == ['A', 'boundary']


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


class TestSpline(TestPrimitivies):
    def test_degenerated_line(self):
        with pytest.raises(AssertionError):
            Spline([self.D, self.A])

    def test_eq_ne(self):
        assert self.ABCA.eq(self.ABCD)

    def test_is_reversed(self):
        assert self.ABCD.is_reversed(self.ACBA)

    def test_closed(self):
        assert self.ABCD.closed is True
        assert self.ABCA.closed is True
        assert self.ABC.closed is False

    def test_colinear(self):
        assert self.ABEF.colinear is True
        assert self.ABC.colinear is False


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
        target = np.array([0.57735027, -0.15470054,  0.57735027])
        check = abs(self.BCJ.midpoint.coors - target) < 1e-7
        assert check.all()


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
        assert ABC.corient == [-1, 1]
        ABC = PlaneSurface([self.CAB, self.BC])
        assert ABC.curves == [self.CAB, self.BC]
        assert ABC.corient == [-1, -1]
        ABC = PlaneSurface([self.BC, self.CAB])
        assert ABC.curves == [self.BC, self.CAB]
        assert ABC.corient == [-1, -1]

    def test_colinear_lines(self):
        with pytest.raises(ValueError):
            PlaneSurface([self.AB, self.BE, self.AE])

    def test_single_spline(self):
        ABCA = PlaneSurface([self.ABCA])
        ACBA = PlaneSurface([self.ACBA])
        assert ABCA.curves == [self.ABCA]
        assert ABCA.corient == [1]
        assert ACBA.corient == [-1]

    def test_gmsh_msh_with_hole(self):
        h = PlaneSurface([self.ABGA], groups='hole', remove=False)
        s = PlaneSurface([self.MFCLM], holes=[h], groups='domain')
        s.gmsh.msh
        # s.gmsh.preview()
        
    def test_surface_add(self):
        s1 = PlaneSurface([self.AB, self.BC, self.CA], groups='ABC')
        s2 = PlaneSurface([self.BE, self.CE, self.CB], groups='BEC')
        s = s1 + s2
        s.gmsh.msh
        #s.gmsh.preview()

    def test_surface_sub(self):
        s1 = PlaneSurface([self.AB, self.BC, self.CA], groups='ABC')
        s2 = PlaneSurface([self.BE, self.CE, self.CB], groups='BEC')
        s = s1 + s2
        s = s - s1
        s.gmsh.preview()
#              o C
#              |\
#              | \
#              |  \
#              |   o G
#              | H  \
#              |  o  \
#    o_________o______o______o___o
#    L         |A,D   B      E   F
#              |
#              |
#              o M


if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file
