# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np
import networkx as nx
from gmsh import Gmsh
import tools
import copy


class Geometry(object):
    """
    Class representing 3D geometry.

    Attributes
    ----------
    points : list
        Points representing geometry
    curves : list
        Curves representing geometry
    surfaces: list
        Surfaces representing geometry
    volumes: list
        Volumes representing geometry
    coors: numpy array
        Coordinates of points
    gmsh : fempy.geometry.Gmsh instance
        Generator of finite element meshes
    elsize : float or None
        Parameter determinig element size at all points of geometry
    elsize_factor: float or None
        Number by which elsize at each point is multiplied

    Methods
    -------

    """
    tol = 1e-7

    def __init__(self, entities=[], **kwargs):
        self._entities = set(entities)
        if 'elsize' not in kwargs:
            self.__dict__['elsize'] = None
        if 'elsize_factor' not in kwargs:
            self.__dict__['elsize_factor'] = None
        for (k, v) in kwargs.iteritems():
            setattr(self, k, v)

    def __repr__(self):
        return '%s' % (self.__class__.__name__,)  # self.groups)

    def __add__(self, other):
        return self.add(other)

    def __sub__(self, other):
        return self.remove(other)

    def __setattr__(self, name, value):
        if name == 'elsize':
            # set via __dict__ to avoid recurrency
            for e in self.points + self.curves + self.surfaces + self.volumes:
                e.__dict__['elsize'] = value
                if e.elsize_factor is None:
                    e.__dict__['elsize_factor'] = 1.0
        elif name == 'elsize_factor':
            for e in self.points + self.curves + self.surfaces + self.volumes:
                e.__dict__['elsize_factor'] = value
                if e.elsize is None:
                    e.__dict__['elsize'] = 1.0
        else:
            object.__setattr__(self, name, value)

    def __get_groups(self, entities):
        groups = {}
        for ent in entities:
            for group in ent.groups:
                if group not in groups:
                    groups[group] = [ent]
                else:
                    groups[group] += [ent]
        return groups

    @property
    def points(self):
        pts = []
        for entity in self._entities:
            if isinstance(entity, Point):  # infinite reccurency otherwise
                pts += [entity]
            else:
                pts += entity.points
        #return list(set(pts))   # TODO: order is lost!
        return tools.uniquify(pts)

    @property
    def curves(self):
        crv = []
        for entity in self._entities:
            if isinstance(entity, Point):
                pass
            elif isinstance(entity, Curve):
                crv += [entity]
            else:
                crv += entity.curves
        #return list(set(crv))
        return tools.uniquify(crv)

    @property
    def surfaces(self):
        srf = []
        for entity in self._entities:
            if isinstance(entity, (Point, Curve)):
                pass
            elif isinstance(entity, Surface):
                srf += [entity]
            else:
                srf += entity.surfaces
        #return list(set(srf))
        return tools.uniquify(srf)

    @property
    def volumes(self):
        return []

    @property
    def point_groups(self):
        return self.__get_groups(self.points)

    @property
    def curve_groups(self):
        return self.__get_groups(self.curves)

    @property
    def surface_groups(self):
        return self.__get_groups(self.surfaces)

    @property
    def volume_groups(self):
        return self.__get_groups(self.volumes)

    @property
    def coors(self):
        coors = []
        for p in self.points:
            coors.append(p.coors)
        return np.array(coors)

    @property
    def gmsh(self):
        if not hasattr(self, '__gmsh'):
            self.__gmsh = Gmsh(self)
        return self.__gmsh

    def eq(self, other):
        return self == other

    def ne(self, other):
        return not self.eq(other)

    def add(self, others):
        """
        This method always returns new Geometry object
        """
        if not isinstance(others, (list, tuple)):
            others = [others]
        entities = self._entities
        sname = self.__class__.__name__
        for other in others:
            if not isinstance(other, Geometry):
                oname = other.__class__.__name__
                raise TypeError('Cannot add %s to %s' % (oname, sname))
            entities = entities.union(other._entities)
        return Geometry(entities)

    def remove(self, others):
        """
        This method always returns new Geometry object
        """
        if not isinstance(others, (list, tuple)):
            others = [others]
        entities = self._entities
        sname = self.__class__.__name__
        for other in others:
            if not isinstance(other, Geometry):
                oname = other.__class__.__name__
                raise TypeError('Cannot remove %s from %s' % (oname, sname))
            entities = entities.difference(other._entities)
        return Geometry(entities)

    def copy(self):
        return copy.deepcopy(self)

    def save(self, fname):
        tools.saveobj(self, fname, ext='.Geometry')

    @classmethod
    def load(cls, fname):
        return tools.loadobj(fname, ext='.Geometry')

    def move(self, vec):
        for p in self.points:
            p.move(vec)

    def rotate(self, angle, axis=[0., 0., 1.]):
        # angle in radians
        R = tools.rotation_matrix(axis, angle)
        for p in self.points:
            p._rotate(R)

    def resize(self, m=1., center=None, resize_elsize_factor=True):
        coors = self.coors
        if center is None:
            center = coors.mean(axis=0)
        vectors = coors - center
        updates = vectors * (m - 1.)
        for p, vec in zip(self.points, updates):
            p.move(vec)
        if resize_elsize_factor:
            if self.elsize_factor is not None:
                self.elsize_factor = self.elsize_factor * m


class Primitive(object):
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
        self.__groups.clear()


class Point(Geometry, Primitive):
    def __init__(self, coors, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        self.__coors = tools.coors3D(coors)
        self.add_to_groups(groups)
        Geometry.__init__(self, [self], **kwargs)

    @property
    def coors(self):
        return self.__coors

    def _rotate(self, R):
        self.__coors = R.dot(self.__coors)

    def move(self, vec):
        vec = tools.coors3D(vec)
        self.__coors += vec

    def eq(self, other):
        if type(self) == type(other):
            tol = min(self.tol, other.tol)
            return (abs(self.coors - other.coors) < tol).all()
        return False

    def distance(self, other):
        return np.linalg.norm(self.coors-other.coors)


class Curve(Geometry, Primitive):
    orientation = 1  # physical orientation - manipulated in PlaneSurface
    slaves = None

    def eq(self, other):
        if type(self) == type(other):
            sp = self.points
            op = other.points
            if len(sp) == len(op):  # not necesserily true for splines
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

    def periodic(self, curve, sign=-1):
        if self.slaves is None:
            self.slaves = {curve: sign}
        else:
            self.slaves[curve] = sign


class Line(Curve):
    def __init__(self, start, end, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        assert start.ne(end)
        self.__start = start
        self.__end = end
        self.add_to_groups(groups)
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
        return np.array([self.start.coors, self.end.coors])

    @property
    def length(self):
        return np.linalg.norm(self.start.coors-self.end.coors)

    @property
    def _lines(self):
        return [self]

    def poly(self, res=None):
        if res is None:
            res = 2
        return tools.multi_linspace(self.start.coors, self.end.coors, num=res)


class Spline(Curve):
    def __init__(self, points, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        if len(points) == 2:
            assert points[0].ne(points[1])
        self.__points = points  # List of points
        self.add_to_groups(groups)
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
    def is_closed(self):
        c = False
        if self.start.eq(self.end):
            c = True
        return c

    @property
    def _lines(self):
        p = self.points
        return [Line(p[i], p[i+1]) for i in range(len(p)-1)]

    def poly(self, res=None):
        if res is None:
            res = len(self.points)
        N = np.linspace(0, 1, res)
        x, y, z = self.coors.T
        ic = self.is_closed
        # interpolate
        x = tools.GmshSpline(x, closed=ic).eval(N)
        y = tools.GmshSpline(y, closed=ic).eval(N)
        z = tools.GmshSpline(z, closed=ic).eval(N)
        return np.array([x, y, z]).T

    # def length(self):  #AND SO ON...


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
#        self.__midpoint = self.__get_midpoint()
        self.add_to_groups(groups)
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
        return self.__get_midpoint()

    @property
    def plane(self):
        return self.__get_plane()

    @property
    def points(self):
        return [self.start, self.center, self.end]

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
    def _lines(self):
        midpoint = self.midpoint
        return [Line(self.start, midpoint), Line(midpoint, self.end)]

    def poly(self, res=None):
        if res is None:
            return np.array([self.start.coors, self.midpoint.coors,
                             self.end.coors])
        c = self.center.coors
        r = self.radius
        a = self.angle
        u, v = self.plane[:-1]
        ai = np.linspace(0, a, res)
        pcoors = r*np.einsum('n, i -> ni', np.cos(ai), u) +\
            r*np.einsum('n, i -> ni', np.sin(ai), v) + c
        return pcoors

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


class EllipticalArc(Curve):
    def __init__(self, start, center, major, end, groups=[], **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        self.__start = start
        self.__center = center
        self.__major = major
        self.__end = end
        assert center.ne(major)
        assert tools.coplanar(self.coors, self.tol)
        assert not tools.colinear([start.coors, center.coors, end.coors],
                                  self.tol)
        self.radiuses  # raises ValueError is radiuses cannot be calcukated
        self.add_to_groups(groups)
        Geometry.__init__(self, [self], **kwargs)

    @property
    def start(self):
        return self.__start

    @property
    def center(self):
        return self.__center

    @property
    def major(self):
        return self.__major

    @property
    def end(self):
        return self.__end

    @property
    def midpoint(self):
        return self.__get_midpoint()

    @property
    def points(self):
        return [self.start, self.center, self.major, self.end]

    @property
    def start_radius(self):
        return self.center.distance(self.start)

    @property
    def end_radius(self):
        return self.center.distance(self.end)

    @property
    def chord(self):
        return self.start.distance(self.end)

    @property
    def plane(self):
        return self.__get_plane()

    @property
    def start_polar_angle(self):
        v1 = self.major.coors - self.center.coors  # self.__get_plane()[0]
        v2 = self.start.coors - self.center.coors
        return tools.signed_angle(v1, v2)

    @property
    def end_polar_angle(self):
#        v1 = self.major.coors - self.center.coors  # self.__get_plane()[0]
#        v2 = self.end.coors - self.center.coors
#        return tools.signed_angle(v1, v2)
        return self.start_polar_angle + self.polar_angle

    @property
    def polar_angle(self):
        v1 = self.start.coors - self.center.coors
        v2 = self.end.coors - self.center.coors
        return tools.signed_angle(v1, v2)

    @property
    def start_parametric_angle(self):
        return self.__get_parametric_angle(self.start_polar_angle)

    @property
    def end_parametric_angle(self):
        return self.__get_parametric_angle(self.end_polar_angle)

    @property
    def parametric_angle(self):
        return self.end_parametric_angle - self.start_parametric_angle

    @property
    def eccentricity(self):
        A, B = self.radiuses
        a = max(A, B)
        b = min(A, B)
        return np.sqrt(a**2 - b**2)/a

    @property
    def length(self):
        a = max(self.radiuses)
        t1 = self.start_parametric_angle
        t2 = self.end_parametric_angle
        m = self.eccentricity**2
        from scipy.special import ellipeinc  # second kind
        l1 = a*ellipeinc(t1, m)
        l2 = a*ellipeinc(t2, m)
        return l2 - l1

    @property
    def radiuses(self):
        r_1 = self.start_radius
        r_2 = self.end_radius
        t_1 = self.start_polar_angle
        t_2 = self.end_polar_angle
        sqrt = np.sqrt
        sin = np.sin
        cos = np.cos
        # M = np.array([[np.cos(sa), np.sin(sa)], [np.cos(ea), np.sin(ea)]])
        # A, B = np.einsum('ij, j -> i', np.linalg.inv(M), [sr, er])
        usa = r_1**2*r_2**2*(-cos(2*t_1) + cos(2*t_2)) / \
            (r_1**2*sin(t_1)**2 - r_2**2*sin(t_2)**2)
        usb = r_1**2*r_2**2*(cos(2*t_1) - cos(2*t_2)) / \
            (r_1**2*cos(t_1)**2 - r_2**2*cos(t_2)**2)
        if usa < self.tol or usb < self.tol:
            raise ValueError(
                "Wrong ellipse definition. Radiuses cannot be calculated."
                )
        A = sqrt(2)*sqrt(usa)/2.
        B = sqrt(2)*sqrt(usb)/2.
        return A, B

    @property
    def _lines(self):
        midpoint = self.midpoint
        return [Line(self.start, midpoint), Line(midpoint, self.end)]

    def __get_plane(self):
        c = self.center.coors
        mc = self.major.coors - c
        ec = self.end.coors - c
        u = mc/np.linalg.norm(mc)
        n = np.cross(u, ec)
        if np.linalg.norm(n) == 0.:
            ec = self.start.coors - c
            n = np.cross(u, ec)
        if tools.signed_angle(u, ec) < 0.:  # make xy ccw
            n = -n
        n = n/np.linalg.norm(n)
        v = np.cross(n, u)
        return u, v, n  # u - major axis, v - minor axis

    def __get_parametric_angle(self, theta):
        A, B = self.radiuses
        n = int(theta // (np.pi/2.))
        if n % 2 == 0:
            frac = A/B  # we are in first or third quarter
        else:
            frac = B/A  # we are in second or fourth quarter
        base = n * np.pi/2.
        return base + np.arctan(frac * np.tan(theta-base))

    def __get_midpoint(self):
        c = self.center.coors
        A, B = self.radiuses
        # is this really midpoint ??
        a = (self.start_parametric_angle + self.end_parametric_angle)/2.
        u, v = self.plane[:-1]
        mcoors = A*np.cos(a)*u + B*np.sin(a)*v + c
        return Point(mcoors)

    def poly(self, res=None):
        if res is None:
            return np.array([self.start.coors, self.midpoint.coors,
                             self.end.coors])
        c = self.center.coors
        A, B = self.radiuses
        t1 = self.start_parametric_angle
        t2 = self.end_parametric_angle
        u, v = self.plane[:-1]
        ai = np.linspace(t1, t2, res)
        pcoors = A*np.einsum('n, i -> ni', np.cos(ai), u) +\
            B*np.einsum('n, i -> ni', np.sin(ai), v) + c
        return pcoors

    def eq(self, other):
        if type(self) == type(other):
            sp = self.start, self.midpoint, self.end
            op = other.start, other.midpoint, other.end
            if False not in [p1.eq(p2) for p1, p2 in zip(sp, op)]:
                return True
        return False

    def is_reversed(self, other):
        if type(self) == type(other):
            sp = self.start, self.midpoint, self.end
            op = other.end, other.midpoint, other.start
            if False not in [p1.eq(p2) for p1, p2 in zip(sp, op)]:
                return True
        return False


class Surface(Geometry, Primitive):
    pass


class PlaneSurface(Surface):
    def __init__(self, curves, groups=[], holes=[], orientation=1, **kwargs):
        if 'tol' in kwargs:
            self.tol = kwargs['tol']
        self.__graph, self.__curves, self.__corient = self.__arrange(curves)
        self.__holes = []
        self.add_holes(holes)
        if not tools.coplanar(self.coors, tol=self.tol):
            raise ValueError("Coordinates of points are not coplanar")
        self.add_to_groups(groups)
        self.orientation = orientation  # see __setattr__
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

#    @property
#    def coors(self):
#        coors = []
#        for p in self.points:
#            coors.append(p.coors)
#        return np.array(coors)
#
#    @property
#    def center(self):
#        return self.coors.mean(axis=0)

    def __arrange(self, curves):
        # Create graph
        g = nx.Graph()
        uvd = []
        for c in curves:
            for p in c._lines:
                uvd += [(p.start, p.end, {'curve': c})]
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
        # but then we will get curves starting from random curve  (SO WHAT?)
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
        poly = self.poly()
        pcenter = poly[:-1].mean(axis=0) + 10*self.tol  # shift a bit to
                                                        # avoid perfect symm.
        vectors = poly - pcenter
        lengths = np.sqrt((vectors**2).sum(1))
        slengths = lengths[0:-1] * lengths[1:]
        dots = (vectors[0:-1] * vectors[1:]).sum(1)
        cross = np.cross(vectors[0:-1], vectors[1:])
        angles = np.arccos((dots/slengths).round(15))
        signs = np.sign(cross.sum(1))  # cross.sum(1): dot product with [1,1,1]
        if (angles*signs).sum() < 0:  # is possible = 0 here? no, if no symm.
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
            for c, o in zip(self.__curves, self.__corient):
                c.orientation = o   # This can make also
                                    # unwanted changes!
        Geometry.__setattr__(self, name, value)

    def poly(self, res=None):  # repeated point at start and end
        pcoors = []
        #only exterior boundary
        for c, o in zip(self.__curves, self.__corient):
            poly = c.poly(res)
            if o == -1:
                poly = poly[::-1]
            pcoors += poly[:-1].tolist()
        if Point(pcoors[0]).ne(Point(pcoors[-1])):
            pcoors = np.asarray(pcoors + [pcoors[0]])  # close polygon
        return pcoors

    def poly_center(self, res=None):
        poly = self.poly(res=res)
        return poly.mean(0)

    def poly_bbox(self, res=None):
        poly = self.poly(res=res)
        mini = poly[poly.argmin(axis=0)]
        maxi = poly[poly.argmax(axis=0)]
        return mini, maxi

    def add_hole(self, hole, validate=False, m=1.0, res=50):
        ss = self
        os = hole
        add_hole = True
        if validate:
            ost = os.copy()
            ost.resize(m)
            if ss.contains(ost):
                for ssh in ss.holes:
                    if not ost.disjoint(ssh, res) or \
                       not ssh.disjoint(ost, res):
                        add_hole = False
                        break
            else:
                add_hole = False
        if add_hole:
            ss.__holes = ss.__holes + [os]
            return True
        return False

    def add_holes(self, holes, **kwargs):
        for i, h in enumerate(holes):
            success = self.add_hole(h, **kwargs)
            if not success:
                raise ValueError('Hole %i cannot be added' % i)

    def remove_holes(self, holes):
        for h in holes:
            idx = self.__holes.index(h)
            del self.__holes[idx]

    def contains(self, other, res=50):
        polygon = self.poly(res)
        points = other.poly(res)
        test = tools.contains(polygon, points)
        return test

    def disjoint(self, other, res=50):
        polygon = self.poly(res)
        points = other.poly(res)
        test = tools.disjoint(polygon, points)
        return test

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
    N = Point([0.5, 0.3, 0], groups=['N'])
    O = Point([0.5, 0.1, 0], groups=['O'])
    P = Point([0.5, -0.1, 0], groups=['P'])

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

    # Elliptical Arcs
    EAEC = EllipticalArc(E, A, E, C)
    EALC = EllipticalArc(E, A, L, C)
    CALE = EllipticalArc(C, A, L, E)
    CACE = EllipticalArc(C, A, C, E)
    ECEJ = EllipticalArc(E, C, E, J)
    EAFC = EllipticalArc(E, A, F, C)
    BALM = EllipticalArc(B, A, L, M)
    BAEM = EllipticalArc(B, A, E, M)
    BAEC = EllipticalArc(B, A, E, C)
    OAEM = EllipticalArc(O, A, E, M)
    OALM = EllipticalArc(O, A, E, M)
    OACL = EllipticalArc(O, A, C, L)
    MAMO = EllipticalArc(M, A, M, O)
    MALO = EllipticalArc(M, A, L, O)
    MAEO = EllipticalArc(M, A, E, O)

    # Plane surfaces
    ABCAs = PlaneSurface([ABCA], groups=['domain'])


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

    def test_poly(self):
        np.testing.assert_almost_equal(self.AB.poly(), self.AB.coors)
        print self.AB.poly()
        #assert self.ABCD.poly(resolution=12).shape[0] == 12


class TestSpline(TestPrimitivies):
    def test_degenerated_line(self):
        with pytest.raises(AssertionError):
            Spline([self.D, self.A])

    def test_eq_ne(self):
        assert self.ABCA.eq(self.ABCD)

    def test_is_reversed(self):
        assert self.ABCD.is_reversed(self.ACBA)

    def test_is_closed(self):
        assert self.ABCD.is_closed is True
        assert self.ABCA.is_closed is True
        assert self.ABC.is_closed is False

    def test_poly(self):
        np.testing.assert_almost_equal(self.ABC.poly(), self.ABC.coors)
        assert self.ABCD.poly(res=12).shape[0] == 12
        x = [1, 0, -1, 0, 1]
        y = [0, 1, 0, -1, 0]
        pts = [Point(p) for p in zip(x, y)]
        S = Spline(pts)
        xy = S.poly(50)
        np.testing.assert_almost_equal(xy[0], xy[-1])
#        import pylab
#        pylab.plot(xy.T[0], xy.T[1])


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

    def test_poly(self):
        np.testing.assert_almost_equal(self.BCJ.poly(), [self.BCJ.start.coors,
                                       self.BCJ.midpoint.coors,
                                       self.BCJ.end.coors])
        np.testing.assert_almost_equal(self.BCJ.poly(3)[1],
                                       self.BCJ.midpoint.coors)
        np.testing.assert_almost_equal(self.BCJ.poly(11)[[0, 5, 10]],
                                       [self.BCJ.start.coors,
                                        self.BCJ.midpoint.coors,
                                        self.BCJ.end.coors])


class TestEllipticalArc(TestPrimitivies):
    def test_degenerated_arc(self):
        with pytest.raises(AssertionError):
            EllipticalArc(self.D, self.B, self.D, self.E)  # colinear
        with pytest.raises(AssertionError):
            EllipticalArc(self.E, self.A, self.C, self.L)  # 180 degree
        with pytest.raises(ValueError):
            EllipticalArc(self.E, self.A, self.N, self.C)  # wrong radiuses

    def test_eq_ne(self):
        assert self.EAEC.eq(self.EAFC)
        assert self.EAEC.eq(self.EALC)
        assert self.MAMO.eq(self.MAEO)
        assert self.MAMO.eq(self.MALO)
        assert self.OAEM.eq(self.OALM)
        assert self.CALE.eq(self.CACE)
        assert self.OAEM.ne(self.MAMO)

    def test_is_reversed(self):
        assert self.OAEM.is_reversed(self.MAMO)
        assert self.EALC.is_reversed(self.CALE)

    def test_parametric_angle(self):
        spcangle = round(self.EALC.start_parametric_angle, 7)
        sprangle = round(self.EALC.start_polar_angle, 7)
        epcangle = round(self.EALC.end_parametric_angle, 7)
        eprangle = round(self.EALC.end_polar_angle, 7)
        assert spcangle == sprangle
        assert epcangle == eprangle

    def test_radiuses(self):
        aae = np.testing.assert_almost_equal
        aae(self.CALE.radiuses, (2, 1))
        aae(self.CACE.radiuses, (1, 2))

    def test_length(self):
        assert abs(self.EAEC.length - self.EALC.length) < 1e-7
        assert self.BAEC.length - np.pi/2. < 1e-7
        assert abs(self.EAEC.length - np.sqrt(93 + np.sqrt(3)/2)/4.) < 1e-7

    def test_midpoint(self):
        target = np.array([np.sqrt(2), np.sqrt(2)/2,  0.])
        check = abs(self.EAEC.midpoint.coors - target) < 1e-7
        assert check.all()

    def test_poly(self):
        aae = np.testing.assert_almost_equal
        aae(self.EAEC.poly(), [self.EAEC.start.coors,
                               self.EAEC.midpoint.coors,
                               self.EAEC.end.coors])
        aae(self.EAEC.poly(3)[1], self.EAEC.midpoint.coors)
        aae(self.EAEC.poly(11)[[0, 5, 10]], [self.EAEC.start.coors,
                                             self.EAEC.midpoint.coors,
                                             self.EAEC.end.coors])
        np.testing.assert_almost_equal(self.EAEC.poly(50), self.EALC.poly(50))
        x, y, z = self.EAEC.poly(50).T
        #import pylab
        #pylab.plot(x, y)
        #pylab.show()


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

    def test_cw_ccw_cieslik(self):
        A = Point([0, 0], groups=['corners'], elsize=1)
        B = Point([0, 462], groups=['corners'], elsize=1)
        B1 = Point([0, 457], groups=['corners'], elsize=1)
        C = Point([462, 462], groups=['corners'], elsize=1)
        D = Point([462, 0], groups=['corners'], elsize=1)
        D1 = Point([457, 0], groups=['corners'], elsize=1)

        B1B = Line(B1, B, groups=['left'])
        BC = Line(B, C, groups=['top'])
        CD = Line(C, D, groups=['right'])
        DD1 = Line(D, D1, groups=['bottom'])
        B1AD1 = CircularArc(B1, A, D1)

        BDC_Surface = PlaneSurface([B1B, BC, CD, DD1, B1AD1],
                                   groups=['matrix2'],
                                   elsize_factor=20.)

        assert BDC_Surface.curves == [B1B, B1AD1, DD1, CD, BC]
        assert BDC_Surface.corient == [-1, 1, -1, -1, -1]
        BDC_Surface.orientation = -1
        assert BDC_Surface.curves == [B1B, BC, CD, DD1, B1AD1]
        assert BDC_Surface.corient == [1, 1, 1, 1, -1]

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

    def test_two_curves_ellipse(self):
        ABC = PlaneSurface([self.EAEC, self.CE], 'two curves')
        ABC.gmsh.msh
        #ABC.gmsh.preview()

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
        s.gmsh.msh
        #s.gmsh.preview()

    def test_surface_move(self):
        s = PlaneSurface([self.AB, self.BC, self.CA], groups='ABC')
        s.move([2, 0])
        s.gmsh.msh
        #s.gmsh.preview()

    def test_surface_resize(self):
        s1 = PlaneSurface([self.AB, self.BC, self.CA], groups='ABC')
        s2 = s1.copy()
        s2.resize(0.5)
        s1.add_hole(s2)
        s1.gmsh.msh
        # s1.gmsh.preview()

    def test_periodic_lines(self):
        ef = self.A.elsize_factor
        self.A.elsize_factor=0.05
        self.AB.periodic(self.BC, -1)
        s1 = PlaneSurface([self.AB, self.BC, self.CA], groups='ABC')
        s1.gmsh.msh
        # s1.gmsh.preview()
        self.A.elsize_factor = ef
        self.AB.slaves = None        


    ### TODO: tests for adding holes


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

    #s = PlaneSurface([TestPoint.AB, TestPoint.BC, TestPoint.CA], groups='ABC')
