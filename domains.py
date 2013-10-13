# -*- coding: utf-8 -*-
"""
Created on Sat Oct  5 10:31:10 2013

@author: mwojc
"""

import numpy as np
#import scipy as sp


class Point(object):
    def __init__(self, coors, **kwargs):
        self.coors = np.array(coors, dtype='float')
        self.__dict__.update(kwargs)

    def gmsh_string(self):
        coors = str(self.coors.tolist())[1:-1]
        return 'Point(%i) = {%s, %s};\n' \
               % (self.label, coors, self.elsize)

    def __repr__(self):
        return 'Point: %s' % self.coors


class Curve(object):  # All curves shoud inherit from this class
    def __init__(self):
        raise TypeError('Do not instantiate directly.')

    def __repr__(self):
        try:
            name = self.name
        except:
            name = ''
        return '%s %s: %s' % (self.__class__.__name__, name, self.points)


class Line(Curve):
    def __init__(self, points, **kwargs):
        self.points = points
        self.__dict__.update(kwargs)


class CurveLoop(object):
    def __init__(self, curves, **kwargs):
        self.curves = curves
        self.__dict__.update(kwargs)

    def __repr__(self):
        return 'Curve Loop: %s' % self.curves


class Surface(object):
    def __init__(self, curve_loop, curve_loop_holes=[], **kwargs):
        self.curve_loop = curve_loop
        self.curve_loop_holes = curve_loop_holes
        self.__dict__.update(kwargs)

    def __repr__(self):
        return 'Surface: from curve loop %s with holes %s' \
               % (self.curve_loop, self.curve_loop_holes)


class Volume(object):
    def __init__(self, surfaces, holes=None, name=None):
        self.surfaces = surfaces
        self.holes = holes
        self.name = name


class Geometry(object):
    def __init__(self):
        self.counter = 1
        self.points = {}
        self.curves = {}
        self.curve_loops = {}
        self.surfaces = {}
        self.surface_loops = {}
        self.volumes = {}

    def add_point(self, coors, **kwargs):
        """
        coors
            Cartesian coordinates in 3D
        """
        label = self.counter
        point = Point(coors, label=label, **kwargs)
        self.points[label] = point
        self.counter += 1
        return label

    def add_line(self, point_list, **kwargs):
        """
        point_list
            Contains point *labels* or point *names* or points *themselves*
        """
        label = self.counter
        point_labels = self.get_point_labels(point_list)
        line = Line(point_labels, label=label, **kwargs)
        self.curves[label] = line
        self.counter += 1
        return label

    def add_curve_loop(self, curve_list, **kwargs):
        """
        curve_list
            Contains curve *labels* or curve *names* or curves *themselves*
            However this is a tricky part. To be consistent with gmsh,
            subsequent curves must start where the previous curve ended.
            Moreover the loop should be *counter-clockwise*.
        """
        label = self.counter
        curve_labels = self.get_curve_labels(curve_list)
        curve_loop = CurveLoop(curve_labels, label=label, **kwargs)
        self.curve_loops[label] = curve_loop
        self.counter += 1
        return label

    def add_surface(self, curve_loop, holes=[], **kwargs):
        """
        loop
            Loop label or list of curves

        curve_loop_holes
            List of loops for holes inside surface
        """
        # loops can be the curve lists - create these loops then
        curve_loop_holes=holes  # TODO: to verbose        
        if isinstance(curve_loop, (list, tuple)):
            curve_loop = self.add_curve_loop(curve_loop)
        for i in range(len(curve_loop_holes)):
            if isinstance(curve_loop_holes[i], (list, tuple)):
                curve_loop_holes[i] = self.add_curve_loop(curve_loop_holes[i])

        # now add the surface
        label = self.counter
        curve_loop_label = self.get_curve_loop_labels(curve_loop)
        curve_loop_holes_labels = \
            [self.get_curve_loop_labels(h) for h in curve_loop_holes]
        surface = Surface(curve_loop_label, curve_loop_holes_labels,
                          label=label, **kwargs)
        self.surfaces[label] = surface
        self.counter += 1
        return label

    def get_point_labels(self, point_list):
        return self.__get_labels(point_list, self.points, msg='Point')

    def get_curve_labels(self, curve_list):
        return self.__get_labels(curve_list, self.curves, msg='Curve')

    def get_curve_loop_labels(self, curve_loop_list):
        return self.__get_labels(curve_loop_list, self.curve_loops,
                                 'Curve Loop')

    def __get_labels(self, qlist, qdict, msg=''):
        if not isinstance(qlist, (list, tuple)):
            qlist = [qlist]
        labels = []
        for i, qq in enumerate(qlist):
            if qq in qdict.keys():
                labels.append(qq)
            else:
                for l, q in qdict.iteritems():
                    if isinstance(qq, str):
                        if hasattr(q, 'name') and qq == q.name:
                            labels.append(l)
                            break
                    elif qq == q:
                        labels.append(l)
                        break
                    else:
                        pass
            if len(labels) == i:  # labels were not updated
                raise ValueError('Item %i: %s "%s" not in geometry.'
                                 % (i+1, msg, qq))
        if len(labels) == 1:
            labels = labels[0]
        return labels

    def gmsh_point(self, p):
        label = self.get_point_labels(p)
        point = self.points[label]
        if not hasattr(point, 'elsize'):
            elsize = 1.
        else:
            elsize = point.elsize
        coors = str(point.coors.tolist())[1:-1]
        return 'Point(%i) = {%s, %s};\n' \
               % (label, coors, elsize)
        
    

if __name__=='__main__':
    g = Geometry()

    g.add_point([0, 0, 0], name='A', elsize=.1)
    g.add_point([1, 0, 0], name='B', elsize=1)
    g.add_point([1, 1, 0], name='C', elsize=1)

    g.add_line(['A', 'B'], name='AB')
    g.add_line(['B', 'C'], name='BC')
    g.add_line(['C', 'A'], name='CA')

    g.add_surface(['AB', 'BC', 'CA'], name='domain')

    A = Point([0, 0, 0], name="A", elsize=.1)
    B = Point([1, 0, 0], name="B", elsize=.1)
    C = Point([1, 1, 0], name="C", elsize=.1)
    AB = Line(A, B, name="AB")
    BC = Line(B, C, name="BC")
    CA = Line(C, A, name="CA")
    
    ABC = Surface(AB, BC, CA, holes=[], name='ABC')
        
    # domain = GmshMesher(ABC)
    




#    g.points[1] = Point([1, 0, 0], name='B')
#    g.points[2] = Point([1, 1, 0], name='C')
#    
#    g.curves[0] = Line([0, 1], name='AB')
#    g.curves[1] = Line([1, 2], name='BC')
#    g.curves[2] = Line([2, 0], name='CA')
#    
#    g.surfaces[0] = Surface([0, 1, 2], name = 'triangle')
    
    
    

#    def get_point_labels(self, point_list):
#        if not isinstance(point_list, (list, tuple)):
#            point_list = [point_list]        
#        labels = []
#        for i, point in enumerate(point_list):
#            if point in self.points.keys():  # point is point label?
#                labels.append(point)
#            elif isinstance(point, (str, Point)):  # name or Point instance?
#                for l, p in self.points.iteritems():
#                    if (hasattr(p, 'name') and point == p.name) or point == p:
#                        labels.append(l)                        
#                        break
#            else:
#                pass
#            if len(labels) == i:  # labels were not updated
#                raise ValueError("No point %i: %s" % (i+1, point))
#        return labels

#    def get_curve_labels(self, curve_list):
#        if not isinstance(curve_list, (list, tuple)):
#            curve_list = [curve_list] 
#        labels = []
#        for i, curve in enumerate(curve_list):
#            if curve in self.curves.keys():  # point is point label?
#                labels.append(curve)
#            elif isinstance(curve, (str, Curve)):  # name or Point instance?
#                for l, c in self.curves.iteritems():
#                    if (hasattr(c, 'name') and curve == c.name) or curve == c:
#                        labels.append(l)                        
#                        break
#            else:
#                pass
#            if len(labels) == i:  # labels were not updated
#                raise ValueError("No curve %i: %s" % (i+1, curve))
#        return labels