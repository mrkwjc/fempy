# -*- coding: utf-8 -*-
"""
Created on Mon Feb 10 16:20:15 2014

@author: mwojc
"""
from fempy.backends import np


class Element(object):
    """
    Base finite element from which all elements should derive

    Subclasses have to provide the following attributes:
        ncoors          - local coordinates of nodes
        gcoors          - local coordinates of Gauss points
        gweights        - weights of Gauss points
        faces           - array of nodes defining faces or None
        btype           - type of face element or None

    and methods:
        shp(xloc)
        shpd(xloc)
        shpd2(xloc) [optional]
    """
    name = None
    shpd2 = None
    gshpd2 = None

    faces = None
    btype = None
    bncoors = None
    bgcoors = None
    bgshp = None
    bgshpd = None
    bgshpd2 = None
    nfaces = None

    def __init__(self):
        gc = self.gcoors
        self.nshp = np.array([self.shp(xloc).tolist()
                              for xloc in self.ncoors])
        self.nshpd = np.array([self.shpd(xloc).tolist()
                               for xloc in self.ncoors])
        self.gshp = np.array([self.shp(xloc).tolist()
                              for xloc in gc])
        self.gshpd = np.array([self.shpd(xloc).tolist()
                               for xloc in gc])
        if self.shpd2 is not None:
            self.gshpd2 = np.array([self.shpd2(xloc).tolist()
                                    for xloc in gc])
        self.ngauss, self.nnode, self.ndime = self.gshpd.shape
        # boundary data...
        if self.faces is not None and self.btype is not None:
            if not isinstance(self.btype, Element):
                self.btype = self.btype()
            self.bncoors = self.ncoors[self.faces]
            self.bgcoors = np.einsum('eni, gn -> egi',
                                     self.bncoors, self.btype.gshp)
            self.bgshp = np.array([[self.shp(xloc).tolist()
                                    for xloc in bgc]
                                   for bgc in self.bgcoors])
            self.bgshpd = np.array([[self.shpd(xloc).tolist()
                                     for xloc in bgc]
                                    for bgc in self.bgcoors])
            if self.shpd2 is not None:
                self.bgshpd2 = np.array([[self.shpd2(xloc).tolist()
                                          for xloc in bgc]
                                         for bgc in self.bgcoors])
            self.nfaces = len(self.faces)

    @property
    def domain(self):
        from fempy.domain.domain import Domain
        d = Domain(self.ncoors, np.arange(self.nnode)[None, :], etype=self)
        return d

    def preview(self):
        self.domain.preview()


class Point10(Element):
    """
    1-node dummy point element
    """
    # Name used throughout fempy
    name = 'point'
    # Coordinates of nodes
    ncoors = np.array([[0.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.]])
    gweights = np.array([1.])
    # Face ordering
    faces = None
    # Face element type
    btype = None

    # Shape functions...
    def shp(self, xloc):
        shp = np.zeros(1)
        shp[0] = 1.
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        dshp = np.array(()).reshape((1, 0))
        return dshp


class Line21(Element):
    """
    2-noded line with 1 Gauss point
    """
    # Name used throughout fempy
    name = 'line2'
    # Coordinates of nodes
    ncoors = np.array([[-1.], [1.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.]])
    gweights = np.array([2.])
    # Face ordering
    faces = np.array([[0], [1]])
    # Face element type
    btype = Point10
    # Element segments (specific for 1D elements only)
    segments = [[0, 1]]

    # Shape functions...
    def shp(self, xloc):
        xi, = xloc
        shp = np.zeros(2)
        shp[0] = 0.5*(1.0-xi)
        shp[1] = 0.5*(1.0+xi)
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, = xloc
        dshp = np.zeros((2, 1))
        dshp[0, 0] = -0.5
        dshp[1, 0] = 0.5
        return dshp


class Line32(Element):
    """
    3-noded line with 2 Gauss points
    """
    # Name used throughout fempy
    name = 'line3'
    # Coordinates of nodes
    ncoors = np.array([[-1.], [1.], [0.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-0.577350269189626], [0.577350269189626]])
    gweights = np.array([1., 1.])
    # Face ordering
    faces = np.array([[0], [1]])
    # Face element type
    btype = Point10
    # Element segments (specific for 1D elements only)
    segments = [[0, 2], [2, 1]]

    # Shape functions...
    def shp(self, xloc):
        xi, = xloc
        shp = np.zeros(3)
        shp[0] = 0.5*xi*(xi-1.0)
        shp[1] = 0.5*xi*(xi+1.0)
        shp[2] = 1.0 - xi*xi
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, = xloc
        dshp = np.zeros((3, 1))
        dshp[0, 0] = xi-0.5
        dshp[1, 0] = xi+0.5
        dshp[2, 0] = -2.0*xi
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, = xloc
        dshp2 = np.zeros((3, 1, 1))
        dshp2[0, 0, 0] = 1.
        dshp2[1, 0, 0] = 1.
        dshp2[2, 0, 0] = -2.
        return dshp2


class Tria31(Element):
    """
    3-noded triangle with 1 Gauss point
    """
    # Name used throughout fempy
    name = 'tria3'
    # Coordinates of nodes
    ncoors = np.array([[0., 0.], [1., 0.], [0., 1.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.333333333333333, 0.333333333333333]])
    gweights = np.array([0.5])
    # Face ordering
    faces = np.array([[0, 1], [1, 2], [2, 0]])
    # Face element type
    btype = Line21

    # Shape functions...
    def shp(self, xloc):
        xi, et = xloc
        shp = np.zeros(3)
        shp[0] = 1.-xi-et
        shp[1] = xi
        shp[2] = et
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et = xloc
        dshp = np.zeros((3, 2))
        dshp[0, 0] = -1.
        dshp[1, 0] = 1.
        dshp[2, 0] = 0.
        dshp[0, 1] = -1.
        dshp[1, 1] = 0.
        dshp[2, 1] = 1.
        return dshp


class Tria63(Element):
    """
    6-noded triangle with 3 Gauss points
    """
    # Name used throughout fempy
    name = 'tria6'
    # Coordinates of nodes
    ncoors = np.array([[0., 0.], [1., 0.], [0., 1.],
                       [.5, 0.], [.5, .5], [0., .5]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.166666666666667, 0.166666666666667],
                       [0.666666666666667, 0.166666666666667],
                       [0.166666666666667, 0.666666666666667]])
    gweights = np.array([0.166666666666666, 0.166666666666666,
                         0.166666666666666])
    # Face ordering
    faces = np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]])
    # Face element type
    btype = Line32

    # Shape functions...
    def shp(self, xloc):
        xi, et = xloc
        shp = np.zeros(6)
        shp[0] = 2.*(0.5-xi-et)*(1.-xi-et)
        shp[1] = xi*(2.*xi-1.)
        shp[2] = et*(2.*et-1.)
        shp[3] = 4.*xi*(1.-xi-et)
        shp[4] = 4.*xi*et
        shp[5] = 4.*et*(1.-xi-et)
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et = xloc
        dshp = np.zeros((6, 2))
        dshp[0, 0] = 4.*(xi+et)-3.
        dshp[1, 0] = 4.*xi-1.
        dshp[2, 0] = 0.
        dshp[3, 0] = 4.*(1.-2.*xi-et)
        dshp[4, 0] = 4.*et
        dshp[5, 0] = -4.*et
        dshp[0, 1] = 4.*(xi+et)-3.
        dshp[1, 1] = 0.
        dshp[2, 1] = 4.*et-1.
        dshp[3, 1] = -4.*xi
        dshp[4, 1] = 4.*xi
        dshp[5, 1] = 4.*(1.-xi-2.*et)
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et = xloc
        dshp2 = np.zeros((6, 2, 2))
        dshp2[0, 0, 0] = 4.
        dshp2[1, 0, 0] = 4.
        dshp2[2, 0, 0] = 0.
        dshp2[3, 0, 0] = -8.
        dshp2[4, 0, 0] = 0.
        dshp2[5, 0, 0] = 0.
        dshp2[0, 1, 0] = 4.
        dshp2[1, 1, 0] = 0.
        dshp2[2, 1, 0] = 0.
        dshp2[3, 1, 0] = -4.
        dshp2[4, 1, 0] = 4.
        dshp2[5, 1, 0] = -4.
        dshp2[0, 0, 1] = 4.
        dshp2[1, 0, 1] = 0.
        dshp2[2, 0, 1] = 0.
        dshp2[3, 0, 1] = -4.
        dshp2[4, 0, 1] = 4.
        dshp2[5, 0, 1] = -4.
        dshp2[0, 1, 1] = 4.
        dshp2[1, 1, 1] = 0.
        dshp2[2, 1, 1] = 4.
        dshp2[3, 1, 1] = 0.
        dshp2[4, 1, 1] = 0.
        dshp2[5, 1, 1] = -8.
        return dshp2


class Quad44(Element):
    """
    4-noded quadrangle with 4 Gauss points
    """
    # Name used throughout fempy
    name = 'quad4'
    # Coordinates of nodes
    ncoors = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1, 1.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3)]])
    gweights = np.array([1., 1., 1., 1.])
    # Face ordering
    faces = np.array([[0, 1], [1, 2], [2, 3], [3, 0]])
    # Face element type
    btype = Line21

    # Shape functions...
    def shp(self, xloc):
        xi, et = xloc
        shp = np.zeros(4)
        shp[0] = (1-xi)*(1-et)/4.
        shp[1] = (1+xi)*(1-et)/4.
        shp[2] = (1+xi)*(1+et)/4.
        shp[3] = (1-xi)*(1+et)/4.
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et = xloc
        dshp = np.zeros((4, 2))
        dshp[0, 0] = -(1-et)/4.
        dshp[1, 0] = +(1-et)/4.
        dshp[2, 0] = +(1+et)/4.
        dshp[3, 0] = -(1+et)/4.
        dshp[0, 1] = -(1-xi)/4.
        dshp[1, 1] = -(1+xi)/4.
        dshp[2, 1] = +(1+xi)/4.
        dshp[3, 1] = +(1-xi)/4.
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et = xloc
        dshp2 = np.zeros((4, 2, 2))
        dshp2[0, 0, 0] = 0
        dshp2[1, 0, 0] = 0
        dshp2[2, 0, 0] = 0.
        dshp2[3, 0, 0] = 0
        dshp2[0, 1, 0] = 1/4.
        dshp2[1, 1, 0] = -1/4.
        dshp2[2, 1, 0] = 1/4.
        dshp2[3, 1, 0] = -1/4.
        dshp2[0, 0, 1] = 1/4.
        dshp2[1, 0, 1] = -1/4.
        dshp2[2, 0, 1] = 1/4.
        dshp2[3, 0, 1] = -1/4.
        dshp2[0, 1, 1] = 0
        dshp2[1, 1, 1] = 0.
        dshp2[2, 1, 1] = 0.
        dshp2[3, 1, 1] = 0.
        return dshp2


class Quad41(Quad44):
    """
    4-noded quadrangle with 1 Gauss point
    """
    # Name used throughout fempy
    name = 'quad4r'
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0., 0.]])
    gweights = np.array([4.])


class Quad89(Element):
    """
    8-noded (serendipity) quadrangle with 9 Gauss points
    """
    # Name used throughout fempy
    name = 'quad8'
    # Coordinates of nodes
    ncoors = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1, 1.],
                       [0, -1], [1, 0], [0, 1], [-1, 0]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-np.sqrt(0.6), -np.sqrt(0.6)],
                       [np.sqrt(0.6), -np.sqrt(0.6)],
                       [np.sqrt(0.6), np.sqrt(0.6)],
                       [-np.sqrt(0.6), np.sqrt(0.6)],
                       [0, -np.sqrt(0.6)],
                       [np.sqrt(0.6), 0],
                       [0, np.sqrt(0.6)],
                       [-np.sqrt(0.6), 0],
                       [0., 0.]])
    gweights = np.array([25/81., 25/81., 25/81., 25/81.,
                         40/81., 40/81., 40/81., 40/81.,
                         64/81.])
    # Face ordering
    faces = np.array([[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]])
    # Face element type
    btype = Line32

    # Shape functions...
    def shp(self, xloc):
        xi, et = xloc
        shp = np.zeros(8)
        shp[0] = -(1-xi)*(1-et)*(1+xi+et)/4.
        shp[1] = -(1+xi)*(1-et)*(1-xi+et)/4.
        shp[2] = -(1+xi)*(1+et)*(1-xi-et)/4.
        shp[3] = -(1-xi)*(1+et)*(1+xi-et)/4.
        shp[4] = (1-xi**2)*(1-et)/2.
        shp[5] = (1+xi)*(1-et**2)/2.
        shp[6] = (1-xi**2)*(1+et)/2.
        shp[7] = (1-xi)*(1-et**2)/2.
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et = xloc
        dshp = np.zeros((8, 2))
        dshp[0, 0] = 0.25*(-et - 2*xi)*(et - 1)
        dshp[1, 0] = 0.25*(et - 1)*(et - 2*xi)
        dshp[2, 0] = 0.25*(et + 1)*(et + 2*xi)
        dshp[3, 0] = 0.25*(-et + 2*xi)*(et + 1)
        dshp[4, 0] = 1.0*xi*(et - 1)
        dshp[5, 0] = 0.5 - 0.5*et**2
        dshp[6, 0] = -1.0*xi*(et + 1)
        dshp[7, 0] = 0.5*et**2 - 0.5
        dshp[0, 1] = 0.25*(-2*et - xi)*(xi - 1)
        dshp[1, 1] = 0.25*(2*et - xi)*(xi + 1)
        dshp[2, 1] = 0.25*(2*et + xi)*(xi + 1)
        dshp[3, 1] = 0.25*(-2*et + xi)*(xi - 1)
        dshp[4, 1] = 0.5*xi**2 - 0.5
        dshp[5, 1] = -1.0*et*(xi + 1)
        dshp[6, 1] = 0.5 - 0.5*xi**2
        dshp[7, 1] = 1.0*et*(xi - 1)
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et = xloc
        dshp2 = np.zeros((8, 2, 2))
        dshp2[0, 0, 0] = 0.5 - 0.5*et
        dshp2[1, 0, 0] = 0.5 - 0.5*et
        dshp2[2, 0, 0] = 0.5*et + 0.5
        dshp2[3, 0, 0] = 0.5*et + 0.5
        dshp2[4, 0, 0] = 1.0*et - 1.0
        dshp2[5, 0, 0] = 0
        dshp2[6, 0, 0] = -1.0*et - 1.0
        dshp2[7, 0, 0] = 0
        dshp2[0, 1, 0] = -0.5*et - 0.5*xi + 0.25
        dshp2[1, 1, 0] = 0.5*et - 0.5*xi - 0.25
        dshp2[2, 1, 0] = 0.5*et + 0.5*xi + 0.25
        dshp2[3, 1, 0] = -0.5*et + 0.5*xi - 0.25
        dshp2[4, 1, 0] = 1.0*xi
        dshp2[5, 1, 0] = -1.0*et
        dshp2[6, 1, 0] = -1.0*xi
        dshp2[7, 1, 0] = 1.0*et
        dshp2[0, 0, 1] = -0.5*et - 0.5*xi + 0.25
        dshp2[1, 0, 1] = 0.5*et - 0.5*xi - 0.25
        dshp2[2, 0, 1] = 0.5*et + 0.5*xi + 0.25
        dshp2[3, 0, 1] = -0.5*et + 0.5*xi - 0.25
        dshp2[4, 0, 1] = 1.0*xi
        dshp2[5, 0, 1] = -1.0*et
        dshp2[6, 0, 1] = -1.0*xi
        dshp2[7, 0, 1] = 1.0*et
        dshp2[0, 1, 1] = 0.5 - 0.5*xi
        dshp2[1, 1, 1] = 0.5*xi + 0.5
        dshp2[2, 1, 1] = 0.5*xi + 0.5
        dshp2[3, 1, 1] = 0.5 - 0.5*xi
        dshp2[4, 1, 1] = 0
        dshp2[5, 1, 1] = -1.0*xi - 1.0
        dshp2[6, 1, 1] = 0
        dshp2[7, 1, 1] = 1.0*xi - 1.0
        return dshp2


class Quad84(Quad89):
    """
    8-noded quadrangle with 4 Gauss points
    """
    # Name used throughout fempy
    name = 'quad8r'
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3)]])
    gweights = np.array([1., 1., 1., 1.])


class Quad99(Element):
    """
    9-noded quadrangle with 9 Gauss points
    """
    # Name used throughout fempy
    name = 'quad9'
    # Coordinates of nodes
    ncoors = np.array([[-1., -1.], [1., -1.], [1., 1.], [-1, 1.],
                       [0, -1], [1, 0], [0, 1], [-1, 0], [0., 0.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-np.sqrt(0.6), -np.sqrt(0.6)],
                       [np.sqrt(0.6), -np.sqrt(0.6)],
                       [np.sqrt(0.6), np.sqrt(0.6)],
                       [-np.sqrt(0.6), np.sqrt(0.6)],
                       [0, -np.sqrt(0.6)],
                       [np.sqrt(0.6), 0],
                       [0, np.sqrt(0.6)],
                       [-np.sqrt(0.6), 0],
                       [0., 0.]])
    gweights = np.array([25/81., 25/81., 25/81., 25/81.,
                         40/81., 40/81., 40/81., 40/81.,
                         64/81.])
    # Face ordering
    faces = np.array([[0, 1, 4], [1, 2, 5], [2, 3, 6], [3, 0, 7]])
    # Face element type
    btype = Line32

    # Shape functions...
    def shp(self, xloc):
        xi, et = xloc
        shp = np.zeros(9)
        shp[0] = xi*(1-xi)*et*(1-et)/4.
        shp[1] = -xi*(1+xi)*et*(1-et)/4.
        shp[2] = xi*(1+xi)*et*(1+et)/4.
        shp[3] = -xi*(1-xi)*et*(1+et)/4.
        shp[4] = -(1+xi)*(1-xi)*(1-et)*et/2.
        shp[5] = xi*(1+xi)*(1+et)*(1-et)/2.
        shp[6] = (1+xi)*(1-xi)*(1+et)*et/2.
        shp[7] = -xi*(1-xi)*(1-et)*(1+et)/2.
        shp[8] = (1-xi**2)*(1-et**2)
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et = xloc
        dshp = np.zeros((9, 2))
        dshp[0, 0] = 0.25*et*(et - 1)*(2*xi - 1)
        dshp[0, 1] = 0.25*xi*(2*et - 1)*(xi - 1)
        dshp[1, 0] = 0.25*et*(et - 1)*(2*xi + 1)
        dshp[1, 1] = 0.25*xi*(2*et - 1)*(xi + 1)
        dshp[2, 0] = 0.25*et*(et + 1)*(2*xi + 1)
        dshp[2, 1] = 0.25*xi*(2*et + 1)*(xi + 1)
        dshp[3, 0] = 0.25*et*(et + 1)*(2*xi - 1)
        dshp[3, 1] = 0.25*xi*(2*et + 1)*(xi - 1)
        dshp[4, 0] = et*xi*(1 - et)
        dshp[4, 1] = 0.5*(1 - 2*et)*(xi - 1)*(xi + 1)
        dshp[5, 0] = 0.5*(et - 1)*(et + 1)*(-2*xi - 1)
        dshp[5, 1] = et*xi*(-xi - 1)
        dshp[6, 0] = et*xi*(-et - 1)
        dshp[6, 1] = 0.5*(-2*et - 1)*(xi - 1)*(xi + 1)
        dshp[7, 0] = 0.5*(1 - 2*xi)*(et - 1)*(et + 1)
        dshp[7, 1] = et*xi*(1 - xi)
        dshp[8, 0] = 2*xi*(et**2 - 1)
        dshp[8, 1] = 2*et*(xi**2 - 1)
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et = xloc
        dshp2 = np.zeros((9, 2, 2))
        dshp2[0, 0, 0] = 0.5*et*(et - 1)
        dshp2[0, 0, 1] = (2*et - 1)*(0.5*xi - 0.25)
        dshp2[0, 1, 0] = (0.5*et - 0.25)*(2*xi - 1)
        dshp2[0, 1, 1] = 0.5*xi*(xi - 1)
        dshp2[1, 0, 0] = 0.5*et*(et - 1)
        dshp2[1, 0, 1] = (2*et - 1)*(0.5*xi + 0.25)
        dshp2[1, 1, 0] = (0.5*et - 0.25)*(2*xi + 1)
        dshp2[1, 1, 1] = 0.5*xi*(xi + 1)
        dshp2[2, 0, 0] = 0.5*et*(et + 1)
        dshp2[2, 0, 1] = (2*et + 1)*(0.5*xi + 0.25)
        dshp2[2, 1, 0] = (0.5*et + 0.25)*(2*xi + 1)
        dshp2[2, 1, 1] = 0.5*xi*(xi + 1)
        dshp2[3, 0, 0] = 0.5*et*(et + 1)
        dshp2[3, 0, 1] = (2*et + 1)*(0.5*xi - 0.25)
        dshp2[3, 1, 0] = (0.5*et + 0.25)*(2*xi - 1)
        dshp2[3, 1, 1] = 0.5*xi*(xi - 1)
        dshp2[4, 0, 0] = et*(1 - et)
        dshp2[4, 0, 1] = xi*(1 - 2*et)
        dshp2[4, 1, 0] = xi*(1.0 - 2.0*et)
        dshp2[4, 1, 1] = 1.0 - 1.0*xi**2
        dshp2[5, 0, 0] = 1.0 - 1.0*et**2
        dshp2[5, 0, 1] = et*(-2.0*xi - 1.0)
        dshp2[5, 1, 0] = et*(-2*xi - 1)
        dshp2[5, 1, 1] = -xi*(xi + 1)
        dshp2[6, 0, 0] = -et*(et + 1)
        dshp2[6, 0, 1] = xi*(-2*et - 1)
        dshp2[6, 1, 0] = xi*(-2.0*et - 1.0)
        dshp2[6, 1, 1] = 1.0 - 1.0*xi**2
        dshp2[7, 0, 0] = 1.0 - 1.0*et**2
        dshp2[7, 0, 1] = et*(1.0 - 2.0*xi)
        dshp2[7, 1, 0] = et*(1 - 2*xi)
        dshp2[7, 1, 1] = xi*(1 - xi)
        dshp2[8, 0, 0] = 2*et**2 - 2
        dshp2[8, 0, 1] = 4*et*xi
        dshp2[8, 1, 0] = 4*et*xi
        dshp2[8, 1, 1] = 2*xi**2 - 2
        return dshp2


class Quad94(Quad99):
    """
    9-noded quadrangle with 4 Gauss points
    """
    # Name used throughout fempy
    name = 'quad9r'
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3)]])
    gweights = np.array([1., 1., 1., 1.])


class Tetr41(Element):
    """
    4-noded tetrahedra with 1 Gauss points
    """
    # Name used throughout fempy
    name = 'tetr4'
    # Coordinates of nodes
    ncoors = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    # Coordinates and weights of Gauss points
    gcoors = \
        np.array([[0.250000000000000, 0.250000000000000, 0.250000000000000]])
    gweights = np.array([0.166666666666667])
    # Face ordering
    faces = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 1]])
    # Face element type
    btype = Tria31

    # Shape functions...
    def shp(self, xloc):
        xi, et, ze = xloc
        shp = np.zeros(4)
        shp[0] = 1.-xi-et-ze
        shp[1] = xi
        shp[2] = et
        shp[3] = ze
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et, ze = xloc
        dshp = np.zeros((4, 3))
        dshp[0, 0] = -1.
        dshp[1, 0] = 1.
        dshp[2, 0] = 0.
        dshp[3, 0] = 0.
        dshp[0, 1] = -1.
        dshp[1, 1] = 0.
        dshp[2, 1] = 1.
        dshp[3, 1] = 0.
        dshp[0, 2] = -1.
        dshp[1, 2] = 0.
        dshp[2, 2] = 0.
        dshp[3, 2] = 1.
        return dshp


class Tetr104(Element):
    """
    10-noded tetrahedra with 4 Gauss points
    """
    # Name used throughout fempy
    name = 'tetr10'
    # Coordinates of nodes
    ncoors = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                       [.5, 0., 0.], [.5, .5, 0.], [0., .5, 0.],
                       [0., 0., .5], [0., .5, .5], [.5, 0., .5]])
    # Coordinates and weights of Gauss points
    gcoors = \
        np.array([[0.138196601125011, 0.138196601125011, 0.138196601125011],
                  [0.585410196624968, 0.138196601125011, 0.138196601125011],
                  [0.138196601125011, 0.585410196624968, 0.138196601125011],
                  [0.138196601125011, 0.138196601125011, 0.585410196624968]])
    gweights = \
        np.array([0.041666666666667, 0.041666666666667, 0.041666666666667,
                  0.041666666666667])
    # Face ordering
    faces = np.array([[0, 1, 3, 4, 9, 7], [1, 2, 3, 5, 8, 9],
                      [2, 0, 3, 6, 7, 8], [0, 2, 1, 6, 5, 4]])
    # Face element type
    btype = Tria63

    # Shape functions...
    def shp(self, xloc):
        xi, et, ze = xloc
        a = 1.-xi-et-ze
        shp = np.zeros(10)
        shp[0] = (2.*a-1.)*a
        shp[1] = xi*(2.*xi-1.)
        shp[2] = et*(2.*et-1.)
        shp[3] = ze*(2.*ze-1.)
        shp[4] = 4.*xi*a
        shp[5] = 4.*xi*et
        shp[6] = 4.*et*a
        shp[7] = 4.*ze*a
        shp[8] = 4.*et*ze
        shp[9] = 4.*xi*ze
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et, ze = xloc
        dshp = np.zeros((10, 3))
        dshp[0, 0] = 1.-4.*(1.-xi-et-ze)
        dshp[1, 0] = 4.*xi-1.
        dshp[2, 0] = 0.
        dshp[3, 0] = 0.
        dshp[4, 0] = 4.*(1.-2.*xi-et-ze)
        dshp[5, 0] = 4.*et
        dshp[6, 0] = -4.*et
        dshp[7, 0] = -4.*ze
        dshp[8, 0] = 0.
        dshp[9, 0] = 4.*ze
        dshp[0, 1] = 1.-4.*(1.-xi-et-ze)
        dshp[1, 1] = 0.
        dshp[2, 1] = 4.*et-1.
        dshp[3, 1] = 0.
        dshp[4, 1] = -4.*xi
        dshp[5, 1] = 4.*xi
        dshp[6, 1] = 4.*(1.-xi-2.*et-ze)
        dshp[7, 1] = -4.*ze
        dshp[8, 1] = 4.*ze
        dshp[9, 1] = 0.
        dshp[0, 2] = 1.-4.*(1.-xi-et-ze)
        dshp[1, 2] = 0.
        dshp[2, 2] = 0.
        dshp[3, 2] = 4.*ze-1.
        dshp[4, 2] = -4.*xi
        dshp[5, 2] = 0.
        dshp[6, 2] = -4.*et
        dshp[7, 2] = 4.*(1.-xi-et-2.*ze)
        dshp[8, 2] = 4.*et
        dshp[9, 2] = 4.*xi
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et, ze = xloc
        dshp2 = np.zeros((10, 3, 3))
        dshp2[0, 0, 0] = 4.
        dshp2[1, 0, 0] = 4.
        dshp2[2, 0, 0] = 0.
        dshp2[3, 0, 0] = 0.
        dshp2[4, 0, 0] = -8.
        dshp2[5, 0, 0] = 0.
        dshp2[6, 0, 0] = 0.
        dshp2[7, 0, 0] = 0.
        dshp2[8, 0, 0] = 0.
        dshp2[9, 0, 0] = 0.
        dshp2[0, 1, 0] = 4.
        dshp2[1, 1, 0] = 0.
        dshp2[2, 1, 0] = 0.
        dshp2[3, 1, 0] = 0.
        dshp2[4, 1, 0] = -4.
        dshp2[5, 1, 0] = 4.
        dshp2[6, 1, 0] = -4.
        dshp2[7, 1, 0] = 0.
        dshp2[8, 1, 0] = 0.
        dshp2[9, 1, 0] = 0.
        dshp2[0, 2, 0] = 4.
        dshp2[1, 2, 0] = 0.
        dshp2[2, 2, 0] = 0.
        dshp2[3, 2, 0] = 0.
        dshp2[4, 2, 0] = -4.
        dshp2[5, 2, 0] = 0.
        dshp2[6, 2, 0] = 0.
        dshp2[7, 2, 0] = -4.
        dshp2[8, 2, 0] = 0.
        dshp2[9, 2, 0] = 4.
        dshp2[0, 0, 1] = 4.
        dshp2[1, 0, 1] = 0.
        dshp2[2, 0, 1] = 0.
        dshp2[3, 0, 1] = 0.
        dshp2[4, 0, 1] = -4.
        dshp2[5, 0, 1] = 4.
        dshp2[6, 0, 1] = -4.
        dshp2[7, 0, 1] = 0.
        dshp2[8, 0, 1] = 0.
        dshp2[9, 0, 1] = 0.
        dshp2[0, 1, 1] = 4.
        dshp2[1, 1, 1] = 0.
        dshp2[2, 1, 1] = 4.
        dshp2[3, 1, 1] = 0.
        dshp2[4, 1, 1] = 0.
        dshp2[5, 1, 1] = 0.
        dshp2[6, 1, 1] = -8.
        dshp2[7, 1, 1] = 0.
        dshp2[8, 1, 1] = 0.
        dshp2[9, 1, 1] = 0.
        dshp2[0, 2, 1] = 4.
        dshp2[1, 2, 1] = 0.
        dshp2[2, 2, 1] = 0.
        dshp2[3, 2, 1] = 0.
        dshp2[4, 2, 1] = 0.
        dshp2[5, 2, 1] = 0.
        dshp2[6, 2, 1] = -4.
        dshp2[7, 2, 1] = -4.
        dshp2[8, 2, 1] = 4.
        dshp2[9, 2, 1] = 0.
        dshp2[0, 0, 2] = 4.
        dshp2[1, 0, 2] = 0.
        dshp2[2, 0, 2] = 0.
        dshp2[3, 0, 2] = 0.
        dshp2[4, 0, 2] = -4.
        dshp2[5, 0, 2] = 0.
        dshp2[6, 0, 2] = 0.
        dshp2[7, 0, 2] = -4.
        dshp2[8, 0, 2] = 0.
        dshp2[9, 0, 2] = 4.
        dshp2[0, 1, 2] = 4.
        dshp2[1, 1, 2] = 0.
        dshp2[2, 1, 2] = 0.
        dshp2[3, 1, 2] = 0.
        dshp2[4, 1, 2] = 0.
        dshp2[5, 1, 2] = 0.
        dshp2[6, 1, 2] = -4.
        dshp2[7, 1, 2] = -4.
        dshp2[8, 1, 2] = 4.
        dshp2[9, 1, 2] = 0.
        dshp2[0, 2, 2] = 4.
        dshp2[1, 2, 2] = 0.
        dshp2[2, 2, 2] = 0.
        dshp2[3, 2, 2] = 4.
        dshp2[4, 2, 2] = 0.
        dshp2[5, 2, 2] = 0.
        dshp2[6, 2, 2] = 0.
        dshp2[7, 2, 2] = -8.
        dshp2[8, 2, 2] = 0.
        dshp2[9, 2, 2] = 0.
        return dshp2


class Hexa88(Element):
    """
    8-noded hexahedra with 8 Gauss points
    """
    # Name used throughout fempy
    name = 'hexa8'
    # Coordinates of nodes
    ncoors = np.array([[-1., -1., -1.],
                       [+1., -1., -1.],
                       [+1., +1., -1.],
                       [-1,  +1., -1.],
                       [-1., -1., +1.],
                       [+1., -1., +1.],
                       [+1., +1., +1.],
                       [-1,  +1., +1.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-1/np.sqrt(3), -1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3), -1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3), -1/np.sqrt(3)],
                       [-1/np.sqrt(3), -1/np.sqrt(3), +1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3), +1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3), +1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3), +1/np.sqrt(3)]])
    gweights = np.array([1., 1., 1., 1., 1., 1., 1., 1.])
    # Face ordering
    faces = np.array([[0, 4, 7, 3], [1, 2, 6, 5],
                      [1, 5, 4, 0], [2, 3, 7, 6],
                      [0, 3, 2, 1], [4, 5, 6, 7]])
    # Face element type
    btype = Quad44

    # Shape functions...
    def shp(self, xloc):
        xi, et, ze = xloc
        shp = np.zeros(8)
        shp[0] = (1-xi)*(1-et)*(1-ze)/8.
        shp[1] = (1+xi)*(1-et)*(1-ze)/8.
        shp[2] = (1+xi)*(1+et)*(1-ze)/8.
        shp[3] = (1-xi)*(1+et)*(1-ze)/8.
        shp[4] = (1-xi)*(1-et)*(1+ze)/8.
        shp[5] = (1+xi)*(1-et)*(1+ze)/8.
        shp[6] = (1+xi)*(1+et)*(1+ze)/8.
        shp[7] = (1-xi)*(1+et)*(1+ze)/8.
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et, ze = xloc
        dshp = np.zeros((8, 3))
        dshp[0, 0] = -(1-et)*(1-ze)/8.
        dshp[1, 0] = +(1-et)*(1-ze)/8.
        dshp[2, 0] = +(1+et)*(1-ze)/8.
        dshp[3, 0] = -(1+et)*(1-ze)/8.
        dshp[4, 0] = -(1-et)*(1+ze)/8.
        dshp[5, 0] = +(1-et)*(1+ze)/8.
        dshp[6, 0] = +(1+et)*(1+ze)/8.
        dshp[7, 0] = -(1+et)*(1+ze)/8.
        dshp[0, 1] = -(1-xi)*(1-ze)/8.
        dshp[1, 1] = -(1+xi)*(1-ze)/8.
        dshp[2, 1] = +(1+xi)*(1-ze)/8.
        dshp[3, 1] = +(1-xi)*(1-ze)/8.
        dshp[4, 1] = -(1-xi)*(1+ze)/8.
        dshp[5, 1] = -(1+xi)*(1+ze)/8.
        dshp[6, 1] = +(1+xi)*(1+ze)/8.
        dshp[7, 1] = +(1-xi)*(1+ze)/8.
        dshp[0, 2] = -(1-xi)*(1-et)/8.
        dshp[1, 2] = -(1+xi)*(1-et)/8.
        dshp[2, 2] = -(1+xi)*(1+et)/8.
        dshp[3, 2] = -(1-xi)*(1+et)/8.
        dshp[4, 2] = +(1-xi)*(1-et)/8.
        dshp[5, 2] = +(1+xi)*(1-et)/8.
        dshp[6, 2] = +(1+xi)*(1+et)/8.
        dshp[7, 2] = +(1-xi)*(1+et)/8.
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et, ze = xloc
        dshp2 = np.zeros((8, 3, 3))
        dshp2[0, 0, 0] = 0
        dshp2[0, 0, 1] = 0.125 - 0.125*ze
        dshp2[0, 0, 2] = 0.125 - 0.125*et
        dshp2[0, 1, 0] = 0.125 - 0.125*ze
        dshp2[0, 1, 1] = 0
        dshp2[0, 1, 2] = 0.125 - 0.125*xi
        dshp2[0, 2, 0] = 0.125 - 0.125*et
        dshp2[0, 2, 1] = 0.125 - 0.125*xi
        dshp2[0, 2, 2] = 0
        dshp2[1, 0, 0] = 0
        dshp2[1, 0, 1] = 0.125*ze - 0.125
        dshp2[1, 0, 2] = 0.125*et - 0.125
        dshp2[1, 1, 0] = 0.125*ze - 0.125
        dshp2[1, 1, 1] = 0
        dshp2[1, 1, 2] = 0.125*xi + 0.125
        dshp2[1, 2, 0] = 0.125*et - 0.125
        dshp2[1, 2, 1] = 0.125*xi + 0.125
        dshp2[1, 2, 2] = 0
        dshp2[2, 0, 0] = 0
        dshp2[2, 0, 1] = 0.125 - 0.125*ze
        dshp2[2, 0, 2] = -0.125*et - 0.125
        dshp2[2, 1, 0] = 0.125 - 0.125*ze
        dshp2[2, 1, 1] = 0
        dshp2[2, 1, 2] = -0.125*xi - 0.125
        dshp2[2, 2, 0] = -0.125*et - 0.125
        dshp2[2, 2, 1] = -0.125*xi - 0.125
        dshp2[2, 2, 2] = 0
        dshp2[3, 0, 0] = 0
        dshp2[3, 0, 1] = 0.125*ze - 0.125
        dshp2[3, 0, 2] = 0.125*et + 0.125
        dshp2[3, 1, 0] = 0.125*ze - 0.125
        dshp2[3, 1, 1] = 0
        dshp2[3, 1, 2] = 0.125*xi - 0.125
        dshp2[3, 2, 0] = 0.125*et + 0.125
        dshp2[3, 2, 1] = 0.125*xi - 0.125
        dshp2[3, 2, 2] = 0
        dshp2[4, 0, 0] = 0
        dshp2[4, 0, 1] = 0.125*ze + 0.125
        dshp2[4, 0, 2] = 0.125*et - 0.125
        dshp2[4, 1, 0] = 0.125*ze + 0.125
        dshp2[4, 1, 1] = 0
        dshp2[4, 1, 2] = 0.125*xi - 0.125
        dshp2[4, 2, 0] = 0.125*et - 0.125
        dshp2[4, 2, 1] = 0.125*xi - 0.125
        dshp2[4, 2, 2] = 0
        dshp2[5, 0, 0] = 0
        dshp2[5, 0, 1] = -0.125*ze - 0.125
        dshp2[5, 0, 2] = 0.125 - 0.125*et
        dshp2[5, 1, 0] = -0.125*ze - 0.125
        dshp2[5, 1, 1] = 0
        dshp2[5, 1, 2] = -0.125*xi - 0.125
        dshp2[5, 2, 0] = 0.125 - 0.125*et
        dshp2[5, 2, 1] = -0.125*xi - 0.125
        dshp2[5, 2, 2] = 0
        dshp2[6, 0, 0] = 0
        dshp2[6, 0, 1] = 0.125*ze + 0.125
        dshp2[6, 0, 2] = 0.125*et + 0.125
        dshp2[6, 1, 0] = 0.125*ze + 0.125
        dshp2[6, 1, 1] = 0
        dshp2[6, 1, 2] = 0.125*xi + 0.125
        dshp2[6, 2, 0] = 0.125*et + 0.125
        dshp2[6, 2, 1] = 0.125*xi + 0.125
        dshp2[6, 2, 2] = 0
        dshp2[7, 0, 0] = 0
        dshp2[7, 0, 1] = -0.125*ze - 0.125
        dshp2[7, 0, 2] = -0.125*et - 0.125
        dshp2[7, 1, 0] = -0.125*ze - 0.125
        dshp2[7, 1, 1] = 0
        dshp2[7, 1, 2] = 0.125 - 0.125*xi
        dshp2[7, 2, 0] = -0.125*et - 0.125
        dshp2[7, 2, 1] = 0.125 - 0.125*xi
        dshp2[7, 2, 2] = 0
        return dshp2


class Hexa81(Hexa88):
    """
    8-noded hexahedra with 1 Gauss point
    """
    # Name used throughout fempy
    name = 'hexa8r'
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0., 0., 0.]])
    gweights = np.array([8.])
    # Face element type
    btype = Quad41


class Hexa2027(Element):
    """
    20-noded hexahedra with 27 Gauss points
    """
    # Name used throughout fempy
    name = 'hexa20'
    # Coordinates of nodes
    ncoors = np.array([[-1., -1., -1.],
                       [+1., -1., -1.],
                       [+1., +1., -1.],
                       [-1., +1., -1.],
                       [-1., -1., +1.],
                       [+1., -1., +1.],
                       [+1., +1., +1.],
                       [-1., +1., +1.],
                       [+0,  -1., -1.],
                       [-1., +0., -1.],
                       [-1., -1., +0.],
                       [+1., +0., -1.],
                       [+1., -1., +0.],
                       [+0., +1., -1.],
                       [+1., +1., +0.],
                       [-1., +1., +0.],
                       [+0., -1., +1.],
                       [-1., +0., +1.],
                       [+1., +0., +1.],
                       [+0., +1., +1.]])
    # Coordinates and weights of Gauss points
    _xg = np.sqrt(0.6)
    gcoors = np.array([[-_xg, -_xg, -_xg],
                       [+_xg, -_xg, -_xg],
                       [+_xg, +_xg, -_xg],
                       [-_xg, +_xg, -_xg],
                       [-_xg, -_xg, +_xg],
                       [+_xg, -_xg, +_xg],
                       [+_xg, +_xg, +_xg],
                       [-_xg, +_xg, +_xg],
                       [+0,  -_xg, -_xg],
                       [-_xg, +0., -_xg],
                       [-_xg, -_xg, +0.],
                       [+_xg, +0., -_xg],
                       [+_xg, -_xg, +0.],
                       [+0., +_xg, -_xg],
                       [+_xg, +_xg, +0.],
                       [-_xg, +_xg, +0.],
                       [+0., -_xg, +_xg],
                       [-_xg, +0., +_xg],
                       [+_xg, +0., +_xg],
                       [+0., +_xg, +_xg],
                       [+0., +0., -_xg],
                       [+0., -_xg, +0.],
                       [-_xg, +0., +0.],
                       [+_xg, +0., +0.],
                       [+0., +_xg, +0.],
                       [+0., +0., +_xg],
                       [+0., +0., +0.]])
    _w1 = (5*5*5)/(9*9*9)
    _w2 = (5*5*8)/(9*9*9)
    _w3 = (5*8*8)/(9*9*9)
    _w4 = (8*8*8)/(9*9*9)
    gweights = np.array([_w1, _w1, _w1, _w1, _w1, _w1, _w1, _w1,
                         _w2, _w2, _w2, _w2,
                         _w2, _w2, _w2, _w2,
                         _w2, _w2, _w2, _w2,
                         _w3, _w3, _w3, _w3, _w3, _w3,
                         _w4])
    # Face ordering
    faces = np.array([[0, 4, 7, 3, 10, 17, 15, 9],
                      [1, 2, 6, 5, 11, 14, 18, 12],
                      [1, 5, 4, 0, 12, 16, 10, 8],
                      [2, 3, 7, 6, 13, 15, 19, 14],
                      [0, 3, 2, 1, 9, 13, 11, 8],
                      [4, 5, 6, 7, 16, 18, 19, 17]])
    # Face element type
    btype = Quad89

    # Shape functions...
    def shp(self, xloc):
        xi, et, ze = xloc
        shp = np.zeros(20)
        shp[0] = 0.125*(1 - et)*(1 - xi)*(1 - ze)*(-et - xi - ze - 2)
        shp[1] = 0.125*(1 - et)*(1 - ze)*(xi + 1)*(-et + xi - ze - 2)
        shp[2] = 0.125*(1 - ze)*(et + 1)*(xi + 1)*(et + xi - ze - 2)
        shp[3] = 0.125*(1 - xi)*(1 - ze)*(et + 1)*(et - xi - ze - 2)
        shp[4] = 0.125*(1 - et)*(1 - xi)*(ze + 1)*(-et - xi + ze - 2)
        shp[5] = 0.125*(1 - et)*(xi + 1)*(ze + 1)*(-et + xi + ze - 2)
        shp[6] = 0.125*(et + 1)*(xi + 1)*(ze + 1)*(et + xi + ze - 2)
        shp[7] = 0.125*(1 - xi)*(et + 1)*(ze + 1)*(et - xi + ze - 2)
        shp[8] = 0.25*(1 - et)*(1 - xi**2)*(1 - ze)
        shp[9] = 0.25*(1 - et**2)*(1 - xi)*(1 - ze)
        shp[10] = 0.25*(1 - et)*(1 - xi)*(1 - ze**2)
        shp[11] = 0.25*(1 - et**2)*(1 - ze)*(xi + 1)
        shp[12] = 0.25*(1 - et)*(1 - ze**2)*(xi + 1)
        shp[13] = 0.25*(1 - xi**2)*(1 - ze)*(et + 1)
        shp[14] = 0.25*(1 - ze**2)*(et + 1)*(xi + 1)
        shp[15] = 0.25*(1 - xi)*(1 - ze**2)*(et + 1)
        shp[16] = 0.25*(1 - et)*(1 - xi**2)*(ze + 1)
        shp[17] = 0.25*(1 - et**2)*(1 - xi)*(ze + 1)
        shp[18] = 0.25*(1 - et**2)*(xi + 1)*(ze + 1)
        shp[19] = 0.25*(1 - xi**2)*(et + 1)*(ze + 1)
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et, ze = xloc
        dshp = np.zeros((20, 3))
        dshp[0, 0] = 0.125*(et - 1)*(ze - 1)*(et + 2*xi + ze + 1)
        dshp[0, 1] = 0.125*(xi - 1)*(ze - 1)*(2*et + xi + ze + 1)
        dshp[0, 2] = 0.125*(et - 1)*(xi - 1)*(et + xi + 2*ze + 1)
        dshp[1, 0] = 0.125*(et - 1)*(ze - 1)*(-et + 2*xi - ze - 1)
        dshp[1, 1] = 0.125*(xi + 1)*(ze - 1)*(-2*et + xi - ze - 1)
        dshp[1, 2] = 0.125*(et - 1)*(xi + 1)*(-et + xi - 2*ze - 1)
        dshp[2, 0] = 0.125*(et + 1)*(ze - 1)*(-et - 2*xi + ze + 1)
        dshp[2, 1] = 0.125*(xi + 1)*(ze - 1)*(-2*et - xi + ze + 1)
        dshp[2, 2] = 0.125*(et + 1)*(xi + 1)*(-et - xi + 2*ze + 1)
        dshp[3, 0] = 0.125*(et + 1)*(ze - 1)*(et - 2*xi - ze - 1)
        dshp[3, 1] = 0.125*(xi - 1)*(ze - 1)*(2*et - xi - ze - 1)
        dshp[3, 2] = 0.125*(et + 1)*(xi - 1)*(et - xi - 2*ze - 1)
        dshp[4, 0] = 0.125*(et - 1)*(ze + 1)*(-et - 2*xi + ze - 1)
        dshp[4, 1] = 0.125*(xi - 1)*(ze + 1)*(-2*et - xi + ze - 1)
        dshp[4, 2] = 0.125*(et - 1)*(xi - 1)*(-et - xi + 2*ze - 1)
        dshp[5, 0] = 0.125*(et - 1)*(ze + 1)*(et - 2*xi - ze + 1)
        dshp[5, 1] = 0.125*(xi + 1)*(ze + 1)*(2*et - xi - ze + 1)
        dshp[5, 2] = 0.125*(et - 1)*(xi + 1)*(et - xi - 2*ze + 1)
        dshp[6, 0] = 0.125*(et + 1)*(ze + 1)*(et + 2*xi + ze - 1)
        dshp[6, 1] = 0.125*(xi + 1)*(ze + 1)*(2*et + xi + ze - 1)
        dshp[6, 2] = 0.125*(et + 1)*(xi + 1)*(et + xi + 2*ze - 1)
        dshp[7, 0] = 0.125*(et + 1)*(ze + 1)*(-et + 2*xi - ze + 1)
        dshp[7, 1] = 0.125*(xi - 1)*(ze + 1)*(-2*et + xi - ze + 1)
        dshp[7, 2] = 0.125*(et + 1)*(xi - 1)*(-et + xi - 2*ze + 1)
        dshp[8, 0] = -0.5*xi*(et - 1)*(ze - 1)
        dshp[8, 1] = -0.25*(xi**2 - 1)*(ze - 1)
        dshp[8, 2] = -0.25*(et - 1)*(xi**2 - 1)
        dshp[9, 0] = -0.25*(et**2 - 1)*(ze - 1)
        dshp[9, 1] = -0.5*et*(xi - 1)*(ze - 1)
        dshp[9, 2] = -0.25*(et**2 - 1)*(xi - 1)
        dshp[10, 0] = -0.25*(et - 1)*(ze**2 - 1)
        dshp[10, 1] = -0.25*(xi - 1)*(ze**2 - 1)
        dshp[10, 2] = -0.5*ze*(et - 1)*(xi - 1)
        dshp[11, 0] = 0.25*(et**2 - 1)*(ze - 1)
        dshp[11, 1] = 0.5*et*(xi + 1)*(ze - 1)
        dshp[11, 2] = 0.25*(et**2 - 1)*(xi + 1)
        dshp[12, 0] = 0.25*(et - 1)*(ze**2 - 1)
        dshp[12, 1] = 0.25*(xi + 1)*(ze**2 - 1)
        dshp[12, 2] = 0.5*ze*(et - 1)*(xi + 1)
        dshp[13, 0] = 0.5*xi*(et + 1)*(ze - 1)
        dshp[13, 1] = 0.25*(xi**2 - 1)*(ze - 1)
        dshp[13, 2] = 0.25*(et + 1)*(xi**2 - 1)
        dshp[14, 0] = -0.25*(et + 1)*(ze**2 - 1)
        dshp[14, 1] = -0.25*(xi + 1)*(ze**2 - 1)
        dshp[14, 2] = -0.5*ze*(et + 1)*(xi + 1)
        dshp[15, 0] = 0.25*(et + 1)*(ze**2 - 1)
        dshp[15, 1] = 0.25*(xi - 1)*(ze**2 - 1)
        dshp[15, 2] = 0.5*ze*(et + 1)*(xi - 1)
        dshp[16, 0] = 0.5*xi*(et - 1)*(ze + 1)
        dshp[16, 1] = 0.25*(xi**2 - 1)*(ze + 1)
        dshp[16, 2] = 0.25*(et - 1)*(xi**2 - 1)
        dshp[17, 0] = 0.25*(et**2 - 1)*(ze + 1)
        dshp[17, 1] = 0.5*et*(xi - 1)*(ze + 1)
        dshp[17, 2] = 0.25*(et**2 - 1)*(xi - 1)
        dshp[18, 0] = -0.25*(et**2 - 1)*(ze + 1)
        dshp[18, 1] = -0.5*et*(xi + 1)*(ze + 1)
        dshp[18, 2] = -0.25*(et**2 - 1)*(xi + 1)
        dshp[19, 0] = -0.5*xi*(et + 1)*(ze + 1)
        dshp[19, 1] = -0.25*(xi**2 - 1)*(ze + 1)
        dshp[19, 2] = -0.25*(et + 1)*(xi**2 - 1)
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et, ze = xloc
        dshp2 = np.zeros((20, 3, 3))
        dshp2[0, 0, 0] = 0.25*(et - 1)*(ze - 1)
        dshp2[0, 0, 1] = 0.125*(ze - 1)*(2*et + 2*xi + ze)
        dshp2[0, 0, 2] = 0.125*(et - 1)*(et + 2*xi + 2*ze)
        dshp2[0, 1, 0] = 0.125*(ze - 1)*(2*et + 2*xi + ze)
        dshp2[0, 1, 1] = 0.25*(xi - 1)*(ze - 1)
        dshp2[0, 1, 2] = 0.125*(xi - 1)*(2*et + xi + 2*ze)
        dshp2[0, 2, 0] = 0.125*(et - 1)*(et + 2*xi + 2*ze)
        dshp2[0, 2, 1] = 0.125*(xi - 1)*(2*et + xi + 2*ze)
        dshp2[0, 2, 2] = 0.25*(et - 1)*(xi - 1)
        dshp2[1, 0, 0] = 0.25*(et - 1)*(ze - 1)
        dshp2[1, 0, 1] = 0.125*(ze - 1)*(-2*et + 2*xi - ze)
        dshp2[1, 0, 2] = 0.125*(et - 1)*(-et + 2*xi - 2*ze)
        dshp2[1, 1, 0] = 0.125*(ze - 1)*(-2*et + 2*xi - ze)
        dshp2[1, 1, 1] = -0.25*(xi + 1)*(ze - 1)
        dshp2[1, 1, 2] = 0.125*(xi + 1)*(-2*et + xi - 2*ze)
        dshp2[1, 2, 0] = 0.125*(et - 1)*(-et + 2*xi - 2*ze)
        dshp2[1, 2, 1] = 0.125*(xi + 1)*(-2*et + xi - 2*ze)
        dshp2[1, 2, 2] = -0.25*(et - 1)*(xi + 1)
        dshp2[2, 0, 0] = -0.25*(et + 1)*(ze - 1)
        dshp2[2, 0, 1] = 0.125*(ze - 1)*(-2*et - 2*xi + ze)
        dshp2[2, 0, 2] = 0.125*(et + 1)*(-et - 2*xi + 2*ze)
        dshp2[2, 1, 0] = 0.125*(ze - 1)*(-2*et - 2*xi + ze)
        dshp2[2, 1, 1] = -0.25*(xi + 1)*(ze - 1)
        dshp2[2, 1, 2] = 0.125*(xi + 1)*(-2*et - xi + 2*ze)
        dshp2[2, 2, 0] = 0.125*(et + 1)*(-et - 2*xi + 2*ze)
        dshp2[2, 2, 1] = 0.125*(xi + 1)*(-2*et - xi + 2*ze)
        dshp2[2, 2, 2] = 0.25*(et + 1)*(xi + 1)
        dshp2[3, 0, 0] = -0.25*(et + 1)*(ze - 1)
        dshp2[3, 0, 1] = 0.125*(ze - 1)*(2*et - 2*xi - ze)
        dshp2[3, 0, 2] = 0.125*(et + 1)*(et - 2*xi - 2*ze)
        dshp2[3, 1, 0] = 0.125*(ze - 1)*(2*et - 2*xi - ze)
        dshp2[3, 1, 1] = 0.25*(xi - 1)*(ze - 1)
        dshp2[3, 1, 2] = 0.125*(xi - 1)*(2*et - xi - 2*ze)
        dshp2[3, 2, 0] = 0.125*(et + 1)*(et - 2*xi - 2*ze)
        dshp2[3, 2, 1] = 0.125*(xi - 1)*(2*et - xi - 2*ze)
        dshp2[3, 2, 2] = -0.25*(et + 1)*(xi - 1)
        dshp2[4, 0, 0] = -0.25*(et - 1)*(ze + 1)
        dshp2[4, 0, 1] = 0.125*(ze + 1)*(-2*et - 2*xi + ze)
        dshp2[4, 0, 2] = 0.125*(et - 1)*(-et - 2*xi + 2*ze)
        dshp2[4, 1, 0] = 0.125*(ze + 1)*(-2*et - 2*xi + ze)
        dshp2[4, 1, 1] = -0.25*(xi - 1)*(ze + 1)
        dshp2[4, 1, 2] = 0.125*(xi - 1)*(-2*et - xi + 2*ze)
        dshp2[4, 2, 0] = 0.125*(et - 1)*(-et - 2*xi + 2*ze)
        dshp2[4, 2, 1] = 0.125*(xi - 1)*(-2*et - xi + 2*ze)
        dshp2[4, 2, 2] = 0.25*(et - 1)*(xi - 1)
        dshp2[5, 0, 0] = -0.25*(et - 1)*(ze + 1)
        dshp2[5, 0, 1] = 0.125*(ze + 1)*(2*et - 2*xi - ze)
        dshp2[5, 0, 2] = 0.125*(et - 1)*(et - 2*xi - 2*ze)
        dshp2[5, 1, 0] = 0.125*(ze + 1)*(2*et - 2*xi - ze)
        dshp2[5, 1, 1] = 0.25*(xi + 1)*(ze + 1)
        dshp2[5, 1, 2] = 0.125*(xi + 1)*(2*et - xi - 2*ze)
        dshp2[5, 2, 0] = 0.125*(et - 1)*(et - 2*xi - 2*ze)
        dshp2[5, 2, 1] = 0.125*(xi + 1)*(2*et - xi - 2*ze)
        dshp2[5, 2, 2] = -0.25*(et - 1)*(xi + 1)
        dshp2[6, 0, 0] = 0.25*(et + 1)*(ze + 1)
        dshp2[6, 0, 1] = 0.125*(ze + 1)*(2*et + 2*xi + ze)
        dshp2[6, 0, 2] = 0.125*(et + 1)*(et + 2*xi + 2*ze)
        dshp2[6, 1, 0] = 0.125*(ze + 1)*(2*et + 2*xi + ze)
        dshp2[6, 1, 1] = 0.25*(xi + 1)*(ze + 1)
        dshp2[6, 1, 2] = 0.125*(xi + 1)*(2*et + xi + 2*ze)
        dshp2[6, 2, 0] = 0.125*(et + 1)*(et + 2*xi + 2*ze)
        dshp2[6, 2, 1] = 0.125*(xi + 1)*(2*et + xi + 2*ze)
        dshp2[6, 2, 2] = 0.25*(et + 1)*(xi + 1)
        dshp2[7, 0, 0] = 0.25*(et + 1)*(ze + 1)
        dshp2[7, 0, 1] = 0.125*(ze + 1)*(-2*et + 2*xi - ze)
        dshp2[7, 0, 2] = 0.125*(et + 1)*(-et + 2*xi - 2*ze)
        dshp2[7, 1, 0] = 0.125*(ze + 1)*(-2*et + 2*xi - ze)
        dshp2[7, 1, 1] = -0.25*(xi - 1)*(ze + 1)
        dshp2[7, 1, 2] = 0.125*(xi - 1)*(-2*et + xi - 2*ze)
        dshp2[7, 2, 0] = 0.125*(et + 1)*(-et + 2*xi - 2*ze)
        dshp2[7, 2, 1] = 0.125*(xi - 1)*(-2*et + xi - 2*ze)
        dshp2[7, 2, 2] = -0.25*(et + 1)*(xi - 1)
        dshp2[8, 0, 0] = -0.5*(et - 1)*(ze - 1)
        dshp2[8, 0, 1] = 0.5*xi*(1 - ze)
        dshp2[8, 0, 2] = 0.5*xi*(1 - et)
        dshp2[8, 1, 0] = 0.5*xi*(1 - ze)
        dshp2[8, 1, 1] = 0
        dshp2[8, 1, 2] = 0.25 - 0.25*xi**2
        dshp2[8, 2, 0] = 0.5*xi*(1 - et)
        dshp2[8, 2, 1] = 0.25 - 0.25*xi**2
        dshp2[8, 2, 2] = 0
        dshp2[9, 0, 0] = 0
        dshp2[9, 0, 1] = 0.5*et*(1 - ze)
        dshp2[9, 0, 2] = 0.25 - 0.25*et**2
        dshp2[9, 1, 0] = 0.5*et*(1 - ze)
        dshp2[9, 1, 1] = -0.5*(xi - 1)*(ze - 1)
        dshp2[9, 1, 2] = 0.5*et*(1 - xi)
        dshp2[9, 2, 0] = 0.25 - 0.25*et**2
        dshp2[9, 2, 1] = 0.5*et*(1 - xi)
        dshp2[9, 2, 2] = 0
        dshp2[10, 0, 0] = 0
        dshp2[10, 0, 1] = 0.25 - 0.25*ze**2
        dshp2[10, 0, 2] = 0.5*ze*(1 - et)
        dshp2[10, 1, 0] = 0.25 - 0.25*ze**2
        dshp2[10, 1, 1] = 0
        dshp2[10, 1, 2] = 0.5*ze*(1 - xi)
        dshp2[10, 2, 0] = 0.5*ze*(1 - et)
        dshp2[10, 2, 1] = 0.5*ze*(1 - xi)
        dshp2[10, 2, 2] = -0.5*(et - 1)*(xi - 1)
        dshp2[11, 0, 0] = 0
        dshp2[11, 0, 1] = 0.5*et*(ze - 1)
        dshp2[11, 0, 2] = 0.25*et**2 - 0.25
        dshp2[11, 1, 0] = 0.5*et*(ze - 1)
        dshp2[11, 1, 1] = 0.5*(xi + 1)*(ze - 1)
        dshp2[11, 1, 2] = 0.5*et*(xi + 1)
        dshp2[11, 2, 0] = 0.25*et**2 - 0.25
        dshp2[11, 2, 1] = 0.5*et*(xi + 1)
        dshp2[11, 2, 2] = 0
        dshp2[12, 0, 0] = 0
        dshp2[12, 0, 1] = 0.25*ze**2 - 0.25
        dshp2[12, 0, 2] = 0.5*ze*(et - 1)
        dshp2[12, 1, 0] = 0.25*ze**2 - 0.25
        dshp2[12, 1, 1] = 0
        dshp2[12, 1, 2] = 0.5*ze*(xi + 1)
        dshp2[12, 2, 0] = 0.5*ze*(et - 1)
        dshp2[12, 2, 1] = 0.5*ze*(xi + 1)
        dshp2[12, 2, 2] = 0.5*(et - 1)*(xi + 1)
        dshp2[13, 0, 0] = 0.5*(et + 1)*(ze - 1)
        dshp2[13, 0, 1] = 0.5*xi*(ze - 1)
        dshp2[13, 0, 2] = 0.5*xi*(et + 1)
        dshp2[13, 1, 0] = 0.5*xi*(ze - 1)
        dshp2[13, 1, 1] = 0
        dshp2[13, 1, 2] = 0.25*xi**2 - 0.25
        dshp2[13, 2, 0] = 0.5*xi*(et + 1)
        dshp2[13, 2, 1] = 0.25*xi**2 - 0.25
        dshp2[13, 2, 2] = 0
        dshp2[14, 0, 0] = 0
        dshp2[14, 0, 1] = 0.25 - 0.25*ze**2
        dshp2[14, 0, 2] = -0.5*ze*(et + 1)
        dshp2[14, 1, 0] = 0.25 - 0.25*ze**2
        dshp2[14, 1, 1] = 0
        dshp2[14, 1, 2] = -0.5*ze*(xi + 1)
        dshp2[14, 2, 0] = -0.5*ze*(et + 1)
        dshp2[14, 2, 1] = -0.5*ze*(xi + 1)
        dshp2[14, 2, 2] = -0.5*(et + 1)*(xi + 1)
        dshp2[15, 0, 0] = 0
        dshp2[15, 0, 1] = 0.25*ze**2 - 0.25
        dshp2[15, 0, 2] = 0.5*ze*(et + 1)
        dshp2[15, 1, 0] = 0.25*ze**2 - 0.25
        dshp2[15, 1, 1] = 0
        dshp2[15, 1, 2] = 0.5*ze*(xi - 1)
        dshp2[15, 2, 0] = 0.5*ze*(et + 1)
        dshp2[15, 2, 1] = 0.5*ze*(xi - 1)
        dshp2[15, 2, 2] = 0.5*(et + 1)*(xi - 1)
        dshp2[16, 0, 0] = 0.5*(et - 1)*(ze + 1)
        dshp2[16, 0, 1] = 0.5*xi*(ze + 1)
        dshp2[16, 0, 2] = 0.5*xi*(et - 1)
        dshp2[16, 1, 0] = 0.5*xi*(ze + 1)
        dshp2[16, 1, 1] = 0
        dshp2[16, 1, 2] = 0.25*xi**2 - 0.25
        dshp2[16, 2, 0] = 0.5*xi*(et - 1)
        dshp2[16, 2, 1] = 0.25*xi**2 - 0.25
        dshp2[16, 2, 2] = 0
        dshp2[17, 0, 0] = 0
        dshp2[17, 0, 1] = 0.5*et*(ze + 1)
        dshp2[17, 0, 2] = 0.25*et**2 - 0.25
        dshp2[17, 1, 0] = 0.5*et*(ze + 1)
        dshp2[17, 1, 1] = 0.5*(xi - 1)*(ze + 1)
        dshp2[17, 1, 2] = 0.5*et*(xi - 1)
        dshp2[17, 2, 0] = 0.25*et**2 - 0.25
        dshp2[17, 2, 1] = 0.5*et*(xi - 1)
        dshp2[17, 2, 2] = 0
        dshp2[18, 0, 0] = 0
        dshp2[18, 0, 1] = -0.5*et*(ze + 1)
        dshp2[18, 0, 2] = 0.25 - 0.25*et**2
        dshp2[18, 1, 0] = -0.5*et*(ze + 1)
        dshp2[18, 1, 1] = -0.5*(xi + 1)*(ze + 1)
        dshp2[18, 1, 2] = -0.5*et*(xi + 1)
        dshp2[18, 2, 0] = 0.25 - 0.25*et**2
        dshp2[18, 2, 1] = -0.5*et*(xi + 1)
        dshp2[18, 2, 2] = 0
        dshp2[19, 0, 0] = -0.5*(et + 1)*(ze + 1)
        dshp2[19, 0, 1] = -0.5*xi*(ze + 1)
        dshp2[19, 0, 2] = -0.5*xi*(et + 1)
        dshp2[19, 1, 0] = -0.5*xi*(ze + 1)
        dshp2[19, 1, 1] = 0
        dshp2[19, 1, 2] = 0.25 - 0.25*xi**2
        dshp2[19, 2, 0] = -0.5*xi*(et + 1)
        dshp2[19, 2, 1] = 0.25 - 0.25*xi**2
        dshp2[19, 2, 2] = 0
        return dshp2


class Hexa208(Hexa2027):
    """
    20-noded hexahedra with 8 Gauss points
    """
    # Name used throughout fempy
    name = 'hexa20r'
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-1/np.sqrt(3), -1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3), -1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3), -1/np.sqrt(3)],
                       [-1/np.sqrt(3), -1/np.sqrt(3), +1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3), +1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3), +1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3), +1/np.sqrt(3)]])
    gweights = np.array([1., 1., 1., 1., 1., 1., 1., 1.])
    # Face element type
    btype = Quad84


class Hexa2727(Element):
    """
    27-noded hexahedra with 27 Gauss points
    """
    # Name used throughout fempy
    name = 'hexa27'
    # Coordinates of nodes
    ncoors = np.array([[-1., -1., -1.],
                       [+1., -1., -1.],
                       [+1., +1., -1.],
                       [-1., +1., -1.],
                       [-1., -1., +1.],
                       [+1., -1., +1.],
                       [+1., +1., +1.],
                       [-1., +1., +1.],
                       [+0,  -1., -1.],
                       [-1., +0., -1.],
                       [-1., -1., +0.],
                       [+1., +0., -1.],
                       [+1., -1., +0.],
                       [+0., +1., -1.],
                       [+1., +1., +0.],
                       [-1., +1., +0.],
                       [+0., -1., +1.],
                       [-1., +0., +1.],
                       [+1., +0., +1.],
                       [+0., +1., +1.],
                       [+0., +0., -1.],
                       [+0., -1., +0.],
                       [-1., +0., +0.],
                       [+1., +0., +0.],
                       [+0., +1., +0.],
                       [+0., +0., +1.],
                       [+0., +0., +0.]])
    # Coordinates and weights of Gauss points
    _xg = np.sqrt(0.6)
    gcoors = np.array([[-_xg, -_xg, -_xg],
                       [+_xg, -_xg, -_xg],
                       [+_xg, +_xg, -_xg],
                       [-_xg, +_xg, -_xg],
                       [-_xg, -_xg, +_xg],
                       [+_xg, -_xg, +_xg],
                       [+_xg, +_xg, +_xg],
                       [-_xg, +_xg, +_xg],
                       [+0,  -_xg, -_xg],
                       [-_xg, +0., -_xg],
                       [-_xg, -_xg, +0.],
                       [+_xg, +0., -_xg],
                       [+_xg, -_xg, +0.],
                       [+0., +_xg, -_xg],
                       [+_xg, +_xg, +0.],
                       [-_xg, +_xg, +0.],
                       [+0., -_xg, +_xg],
                       [-_xg, +0., +_xg],
                       [+_xg, +0., +_xg],
                       [+0., +_xg, +_xg],
                       [+0., +0., -_xg],
                       [+0., -_xg, +0.],
                       [-_xg, +0., +0.],
                       [+_xg, +0., +0.],
                       [+0., +_xg, +0.],
                       [+0., +0., +_xg],
                       [+0., +0., +0.]])
    _w1 = (5*5*5)/(9*9*9)
    _w2 = (5*5*8)/(9*9*9)
    _w3 = (5*8*8)/(9*9*9)
    _w4 = (8*8*8)/(9*9*9)
    gweights = np.array([_w1, _w1, _w1, _w1, _w1, _w1, _w1, _w1,
                         _w2, _w2, _w2, _w2,
                         _w2, _w2, _w2, _w2,
                         _w2, _w2, _w2, _w2,
                         _w3, _w3, _w3, _w3, _w3, _w3,
                         _w4])
    # Face ordering
    faces = np.array([[0, 4, 7, 3, 10, 17, 15, 9, 22],
                      [1, 2, 6, 5, 11, 14, 18, 12, 23],
                      [1, 5, 4, 0, 12, 16, 10, 8, 21],
                      [2, 3, 7, 6, 13, 15, 19, 14, 24],
                      [0, 3, 2, 1, 9, 13, 11, 8, 20],
                      [4, 5, 6, 7, 16, 18, 19, 17, 25]])
    # Face element type
    btype = Quad99

    # Shape functions...
    def shp(self, xloc):
        xi, et, ze = xloc
        shp = np.zeros(27)
        shp[0] = -0.125*et*xi*ze*(1 - et)*(1 - xi)*(1 - ze)
        shp[1] = 0.125*et*xi*ze*(1 - et)*(1 - ze)*(xi + 1)
        shp[2] = -0.125*et*xi*ze*(1 - ze)*(et + 1)*(xi + 1)
        shp[3] = 0.125*et*xi*ze*(1 - xi)*(1 - ze)*(et + 1)
        shp[4] = 0.125*et*xi*ze*(1 - et)*(1 - xi)*(ze + 1)
        shp[5] = -0.125*et*xi*ze*(1 - et)*(xi + 1)*(ze + 1)
        shp[6] = 0.125*et*xi*ze*(et + 1)*(xi + 1)*(ze + 1)
        shp[7] = -0.125*et*xi*ze*(1 - xi)*(et + 1)*(ze + 1)
        shp[8] = 0.25*et*ze*(1 - et)*(1 - xi**2)*(1 - ze)
        shp[9] = 0.25*xi*ze*(1 - et**2)*(1 - xi)*(1 - ze)
        shp[10] = 0.25*et*xi*(1 - et)*(1 - xi)*(1 - ze**2)
        shp[11] = -0.25*xi*ze*(1 - et**2)*(1 - ze)*(xi + 1)
        shp[12] = -0.25*et*xi*(1 - et)*(1 - ze**2)*(xi + 1)
        shp[13] = -0.25*et*ze*(1 - xi**2)*(1 - ze)*(et + 1)
        shp[14] = 0.25*et*xi*(1 - ze**2)*(et + 1)*(xi + 1)
        shp[15] = -0.25*et*xi*(1 - xi)*(1 - ze**2)*(et + 1)
        shp[16] = -0.25*et*ze*(1 - et)*(1 - xi**2)*(ze + 1)
        shp[17] = -0.25*xi*ze*(1 - et**2)*(1 - xi)*(ze + 1)
        shp[18] = 0.25*xi*ze*(1 - et**2)*(xi + 1)*(ze + 1)
        shp[19] = 0.25*et*ze*(1 - xi**2)*(et + 1)*(ze + 1)
        shp[20] = -ze*(0.5 - 0.5*xi**2)*(1 - et**2)*(1 - ze)
        shp[21] = -et*(0.5 - 0.5*xi**2)*(1 - et)*(1 - ze**2)
        shp[22] = -xi*(0.5 - 0.5*et**2)*(1 - xi)*(1 - ze**2)
        shp[23] = xi*(0.5 - 0.5*et**2)*(1 - ze**2)*(xi + 1)
        shp[24] = et*(0.5 - 0.5*xi**2)*(1 - ze**2)*(et + 1)
        shp[25] = ze*(0.5 - 0.5*xi**2)*(1 - et**2)*(ze + 1)
        shp[26] = (1 - et**2)*(1 - xi**2)*(1 - ze**2)
        return shp

    # ...and their derivatives
    def shpd(self, xloc):
        xi, et, ze = xloc
        dshp = np.zeros((27, 3))
        dshp[0, 0] = 0.125*et*ze*(et - 1)*(2*xi - 1)*(ze - 1)
        dshp[0, 1] = 0.125*xi*ze*(2*et - 1)*(xi - 1)*(ze - 1)
        dshp[0, 2] = 0.125*et*xi*(et - 1)*(xi - 1)*(2*ze - 1)
        dshp[1, 0] = 0.125*et*ze*(et - 1)*(2*xi + 1)*(ze - 1)
        dshp[1, 1] = 0.125*xi*ze*(2*et - 1)*(xi + 1)*(ze - 1)
        dshp[1, 2] = 0.125*et*xi*(et - 1)*(xi + 1)*(2*ze - 1)
        dshp[2, 0] = 0.125*et*ze*(et + 1)*(2*xi + 1)*(ze - 1)
        dshp[2, 1] = 0.125*xi*ze*(2*et + 1)*(xi + 1)*(ze - 1)
        dshp[2, 2] = 0.125*et*xi*(et + 1)*(xi + 1)*(2*ze - 1)
        dshp[3, 0] = 0.125*et*ze*(et + 1)*(2*xi - 1)*(ze - 1)
        dshp[3, 1] = 0.125*xi*ze*(2*et + 1)*(xi - 1)*(ze - 1)
        dshp[3, 2] = 0.125*et*xi*(et + 1)*(xi - 1)*(2*ze - 1)
        dshp[4, 0] = 0.125*et*ze*(et - 1)*(2*xi - 1)*(ze + 1)
        dshp[4, 1] = 0.125*xi*ze*(2*et - 1)*(xi - 1)*(ze + 1)
        dshp[4, 2] = 0.125*et*xi*(et - 1)*(xi - 1)*(2*ze + 1)
        dshp[5, 0] = 0.125*et*ze*(et - 1)*(2*xi + 1)*(ze + 1)
        dshp[5, 1] = 0.125*xi*ze*(2*et - 1)*(xi + 1)*(ze + 1)
        dshp[5, 2] = 0.125*et*xi*(et - 1)*(xi + 1)*(2*ze + 1)
        dshp[6, 0] = 0.125*et*ze*(et + 1)*(2*xi + 1)*(ze + 1)
        dshp[6, 1] = 0.125*xi*ze*(2*et + 1)*(xi + 1)*(ze + 1)
        dshp[6, 2] = 0.125*et*xi*(et + 1)*(xi + 1)*(2*ze + 1)
        dshp[7, 0] = 0.125*et*ze*(et + 1)*(2*xi - 1)*(ze + 1)
        dshp[7, 1] = 0.125*xi*ze*(2*et + 1)*(xi - 1)*(ze + 1)
        dshp[7, 2] = 0.125*et*xi*(et + 1)*(xi - 1)*(2*ze + 1)
        dshp[8, 0] = -0.5*et*xi*ze*(et - 1)*(ze - 1)
        dshp[8, 1] = 0.25*ze*(1 - 2*et)*(xi**2 - 1)*(ze - 1)
        dshp[8, 2] = 0.25*et*(1 - 2*ze)*(et - 1)*(xi**2 - 1)
        dshp[9, 0] = 0.25*ze*(1 - 2*xi)*(et**2 - 1)*(ze - 1)
        dshp[9, 1] = -0.5*et*xi*ze*(xi - 1)*(ze - 1)
        dshp[9, 2] = 0.25*xi*(1 - 2*ze)*(et**2 - 1)*(xi - 1)
        dshp[10, 0] = 0.25*et*(1 - 2*xi)*(et - 1)*(ze**2 - 1)
        dshp[10, 1] = 0.25*xi*(1 - 2*et)*(xi - 1)*(ze**2 - 1)
        dshp[10, 2] = -0.5*et*xi*ze*(et - 1)*(xi - 1)
        dshp[11, 0] = 0.25*ze*(et**2 - 1)*(-2*xi - 1)*(ze - 1)
        dshp[11, 1] = -0.5*et*xi*ze*(xi + 1)*(ze - 1)
        dshp[11, 2] = 0.25*xi*(1 - 2*ze)*(et**2 - 1)*(xi + 1)
        dshp[12, 0] = 0.25*et*(et - 1)*(-2*xi - 1)*(ze**2 - 1)
        dshp[12, 1] = 0.25*xi*(1 - 2*et)*(xi + 1)*(ze**2 - 1)
        dshp[12, 2] = -0.5*et*xi*ze*(et - 1)*(xi + 1)
        dshp[13, 0] = -0.5*et*xi*ze*(et + 1)*(ze - 1)
        dshp[13, 1] = 0.25*ze*(-2*et - 1)*(xi**2 - 1)*(ze - 1)
        dshp[13, 2] = 0.25*et*(1 - 2*ze)*(et + 1)*(xi**2 - 1)
        dshp[14, 0] = 0.25*et*(et + 1)*(-2*xi - 1)*(ze**2 - 1)
        dshp[14, 1] = 0.25*xi*(-2*et - 1)*(xi + 1)*(ze**2 - 1)
        dshp[14, 2] = -0.5*et*xi*ze*(et + 1)*(xi + 1)
        dshp[15, 0] = 0.25*et*(1 - 2*xi)*(et + 1)*(ze**2 - 1)
        dshp[15, 1] = 0.25*xi*(-2*et - 1)*(xi - 1)*(ze**2 - 1)
        dshp[15, 2] = -0.5*et*xi*ze*(et + 1)*(xi - 1)
        dshp[16, 0] = -0.5*et*xi*ze*(et - 1)*(ze + 1)
        dshp[16, 1] = 0.25*ze*(1 - 2*et)*(xi**2 - 1)*(ze + 1)
        dshp[16, 2] = 0.25*et*(et - 1)*(xi**2 - 1)*(-2*ze - 1)
        dshp[17, 0] = 0.25*ze*(1 - 2*xi)*(et**2 - 1)*(ze + 1)
        dshp[17, 1] = -0.5*et*xi*ze*(xi - 1)*(ze + 1)
        dshp[17, 2] = 0.25*xi*(et**2 - 1)*(xi - 1)*(-2*ze - 1)
        dshp[18, 0] = 0.25*ze*(et**2 - 1)*(-2*xi - 1)*(ze + 1)
        dshp[18, 1] = -0.5*et*xi*ze*(xi + 1)*(ze + 1)
        dshp[18, 2] = 0.25*xi*(et**2 - 1)*(xi + 1)*(-2*ze - 1)
        dshp[19, 0] = -0.5*et*xi*ze*(et + 1)*(ze + 1)
        dshp[19, 1] = 0.25*ze*(-2*et - 1)*(xi**2 - 1)*(ze + 1)
        dshp[19, 2] = 0.25*et*(et + 1)*(xi**2 - 1)*(-2*ze - 1)
        dshp[20, 0] = 1.0*xi*ze*(et**2 - 1)*(ze - 1)
        dshp[20, 1] = 1.0*et*ze*(xi**2 - 1)*(ze - 1)
        dshp[20, 2] = 0.5*(et**2 - 1)*(xi**2 - 1)*(2*ze - 1)
        dshp[21, 0] = 1.0*et*xi*(et - 1)*(ze**2 - 1)
        dshp[21, 1] = 0.5*(2*et - 1)*(xi**2 - 1)*(ze**2 - 1)
        dshp[21, 2] = 1.0*et*ze*(et - 1)*(xi**2 - 1)
        dshp[22, 0] = 0.5*(et**2 - 1)*(2*xi - 1)*(ze**2 - 1)
        dshp[22, 1] = 1.0*et*xi*(xi - 1)*(ze**2 - 1)
        dshp[22, 2] = 1.0*xi*ze*(et**2 - 1)*(xi - 1)
        dshp[23, 0] = 0.5*(et**2 - 1)*(2*xi + 1)*(ze**2 - 1)
        dshp[23, 1] = 1.0*et*xi*(xi + 1)*(ze**2 - 1)
        dshp[23, 2] = 1.0*xi*ze*(et**2 - 1)*(xi + 1)
        dshp[24, 0] = 1.0*et*xi*(et + 1)*(ze**2 - 1)
        dshp[24, 1] = 0.5*(2*et + 1)*(xi**2 - 1)*(ze**2 - 1)
        dshp[24, 2] = 1.0*et*ze*(et + 1)*(xi**2 - 1)
        dshp[25, 0] = 1.0*xi*ze*(et**2 - 1)*(ze + 1)
        dshp[25, 1] = 1.0*et*ze*(xi**2 - 1)*(ze + 1)
        dshp[25, 2] = 0.5*(et**2 - 1)*(xi**2 - 1)*(2*ze + 1)
        dshp[26, 0] = -2*xi*(et**2 - 1)*(ze**2 - 1)
        dshp[26, 1] = -2*et*(xi**2 - 1)*(ze**2 - 1)
        dshp[26, 2] = -2*ze*(et**2 - 1)*(xi**2 - 1)
        return dshp

    # ...and their second derivatives
    def shpd2(self, xloc):
        xi, et, ze = xloc
        dshp2 = np.zeros((27, 3, 3))
        dshp2[0, 0, 0] = 0.25*et*ze*(et - 1)*(ze - 1)
        dshp2[0, 0, 1] = 0.125*ze*(2*et - 1)*(2*xi - 1)*(ze - 1)
        dshp2[0, 0, 2] = 0.125*et*(et - 1)*(2*xi - 1)*(2*ze - 1)
        dshp2[0, 1, 0] = 0.125*ze*(2*et - 1)*(2*xi - 1)*(ze - 1)
        dshp2[0, 1, 1] = 0.25*xi*ze*(xi - 1)*(ze - 1)
        dshp2[0, 1, 2] = 0.125*xi*(2*et - 1)*(xi - 1)*(2*ze - 1)
        dshp2[0, 2, 0] = 0.125*et*(et - 1)*(2*xi - 1)*(2*ze - 1)
        dshp2[0, 2, 1] = 0.125*xi*(2*et - 1)*(xi - 1)*(2*ze - 1)
        dshp2[0, 2, 2] = 0.25*et*xi*(et - 1)*(xi - 1)
        dshp2[1, 0, 0] = 0.25*et*ze*(et - 1)*(ze - 1)
        dshp2[1, 0, 1] = 0.125*ze*(2*et - 1)*(2*xi + 1)*(ze - 1)
        dshp2[1, 0, 2] = 0.125*et*(et - 1)*(2*xi + 1)*(2*ze - 1)
        dshp2[1, 1, 0] = 0.125*ze*(2*et - 1)*(2*xi + 1)*(ze - 1)
        dshp2[1, 1, 1] = 0.25*xi*ze*(xi + 1)*(ze - 1)
        dshp2[1, 1, 2] = 0.125*xi*(2*et - 1)*(xi + 1)*(2*ze - 1)
        dshp2[1, 2, 0] = 0.125*et*(et - 1)*(2*xi + 1)*(2*ze - 1)
        dshp2[1, 2, 1] = 0.125*xi*(2*et - 1)*(xi + 1)*(2*ze - 1)
        dshp2[1, 2, 2] = 0.25*et*xi*(et - 1)*(xi + 1)
        dshp2[2, 0, 0] = 0.25*et*ze*(et + 1)*(ze - 1)
        dshp2[2, 0, 1] = 0.125*ze*(2*et + 1)*(2*xi + 1)*(ze - 1)
        dshp2[2, 0, 2] = 0.125*et*(et + 1)*(2*xi + 1)*(2*ze - 1)
        dshp2[2, 1, 0] = 0.125*ze*(2*et + 1)*(2*xi + 1)*(ze - 1)
        dshp2[2, 1, 1] = 0.25*xi*ze*(xi + 1)*(ze - 1)
        dshp2[2, 1, 2] = 0.125*xi*(2*et + 1)*(xi + 1)*(2*ze - 1)
        dshp2[2, 2, 0] = 0.125*et*(et + 1)*(2*xi + 1)*(2*ze - 1)
        dshp2[2, 2, 1] = 0.125*xi*(2*et + 1)*(xi + 1)*(2*ze - 1)
        dshp2[2, 2, 2] = 0.25*et*xi*(et + 1)*(xi + 1)
        dshp2[3, 0, 0] = 0.25*et*ze*(et + 1)*(ze - 1)
        dshp2[3, 0, 1] = 0.125*ze*(2*et + 1)*(2*xi - 1)*(ze - 1)
        dshp2[3, 0, 2] = 0.125*et*(et + 1)*(2*xi - 1)*(2*ze - 1)
        dshp2[3, 1, 0] = 0.125*ze*(2*et + 1)*(2*xi - 1)*(ze - 1)
        dshp2[3, 1, 1] = 0.25*xi*ze*(xi - 1)*(ze - 1)
        dshp2[3, 1, 2] = 0.125*xi*(2*et + 1)*(xi - 1)*(2*ze - 1)
        dshp2[3, 2, 0] = 0.125*et*(et + 1)*(2*xi - 1)*(2*ze - 1)
        dshp2[3, 2, 1] = 0.125*xi*(2*et + 1)*(xi - 1)*(2*ze - 1)
        dshp2[3, 2, 2] = 0.25*et*xi*(et + 1)*(xi - 1)
        dshp2[4, 0, 0] = 0.25*et*ze*(et - 1)*(ze + 1)
        dshp2[4, 0, 1] = 0.125*ze*(2*et - 1)*(2*xi - 1)*(ze + 1)
        dshp2[4, 0, 2] = 0.125*et*(et - 1)*(2*xi - 1)*(2*ze + 1)
        dshp2[4, 1, 0] = 0.125*ze*(2*et - 1)*(2*xi - 1)*(ze + 1)
        dshp2[4, 1, 1] = 0.25*xi*ze*(xi - 1)*(ze + 1)
        dshp2[4, 1, 2] = 0.125*xi*(2*et - 1)*(xi - 1)*(2*ze + 1)
        dshp2[4, 2, 0] = 0.125*et*(et - 1)*(2*xi - 1)*(2*ze + 1)
        dshp2[4, 2, 1] = 0.125*xi*(2*et - 1)*(xi - 1)*(2*ze + 1)
        dshp2[4, 2, 2] = 0.25*et*xi*(et - 1)*(xi - 1)
        dshp2[5, 0, 0] = 0.25*et*ze*(et - 1)*(ze + 1)
        dshp2[5, 0, 1] = 0.125*ze*(2*et - 1)*(2*xi + 1)*(ze + 1)
        dshp2[5, 0, 2] = 0.125*et*(et - 1)*(2*xi + 1)*(2*ze + 1)
        dshp2[5, 1, 0] = 0.125*ze*(2*et - 1)*(2*xi + 1)*(ze + 1)
        dshp2[5, 1, 1] = 0.25*xi*ze*(xi + 1)*(ze + 1)
        dshp2[5, 1, 2] = 0.125*xi*(2*et - 1)*(xi + 1)*(2*ze + 1)
        dshp2[5, 2, 0] = 0.125*et*(et - 1)*(2*xi + 1)*(2*ze + 1)
        dshp2[5, 2, 1] = 0.125*xi*(2*et - 1)*(xi + 1)*(2*ze + 1)
        dshp2[5, 2, 2] = 0.25*et*xi*(et - 1)*(xi + 1)
        dshp2[6, 0, 0] = 0.25*et*ze*(et + 1)*(ze + 1)
        dshp2[6, 0, 1] = 0.125*ze*(2*et + 1)*(2*xi + 1)*(ze + 1)
        dshp2[6, 0, 2] = 0.125*et*(et + 1)*(2*xi + 1)*(2*ze + 1)
        dshp2[6, 1, 0] = 0.125*ze*(2*et + 1)*(2*xi + 1)*(ze + 1)
        dshp2[6, 1, 1] = 0.25*xi*ze*(xi + 1)*(ze + 1)
        dshp2[6, 1, 2] = 0.125*xi*(2*et + 1)*(xi + 1)*(2*ze + 1)
        dshp2[6, 2, 0] = 0.125*et*(et + 1)*(2*xi + 1)*(2*ze + 1)
        dshp2[6, 2, 1] = 0.125*xi*(2*et + 1)*(xi + 1)*(2*ze + 1)
        dshp2[6, 2, 2] = 0.25*et*xi*(et + 1)*(xi + 1)
        dshp2[7, 0, 0] = 0.25*et*ze*(et + 1)*(ze + 1)
        dshp2[7, 0, 1] = 0.125*ze*(2*et + 1)*(2*xi - 1)*(ze + 1)
        dshp2[7, 0, 2] = 0.125*et*(et + 1)*(2*xi - 1)*(2*ze + 1)
        dshp2[7, 1, 0] = 0.125*ze*(2*et + 1)*(2*xi - 1)*(ze + 1)
        dshp2[7, 1, 1] = 0.25*xi*ze*(xi - 1)*(ze + 1)
        dshp2[7, 1, 2] = 0.125*xi*(2*et + 1)*(xi - 1)*(2*ze + 1)
        dshp2[7, 2, 0] = 0.125*et*(et + 1)*(2*xi - 1)*(2*ze + 1)
        dshp2[7, 2, 1] = 0.125*xi*(2*et + 1)*(xi - 1)*(2*ze + 1)
        dshp2[7, 2, 2] = 0.25*et*xi*(et + 1)*(xi - 1)
        dshp2[8, 0, 0] = -0.5*et*ze*(et - 1)*(ze - 1)
        dshp2[8, 0, 1] = 0.5*xi*ze*(1 - 2*et)*(ze - 1)
        dshp2[8, 0, 2] = 0.5*et*xi*(1 - 2*ze)*(et - 1)
        dshp2[8, 1, 0] = -0.5*xi*ze*(2*et - 1)*(ze - 1)
        dshp2[8, 1, 1] = -0.5*ze*(xi**2 - 1)*(ze - 1)
        dshp2[8, 1, 2] = 0.25*(1 - 2*ze)*(2*et - 1)*(xi**2 - 1)
        dshp2[8, 2, 0] = -0.5*et*xi*(et - 1)*(2*ze - 1)
        dshp2[8, 2, 1] = 0.25*(1 - 2*et)*(xi**2 - 1)*(2*ze - 1)
        dshp2[8, 2, 2] = -0.5*et*(et - 1)*(xi**2 - 1)
        dshp2[9, 0, 0] = -0.5*ze*(et**2 - 1)*(ze - 1)
        dshp2[9, 0, 1] = -0.5*et*ze*(2*xi - 1)*(ze - 1)
        dshp2[9, 0, 2] = 0.25*(1 - 2*ze)*(et**2 - 1)*(2*xi - 1)
        dshp2[9, 1, 0] = 0.5*et*ze*(1 - 2*xi)*(ze - 1)
        dshp2[9, 1, 1] = -0.5*xi*ze*(xi - 1)*(ze - 1)
        dshp2[9, 1, 2] = 0.5*et*xi*(1 - 2*ze)*(xi - 1)
        dshp2[9, 2, 0] = 0.25*(1 - 2*xi)*(et**2 - 1)*(2*ze - 1)
        dshp2[9, 2, 1] = -0.5*et*xi*(xi - 1)*(2*ze - 1)
        dshp2[9, 2, 2] = -0.5*xi*(et**2 - 1)*(xi - 1)
        dshp2[10, 0, 0] = -0.5*et*(et - 1)*(ze**2 - 1)
        dshp2[10, 0, 1] = 0.25*(1 - 2*et)*(2*xi - 1)*(ze**2 - 1)
        dshp2[10, 0, 2] = -0.5*et*ze*(et - 1)*(2*xi - 1)
        dshp2[10, 1, 0] = 0.25*(1 - 2*xi)*(2*et - 1)*(ze**2 - 1)
        dshp2[10, 1, 1] = -0.5*xi*(xi - 1)*(ze**2 - 1)
        dshp2[10, 1, 2] = -0.5*xi*ze*(2*et - 1)*(xi - 1)
        dshp2[10, 2, 0] = 0.5*et*ze*(1 - 2*xi)*(et - 1)
        dshp2[10, 2, 1] = 0.5*xi*ze*(1 - 2*et)*(xi - 1)
        dshp2[10, 2, 2] = -0.5*et*xi*(et - 1)*(xi - 1)
        dshp2[11, 0, 0] = -0.5*ze*(et**2 - 1)*(ze - 1)
        dshp2[11, 0, 1] = -0.5*et*ze*(2*xi + 1)*(ze - 1)
        dshp2[11, 0, 2] = 0.25*(1 - 2*ze)*(et**2 - 1)*(2*xi + 1)
        dshp2[11, 1, 0] = 0.5*et*ze*(-2*xi - 1)*(ze - 1)
        dshp2[11, 1, 1] = -0.5*xi*ze*(xi + 1)*(ze - 1)
        dshp2[11, 1, 2] = 0.5*et*xi*(1 - 2*ze)*(xi + 1)
        dshp2[11, 2, 0] = 0.25*(et**2 - 1)*(-2*xi - 1)*(2*ze - 1)
        dshp2[11, 2, 1] = -0.5*et*xi*(xi + 1)*(2*ze - 1)
        dshp2[11, 2, 2] = -0.5*xi*(et**2 - 1)*(xi + 1)
        dshp2[12, 0, 0] = -0.5*et*(et - 1)*(ze**2 - 1)
        dshp2[12, 0, 1] = 0.25*(1 - 2*et)*(2*xi + 1)*(ze**2 - 1)
        dshp2[12, 0, 2] = -0.5*et*ze*(et - 1)*(2*xi + 1)
        dshp2[12, 1, 0] = 0.25*(2*et - 1)*(-2*xi - 1)*(ze**2 - 1)
        dshp2[12, 1, 1] = -0.5*xi*(xi + 1)*(ze**2 - 1)
        dshp2[12, 1, 2] = -0.5*xi*ze*(2*et - 1)*(xi + 1)
        dshp2[12, 2, 0] = 0.5*et*ze*(et - 1)*(-2*xi - 1)
        dshp2[12, 2, 1] = 0.5*xi*ze*(1 - 2*et)*(xi + 1)
        dshp2[12, 2, 2] = -0.5*et*xi*(et - 1)*(xi + 1)
        dshp2[13, 0, 0] = -0.5*et*ze*(et + 1)*(ze - 1)
        dshp2[13, 0, 1] = 0.5*xi*ze*(-2*et - 1)*(ze - 1)
        dshp2[13, 0, 2] = 0.5*et*xi*(1 - 2*ze)*(et + 1)
        dshp2[13, 1, 0] = -0.5*xi*ze*(2*et + 1)*(ze - 1)
        dshp2[13, 1, 1] = -0.5*ze*(xi**2 - 1)*(ze - 1)
        dshp2[13, 1, 2] = 0.25*(1 - 2*ze)*(2*et + 1)*(xi**2 - 1)
        dshp2[13, 2, 0] = -0.5*et*xi*(et + 1)*(2*ze - 1)
        dshp2[13, 2, 1] = 0.25*(-2*et - 1)*(xi**2 - 1)*(2*ze - 1)
        dshp2[13, 2, 2] = -0.5*et*(et + 1)*(xi**2 - 1)
        dshp2[14, 0, 0] = -0.5*et*(et + 1)*(ze**2 - 1)
        dshp2[14, 0, 1] = 0.25*(-2*et - 1)*(2*xi + 1)*(ze**2 - 1)
        dshp2[14, 0, 2] = -0.5*et*ze*(et + 1)*(2*xi + 1)
        dshp2[14, 1, 0] = 0.25*(2*et + 1)*(-2*xi - 1)*(ze**2 - 1)
        dshp2[14, 1, 1] = -0.5*xi*(xi + 1)*(ze**2 - 1)
        dshp2[14, 1, 2] = -0.5*xi*ze*(2*et + 1)*(xi + 1)
        dshp2[14, 2, 0] = 0.5*et*ze*(et + 1)*(-2*xi - 1)
        dshp2[14, 2, 1] = 0.5*xi*ze*(-2*et - 1)*(xi + 1)
        dshp2[14, 2, 2] = -0.5*et*xi*(et + 1)*(xi + 1)
        dshp2[15, 0, 0] = -0.5*et*(et + 1)*(ze**2 - 1)
        dshp2[15, 0, 1] = 0.25*(-2*et - 1)*(2*xi - 1)*(ze**2 - 1)
        dshp2[15, 0, 2] = -0.5*et*ze*(et + 1)*(2*xi - 1)
        dshp2[15, 1, 0] = 0.25*(1 - 2*xi)*(2*et + 1)*(ze**2 - 1)
        dshp2[15, 1, 1] = -0.5*xi*(xi - 1)*(ze**2 - 1)
        dshp2[15, 1, 2] = -0.5*xi*ze*(2*et + 1)*(xi - 1)
        dshp2[15, 2, 0] = 0.5*et*ze*(1 - 2*xi)*(et + 1)
        dshp2[15, 2, 1] = 0.5*xi*ze*(-2*et - 1)*(xi - 1)
        dshp2[15, 2, 2] = -0.5*et*xi*(et + 1)*(xi - 1)
        dshp2[16, 0, 0] = -0.5*et*ze*(et - 1)*(ze + 1)
        dshp2[16, 0, 1] = 0.5*xi*ze*(1 - 2*et)*(ze + 1)
        dshp2[16, 0, 2] = 0.5*et*xi*(et - 1)*(-2*ze - 1)
        dshp2[16, 1, 0] = -0.5*xi*ze*(2*et - 1)*(ze + 1)
        dshp2[16, 1, 1] = -0.5*ze*(xi**2 - 1)*(ze + 1)
        dshp2[16, 1, 2] = 0.25*(2*et - 1)*(xi**2 - 1)*(-2*ze - 1)
        dshp2[16, 2, 0] = -0.5*et*xi*(et - 1)*(2*ze + 1)
        dshp2[16, 2, 1] = 0.25*(1 - 2*et)*(xi**2 - 1)*(2*ze + 1)
        dshp2[16, 2, 2] = -0.5*et*(et - 1)*(xi**2 - 1)
        dshp2[17, 0, 0] = -0.5*ze*(et**2 - 1)*(ze + 1)
        dshp2[17, 0, 1] = -0.5*et*ze*(2*xi - 1)*(ze + 1)
        dshp2[17, 0, 2] = 0.25*(et**2 - 1)*(2*xi - 1)*(-2*ze - 1)
        dshp2[17, 1, 0] = 0.5*et*ze*(1 - 2*xi)*(ze + 1)
        dshp2[17, 1, 1] = -0.5*xi*ze*(xi - 1)*(ze + 1)
        dshp2[17, 1, 2] = 0.5*et*xi*(xi - 1)*(-2*ze - 1)
        dshp2[17, 2, 0] = 0.25*(1 - 2*xi)*(et**2 - 1)*(2*ze + 1)
        dshp2[17, 2, 1] = -0.5*et*xi*(xi - 1)*(2*ze + 1)
        dshp2[17, 2, 2] = -0.5*xi*(et**2 - 1)*(xi - 1)
        dshp2[18, 0, 0] = -0.5*ze*(et**2 - 1)*(ze + 1)
        dshp2[18, 0, 1] = -0.5*et*ze*(2*xi + 1)*(ze + 1)
        dshp2[18, 0, 2] = 0.25*(et**2 - 1)*(2*xi + 1)*(-2*ze - 1)
        dshp2[18, 1, 0] = 0.5*et*ze*(-2*xi - 1)*(ze + 1)
        dshp2[18, 1, 1] = -0.5*xi*ze*(xi + 1)*(ze + 1)
        dshp2[18, 1, 2] = 0.5*et*xi*(xi + 1)*(-2*ze - 1)
        dshp2[18, 2, 0] = 0.25*(et**2 - 1)*(-2*xi - 1)*(2*ze + 1)
        dshp2[18, 2, 1] = -0.5*et*xi*(xi + 1)*(2*ze + 1)
        dshp2[18, 2, 2] = -0.5*xi*(et**2 - 1)*(xi + 1)
        dshp2[19, 0, 0] = -0.5*et*ze*(et + 1)*(ze + 1)
        dshp2[19, 0, 1] = 0.5*xi*ze*(-2*et - 1)*(ze + 1)
        dshp2[19, 0, 2] = 0.5*et*xi*(et + 1)*(-2*ze - 1)
        dshp2[19, 1, 0] = -0.5*xi*ze*(2*et + 1)*(ze + 1)
        dshp2[19, 1, 1] = -0.5*ze*(xi**2 - 1)*(ze + 1)
        dshp2[19, 1, 2] = 0.25*(2*et + 1)*(xi**2 - 1)*(-2*ze - 1)
        dshp2[19, 2, 0] = -0.5*et*xi*(et + 1)*(2*ze + 1)
        dshp2[19, 2, 1] = 0.25*(-2*et - 1)*(xi**2 - 1)*(2*ze + 1)
        dshp2[19, 2, 2] = -0.5*et*(et + 1)*(xi**2 - 1)
        dshp2[20, 0, 0] = 1.0*ze*(et**2 - 1)*(ze - 1)
        dshp2[20, 0, 1] = 2.0*et*xi*ze*(ze - 1)
        dshp2[20, 0, 2] = 1.0*xi*(et**2 - 1)*(2*ze - 1)
        dshp2[20, 1, 0] = 2.0*et*xi*ze*(ze - 1)
        dshp2[20, 1, 1] = 1.0*ze*(xi**2 - 1)*(ze - 1)
        dshp2[20, 1, 2] = 1.0*et*(xi**2 - 1)*(2*ze - 1)
        dshp2[20, 2, 0] = 1.0*xi*(et**2 - 1)*(2*ze - 1)
        dshp2[20, 2, 1] = 1.0*et*(xi**2 - 1)*(2*ze - 1)
        dshp2[20, 2, 2] = 1.0*(et**2 - 1)*(xi**2 - 1)
        dshp2[21, 0, 0] = 1.0*et*(et - 1)*(ze**2 - 1)
        dshp2[21, 0, 1] = 1.0*xi*(2*et - 1)*(ze**2 - 1)
        dshp2[21, 0, 2] = 2.0*et*xi*ze*(et - 1)
        dshp2[21, 1, 0] = 1.0*xi*(2*et - 1)*(ze**2 - 1)
        dshp2[21, 1, 1] = 1.0*(xi**2 - 1)*(ze**2 - 1)
        dshp2[21, 1, 2] = 1.0*ze*(2*et - 1)*(xi**2 - 1)
        dshp2[21, 2, 0] = 2.0*et*xi*ze*(et - 1)
        dshp2[21, 2, 1] = 1.0*ze*(2*et - 1)*(xi**2 - 1)
        dshp2[21, 2, 2] = 1.0*et*(et - 1)*(xi**2 - 1)
        dshp2[22, 0, 0] = 1.0*(et**2 - 1)*(ze**2 - 1)
        dshp2[22, 0, 1] = 1.0*et*(2*xi - 1)*(ze**2 - 1)
        dshp2[22, 0, 2] = 1.0*ze*(et**2 - 1)*(2*xi - 1)
        dshp2[22, 1, 0] = 1.0*et*(2*xi - 1)*(ze**2 - 1)
        dshp2[22, 1, 1] = 1.0*xi*(xi - 1)*(ze**2 - 1)
        dshp2[22, 1, 2] = 2.0*et*xi*ze*(xi - 1)
        dshp2[22, 2, 0] = 1.0*ze*(et**2 - 1)*(2*xi - 1)
        dshp2[22, 2, 1] = 2.0*et*xi*ze*(xi - 1)
        dshp2[22, 2, 2] = 1.0*xi*(et**2 - 1)*(xi - 1)
        dshp2[23, 0, 0] = 1.0*(et**2 - 1)*(ze**2 - 1)
        dshp2[23, 0, 1] = 1.0*et*(2*xi + 1)*(ze**2 - 1)
        dshp2[23, 0, 2] = 1.0*ze*(et**2 - 1)*(2*xi + 1)
        dshp2[23, 1, 0] = 1.0*et*(2*xi + 1)*(ze**2 - 1)
        dshp2[23, 1, 1] = 1.0*xi*(xi + 1)*(ze**2 - 1)
        dshp2[23, 1, 2] = 2.0*et*xi*ze*(xi + 1)
        dshp2[23, 2, 0] = 1.0*ze*(et**2 - 1)*(2*xi + 1)
        dshp2[23, 2, 1] = 2.0*et*xi*ze*(xi + 1)
        dshp2[23, 2, 2] = 1.0*xi*(et**2 - 1)*(xi + 1)
        dshp2[24, 0, 0] = 1.0*et*(et + 1)*(ze**2 - 1)
        dshp2[24, 0, 1] = 1.0*xi*(2*et + 1)*(ze**2 - 1)
        dshp2[24, 0, 2] = 2.0*et*xi*ze*(et + 1)
        dshp2[24, 1, 0] = 1.0*xi*(2*et + 1)*(ze**2 - 1)
        dshp2[24, 1, 1] = 1.0*(xi**2 - 1)*(ze**2 - 1)
        dshp2[24, 1, 2] = 1.0*ze*(2*et + 1)*(xi**2 - 1)
        dshp2[24, 2, 0] = 2.0*et*xi*ze*(et + 1)
        dshp2[24, 2, 1] = 1.0*ze*(2*et + 1)*(xi**2 - 1)
        dshp2[24, 2, 2] = 1.0*et*(et + 1)*(xi**2 - 1)
        dshp2[25, 0, 0] = 1.0*ze*(et**2 - 1)*(ze + 1)
        dshp2[25, 0, 1] = 2.0*et*xi*ze*(ze + 1)
        dshp2[25, 0, 2] = 1.0*xi*(et**2 - 1)*(2*ze + 1)
        dshp2[25, 1, 0] = 2.0*et*xi*ze*(ze + 1)
        dshp2[25, 1, 1] = 1.0*ze*(xi**2 - 1)*(ze + 1)
        dshp2[25, 1, 2] = 1.0*et*(xi**2 - 1)*(2*ze + 1)
        dshp2[25, 2, 0] = 1.0*xi*(et**2 - 1)*(2*ze + 1)
        dshp2[25, 2, 1] = 1.0*et*(xi**2 - 1)*(2*ze + 1)
        dshp2[25, 2, 2] = 1.0*(et**2 - 1)*(xi**2 - 1)
        dshp2[26, 0, 0] = -2*(et**2 - 1)*(ze**2 - 1)
        dshp2[26, 0, 1] = 4*et*xi*(1 - ze**2)
        dshp2[26, 0, 2] = 4*xi*ze*(1 - et**2)
        dshp2[26, 1, 0] = 4*et*xi*(1 - ze**2)
        dshp2[26, 1, 1] = -2*(xi**2 - 1)*(ze**2 - 1)
        dshp2[26, 1, 2] = 4*et*ze*(1 - xi**2)
        dshp2[26, 2, 0] = 4*xi*ze*(1 - et**2)
        dshp2[26, 2, 1] = 4*et*ze*(1 - xi**2)
        dshp2[26, 2, 2] = -2*(et**2 - 1)*(xi**2 - 1)
        return dshp2


class Hexa278(Hexa2727):
    """
    27-noded hexahedra with 8 Gauss points
    """
    # Name used throughout fempy
    name = 'hexa27r'
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-1/np.sqrt(3), -1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3), -1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3), -1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3), -1/np.sqrt(3)],
                       [-1/np.sqrt(3), -1/np.sqrt(3), +1/np.sqrt(3)],
                       [+1/np.sqrt(3), -1/np.sqrt(3), +1/np.sqrt(3)],
                       [+1/np.sqrt(3), +1/np.sqrt(3), +1/np.sqrt(3)],
                       [-1/np.sqrt(3), +1/np.sqrt(3), +1/np.sqrt(3)]])
    gweights = np.array([1., 1., 1., 1., 1., 1., 1., 1.])
    # Face element type
    btype = Quad94


# Convenience definitions
etypes = {'point': Point10,
          'line2': Line21,
          'line3': Line32,
          'tria3': Tria31,
          'tria6': Tria63,
          'quad4': Quad44,
          'quad4r': Quad41,
          'quad8': Quad89,
          'quad8r': Quad84,
          'quad9': Quad99,
          'quad9r': Quad94,
          'tetr4': Tetr41,
          'tetr10': Tetr104,
          'hexa8': Hexa88,
          'hexa8r': Hexa81,
          'hexa20': Hexa2027,
          'hexa20r': Hexa208,
          'hexa27': Hexa2727,
          'hexa27r': Hexa278
          }

edims = {(0, 1):  etypes['point'],
         (1, 2):  etypes['line2'],
         (1, 3):  etypes['line3'],
         (2, 3):  etypes['tria3'],
         (2, 6):  etypes['tria6'],
         (2, 4):  etypes['quad4'],
         (2, 8):  etypes['quad8'],
         (2, 9):  etypes['quad9'],
         (3, 4):  etypes['tetr4'],
         (3, 10): etypes['tetr10'],
         (3, 8):  etypes['hexa8'],
         (3, 20):  etypes['hexa20'],
         (3, 27):  etypes['hexa27']
         }


def guess_etype(coors, conec, etype=None):
    enode = conec.shape[1] if len(conec.shape) == 2 else coors.domain.nenod
    ndime = coors.coors.shape[1] if hasattr(coors, 'coors') else coors.shape[1]
    if etype is not None:
        if isinstance(etype, str) and etype in etypes:  # element string
            try:
                etype = etypes[etype]()
            except KeyError:
                raise ValueError("Unknown element type: %s" % etype)
        elif isinstance(etype, int):  # etype is treated as edime
            try:
                etype = edims[(etype, enode)]()
            except KeyError:
                raise ValueError("%iD element with %i nodes not found!"
                                 % (etype, enode))
        else:  # element class or object is supposed
            import inspect
            if inspect.isclass(etype):
                etype = etype()
            assert enode == etype.nnode, \
                "Conec requires %s-node element but %s is defined on %s" \
                " nodes." % (enode, etype.__name__, etype.nnode)
    else:
        if enode == 1:  # point
            etype = Point10
        elif enode == 2:  # line2
            etype = Line21
        elif enode == 3:
            if len(np.intersect1d(conec[:, :2], conec[:, 2])) == 0:  # line3
                # TODO: doesn't work for single element...
                etype = Line32
            else:
                etype = Tria31
        elif enode == 4:  # quad4 or tetr4
            if ndime == 2:
                etype = Quad44
            else:
                # TODO, this is wrong for shells with quad elements!
                etype = Tetr41  # tetr4
        elif enode == 6:  # tria6
            etype = Tria63
        elif enode == 8:  # quad8 or hexa8
            if ndime == 2:
                etype = Quad89
            else:
                # TODO, this is wrong for shells with quad elements!
                etype = Hexa88
        elif enode == 9:  # quad9
            etype = Quad99
        elif enode == 10:  # tetr10
            etype = Tetr104
        elif enode == 20:  # hexa20
            etype = Hexa2027
        elif enode == 27:  # hexa27
            etype = Hexa2727
        else:
            raise ValueError("Element type is not recognized!")
        etype = etype()
    return etype


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
