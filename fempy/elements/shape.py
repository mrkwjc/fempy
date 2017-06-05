# -*- coding: utf-8 -*-
"""
Created on Mon Feb 10 16:20:15 2014

@author: mwojc
"""
import numpy as np


def geval(shp, shpd, gcoors, shpd2=None):
    """
    Evaluates shape functions at Gauss points.
    Each shape functions class should call this function.
    """
    gshp = np.array([shp(xloc) for xloc in gcoors])
    gshpd = np.array([shpd(xloc) for xloc in gcoors])
    ngauss, nnode, ndime = gshpd.shape
    if shpd2 is not None:
        gshpd2 = np.array([shpd2(xloc) for xloc in gcoors])
    else:
        gshpd2 = None
    return gshp, gshpd, gshpd2, ngauss, nnode, ndime


def neval(ncoors, gcoors):
    gni = np.array([ncoors - gi for gi in gcoors])
    gn = np.linalg.norm(gni, axis=-1)  # distance
    gn = 1/gn**3  # not normalized weights
    n = gn.sum(0)
    gn = gn/n  # normalized weights
#    gn[gn>gn.min(0)] = 0
#    gn[gn.nonzero()] = 1.
#    gn /= gn.sum(0)
    return gn


class Shape(object):
    pass


class Point10(Shape):
    """
    1-node dummy point element
    """
    # Shape functions...
    def shp(xloc):
        shp = np.zeros(1)
        shp[0] = 1.
        return shp

    # ...and their derivatives
    def shpd(xloc):
        dshp = np.array(()).reshape((1, 0))
        return dshp

    # Conec list
    conec = np.array([0])
    # Inversed conec list
    iconec = np.array([0])
    # Face ordering
    faces = None
    # Face element type
    btype = None
    # Coordinates of nodes
    ncoors = np.array([[0.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.000000000000000]])
    gweights = np.array([1.])
    # Evaluate at Gauss points (this line *must* sit here)
    gshp, gshpd, gshpd2, ngauss, nnode, ndime = geval(shp, shpd, gcoors)
    # Calculate nodal weights for recovery fields from Gauss points to nodes
    nweights = np.array([1.])


class Line21(Shape):
    """
    2-noded line with 1 Gauss point
    """
    # Shape functions...
    def shp(xloc):
        xi, = xloc
        shp = np.zeros(2)
        shp[0] = 0.5*(1.0-xi)
        shp[1] = 0.5*(1.0+xi)
        return shp

    # ...and their derivatives
    def shpd(xloc):
        xi, = xloc
        dshp = np.zeros((2, 1))
        dshp[0, 0] = -0.5
        dshp[1, 0] = 0.5
        return dshp

    # Conec list
    conec = np.array([0, 1])
    # Inversed conec list
    iconec = np.array([1, 0])
    # Face ordering
    faces = np.array([[0], [1]])
    # Face element type
    btype = Point10
    # Coordinates of nodes
    ncoors = np.array([[-1.], [1.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.000000000000000]])
    gweights = np.array([2.])
    # Evaluate at Gauss points (this line *must* sit here)
    gshp, gshpd, gshpd2, ngauss, nnode, ndime = geval(shp, shpd, gcoors)
    # Calculate nodal weights for recovery fields from Gauss points to nodes
    nweights = neval(ncoors, gcoors)


class Line32(Shape):
    """
    3-noded line with 2 Gauss points
    """
    # Shape functions...
    def shp(xloc):
        xi, = xloc
        shp = np.zeros(3)
        shp[0] = 0.5*xi*(xi-1.0)
        shp[1] = 0.5*xi*(xi+1.0)
        shp[2] = 1.0 - xi*xi
        return shp

    # ...and their derivatives
    def shpd(xloc):
        xi, = xloc
        dshp = np.zeros((3, 1))
        dshp[0, 0] = xi-0.5
        dshp[1, 0] = xi+0.5
        dshp[2, 0] = -2.0*xi
        return dshp

    # ...and their second derivatives
    def shpd2(xloc):
        xi, = xloc
        dshp2 = np.zeros((3, 1, 1))
        dshp2[0, 0, 0] = 1.
        dshp2[1, 0, 0] = 1.
        dshp2[2, 0, 0] = -2.
        return dshp2

    # Conec list
    conec = np.array([0, 1, 2])
    # Inversed conec list
    iconec = np.array([1, 0, 2])
    # Face ordering
    faces = np.array([[0], [1]])
    # Face element type
    btype = Point10
    # Coordinates of nodes
    ncoors = np.array([[-1.], [1.], [0.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[-0.577350269189626], [0.577350269189626]])
    gweights = np.array([1., 1.])
    # Evaluate at Gauss points (this line *must* sit here)
    gshp, gshpd, gshpd2, ngauss, nnode, ndime = geval(shp, shpd, gcoors, shpd2)
    # Calculate nodal weights for recovery fields from Gauss points to nodes
    nweights = neval(ncoors, gcoors)


class Tria31(Shape):
    """
    3-noded triangule with 1 Gauss point
    """
    # Shape functions...
    def shp(xloc):
        xi, et = xloc
        shp = np.zeros(3)
        shp[0] = 1.-xi-et
        shp[1] = xi
        shp[2] = et
        return shp

    # ...and their derivatives
    def shpd(xloc):
        xi, et = xloc
        dshp = np.zeros((3, 2))
        dshp[0, 0] = -1.
        dshp[1, 0] = 1.
        dshp[2, 0] = 0.
        dshp[0, 1] = -1.
        dshp[1, 1] = 0.
        dshp[2, 1] = 1.
        return dshp

    # Conec list
    conec = np.array([0, 1, 2])
    # Inversed conec list
    iconec = np.array([2, 1, 0])
    # Face ordering
    faces = np.array([[0, 1], [1, 2], [2, 0]])
    # Face element type
    btype = Line21
    # Coordinates of nodes
    ncoors = np.array([[0., 0.], [1., 0.], [0., 1.]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.333333333333333, 0.333333333333333]])
    gweights = np.array([0.5])
    # Evaluate at Gauss points (this line *must* sit here)
    gshp, gshpd, gshpd2, ngauss, nnode, ndime = geval(shp, shpd, gcoors)
    # Calculate nodal weights for recovery fields from Gauss points to nodes
    nweights = neval(ncoors, gcoors)

#    nshp = np.asarray([shp(xloc) for xloc in ncoors])
#    assert np.allclose(nshp, np.eye(nnode))


class Tria63(Shape):
    """
    6-noded triangle with 3 Gauss points
    """
    # Shape functions...
    def shp(xloc):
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
    def shpd(xloc):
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
    def shpd2(xloc):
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

    # Conec list
    conec = np.array([0, 1, 2, 3, 4, 5])
    # Inversed conec list
    iconec = np.array([1, 0, 2, 3, 5, 4])
    # Face ordering
    faces = np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]])
    # Face element type
    btype = Line32
    # Coordinates of nodes
    ncoors = np.array([[0., 0.], [1., 0.], [0., 1.],
                       [.5, 0.], [.5, .5], [0., .5]])
    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.166666666666667, 0.166666666666667],
                       [0.666666666666667, 0.166666666666667],
                       [0.166666666666667, 0.666666666666667]])
    gweights = np.array([0.166666666666666, 0.166666666666666,
                         0.166666666666666])
    # Evaluate at Gauss points (this line *must* sit here)
    gshp, gshpd, gshpd2, ngauss, nnode, ndime = geval(shp, shpd, gcoors, shpd2)
    # Calculate nodal weights for recovery fields from Gauss points to nodes
    nweights = neval(ncoors, gcoors)

#    nshp = np.asarray([shp(xloc) for xloc in ncoors])
#    assert np.allclose(nshp, np.eye(nnode))


class Tetr41(Shape):
    """
    4-noded tetrahedra with 1 Gauss points
    """
    # Shape functions...
    def shp(xloc):
        xi, et, ze = xloc
        shp = np.zeros(4)
        shp[0] = 1.-xi-et-ze
        shp[1] = xi
        shp[2] = et
        shp[3] = ze
        return shp

    # ...and their derivatives
    def shpd(xloc):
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

    # Conec list
    conec = np.array([0, 1, 2, 3])
    # Inversed conec list
    iconec = np.array([1, 0, 3, 2])
    # Face ordering
    faces = np.array([[0, 1, 3], [1, 2, 3], [2, 0, 3], [0, 2, 1]])
    # Face element type
    btype = Tria31
    # Coordinates of nodes
    ncoors = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
    # Coordinates and weights of Gauss points
    gcoors = \
        np.array([[0.250000000000000, 0.250000000000000, 0.250000000000000]])
    gweights = np.array([0.166666666666667])
    # Evaluate at Gauss points (this line *must* sit here)
    gshp, gshpd, gshpd2, ngauss, nnode, ndime = geval(shp, shpd, gcoors)
    # Calculate nodal weights for recovery fields from Gauss points to nodes
    nweights = neval(ncoors, gcoors)

#    nshp = np.asarray([shp(xloc) for xloc in ncoors])
#    assert np.allclose(nshp, np.eye(nnode))


class Tetr104(Shape):
    """
    10-noded tetrahedra with 4 Gauss points
    """
    # Shape functions...
    def shp(xloc):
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
        shp[8] = 4.*xi*ze
        shp[9] = 4.*et*ze
        return shp

    # ...and their derivatives
    def shpd(xloc):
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
        dshp[8, 0] = 4.*ze
        dshp[9, 0] = 0.
        dshp[0, 1] = 1.-4.*(1.-xi-et-ze)
        dshp[1, 1] = 0.
        dshp[2, 1] = 4.*et-1.
        dshp[3, 1] = 0.
        dshp[4, 1] = -4.*xi
        dshp[5, 1] = 4.*xi
        dshp[6, 1] = 4.*(1.-xi-2.*et-ze)
        dshp[7, 1] = -4.*ze
        dshp[8, 1] = 0.
        dshp[9, 1] = 4.*ze
        dshp[0, 2] = 1.-4.*(1.-xi-et-ze)
        dshp[1, 2] = 0.
        dshp[2, 2] = 0.
        dshp[3, 2] = 4.*ze-1.
        dshp[4, 2] = -4.*xi
        dshp[5, 2] = 0.
        dshp[6, 2] = -4.*et
        dshp[7, 2] = 4.*(1.-xi-et-2.*ze)
        dshp[8, 2] = 4.*xi
        dshp[9, 2] = 4.*et
        return dshp

    # ...and their second derivatives
    def shpd2(xloc):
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
        dshp2[8, 2, 0] = 4.
        dshp2[9, 2, 0] = 0.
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
        dshp2[8, 2, 1] = 0.
        dshp2[9, 2, 1] = 4.
        dshp2[0, 0, 2] = 4.
        dshp2[1, 0, 2] = 0.
        dshp2[2, 0, 2] = 0.
        dshp2[3, 0, 2] = 0.
        dshp2[4, 0, 2] = -4.
        dshp2[5, 0, 2] = 0.
        dshp2[6, 0, 2] = 0.
        dshp2[7, 0, 2] = -4.
        dshp2[8, 0, 2] = 4.
        dshp2[9, 0, 2] = 0.
        dshp2[0, 1, 2] = 4.
        dshp2[1, 1, 2] = 0.
        dshp2[2, 1, 2] = 0.
        dshp2[3, 1, 2] = 0.
        dshp2[4, 1, 2] = 0.
        dshp2[5, 1, 2] = 0.
        dshp2[6, 1, 2] = -4.
        dshp2[7, 1, 2] = -4.
        dshp2[8, 1, 2] = 0.
        dshp2[9, 1, 2] = 4.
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

    # Conec list
    conec = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9])
    # Inversed conec list
    iconec = np.array([1, 0, 3, 2, 4, 7, 8, 5, 6, 9])
    # Face ordering
    faces = np.array([[0, 1, 3, 4, 8, 7], [1, 2, 3, 5, 9, 8],
                      [2, 0, 3, 6, 7, 9], [0, 2, 1, 6, 5, 4]])
    # Face element type
    btype = Tria63
    # Coordinates of nodes
    ncoors = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                       [.5, 0., 0.], [.5, .5, 0.], [0., .5, 0.],
                       [0., 0., .5], [.5, 0., .5], [0., .5, .5]])
    # Coordinates and weights of Gauss points
    gcoors = \
        np.array([[0.138196601125011, 0.138196601125011, 0.138196601125011],
                  [0.585410196624968, 0.138196601125011, 0.138196601125011],
                  [0.138196601125011, 0.585410196624968, 0.138196601125011],
                  [0.138196601125011, 0.138196601125011, 0.585410196624968]])
    gweights = \
        np.array([0.041666666666667, 0.041666666666667, 0.041666666666667,
                  0.041666666666667])
    # Evaluate at Gauss points (this line *must* sit here)
    gshp, gshpd, gshpd2, ngauss, nnode, ndime = geval(shp, shpd, gcoors, shpd2)
    # Calculate nodal weights for recovery fields from Gauss points to nodes
    nweights = neval(ncoors, gcoors)

#    nshp = np.asarray([shp(xloc) for xloc in ncoors])
#    assert np.allclose(nshp, np.eye(nnode))


etypes = {'point': Point10,
          'line2': Line21,
          'line3': Line32,
          'tria3': Tria31,
          'tria6': Tria63,
          'tetr4': Tetr41,
          'tetr10': Tetr104}

edims = {(0, 1):  Point10,
         (1, 2):  Line21,
         (1, 3):  Line32,
         (2, 3):  Tria31,
         (2, 6):  Tria63,
         (3, 4):  Tetr41,
         (3, 10): Tetr104
         }


def guess_etype(coors, conec, etype=None):
    enode = conec.shape[1]
    if isinstance(etype, Shape):
        assert enode == etype.nnode, \
            "Conec requires %s-node element but %s is defined on %s" \
            " nodes." % (enode, etype.__name__, etype.nnode)
        return etype
    try:
        if issubclass(etype, Shape):
            assert enode == etype.nnode, \
                "Conec requires %s-node element but %s is defined on %s" \
                " nodes." % (enode, etype.__name__, etype.nnode)
            return etype
    except TypeError:
        pass
    if isinstance(etype, str) and etype in etypes:
        return etypes[etype]
    if isinstance(etype, int):  # etype is treated as edime
        try:
            return edims[(etype, enode)]
        except KeyError:
            raise ValueError("%iD element with %i nodes not found!"
                             % (etype, enode))
    if etype is None:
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
        elif enode == 4:
            etype = Tetr41  # tetr4
        elif enode == 6:  # tria6
            etype = Tria63
        elif enode == 10:  # tetr10
            etype = Tetr104
        else:
            raise ValueError("Element type is not recognized!")
        return etype
    raise ValueError("Unknown element type: %s" % etype)


if __name__ == '__main__':
    from fempy import Domain
    from fempy.elements.shape import *
#    coors = np.array([[0., 0.], [1., 0.], [0., 1.],
#                      [.5, 0.], [.5, .5], [0., .5]])
#    # conec = np.array([[0, 1, 3], [1, 2, 4], [2, 0, 5]])
#    conec = np.array([[0, 1, 2, 3, 4, 5]])
#    d = Domain(coors, conec)
#    np.allclose(d.vol, 0.5)
#    iconec = np.array([[1, 0, 2, 3, 5, 4]])
#    di = Domain(coors, iconec)
#    np.allclose(di.vol, 0.5)

    coors = np.array([[0., 0.], [1., 0.], [0., 1.]])
    conec = np.array([[0, 1, 2]])
    d = Domain(coors, conec, etype=Tria31())
    np.allclose(d.vol, 0.5)
    iconec = np.array([[0, 2, 1]])
    el = Tria31()
    el.gshpd = el.gshpd.copy()
    el.gshpd[:] = d.etype.gshpd[:, iconec]
    di = Domain(coors, iconec, etype=el)
    np.allclose(di.vol, 0.5)
