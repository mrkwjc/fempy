# -*- coding: utf-8 -*-

import numpy as np
import scipy as sp
#from _core import inv123 # 5 times faster than np.linalg.inv

# indices: -1 - (m, n) node number
#          -2 - (i, j, k, l, a, b) spatial coordinates
#          -3 - (g) gauss point number


class BaseElement(object):
    """
    Finite element base class. Do not instantiate directly!

    Classes which inherit from this class should define:

        shpf     -  method returning values of shape functions at given
                    *local* point
        shpd     -  method returning derivatives of shape functions at given
                    *local* point
        gcoor    -  array of Gauss points in *local* coordinates
        gweights -  array of Gauss points' weights
    """

    def __init__(self, x=None, **kwargs):
        """
        x  -  array of global nodal coordinates [ndime x nnode]

        The following **attributes** are defined:

            ndime   -  space dimension
            nnode   -  number of element nodes
            ngauss  -  number of Gauss points
            gshp    -  array of values of shape functions at Gauss points
                       *locally* [ngauss, nnode]
            gshpd   -  array of derivatives of shape functions at Gauss points
                       *locally* [ngauss, nnode, ndime]
            cshp    -  array of values of shape functions at Gauss points
                       *globally* [ngauss, nnode]
            cshpd   -  array of derivatives of shape functions at Gauss points
                       *globally* [ngauss, ndime, nnode]
            jac     -  jacobian for each Gauss point [ngauss, ndime, ndime]
            jaci    -  inverse of jacobian [ngauss, ndime, ndime]
            detj    -  determinant of jacobian [ngauss]
            gvol    -  volumes associated with Gauss points [ngauss]
            vol     -  volume of the element
            b       -  "strain operator" array
                       [ngauss, nnode, ndime, ndime, ndime]
            ib      -  integrated "strain operator" array
                       [nnode, ndime, ndime, ndime]

        **Methods**:
            ke      -  generates "stiffness operator" array
        """
        self.gshp = np.array([self.shpf(xloc) for xloc in self.gcoors])
        self.gshpd = np.array([self.shpd(xloc) for xloc in self.gcoors])
        self.ngauss, self.nnode, self.ndime = self.gshpd.shape

        if x is not None:  # assuming it is coordinate array
            self.init(x, **kwargs)
        else:
            self.__dict__.update(kwargs)

    def init(self, x, **kwargs):
        assert x.shape == (self.nnode, self.ndime)  # Check x shape
        self.jac = np.einsum('ni, gnj -> gij', x, self.gshpd)
        self.detj = np.array([np.linalg.det(j) for j in self.jac])
        if np.any(self.detj <= 0):
            raise ValueError("Jacobian < 0")
        self.ijac = np.array([np.linalg.inv(j) for j in self.jac])
        #self.ijac = np.array([inv123(j, dj)
        #                     for j, dj in zip(self.jac, self.detj)])

        self.gvol = self.detj * self.gweights
        self.vol = self.gvol.sum()

        self.cshp = self.gshp  # einsum('in, gn -> gi', x, self.gshp)  # TODO
        self.cshpd = np.einsum('gij, gni -> gnj', self.ijac, self.gshpd)

        self.__dict__.update(kwargs)


    def norm(self, bx=None):
        """
        Calculates normal vector at Gauss points

        xx      -   nodal coordinates in self.ndime + 1 space (one dim more)

        Returns:
        xn      -   normal vector [ngauss, ndime]
        """
#        import _core
#        self.dxis, self.xnorm = _core.bdxis(self.gshpd[0].T, xx)
        if bx is None:
            xx = self.bx
        else:
            xx = bx
        jac = np.einsum('ni, gnj -> gij', xx, self.gshpd)
        if self.ndime == 1 and xx.shape[1] == 2:  # typical 2D case
            xn = np.einsum('gij, ik -> gk', jac, [[0, -1], [1, 0]])  # rot90
        elif self.ndime == 2 and xx.shape[1] == 3:  # typical 3D case
            xn = np.cross(jac[:, :, 0], jac[:, :, 1])
        return xn

    def isnorm(self, bx=None, gv=1.):
        """
        Integrates scalar boundary function to nodal *vectors*

        bx      -   nodal coordinates in self.ndime + 1 space (one dim more)
        gv      -   function values at nodes (usually the same)
        
        Returns:
        niv     -   integrated nodal values [nnode, ndime]
        """
        if isinstance(gv, (int, float)):  # if scalar make a list
            gv = [gv]*self.nnode
        xn = self.norm(bx)
#        import _core
#        self.pforce = _core.pforce(1., xn[0], self.gshp[0], self.gweights[0])
#        self.pforce += _core.pforce(1., xn[1], self.gshp[1], self.gweights[1])
#        self.pforce += _core.pforce(1., xn[2], self.gshp[2], self.gweights[2])
        ngv = np.einsum('gn, n -> gn', self.gshp, gv)
        niv = np.einsum('gn, gi, g -> ni', ngv, xn, self.gweights)
        return niv
    inorm = isnorm

#    def isnorm2(self, xx, gv):
#        """
#        Integrates scalar boundary function to nodal *scalars*
#
#        xx      -   nodal coordinates in self.ndime + 1 space (one dim more)
#        gv      -   function values at nodes (usually the same)
#        """
#        if isinstance(gv, (int, float)):  # if scalar make an array
#            gv = np.array([gv]*self.nnode)
#        xn = self.norm(xx)
#        gvol = np.array(map(np.linalg.norm, xn)) #*self.gweights
#        ngv = np.einsum('gn, n -> gn', self.gshp, gv)
#        niv = np.einsum('gn, g -> n', ngv, 1./gvol/1.5) #?????????? 
#        return niv

#def enorm(e, xx):
#    gshpd = np.array([e.shpd(xloc) for xloc in e.gcoors])
#    jac = np.einsum('ni, gnj -> gij', xx, gshpd)  #  jacobian
#    xn = np.cross(jac[:, :, 0], jac[:, :, 1])
#    return xn
#
#
#def ipnorm(e, xx, nvals):
#    gshp = np.array([e.shpf(xloc) for xloc in e.gcoors])
#    xn = enorm(e, xx)
#    gvals = np.einsum('gn, n, g -> gn', gshp, nvals, e.gweights)
#    invals = np.einsum('gn, gi -> ni', gvals, xn)
#    return invals


## Fortran code can run 30-40 times faster calculating jacobian!
#from _core import gradsh
#x = rand(2,6)
#def gradsh2(x):
#   return [gradsh(gshpdi, x.T) for gshpdi in gshpd]
# gradsh2(x)

#class Point1n1g(BaseElement):
#    """
#    Implements 2-noded line element with 1 Gauss points
#    """
#    # Shape functions...
#    def shpf(self, xloc):
#        return np.array(1.)
#
#    #...and their derivatives
#    def shpd(self, xloc):
#        return np.array(0)
#
#    #Coordinates and weights of Gauss points
#    gcoors = np.array([])
#    gweights = np.array(1.)

class Line2n1g(BaseElement):
    """
    Implements 2-noded line element with 1 Gauss points
    """
    # Shape functions...
    def shpf(self, xloc):
        xi, = xloc
        shp = np.zeros(2)
        shp[0] = 0.5*(1.0-xi)
        shp[1] = 0.5*(1.0+xi)
        return shp

    #...and their derivatives
    def shpd(self, xloc):
        xi, = xloc
        dshp = np.zeros((2, 1))
        dshp[0, 0] = -0.5
        dshp[1, 0] = 0.5
        return dshp

    #Coordinates and weights of Gauss points
    gcoors = np.array([[0.000000000000000]])
    gweights = np.array([2.])


class Line3n2g(BaseElement):
    """
    Implements 2-noded line element with 1 Gauss points
    """
    # Shape functions...
    def shpf(self, xloc):
        xi, = xloc
        shp = np.zeros(3)
        shp[0] = 0.5*xi*(xi-1.0)
        shp[1] = 0.5*xi*(xi+1.0)
        shp[2] = 1.0 - xi*xi
        return shp

    #...and their derivatives
    def shpd(self, xloc):
        xi, = xloc
        dshp = np.zeros((3, 1))
        dshp[0, 0] = xi-0.5
        dshp[1, 0] = xi+0.5
        dshp[2, 0] = -2.0*xi
        return dshp

    #Coordinates and weights of Gauss points
    gcoors = np.array([[-0.577350269189626], [0.577350269189626]])
    gweights = np.array([1., 1.])


class Tria3n1g(BaseElement):
    """
    Implements 3-noded triangular element with 1 Gauss point
    """
    # Shape functions...
    def shpf(self, xloc):
        xi, et = xloc
        shp = np.zeros(3)
        shp[0] = 1.-xi-et
        shp[1] = xi
        shp[2] = et
        return shp

    #...and their derivatives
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

    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.333333333333333, 0.333333333333333]])
    gweights = np.array([0.5])

    # Boundary element
    belem = Line2n1g


class Tria6n3g(BaseElement):
    """
    Implements 6-noded triangular element with 3 Gauss points
    """
    # Shape functions...
    def shpf(self, xloc):
        xi, et = xloc
        shp = np.zeros(6)
        shp[0] = 2.*(0.5-xi-et)*(1.-xi-et)
        shp[1] = xi*(2.*xi-1.)
        shp[2] = et*(2.*et-1.)
        shp[3] = 4.*xi*(1.-xi-et)
        shp[4] = 4.*xi*et
        shp[5] = 4.*et*(1.-xi-et)
        return shp

    #...and their derivatives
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

    # Coordinates and weights of Gauss points
    gcoors = np.array([[0.166666666666667, 0.166666666666667],
                       [0.666666666666667, 0.166666666666667],
                       [0.166666666666667, 0.666666666666667]])
    gweights = np.array([0.166666666666666, 0.166666666666666,
                         0.166666666666666])

    # Boundary element
    belem = Line3n2g


class Tetr4n1g(BaseElement):
    """
    Implements 4-noded tetrahedra element with 1 Gauss points
    """
    # Shape functions...
    def shpf(self, xloc):
        xi, et, ze = xloc
        shp = np.zeros(4)
        shp[0] = 1.-xi-et-ze
        shp[1] = xi
        shp[2] = et
        shp[3] = ze
        return shp

    #...and their derivatives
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

    #Coordinates and weights of Gauss points
    gcoors = \
        np.array([[0.250000000000000, 0.250000000000000, 0.250000000000000]])
    gweights = np.array([0.166666666666667])

    # Boundary element
    belem = Tria3n1g


class Tetr10n4g(BaseElement):
    """
    Implements 10-noded tetrahedra element with 4 Gauss points
    """
    # Shape functions...
    def shpf(self, xloc):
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

    #...and their derivatives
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

    #Coordinates and weights of Gauss points
    gcoors = \
        np.array([[0.138196601125011, 0.138196601125011, 0.138196601125011],
                  [0.585410196624968, 0.138196601125011, 0.138196601125011],
                  [0.138196601125011, 0.585410196624968, 0.138196601125011],
                  [0.138196601125011, 0.138196601125011, 0.585410196624968]])
    gweights = \
        np.array([0.041666666666667, 0.041666666666667, 0.041666666666667,
                  0.041666666666667])

    # Boundary element
    belem = Tria6n3g


###################################
#class Beam2n1g(Line2n1g):
#    def init(self, x, **kwargs):
#        assert x.shape == (self.nnode, self.ndime+1)  # Check x shape
#        self.jac = np.einsum('ni, gnj -> gij', x, self.gshpd)
#        self.detj = np.array([np.linalg.norm(j.T[0]) for j in self.jac])  # !!!
#        if np.any(self.detj <= 0):
#            raise ValueError("Jacobian = 0")
#        self.gvol = self.detj * self.gweights
#        self.vol = self.gvol.sum()
#        cosa = np.array([j/dj for j, dj in zip(self.jac, self.detj)])
#        sina = np.sqrt(1 - cosa**2)
#        self.cosa = cosa
#        self.sina = sina        
#        self.cshp = np.einsum('ni, gn -> gni', x, self.gshp)
#        self.cshpd1 = np.einsum('gij, gnj -> gnj', self.cosa, self.gshpd)
#        self.cshpd2 = np.einsum('gij, gnj -> gnj', self.sina, self.gshpd)
#        self.cshpd = np.append(self.cshpd1, self.cshpd2)
#        self.__dict__.update(kwargs)

class Beam2n1g(Line3n2g):
    def init(self, x, **kwargs):
        self.ndime = 2
        assert x.shape == (self.nnode, self.ndime)  # Check x shape
        self.tang = np.einsum('ni, gnj, g -> gi', x, self.gshpd, self.gweights)
        self.gvol = np.array([np.linalg.norm(t) for t in self.tang])
        if np.any(self.gvol) < 1e-7:  # TODO needed global tolerance?
            raise ValueError("Length = 0")
        self.vol = self.gvol.sum()

        self.cshp = np.einsum('ni, gn -> gni', x, self.gshp)
        self.cshps = np.einsum('gni -> gi', self.cshp)

        cosa = self.tang[:, 0]/self.gvol
        sina = np.sqrt(1 - cosa*cosa)
        self.cosa = cosa
        self.sina = sina
        self.cshpd = np.zeros((self.ngauss, self.nnode, self.ndime))
        self.cshpd[..., 0] = np.einsum('g, gnj -> gn', cosa, self.gshpd)
        self.cshpd[..., 1] = np.einsum('g, gnj -> gn', sina, self.gshpd)
        self.cshpds = np.einsum('ni, gnj -> gnij', x, self.cshpd)
        self.cshpds = np.einsum('gnij -> gij', self.cshpds)
        self.__dict__.update(kwargs)
###################################

# Testing
if __name__ == '__main__':
    # Create Tria6n3g element
    # take some coordinates
    x0 = np.array([[0, 0], [2, 0], [0, 2], [1, 0], [1, 1], [0, 1.]])/2
    alpha = np.deg2rad(25)
    R = np.array([[np.cos(alpha), -np.sin(alpha)],
                  [np.sin(alpha),  np.cos(alpha)]])
    x = np.einsum('ij, nj -> ni', R, (x0+10.)*2)  # rotate, move, scale a bit
    # create element
    e = Tria6n3g(x)
    # shape funstions some tests
    print e.shpf([0, 0])
    print e.shpf([1, 0])
    print e.shpf([0, 1])
    print e.shpf([0.5, 0])
    print e.shpf([0.5, 0.5])
    print e.shpf([0, 0.5])


    # TODO. Move to proper place!
#    # Strain testing
#    # generate small displacements vector
#    u = sp.rand(6, 2)/10.
#    # calculate strain
#    uij = np.einsum('ni, gnj -> gij', u, e.cshpd)
#    uji = np.einsum('nj, gni -> gij', u, e.cshpd)
#    eps = 0.5*(uij + uji)
#    # calculate strain with "strain operator" b
#    eps2 = np.einsum('nk, gnkij -> gij', u, e.b)
#    # TEST IT
#    # this is quiet if arrays are equal
#    np.testing.assert_almost_equal(eps, eps2)
#
#    # Integrated strain testing (integrated b matrix --> FOR RVE)
#    ieps = np.einsum('gij, g, g -> ij', eps, e.detj, e.gweights)
#    ieps2 = np.einsum('nk, nkij -> ij', u, e.ib)
#    # TEST IT
#    np.testing.assert_almost_equal(ieps, ieps2)
#
#    # Stiffness matrix integration test
#    # elastic tensor (generally could be different for each Gauss point)
#    c = np.zeros((e.ndime,)*4)
#    lam = 1.
#    mu = 0.1
#    for i in xrange(e.ndime):
#        for j in xrange(e.ndime):
#            c[i, i, j, j] += lam
#            c[j, i, j, i] += mu
#            c[j, i, i, j] += mu
#    k = e.ke(c)
#    # TEST IT
#    print k.shape
#    kt = np.einsum('mnij -> nmji', k)  # transposed
#    np.testing.assert_almost_equal(k, kt)  # test for symmetry



    # This rotates stiffness properly:
    #print einsum('ij, jk, kl', R.T, ike[3,1], R)
    # This gives nodal forces in element:
    #print einsum('mnij, jm -> in', ike, u)

    # Speed testing
    # matrix creation and stiffness calculation
    #%timeit Tria6n3g(x)
    #%timeit e.ke(c)

#     Create other elements
    x3_2d = np.array([[0., 0.], [1., 0.], [0., 1.]])
    e3_2d = Tria3n1g(x3_2d)

    x10_3d = np.array([[0.0378376, -0.0326851, 0.0060657],
                       [0.0353553, -0.0353553, 0.0000000],
                       [0.0331691, -0.037414, 0.00617272],
                       [0.0270804, -0.0317071, 0.0000000],
                       [0.0366212, -0.0340424, 0.00303285],
                       [0.0342774, -0.0364013, 0.00308636],
                       [0.0355822, -0.035127, 0.00611921],
                       [0.032459, -0.0321961, 0.00303285],
                       [0.0312179, -0.0335312, 0.0000000],
                       [0.0301248, -0.0345606, 0.00308636]])
    e10_3d = Tetr10n4g(x10_3d)

    x4_3d = np.array([[-0.0360863, 0.0346089, 0.0914278],
                      [-0.0390916, 0.0311745, 0.1000000],
                      [-0.0419472, 0.0272109, 0.091066],
                      [-0.0269108, 0.0269108, 0.100000]])
    e4_3d = Tetr4n1g(x4_3d)

    x2_1d = np.array([[2.], [5.]])
    e2_1d = Line2n1g(x2_1d)

    x3_1d = np.array([[2.], [8.], [5.]])
    e3_1d = Line3n2g(x3_1d)
