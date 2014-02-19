# -*- coding: utf-8 -*-

import numpy as np
import shape
#import inspect


class Element(object):
    """Base class for finite elements.

    """
    tol = 1e-7

    def __init__(self, x=None, **kwargs):
        """
        Parameters
        ----------
        shp : Shape
            Class or its instance with shape functions
        x : array_like, optional
            Coordinates of nodes
        kwargs : dict, optional
            Optional attributes of the class
        """
#        if inspect.isclass(shp):
#            shp = shp()
#        self.__check_shape(shp)
#        self.shp = shp
        if x is not None:
            self.update(x, **kwargs)
        else:
            self.x = x
            self.__dict__.update(kwargs)

    @property
    def gx(self):
        return np.einsum('ni, gn -> gi', self.x, self.cshp)

    @property
    def gxd(self):
        return np.einsum('ni, gnj -> gij', self.x, self.cshpd)

    def __check_shape(self, shp):
        pass


class Solid(Element):
    """Base class for 1D, 2D and 3D solid elements.

    """
    def update(self, x, **kwargs):
        shp = self.shp
        assert x.shape == (shp.nnode, shp.ndime)  # Check x shape
        jac = np.einsum('ni, gnj -> gij', x, shp.gshpd)
        detj = np.linalg.det(jac)
        if np.any(detj <= self.tol):
            raise ValueError("Determinant of jacobian <= 0")
        gvol = detj * shp.gweights
        vol = gvol.sum()
        ijac = np.linalg.inv(jac)
        cshp = shp.gshp
        cshpd = np.einsum('gij, gni -> gnj', ijac, shp.gshpd)

        self.x = x.copy()  # Copy to make sure this is unique object...
        self.jac = jac
        self.detj = detj
        self.gvol = gvol
        self.vol = vol
        self.ijac = ijac
        self.cshp = cshp
        self.cshpd = cshpd
        self.__dict__.update(kwargs)

    @property
    def b(self):
        ng = self.shp.ngauss
        nn = self.shp.nnode
        nd = self.shp.ndime
        b = np.zeros((ng, nn, nd, nd, nd))
        uij = 0.5*self.cshpd
        for i in range(nd):
            b[..., i, i, :] += uij
            b[..., i, :, i] += uij
        return b


class SolidLine21(Solid):
    shp = shape.Line21()


class SolidLine32(Solid):
    shp = shape.Line32()


class SolidTria31(Solid):
    shp = shape.Tria31()


class SolidTria63(Solid):
    shp = shape.Tria63()


class SolidTetr41(Solid):
    shp = shape.Tetr41()


class SolidTetr104(Solid):
    shp = shape.Tetr104()


# Face elements
class Face(Element):
    def inorm(self, gv = 1.):
        """
        Integrates scalar boundary normal function to nodal *vectors*
    
        gv      -   function values at nodes (usually the same)
        
        Returns:
        niv     -   integrated nodal values [nnode, ndime]
        """
        if isinstance(gv, (int, float)):  # if scalar make a list
            gv = [gv]*self.shp.nnode
        ngv = np.einsum('gn, n -> gn', self.shp.gshp, gv)
        niv = np.einsum('gn, gi -> ni', ngv, self.n)
        return niv


class Face2D(Face):
    """Base class for 2D face element.

    2D face elements are intended to be used as boundary elements for
    2D solids.
    """
    __rot90 = np.array([[0, 1], [-1, 0]])  # clockwise (for outward normal)

    def update(self, x, **kwargs):
        shp = self.shp
        assert x.shape == (shp.nnode, 2)  # Check x shape
        t = np.einsum('ni, gnj, g -> gi', x, shp.gshpd, shp.gweights)
        n = np.einsum('gi, ki -> gk', t, self.__rot90)
        gvol = np.linalg.norm(t, axis=1)
        if np.any(gvol < self.tol):
            raise ValueError("Length = 0")
        vol = gvol.sum()
        cshp = shp.gshp
        cs = t/gvol
        cshpd = np.einsum('gi, gnj -> gni', cs, shp.gshpd)

        self.x = x
        self.t = t
        self.n = n
        self.gvol = gvol
        self.vol = vol
        self.cshp = cshp
        self.cs = cs
        self.cshpd = cshpd
        self.__dict__.update(kwargs)

    def __check_shape(self, shp):
        assert shp.ndime == 1


class Face2DLine21(Face2D):
    shp = shape.Line21()


class Face2DLine32(Face2D):
    shp = shape.Line32()


class Face3D(Face):
    """Class for 3D face element.

    3D face elements are intended to be used as boundary elements for
    3D solids.
    """
    def update(self, x, **kwargs):
        shp = self.shp
        assert x.shape == (shp.nnode, 3)  # Check x shape
        t = np.einsum('ni, gnj -> gij', x, shp.gshpd)
        t0 = t[..., 0]
        t1 = t[..., 1]
        n = np.cross(t0, t1)
        nnorm = np.linalg.norm(n, axis=1)
        if np.any(nnorm < self.tol):
            raise ValueError("Normal length = 0")
        gvol = nnorm * shp.gweights
        vol = gvol.sum()
        jac = np.zeros((shp.ngauss, 3, 3))
        jac[..., :2] = t
        jac[..., 2] = n/nnorm
        ijac = np.linalg.inv(jac)
        cshp = shp.gshp
        cshpd = np.einsum('gij, gnj -> gni', ijac[..., :2], shp.gshpd)  # test!

        self.x = x
        self.t0 = t0*shp.gweights
        self.t1 = t1*shp.gweights
        self.n = n*shp.gweights
        self.gvol = gvol
        self.vol = vol
        self.cshp = cshp
        self.cshpd = cshpd
        self.__dict__.update(kwargs)

    def __check_shape(self, shp):
        assert shp.ndime == 2


class Face3DTria31(Face3D):
    shp = shape.Tria31()


class Face3DTria63(Face3D):
    shp = shape.Tria63()


# Dummy point element
class Point1(Element):
    shp = None

    def update(self, x, **kwargs):
        assert x.shape in [(1,), (2,), (3,)]
        self.x = x.copy()

    @property
    def gx(self):
        return self.x

    @property
    def gxd(self):
        return None

###################################
# Testing
import pytest


class TestSolid:
    def strain_check(self, e):
        # generate small displacements vector
        import scipy as sp
        u = sp.rand(e.shp.nnode, e.shp.ndime)/10.
        # calculate strain
        uij = np.einsum('ni, gnj -> gij', u, e.cshpd)
        uji = np.einsum('nj, gni -> gij', u, e.cshpd)
        eps = 0.5*(uij + uji)
        # calculate strain with "strain operator" b
        eps2 = np.einsum('nk, gnkij -> gij', u, e.b)
        # TEST IT
        # this is quiet if arrays are equal
        np.testing.assert_almost_equal(eps, eps2)

    def test_line21(self):
        x = np.array([[2.], [5.]])
        e = SolidLine21(x)
        np.testing.assert_almost_equal(e.gx, [[3.5]])
        self.strain_check(e)
        x[0, 0] = 5.
        with pytest.raises(ValueError):
            e.update(x)

    def test_line32(self):
        x = np.array([[2.], [8.], [5.]])
        e = SolidLine32(x)
        self.strain_check(e)
        x[0, 0] = 5.
        with pytest.raises(ValueError):
            e.update(x)

    def test_tria31(self):
        x = np.array([[0., 0.], [1., 0.], [0., 1.]])
        e = SolidTria31(x)
        np.testing.assert_almost_equal(e.gx, [[1/3., 1/3.]])
        self.strain_check(e)
        x[0, 0] = 5.
        with pytest.raises(ValueError):
            e.update(x)

    def test_tria63(self):
        x0 = np.array([[0, 0], [2, 0], [0, 2], [1, 0], [1, 1], [0, 1.]])/2.
        alpha = np.deg2rad(25)
        R = np.array([[np.cos(alpha), -np.sin(alpha)],
                      [np.sin(alpha),  np.cos(alpha)]])
        x = np.einsum('ij, nj -> ni', R, (x0+10.)*2)  # rotate, move, scale
        e = SolidTria63(x0)
        e.update(x)
        self.strain_check(e)
        x0[0, 0] = 5.
        with pytest.raises(ValueError):
            e.update(x0)

    def test_tetr41(self):
        x = np.array([[-0.0360863, 0.0346089, 0.0914278],
                      [-0.0390916, 0.0311745, 0.1000000],
                      [-0.0419472, 0.0272109, 0.0910660],
                      [-0.0269108, 0.0269108, 0.1000000]])
        e = SolidTetr41(x)
        self.strain_check(e)
        x[0, 0] = -5.
        with pytest.raises(ValueError):
            e.update(x)

    def test_tetr104(self):
        from shape import Tetr104
        x = np.array([[0.0378376, -0.0326851, 0.0060657],
                      [0.0353553, -0.0353553, 0.0000000],
                      [0.0331691, -0.037414, 0.00617272],
                      [0.0270804, -0.0317071, 0.0000000],
                      [0.0366212, -0.0340424, 0.00303285],
                      [0.0342774, -0.0364013, 0.00308636],
                      [0.0355822, -0.035127, 0.00611921],
                      [0.032459, -0.0321961, 0.00303285],
                      [0.0312179, -0.0335312, 0.0000000],
                      [0.0301248, -0.0345606, 0.00308636]])
        e = SolidTetr104(x)
        self.strain_check(e)
        x[0, 0] = 5.
        with pytest.raises(ValueError):
            e.update(x)


class TestFace2D:
    def test_line21(self):
        x = np.array([[2., 0], [5., 0]])
        e = Face2DLine21(x)
        np.testing.assert_almost_equal(e.gx, [[3.5, 0.]])
        np.testing.assert_almost_equal(e.t, [[3., 0]])
        np.testing.assert_almost_equal(e.n, [[0., -3]])
        assert round(e.vol - 3., 7) == 0
        x[0, 0] = 5.
        with pytest.raises(ValueError):
            e.update(x)

    def test_line32(self):
        from shape import Line32
        x = np.array([[2., 0.], [8., 0.], [5., 0.]])
        e = Face2DLine32(x)
        np.testing.assert_almost_equal(e.t, [[3., 0], [3, 0]])
        np.testing.assert_almost_equal(e.n, [[0., -3], [0, -3]])
        assert round(e.vol - 6., 7) == 0
        x[0, 0] = 8.
        x[2, 0] = 8.
        with pytest.raises(ValueError):
            e.update(x)


class TestFace3D:
    def test_tria31(self):
        x = np.array([[1., 0., 0.], [0., 1., 0], [0., 0., 1.]])
        e = Face3DTria31(x)
        np.testing.assert_almost_equal(e.gx, [[1/3., 1/3., 1/3.]])
        a = np.sqrt(2)
        np.testing.assert_almost_equal(e.gvol, [a**2 * (np.sqrt(3)/4.)])
        np.testing.assert_almost_equal(e.n, [[0.5, 0.5, 0.5]])
        with pytest.raises(AssertionError):
            x = np.array([[1., 0.], [0., 1.], [0., 0.]])
            e = Face3DTria31(x)

    def test_line32(self):
        x = np.array([[1, 0, 0.], [0., 1., 0.], [0., 0., 1.],
                      [0.5, 0.5, 0.], [0., 0.5, 0.5], [0.5, 0., 0.5]])
        e = Face3DTria63(x)
        np.testing.assert_almost_equal(e.gx,
                                       [[0.66666667, 0.16666667, 0.16666667],
                                        [0.16666667, 0.66666667, 0.16666667],
                                        [0.16666667, 0.16666667, 0.66666667]])
        a = np.sqrt(2)
        np.testing.assert_almost_equal(e.gvol, [a**2 * (np.sqrt(3)/12.)]*3)
        np.testing.assert_almost_equal(e.n,
                                       [[0.16666667, 0.16666667, 0.16666667],
                                        [0.16666667, 0.16666667, 0.16666667],
                                        [0.16666667, 0.16666667, 0.16666667]])
        with pytest.raises(AssertionError):
            x = np.array([[0, 0], [2, 0], [0, 2], [1, 0], [1, 1], [0, 1.]])/2.
            e = Face3DTria63(x)


if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file
