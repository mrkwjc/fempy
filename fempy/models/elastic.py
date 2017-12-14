# -*- coding: utf-8 -*-
"""
Created on Wed May 18 12:07:58 2016

@author: mwojc
"""
from fempy.models.models import Model
from fempy.fields.nfields import nVector, nScalar
from fempy.fields.gfields import gField, gScalar, gVector
from fempy.fields.gfields import gTensor, gTensor3, gTensor4
from fempy.fields.operators import dot, grad, operator, onboundary, nabla
from fempy.fields.operators import qform, lform, integrate, ongauss
from fempy.fields.algebra import transpose, tensordot
import fempy.solvers.linear as linear
import numpy as np


def lame2cijkl(lam, mu, ndime=3):
    """
    Works for 3D and plain strain
    """
    lam = np.asarray(lam, dtype=np.float)
    mu = np.asarray(mu, dtype=np.float)
    assert lam.shape == mu.shape
    cijkl = np.zeros(lam.shape + (ndime,)*4)
    for i in xrange(ndime):
        for j in xrange(ndime):
            cijkl[..., i, i, j, j] += lam
            cijkl[..., j, i, j, i] += mu
            cijkl[..., j, i, i, j] += mu
    return cijkl


def ev2cijkl(E, v, ndime=3):
    """
    Works for 3D and plain strain
    """
    E = np.asarray(E, dtype=np.float)
    v = np.asarray(v, dtype=np.float)
    assert E.shape == v.shape
    lam = (E*v)/((1.+v)*(1.-2.*v))
    mu = E/(2*(1.+v))
    return lame2cijkl(lam, mu, ndime)


class LinearElastic(Model):
    default_solver = linear.DirectSolver

    def init(self, *args, **kwargs):
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.u = nVector(d)           # displacement
        self.f = nVector(d)           # explicit right hand side forces
        self.bcs = nVector(d, False)  # Dirichlet boundary conditions
        # on domain integration points
        self._cijkl = gTensor4(d)     # material tensor
        self.rho = gScalar(d)         # material density
        self.gravity = gVector(d)     # gravity vector
        # on boundary integration points
        self.p = gScalar(b)           # normal pressures on boundary
        self.t = gScalar(b)           # tangential pressures on boundary
        if d.ndime == 3:
            self.t = gField(b, [0, 0.])
        self.q = gVector(b)           # pressures on global coordinates

        # displacement is our unknown
        self.lhs = self.u

    def lame(self, lam, mu, egroups=None):
        cijkl = lame2cijkl(lam, mu, ndime=self.domain.ndime)
        if egroups is None:
            self._cijkl[:] = cijkl
        else:
            self._cijkl[egroups] = cijkl

    def ev(self, E, v, egroups=None):
        cijkl = ev2cijkl(E, v, ndime=self.domain.ndime)
        if egroups is None:
            self._cijkl[:] = cijkl
        else:
            self._cijkl[egroups] = cijkl

    @property
    def cijkl(self):
        return self._cijkl

    @property
    def rhs(self):
        u = self.u
        b = self.domain.boundary
        # Assemble body forces - weight
        weight = dot(self.rho, self.gravity)
        fw = lform(weight, operator(u))
        # Assemble normal boundary pressures
        npress = dot(b.normal, self.p)
        fn = lform(npress, operator(onboundary(u)))
        # Assemble tangential boundary pressures
        tpress = dot(b.tangent, self.t)
        ft = lform(tpress, operator(onboundary(u)))
        # Assemble surface pressures defined directly on Cartesian coordinates
        fq = lform(self.q, operator(onboundary(u)))
        return self.f + fw + fn + ft + fq

    @property
    def jac(self):
        # Assemble stiffness matrix
        u = self.lhs
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        return qform(self.cijkl, bu, bu)  # the same trial and test

    @property
    def eps(self):
        du = grad(self.u)
        eps = 0.5*(du + transpose(du))
        return eps

    @property
    def rot(self):
        du = grad(self.u)
        rot = 0.5*(du - transpose(du))
        return rot

    @property
    def sigma(self):
        sigma = tensordot(self.cijkl, self.eps)
        return sigma

    @property
    def lop(self):
        return integrate(self.sigma)


class LinearElastic3D(LinearElastic):
    def init(self, *args, **kwargs):
        nd = self.domain.ndime
        ed = self.domain.etype.ndime
        assert nd == 3 and ed == 3, "3D domain is required"
        LinearElastic.init(self, **kwargs)


class LinearElastic2D(LinearElastic):
    def init(self, *args, **kwargs):
        nd = self.domain.ndime
        ed = self.domain.etype.ndime
        assert nd == 2 and ed == 2, "2D domain is required"
        LinearElastic.init(self, **kwargs)


class PlaneStrain(LinearElastic2D):
    @property
    def sigmaz(self):
        eps = self.eps
        c0011 = self.cijkl[..., 0, 0, 1, 1]
        eps00 = eps[..., 0, 0]
        eps11 = eps[..., 1, 1]
        sig33 = c0011 * (eps00 + eps11)
        return gScalar(self.domain, sig33)


class PlaneStress(LinearElastic2D):
    @property
    def cijkl(self):
        cijkl = self._cijkl.copy()
        c0011 = cijkl[..., 0, 0, 1, 1]
        c0000 = cijkl[..., 0, 0, 0, 0]
        corr = (c0011**2)/c0000
        cijkl[..., 0, 0, 0, 0] -= corr
        cijkl[..., 0, 0, 1, 1] -= corr
        cijkl[..., 1, 1, 0, 0] -= corr
        cijkl[..., 1, 1, 1, 1] -= corr
        return cijkl

    @property
    def epsz(self):
        eps = self.eps
        c0000 = self.cijkl[..., 0, 0, 0, 0]
        c0011 = self.cijkl[..., 0, 0, 1, 1]
        eps00 = eps[..., 0, 0]
        eps11 = eps[..., 1, 1]
        eps33 = -(c0011/c0000) * (eps00 + eps11)
        return gScalar(self.domain, eps33)


class Axisymmetry(PlaneStrain):
    def init(self, *args, **kwargs):
        PlaneStrain.init(self, **kwargs)
        axis = kwargs.pop('axis', 'auto')
        self.domain.axis = axis
        self.bcs['axis', 0] = True  # fix horizontal disp

    @property
    def radius(self):
        return self.domain.radius
        #radius = self.domain.gcoors[..., 0] - self.axis
        #return gScalar(self.domain, radius)

    @property
    def epsz(self):
        epsz = ongauss(self.u)[..., 0] / self.radius
        return gScalar(self.domain, epsz)

    @property
    def sigmaz(self):
        eps = self.eps
        epsx = eps[..., 0, 0]
        epsy = eps[..., 1, 1]
        epsz = self.epsz
        sigmaz = self.cijkl[..., 0, 0, 1, 1] * (epsx + epsy) + \
            self.cijkl[..., 1, 1, 1, 1] * epsz
        return gScalar(self.domain, sigmaz)

    @property
    def sigma(self):
        sigma = tensordot(self.cijkl, self.eps)
        dsigma = self.cijkl[..., 0, 0, 1, 1] * self.epsz
        sigma[..., 0, 0] += dsigma
        sigma[..., 1, 1] += dsigma
        return sigma

    @property
    def lop(self):
        # Integrate in-plane stresses
        sigma = self.sigma
        integral = integrate(sigma)
        # Must add sigmaz contribution to first equation
        integralz = lform(self.sigmaz/self.radius)
        integral[..., 0] += integralz
        return integral

    @property
    def jac(self):
        # This is rather tricky (multi-physics like) part :)
        u = self.u
        ou = operator(u)[..., 0]  # u_0 operator
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))
        gvol = self.domain.gvol
        radius = self.radius
        # Plane strain part
        k1 = np.einsum('egmaij, egijkl, egnbkl, eg -> emanb',
                       bu, self.cijkl, bu, gvol)
        # Sigmaz contribution
        c0011 = self.cijkl[..., 0, 0, 1, 1]/radius
        # contribution of epsz on sigmax and sigmay
        ctheta = gTensor(self.domain)
        ctheta[..., 0, 0] = c0011
        ctheta[..., 1, 1] = c0011
        k2 = qform(ctheta, bu, ou)
        k3 = qform(ctheta, ou, bu)
#        k2 = np.einsum('egmaij, egij, egnb, eg -> emanb',
#                       bu, ctheta, ou, gvol)
#        # contribution of epsx and epsy on sigmz
#        k3 = np.einsum('egma, egij, egnbij, eg -> emanb',
#                       ou, ctheta, bu, gvol)
        # diagonal part of epsz contribution (epsz on sigz)
        ctheta = gScalar(self.domain)
        ctheta[:] = self.cijkl[..., 1, 1, 1, 1]/radius**2
        # qform(ctheta, ou, ou)
        k4 = np.einsum('egma, eg, egnb, eg -> emanb',
                       ou, ctheta, ou, gvol)
        # Assemble matrix
        i, j = u.eij
        shape = (u.nsize, u.nsize)
        k = (k1+k4).ravel()
        i = i.ravel()
        j = j.ravel()
        from scipy import sparse
        K = sparse.coo_matrix((k, (i, j)), shape=shape).tocsc()
        return K + k2 + k3


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
