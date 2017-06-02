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
    def init(self, domain, **kwargs):
        self.domain = domain
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.u = nVector(d)           # unknown displacements
        self.f = nVector(d)           # right hand side forces
        self.res = nVector(d)         # residuals
        self.bc = nVector(d, False)  # Dirichlet boundary conditions
        # on domain integration points
        self.cijkl = gTensor4(d)      # material tensor
        self.rho = gScalar(d)         # material density
        self.gravity = gVector(d)     # gravity vector
        # on boundary integration points
        if b is not None:
            self.p = gScalar(b)           # normal pressures on boundary
            self.t = gScalar(b)           # tangential pressures on boundary
            if d.ndime == 3:
                self.t = gField(b, [0, 0.])
            self.q = gVector(b)           # pressures on global coordinates
        # change default solver to direct solver
        from fempy.solvers.linear import DirectSolver
        self.lsolver = DirectSolver()

    def lame(self, lam, mu, egroups=None):
        cijkl = lame2cijkl(lam, mu, ndime=self.domain.ndime)
        if egroups is None:
            self.cijkl[:] = cijkl
        else:
            self.cijkl[egroups] = cijkl

    def ev(self, E, v, egroups=None):
        cijkl = ev2cijkl(E, v, ndime=self.domain.ndime)
        if egroups is None:
            self.cijkl[:] = cijkl
        else:
            self.cijkl[egroups] = cijkl

    @property
    def lhs(self):
        return self.u

    @property
    def bcs(self):
        return self.bc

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
    def sigma(self):
        sigma = tensordot(self.cijkl, self.eps)
        return sigma

    @property
    def lop(self):
        return integrate(self.sigma)

    # change default solve method to lsolve
    def solve(self, **opts):
        return self.lsolve(**opts)


class LinearElastic3D(LinearElastic):
    def init(self, domain, **kwargs):
        nd = domain.ndime
        ed = domain.etype.ndime
        assert nd == 3 and ed == 3, "3D domain is required"
        LinearElastic.init(self, domain, **kwargs)


class LinearElastic2D(LinearElastic):
    def init(self, domain, **kwargs):
        nd = domain.ndime
        ed = domain.etype.ndime
        assert nd == 2 and ed == 2, "2D domain is required"
        LinearElastic.init(self, domain, **kwargs)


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
    def cijkl2(self):
        cijkl2 = self.cijkl.copy()
        c0011 = cijkl2[..., 0, 0, 1, 1]
        c0000 = cijkl2[..., 0, 0, 0, 0]
        corr = (c0011**2)/c0000
        cijkl2[..., 0, 0, 0, 0] -= corr
        cijkl2[..., 0, 0, 1, 1] -= corr
        cijkl2[..., 1, 1, 0, 0] -= corr
        cijkl2[..., 1, 1, 1, 1] -= corr
        return cijkl2

    @property
    def jac(self):
        # Assemble stiffness matrix
        u = self.lhs
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))      # small strain operator
        return qform(self.cijkl2, bu, bu)  # the same trial and test

    @property
    def sigma(self):
        sigma = tensordot(self.cijkl2, self.eps)
        return sigma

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
    def init(self, domain, **kwargs):
        PlaneStrain.init(self, domain, **kwargs)
        # Set axis of symmetry as minimum x coordinate
        self.axis = self.domain.coors[..., 0].min()
        # Set domain thickness for integration integration
        self.domain.thickness[:] = 2 * np.pi * self.radius  # This can evolve?
        # Fix axis of symmetry horizontally if necessary
        dx = self.domain.coors[..., 0] - self.axis
        tol = np.spacing(dx)*2
        self.domain.ngroups['axis'] = dx < tol
        self.bcs[dx < tol, 0] = True
        # Prepare boundary
        # if domain.boundary is not None:
        radiusb = self.domain.boundary.gcoors[..., 0] - self.axis
        self.domain.boundary.cross[:] = 2 * np.pi * radiusb
        self.radiusn = nScalar(self.domain, dx)

    @property
    def radius(self):
        radius = self.domain.gcoors[..., 0] - self.axis
        return gScalar(self.domain, radius)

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
        ou = operator(u)
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))
        gvol = self.domain.gvol
        radius = self.radius
        # Plane strain part
        # qform(cijkl, bu, bu)
        k1 = np.einsum('egmaij, egijkl, egnbkl, eg -> emanb',
                       bu, self.cijkl, bu, gvol)
        # Sigmaz contribution
        c0011 = self.cijkl[..., 0, 0, 1, 1]/radius
        # contribution of epsz on sigmax and sigmay
        ctheta = gTensor3(self.domain)
        ctheta[..., 0, 0, 0] = c0011
        ctheta[..., 0, 1, 1] = c0011
        k2 = np.einsum('egmai, egijk, egnbjk, eg -> emanb',
                       ou, ctheta, bu, gvol)
        # contribution of epsx and epsy on sigmz
        ctheta[:] = 0
        ctheta[..., 0, 0, 0] = c0011
        ctheta[..., 1, 1, 0] = c0011
        k3 = np.einsum('egmajk, egjki, egnbi, eg -> emanb',
                       bu, ctheta, ou, self.domain.gvol)
        # diagonal part of epsz contribution (epsz on sigz)
        ctheta = gTensor(self.domain)
        ctheta[..., 0, 0] = self.cijkl[..., 1, 1, 1, 1]/radius**2
        # qform(ctheta, ou, ou)
        k4 = np.einsum('egmai, egij, egnbj, eg -> emanb',
                       ou, ctheta, ou, gvol)
        # Assemble matrix
        i, j = u.eij
        shape = (u.nsize, u.nsize)
        k = (k1 + k2 + k3 + k4).ravel()
        i = i.ravel()
        j = j.ravel()
        from scipy import sparse
        K = sparse.coo_matrix((k, (i, j)), shape=shape).tocsc()
        return K

#    @property
#    def rhs(self):
#        rhs = super(Axisymmetry, self).rhs
#        rhs['axis'] = rhs['axis']/2.
#        return rhs


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
