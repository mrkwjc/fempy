# -*- coding: utf-8 -*-
"""
Created on Wed May 18 12:07:58 2016

@author: mwojc
"""
from fempy.models.model import Model
from fempy.fields.nfields import nVector
from fempy.fields.gfields import gField, gScalar, gVector
from fempy.fields.gfields import gTensor, gTensor4
from fempy.fields.operators import grad, operator, onboundary, nabla
from fempy.fields.operators import qform, lform, integrate, ongauss
from fempy.fields.operators import BaseOperator
from fempy.fields.algebra import dot, transpose, tensordot
import fempy.solvers.linear as linear
from fempy.backends import np


def lame2cijkl(lam, mu, ndime=3):
    """
    Works for 3D and plain strain
    """
    lam = np.asarray(lam, dtype=float)
    mu = np.asarray(mu, dtype=float)
    assert lam.shape == mu.shape
    cijkl = np.zeros(lam.shape + (ndime,)*4)
    for i in range(ndime):
        for j in range(ndime):
            cijkl[..., i, i, j, j] += lam
            cijkl[..., j, i, j, i] += mu
            cijkl[..., j, i, i, j] += mu
    return cijkl


def ev2cijkl(E, v, ndime=3):
    """
    Works for 3D and plain strain
    """
    E = np.asarray(E, dtype=float)
    v = np.asarray(v, dtype=float)
    assert E.shape == v.shape
    lam = (E*v)/((1.+v)*(1.-2.*v))
    mu = E/(2*(1.+v))
    return lame2cijkl(lam, mu, ndime)


def orthotropic_cijkl(E1, E2, E3, v12, v13, v23, G12, G13, G23):
    E1 = np.asarray(E1)
    cijkl = np.zeros(E1.shape + (3,)*4)
    v21 = v12*E1/E2
    v31 = v13*E1/E3
    v32 = v23*E2/E3
    D = (1 - v12*v21 - v23*v32 - v31*v13 - 2*v12*v23*v31)/(E1*E2*E3)
    i0, i1, i2 = 0, 1, 2
    cijkl[..., i0, i0, i0, i0] = (1 - v23*v32)/(E2*E3*D)
    cijkl[..., i1, i1, i1, i1] = (1 - v13*v31)/(E1*E3*D)
    cijkl[..., i2, i2, i2, i2] = (1 - v12*v21)/(E1*E2*D)
    cijkl[..., i0, i0, i1, i1] = (v12 + v13*v32)/(E2*E3*D)
    cijkl[..., i1, i1, i0, i0] = cijkl[..., i0, i0, i1, i1]
    cijkl[..., i0, i0, i2, i2] = (v13 + v12*v23)/(E2*E3*D)
    cijkl[..., i2, i2, i0, i0] = cijkl[..., i0, i0, i2, i2]
    cijkl[..., i1, i1, i2, i2] = (v23 + v21*v13)/(E1*E3*D)
    cijkl[..., i2, i2, i1, i1] = cijkl[..., i1, i1, i2, i2]
    cijkl[..., i0, i1, i0, i1] = G12
    cijkl[..., i0, i1, i1, i0] = G12
    cijkl[..., i1, i0, i0, i1] = G12
    cijkl[..., i1, i0, i1, i0] = G12
    cijkl[..., i0, i2, i0, i2] = G13
    cijkl[..., i0, i2, i2, i0] = G13
    cijkl[..., i2, i0, i0, i2] = G13
    cijkl[..., i2, i0, i2, i0] = G13
    cijkl[..., i1, i2, i1, i2] = G23
    cijkl[..., i1, i2, i2, i1] = G23
    cijkl[..., i2, i1, i1, i2] = G23
    cijkl[..., i2, i1, i2, i1] = G23
    return cijkl


def transverse_isotropic_cijkl(Ep, Et, vp, vtp, Gtp, axis=(0, 0, 1.)):
    """
    Transvere isotropy

    Parameters
    ----------
    Ep  : float
        Young modulus in isotropic plane
    Et  : float
        Young modulus in transverse direction
    vp  : float
        Poison ratio in isotropic plane
    vtp : float
        Ratio of strain appearing in transverse direction when applying
        uniform tension in isotropic plane (eps_tt / eps_pp).
    Gtp : float
        Shear modulus for transverse-isotropic planes
    axis : 1, 2, 3 or tuple of floats
        Orientation of transverse axis. The default is (0, 0, 1.).
    """
    # first define tensor assuming axis 3 as a transverse direction
    E1 = Ep
    E2 = Ep
    E3 = Et
    v12 = vp
    v13 = vtp * Et/Ep  # must be recalculated for vpt  (1 is isotropic axis)
    v23 = vtp * Et/Ep  # must be recalculated for vpt  (2 is isotropic axis)
    G12 = 0.5*Ep/(1+vp)
    G13 = Gtp  # == Gpt
    G23 = Gtp  # == Gpt
    cijkl = orthotropic_cijkl(E1, E2, E3, v12, v13, v23, G12, G13, G23)
    # now rotate cijkl to match transverse axis as defined be axis
    from fempy.geometry.tools import rotation_matrix_from_vectors
    axis = (0, 0, 1.) if axis == 3 else axis
    axis = (0, 1., 0) if axis == 2 else axis
    axis = (1., 0, 0) if axis == 1 else axis
    R = rotation_matrix_from_vectors([0, 0, 1], axis)
    cijkl = np.einsum('...ip,...jq,...kr,...ls,pqrs->ijkl',
                      R, R, R, R, cijkl)
    return cijkl


def isotropic_cijkl(E, v):
    E1 = E
    E2 = E
    E3 = E
    v12 = v
    v13 = v
    v23 = v
    G12 = 0.5*E/(1+v)
    G13 = 0.5*E/(1+v)
    G23 = 0.5*E/(1+v)
    return orthotropic_cijkl(E1, E2, E3, v12, v13, v23, G12, G13, G23)


class LinearElastic(Model):
    default_solver = linear.DirectSolver

    def init(self, **kwargs):
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.u = nVector(d)             # displacement
        self.f = nVector(d)             # explicit right hand side forces
        self.bcsu = nVector(d, False)   # Dirichlet boundary conditions
        # on domain integration points
        self.cijkl3D = gTensor4(d)      # material tensor
        self.aij3D = gTensor(d)         # thermal expansion [1/K]
        self.rho = gScalar(d)           # material density
        self.gravity = gVector(d)       # gravity vector
        self.gravity[..., -1] = -9.80655
        self.Tref = gScalar(d, 293.15)  # reference temperature
        self.T = gScalar(d, 293.15)     # current temperature
        # on boundary integration points
        self.p = gScalar(b)             # normal pressures on boundary
        self.t = gScalar(b)             # tangential pressures on boundary
        if d.ndime == 3:
            self.t = gField(b, [0, 0.])
        self.pij = gTensor(b)           # boundary stresses - element CS
        self.pi = gVector(b)            # boundary surface forces - elemet CS
        self.qi = gVector(b)            # boundary surface forces - global CS
        self.dik = gTensor(b)           # boundary stiffness tensor
        self.udik = gVector(b)          # boundary displacements for dik

        # displacement is our unknown
#        self.lhs = self.u

    @property
    def lhs(self):
        return self.u

    @lhs.setter
    def lhs(self, u):
        self.u[:] = u.reshape(self.u.shape)

    @property
    def bcs(self):
        return self.bcsu

    def lame(self, lam, mu, egroups=None):
        cijkl = lame2cijkl(lam, mu)
        if egroups is None:
            self.cijkl3D[:] = cijkl
        else:
            self.cijkl3D[egroups] = cijkl

    def ev(self, E, v, egroups=None):
        cijkl = ev2cijkl(E, v)
        if egroups is None:
            self.cijkl3D[:] = cijkl
        else:
            self.cijkl3D[egroups] = cijkl

    def alpha(self, alpha, egroups=None):
        aij = np.eye(3) * alpha
        if egroups is None:
            self.aij3D[:] = aij
        else:
            self.aij3D[egroups] = aij

    @property
    def cijkl(self):
        return self.cijkl3D

    @property
    def aij(self):
        return self.aij3D

    @property
    def rhs(self):
        u = self.u
        b = self.domain.boundary
        # Assemble body forces - weight
        weight = dot(self.rho, self.gravity)
        fw = lform(weight, operator(u))
        # Assemble boundary surface forces
        qi = dot(self.pij, b.normal)
        qi += dot(b.normal, self.p)
        qi += dot(b.tangent, self.t)
        qi += dot(transpose(b.uvw), self.pi)
        qi += self.qi + dot(self.dik, self.udik)
        fb = lform(qi, operator(onboundary(u)))
        # Assemble thermal load
        fdT = integrate(self.sigma_dT)  # should be lform(sigma_dT, bu)
        return self.f + fw + fb + fdT

    @property
    def jacd(self):
        # Assemble stiffness matrix
        u = self.u
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        return qform(self.cijkl, bu, bu)  # the same trial and test

    @property
    def jacb(self):
        # Assemble stiffness matrix
        u = self.u.onboundary
        op = operator(u)
        return qform(self.dik, op, op)

    @property
    def jac(self):
        return self.jacd + self.jacb

    @property
    def eps(self):
        du = grad(self.u)
        eps = 0.5*(du + transpose(du))
        return eps
    eps3D = eps

    @property
    def rot(self):
        du = grad(self.u)
        rot = 0.5*(du - transpose(du))
        return rot

    @property
    def dT(self):
        return self.T - self.Tref

    @property
    def eps_dT(self):
        return dot(self.aij, self.dT)

    @property
    def sigma_dT(self):
        sigma_dT = tensordot(self.cijkl, self.eps_dT)
        return sigma_dT

    @property
    def sigma_tot(self):
        sigma_tot = tensordot(self.cijkl, self.eps)
        return sigma_tot

    @property
    def sigma(self):
        # sigma = tensordot(self.cijkl, self.eps - self.eps_dT)
        sigma = self.sigma_tot - self.sigma_dT
        return sigma
    sigma3D = sigma

    @property
    def lop(self):
        # sigma_tot = tensordot(self.cijkl, self.eps)
        L1 = integrate(self.sigma_tot)
        L2 = lform(dot(self.dik, ongauss(onboundary(self.u))))
        return L1 + L2  # integrate(sigma_tot)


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
        self.cijkl3D = gField(self.domain, np.zeros((3, 3, 3, 3)))
        self.aij3D = gField(self.domain, np.zeros((3, 3)))

    @property
    def cijkl(self):
        return gTensor4(self.domain, self.cijkl3D[..., :2, :2, :2, :2])

    @property
    def aij(self):
        return gTensor(self.domain, self.aij3D[..., :2, :2])

    @property
    def c2222(self):
        return gScalar(self.domain, self.cijkl3D[..., 2, 2, 2, 2])

    @property
    def c0022(self):
        return gScalar(self.domain, self.cijkl3D[..., 0, 0, 2, 2])

    @property
    def c1122(self):
        return gScalar(self.domain, self.cijkl3D[..., 1, 1, 2, 2])

    @property
    def aij22(self):
        return gScalar(self.domain, self.aij3D[..., 2, 2])

    @property
    def sigma3D(self):
        sigma3D = gField(self.domain, np.zeros((3, 3)))
        sigma3D[..., :2, :2] = self.sigma
        sigma3D[..., 2, 2] = self.sigmaz
        return sigma3D

    @property
    def eps3D(self):
        eps3D = gField(self.domain, np.zeros((3, 3)))
        eps3D[..., :2, :2] = self.eps
        eps3D[..., 2, 2] = self.epsz
        return eps3D


class PlaneStrain(LinearElastic2D):
    @property
    def sigma_dT(self):
        sigma_dT = super(PlaneStrain, self).sigma_dT
        sigma_dT[..., 0, 0] += self.c0022 * self.aij22 * self.dT
        sigma_dT[..., 1, 1] += self.c1122 * self.aij22 * self.dT
        return sigma_dT

    @property
    def epsz(self):
        return gScalar(self.domain)

    @property
    def sigmaz(self):
        eps = self.eps - self.eps_dT
        c0011 = self.cijkl[..., 0, 0, 1, 1]
        c0000 = self.cijkl[..., 0, 0, 0, 0]
        eps00 = eps[..., 0, 0]
        eps11 = eps[..., 1, 1]
        sig33 = c0011 * (eps00 + eps11) - c0000*self.eps_dT[..., 0, 0]
        return gScalar(self.domain, sig33)


class PlaneStress(LinearElastic2D):
    @property
    def cijkl(self):
        cijkl = gTensor4(self.domain, self.cijkl3D[..., :2, :2, :2, :2].copy())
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
        eps_dT = self.eps_dT
        eps = self.eps - eps_dT
        c0000 = self.cijkl[..., 0, 0, 0, 0]
        c0011 = self.cijkl[..., 0, 0, 1, 1]
        eps00 = eps[..., 0, 0]
        eps11 = eps[..., 1, 1]
        # isotropic only!
        eps33 = -(c0011/c0000) * (eps00 + eps11) + eps_dT[..., 0, 0]
        return gScalar(self.domain, eps33)

    @property
    def sigmaz(self):
        return gScalar(self.domain)


# TODO: not implemented and not tested dT!
class Axisymmetry(PlaneStrain):
    def init(self, **kwargs):
        PlaneStrain.init(self, **kwargs)
        axis = kwargs.pop('axis', 'auto')
        self.domain.axis = axis
        self.bcs['axis', 0] = True  # fix horizontal disp

    @property
    def radius(self):
        return self.domain.radius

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
        # dik contribution
        L2 = lform(dot(self.dik, ongauss(onboundary(self.u))))
        return integral + L2

    @property
    def jacd(self):
        # Plane strain part (non-linar solver works with this part only :))
        u = self.u
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        K1 = qform(self.cijkl, bu, bu)
        # Contribution of epsz on sigmax and sigmay and symmetrically
        # contribution of epsx and epsy on sigmaz
        r = self.radius
        ou = operator(u)[..., 0]  # radial displacement operator (u_0)
        ou = BaseOperator(u, ou)  # TODO: rethink general operator creation
        c0011 = self.cijkl[..., 0, 0, 1, 1]/r     # lambda/r
        dij = gTensor(self.domain)
        dij[..., 0, 0] = c0011
        dij[..., 1, 1] = c0011
        K2 = qform(dij, bu, ou)
        K3 = qform(dij, ou, bu)
        # Contribution of eps22 on sigma22
        c1111 = self.cijkl[..., 1, 1, 1, 1]/r**2  # (lambda + 2*mu)/r**2
        h = gScalar(self.domain, c1111)
        K4 = qform(h, ou, ou)
        # Sum and return
        # Note: resulting jacobian is not symmetric anymore...
        return K1 + K2 + K3 + K4


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
