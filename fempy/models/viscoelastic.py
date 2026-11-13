# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.solvers.ivp import BDFSolverDS
from fempy.models.elastic import Model, Axisymmetry
import numpy as np
from scipy import sparse


def kg2ev(K, G):
    return (9*K*G)/(3*K+G), (3*K-2*G)/(6*K+2*G)


def ev2kg(E, v):
    return E/(3-6*v), E/(2+2*v)


class ViscoElastic(Model):
    default_solver = BDFSolverDS

    def init(self, *args, **kwargs):
        self._elastic = Axisymmetry(self.domain)
        self._visco = Axisymmetry(self.domain)

    def ev(self, E, v, tauK=None, tauG=None, egroups=None):
        self._elastic.ev(E, v, egroups)
        if tauK is None and tauG is None:
            return
        tauK = 0. if tauK is None else tauK
        tauG = 0. if tauG is None else tauG
        if np.allclose([tauK, tauG], 0.):
            return
        K, G = ev2kg(E, v)
        self.tau(tauK*K, tauG*G, egroups)
        # Etau, vtau = kg2ev(tauK*K, tauG*G)
        # self._visco.ev(Etau, vtau, egroups)

    def tau(self, Ktau, Gtau, egroups=None):
        Etau, vtau = kg2ev(Ktau, Gtau)
        self._visco.ev(Etau, vtau, egroups)
    #
    # def evtau(self, E, v, tauK, tauG, egroups=None):
    #     K, G = ev2kg(E, v)
    #     E2, v2 = kg2ev(tauK*K, tauG*G)
    #     self._visco.ev(E2, v2, egroups)

    # def eta(self, eta, egroups=None):
    #     nd = self.domain.ndime
    #     eta_ones = np.eye(nd**2).reshape((nd,)*4)
    #     if isinstance(eta, (float, int)):
    #         eta = eta*eta_ones
    #     else:
    #         eta_all = self._visco.cijkl.factory(eta_ones)
    #         eta = (eta_all.T*eta).T
    #         # eta = dot(eta_all, eta)
    #     if egroups is None:
    #         self._visco.cijkl[:] = eta
    #     else:
    #         self._visco.cijkl[egroups] = eta

    # def eta(self, eta, egroups=None):
    #     # nd = self.domain.ndime
    #     # eta_ones = np.eye(nd**2).reshape((nd,)*4)
    #     # if isinstance(eta, (float, int)):
    #     #     eta = eta*eta_ones
    #     # else:
    #     #     eta_all = self._visco.cijkl.factory(eta_ones)
    #     #     eta = (eta_all.T*eta).T
    #     #     # eta = dot(eta_all, eta)
    #     if egroups is None:
    #         self._visco.cijkl[:] = eta*self._elastic.cijkl
    #     else:
    #         self._visco.cijkl[egroups] = eta*self._elastic.cijkl[egroups]

    @property
    def sigma(self):
        return self._elastic.sigma + self._visco.sigma

    @property
    def sigma_u(self):
        return self._elastic.sigma

    @property
    def sigma_v(self):
        return self._visco.sigma

    @property
    def eps_u(self):
        return self._elastic.eps

    @property
    def eps_v(self):
        return self._visco.eps

    @property
    def sigma_rr(self):
        return self.sigma.component(0, 0)

    @property
    def sigma_zz(self):
        return self.sigma.component(1, 1)

    @property
    def sigma_rz(self):
        return self.sigma.component(1, 0)

    @property
    def deps(self):
        return self._visco.eps

    @property
    def deps_rr(self):
        return self.deps.component(0, 0)

    @property
    def deps_zz(self):
        return self.deps.component(1, 1)

    @property
    def deps_rz(self):
        return self.deps.component(1, 0)

    @property
    def deps0(self):
        return self._visco.eps3D.factory(self._visco.eps3D.field.trace(axis1=-2, axis2=-1)/3.)

    def rho(self, rho, egroups=None):
        if egroups is None:
            self._elastic.rho[:] = rho
        else:
            self._elastic.rho[egroups] = rho

    def gravity(self, gravity, egroups=None):
        if egroups is None:
            self._elastic.gravity[:] = gravity
        else:
            self._elastic.gravity[egroups] = gravity

    @property
    def gmass(self):
        return self._elastic.rho * self.domain.gvol

    @property
    def nmass(self):
        from fempy.fields.algebra import dot
        from fempy.fields.operators import lformu
        from fempy.fields.gfields import gVector
        rho = dot(gVector(self.domain, 1), self._elastic.rho)
        return lformu(rho)

    @property
    def u(self):
        return self._elastic.lhs

    @property
    def v(self):
        return self._visco.lhs

    @property
    def lhs(self):
        u = self.u.ravel()
        v = self.v.ravel()
        return np.concatenate((u, v))

    @lhs.setter
    def lhs(self, lhs):
        n = self.u.nsize
        shape = self.u.shape
        self.u[:] = lhs[:n].reshape(shape)
        self.v[:] = lhs[n:].reshape(shape)

    @property
    def bcsu(self):
        return self._elastic.bcs

    @property
    def bcsv(self):
        return self._visco.bcs

    @property
    def bcs(self):
        bcsu = self.bcsu.ravel()
        bcsv = self.bcsv.ravel()
        return np.concatenate((bcsu, bcsv))

    @property
    def rhsu(self):
        return self.u.factory()
        # return -self._visco.lhs

    @property
    def rhsv(self):
        return self._elastic.rhs

    @property
    def rhs(self):
        rhsu = self.rhsu.ravel()
        rhsv = self.rhsv.ravel()
        return np.concatenate((rhsu, rhsv))

    @property
    def lopu(self):
        return -self.v

    @property
    def lopv(self):
        return self._elastic.lop + self._visco.lop

    @property
    def lop(self):
        lopu = self.lopu.ravel()
        lopv = self.lopv.ravel()
        return np.concatenate((lopu, lopv))
#        return self.jac_const * self.lhs

    @property
    def jacu(self):
        return self._elastic.jac

    @property
    def jacv(self):
        return self._visco.jac

    @property
    def jacc(self):
        return -sparse.identity(self.u.nsize)  # coupling jac

    @property
    def jacm(self):  # lumped mass matrix
        return sparse.diags(self.nmass.ravel())

    @property
    def jac(self):
        K = self.jacu
        C = self.jacv
        II = self.jacc
        return sparse.bmat([[None, II], [K, C]])

    @property
    def jactu(self):
        return np.ones_like(self.u)

    @property
    def jactv(self):
        return self.nmass

    @property
    def jact(self):
        jactu = self.jactu.ravel()
        jactv = self.jactv.ravel()
        return np.concatenate((jactu, jactv))

    def update(self):
        Model.update(self)
        self._elastic.update()
        self._visco.update()

    # def solve(self, *args, **kwargs):
    #     self._elastic.solve()  # apply body forces
    #     self.u0 = self._elastic.lhs.copy()
    #     super().solve(*args, **kwargs)

    @property
    def time0(self):
        if hasattr(self, '_time0'):
            return self._time0
        else:
            return 0.

    @time0.setter
    def time0(self, value):
        self._time0 = value
        self._elastic.time0 = value
        self._visco.time0 = value

    @property
    def time1(self):
        if hasattr(self, '_time1'):
            return self._time1
        else:
            return 1.

    @time1.setter
    def time1(self, value):
        self._time1 = value
        self._elastic.time1 = value
        self._visco.time1 = value

    @property
    def time(self):
        if hasattr(self, '_time'):
            return self._time
        else:
            return 0.

    @time.setter
    def time(self, value):
        self._time = value
        self._elastic.time = value
        self._visco.time = value


if __name__ == "__main__":
    class Visco(ViscoElastic):
        def rhs_update(self):
            t = self.time
            self._elastic.p['top'] = 10*t if t < 0.1 else 0.

    from fempy.geometry.shapes import Rectangle
    d = Rectangle().gmsh.domain()
    m = Visco(d)
    m.ev(20000, 0.2, 0.001, 0.001)
    # m.eta(10.)
    m.rho(2.)
    m.bcsv['bottom'] = True
    m.bcsu['bottom'] = True
    m.time1 = 0.3
    m.solve(verbose=True, atol=1e-4, max_step=0.005)
    m.preview('u', 100)
    m.preview_dump('test', 'all', 100)
