# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""
from fempy.solvers.ivp import BDFSolver
from fempy.fields.gfields import gTensor
from fempy.models.elastic import PlaneStrain
from fempy.fields.operators import grad, nabla, qform
from fempy.fields.algebra import transpose, tensordot
from fempy.models.plastic.rmap import ReturnMapping


class PlaneStrainEP(PlaneStrain):
    default_solver = BDFSolver

    def init(self, *args, **kwargs):
        super().init(*args, **kwargs)
        self.time0 = 0.
        self.time1 = 1e10
        self.ptime = 0.                     # previous time step
        self.plhs = self.lhs.copy()         # previous step solution
        self.psigma = gTensor(self.domain)  # previous stress
        self.tsigma = gTensor(self.domain)  # current stress
        self.pepsp = gTensor(self.domain)   # previous plastic strain
        self.epsp = gTensor(self.domain)    # current plastic strain
        self.RM = kwargs.pop('RM', None)    # return mapping instance

    def prepare_time_step(self):
        # this is called always before starting the new time step
        self.ptime = self.time
        self.plhs = self.lhs.copy()
        self.psigma = self.tsigma
        self.pepsp = self.epsp

    @property
    def sigma_tot(self):  # TODO what about temperature
        du = self.lhs - self.plhs             # trial soution increment
        deps = grad(du)
        deps = 0.5*(deps + transpose(deps))   # trial strain increment
        dsigma = tensordot(self.cijkl, deps)  # trial stress increment
        psigma = self.psigma                  # previous stress
        self.tsigma, depsp, n = self.RM.sigma_ep(psigma, dsigma, self.cijkl)
        self.epsp = self.pepsp + depsp
        return self.tsigma

    @property
    def jacd(self):
        # Assemble stiffness matrix
        u = self.u
        nu = nabla(u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        self.cijkl_ep = self.RM.cijkl_ep(self.psigma, self.cijkl)
        return qform(self.cijkl_ep, bu, bu)  # the same trial and test

    @property
    def epse(self):
        return self.eps - self.epsp


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)

    class MyPlastic(PlaneStrainEP):
        def setup_domain(self):
            from fempy.geometry.shapes import Rectangle
            self.domain = Rectangle().gmsh.domain()

        def setup_model(self):
            from fempy.models.plastic.yielding import DruckerPrager
            F = DruckerPrager(30, 1)
            G = DruckerPrager(3)
            self.RM = ReturnMapping(F, G)
            self.bcs['__bottom__', 1] = True
            self.bcs['__left__+__right__', 0] = True
            self.ev(20000, 0.2)

        def p_update(self):
            t = self.time/self.time1
            if t < 0.5:
                self.p['__top__*(x<-0.25)'] = -t*2.
            else:
                self.p['__top__*(x<-0.25)'] = -(1-t)*2.

    m = MyPlastic()
    m.solve(verbose=True,
            atol=1e-4,
            max_step=m.time1/100,
            first_step=m.time1/100)
    m.preview(time=100)
