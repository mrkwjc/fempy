#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul  7 12:52:00 2022

@author: mwojc
"""

from fempy.backends import np
from fempy.models.plastic import PlaneStrainEP
from fempy.models.plastic.yielding import DruckerPrager
from fempy.models.plastic.rmap import ReturnMapping


class MyPlastic2D(PlaneStrainEP):
    def setup_domain(self, *args, **kwargs):
        from fempy.geometry.shapes import Rectangle
        self.domain = Rectangle().gmsh.domain()

    def setup_model(self, *args, **kwargs):
        self.bcs['__bottom__', 1] = True
        self.bcs['__left__+__right__', 0] = True
        self.ev(20000, 0.2)
        self.peak_load = kwargs.pop('peak_load', 0.)

    def p_update(self):
        t = self.time/self.time1
        if t < 0.5:
            self.p['__top__*(x<-0.25)'] = -t*self.peak_load
        else:
            self.p['__top__*(x<-0.25)'] = -(1-t)*self.peak_load


# class MyPlastic3D(LinearElastic3D):
#     def setup_domain(self, *args, **kwargs):
#         from fempy.geometry.shapes import Box
#         self.domain = Box().gmsh.domain()

#     def setup_model(self, *args, **kwargs):
#         self.bcs['__bottom__', 2] = True
#         self.bcs['__left__+__right__', 0] = True
#         self.bcs['__front__+__back__', 1] = True
#         self.ev(20000, 0.2)
#         self.peak_load = kwargs.pop('peak_load', 0.)

#     def p_update(self):
#         t = self.time/self.time1
#         if t < 0.5:
#             self.p['__top__*(x<-0.25)'] = -t*self.peak_load
#         else:
#             self.p['__top__*(x<-0.25)'] = -(1-t)*self.peak_load


class TestPlainStrainEP(object):
    def test_drucker_prager_2D_elastoplastic(self):
        F = DruckerPrager(30, 1)
        G = DruckerPrager(3)
        RM = ReturnMapping(F, G)
        m = MyPlastic2D(RM=RM, peak_load=20.)
        m.solve(verbose=True,
                atol=1e-4,
                max_step=m.time1/100,
                first_step=m.time1/100)
        # m.preview(time=100)
        assert (abs(m.epsp) > 0).any()

    def test_drucker_prager_2D_elastic(self):
        F = DruckerPrager(30, 1)
        G = DruckerPrager(3)
        RM = ReturnMapping(F, G)
        m = MyPlastic2D(RM=RM, peak_load=2.)
        m.solve(verbose=True,
                atol=1e-4,
                max_step=m.time1/100,
                first_step=m.time1/100)
        # m.preview(time=100)
        np.testing.assert_almost_equal(m.u.field, 0.)

    # def test_drucker_prager_3D_elastic(self):
    #     F = DruckerPrager(30, 1)
    #     G = DruckerPrager(3)
    #     RM = ReturnMapping(F, G)
    #     m = MyPlastic3D(RM=RM, peak_load=2.)
    #     m.solve(verbose=True,
    #             atol=1e-4,
    #             max_step=m.time1/100,
    #             first_step=m.time1/100)
    #     m.preview(time=100)
    #     np.testing.assert_almost_equal(m.u.field, 0.)


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
