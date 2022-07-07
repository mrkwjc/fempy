# -*- coding: utf-8 -*-
"""
Created on Mon Jan  5 09:53:47 2015

@author: mwojc
"""

from fempy.backends import np
from fempy.models.plastic.yielding import DruckerPrager
from fempy.fields.algebra import transpose
from fempy.fields.fields import Field
# from fempy.testing import testdata


class TestDruckerPrager(object):
    def test_sigma2D(self):
        sigma = Field(np.random.rand(100, 3, 2, 2), 2)
        sigma = sigma + transpose(sigma)  # symmetrize
        dp = DruckerPrager(20.)
        dp.sigma = sigma
        dp.f()
        dp.df(sigma)

    def test_sigma3D(self):
        sigma = Field(np.random.rand(100, 3, 3, 3), 2)
        sigma = sigma + transpose(sigma)  # symmetrize
        dp = DruckerPrager(20.)
        dp.sigma = sigma
        dp.f()
        dp.df(sigma)


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
