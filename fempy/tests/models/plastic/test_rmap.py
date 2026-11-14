#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Jul  7 11:22:14 2022

@author: mwojc
"""

from fempy.backends import np
from fempy.models.plastic.yielding import DruckerPrager
from fempy.models.plastic.rmap import ReturnMapping
from fempy.fields.fields import Field
from fempy.fields.algebra import transpose
from fempy.models.elastic import lame2cijkl


class TestReturnMapping(object):
    def test_drucker_prager_2D(self):
        F = DruckerPrager(30, 1)
        G = DruckerPrager(3)
        RM = ReturnMapping(F, G)
        psigma = Field(-np.random.rand(50, 3, 2, 2), 2)
        psigma = psigma + transpose(psigma)  # symmetrize
        dsigma = 0.1*psigma
        cijkl = Field(np.zeros((50, 3, 2, 2, 2, 2)), 2)
        cijkl[:] = lame2cijkl(1, 1, ndime=2)
        sigma, depsp, n = RM.sigma_ep(psigma, dsigma, cijkl)
        cijkl_ep = RM.cijkl_ep(psigma, cijkl)
        assert n > 0
        assert abs((sigma - psigma - dsigma).sum()) > 0
        assert abs((cijkl - cijkl_ep).sum()) > 0

    def test_drucker_prager_3D(self):
        F = DruckerPrager(30, 1)
        G = DruckerPrager(3)
        RM = ReturnMapping(F, G)
        psigma = Field(-np.random.rand(50, 3, 3, 3), 2)
        psigma = psigma + transpose(psigma)  # symmetrize
        dsigma = 0.1*psigma
        cijkl = Field(np.zeros((50, 3, 3, 3, 3, 3)), 2)
        cijkl[:] = lame2cijkl(1, 1, ndime=3)
        sigma, depsp, n = RM.sigma_ep(psigma, dsigma, cijkl)
        cijkl_ep = RM.cijkl_ep(psigma, cijkl)
        assert n > 0
        assert abs((sigma - psigma - dsigma).sum()) > 0
        assert abs((cijkl - cijkl_ep).sum()) > 0

    def test_additive_decomposition(self):
        """Stress correction equals the elastic stress of the plastic
        strain increment: trial stress - sigma = C : depsp."""
        from fempy.fields.algebra import tensordot
        for nd in (2, 3):
            F = DruckerPrager(30, 1)
            G = DruckerPrager(3)
            RM = ReturnMapping(F, G)
            psigma = Field(-np.random.rand(50, 3, nd, nd), 2)
            psigma = psigma + transpose(psigma)  # symmetrize
            dsigma = 0.1*psigma
            cijkl = Field(np.zeros((50, 3) + (nd,)*4), 2)
            cijkl[:] = lame2cijkl(1, 1, ndime=nd)
            trial = psigma + dsigma
            sigma, depsp, n = RM.sigma_ep(psigma, dsigma.copy(), cijkl)
            assert n > 0
            np.testing.assert_allclose(
                np.asarray(trial - sigma),
                np.asarray(tensordot(cijkl, depsp)),
                atol=1e-12*np.abs(np.asarray(dsigma)).max())


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
