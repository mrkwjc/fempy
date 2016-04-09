# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 13:39:33 2016

@author: mwojc
"""

import numpy as np
from scipy import sparse
from fempy.solvers import direct
from fempy.fields import nfields

#import pytest


class DummyDomain(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class Test_LU:
    def get_matrix(self, n):
        Adense = np.random.rand(n, n)
        Asparse = sparse.csr_matrix(Adense) # + Adense.T)
        return Asparse

    def test_scalar_field_solve(self):
        Field = nfields.nScalar
        ndime = 2
        nnode = 12
        domain = DummyDomain(ndime=ndime, nnode=nnode)
        b = Field(domain, 1.)
        size = b.size
        shape = b.shape

        A = self.get_matrix(size)
        # bsc is True everywhere
        bcs = np.ones_like(b, dtype=np.bool)
        lu = direct.LU(A, bcs)
        x = lu.solve(b)
        assert isinstance(x, nfields.nScalar)
        x, r = lu.solve(b, residuals=True)
        assert isinstance(r, nfields.nScalar)
        assert np.allclose(x, 0.)
        assert np.allclose(r, -1)

        # bsc is False everywhere
        bcs = np.zeros_like(b, dtype=np.bool)
        lu = direct.LU(A, bcs)
        x, r = lu.solve(b, residuals=True)
        assert np.allclose(x.ravel(), np.linalg.solve(A.todense(), b.ravel()))
        assert np.allclose(r, 0.)

        # bsc is True and False
        bcs = np.random.randint(2, size=size).reshape(shape)
        bcs = np.asarray(bcs, dtype=np.bool)
        lu = direct.LU(A, bcs)
        x, r = lu.solve(b, residuals=True)
        assert np.allclose(x[bcs], 0.)
        assert np.allclose(r[~bcs], 0.)
        assert np.allclose(r.ravel(), A*x.ravel() - b.ravel())

        # use non zero x entries
        x[bcs] = 2.
        x, r = lu.solve(b, x, residuals=True)
        assert np.allclose(x[bcs], 2.)
        assert np.allclose(r[~bcs], 0.)
        assert np.allclose(r, A*x.ravel() - b.ravel())
        
        # use multiple 'b
        x, r = lu.solve([b, b*2], residuals=True)



if __name__ == '__main__':
    import pytest
    pytest.main(str(__file__) + ' -v')  # Run tests from current file