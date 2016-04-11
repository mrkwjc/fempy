# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 13:39:33 2016

@author: mwojc
"""

import numpy as np
from scipy import sparse
from fempy.solvers import direct
from fempy.fields import nfields

import pytest


class DummyDomain(object):
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class Test_LUSolver:
    def get_matrix(self, n):
        Adense = np.random.rand(n, n)
        Asparse = sparse.csr_matrix(Adense)  # + Adense.T)
        return Asparse

    def test_field_solve(self):
        self.field_solve(nfields.nScalar, ndime=2)
        self.field_solve(nfields.nScalar, ndime=3)
        self.field_solve(nfields.nVector, ndime=2)
        self.field_solve(nfields.nVector, ndime=3)
        self.field_solve(nfields.nTensor, ndime=2)
        self.field_solve(nfields.nTensor, ndime=3)

        self.field_solve_lagrange(nfields.nScalar, ndime=2)
        self.field_solve_lagrange(nfields.nScalar, ndime=3)
        self.field_solve_lagrange(nfields.nVector, ndime=2)
        self.field_solve_lagrange(nfields.nVector, ndime=3)
        self.field_solve_lagrange(nfields.nTensor, ndime=2)
        self.field_solve_lagrange(nfields.nTensor, ndime=3)

    def field_solve(self, Field, ndime=2, nnode=36):
        domain = DummyDomain(ndime=ndime, nnode=nnode)
        b = Field(domain, 1.)
        size = b.size
        shape = b.shape
        A = self.get_matrix(size)

        # no bcs
        lu = direct.LUSolver(A)
        x, r = lu.solve(b, residuals=True)
        assert np.allclose(r.ravel(), A*x.ravel() - b.ravel())

        # input bcs is ravelled Field
        bcs = np.zeros_like(b, dtype=np.bool)
        bcs[0] = True
        lu = direct.LUSolver(A, bcs.ravel())
        x, r = lu.solve(b, residuals=True)
        assert np.allclose(r.ravel(), A*x.ravel() - b.ravel())
        assert isinstance(x, Field)

        # bsc is True everywhere
        bcs = np.ones_like(b, dtype=np.bool)
        lu = direct.LUSolver(A, bcs)
        x = lu.solve(b)
        assert isinstance(x, Field)
        x, r = lu.solve(b, residuals=True)
        assert isinstance(r, Field)
        assert np.allclose(x, 0.)
        assert np.allclose(r, -1)

        # bsc is False everywhere
        bcs = np.zeros_like(b, dtype=np.bool)
        lu = direct.LUSolver(A, bcs)
        x, r = lu.solve(b, residuals=True, tol=1e-8)
        assert np.allclose(x.ravel(), np.linalg.solve(A.todense(), b.ravel()))
        assert np.allclose(r, 0.)

        # bsc is True and False
        bcs = np.random.randint(2, size=size).reshape(shape)
        bcs = np.asarray(bcs, dtype=np.bool)
        lu = direct.LUSolver(A, bcs)
        x, r = lu.solve(b, residuals=True)
        assert np.allclose(x[bcs], 0.)
        assert np.allclose(r[~bcs], 0.)
        assert np.allclose(r.ravel(), A*x.ravel() - b.ravel())

        # use non zero x entries
        x[bcs] = 2.
        x, r = lu.solve(b, x, residuals=True)
        assert np.allclose(x[bcs], 2.)
        assert np.allclose(r[~bcs], 0.)
        assert np.allclose(r.ravel(), A*x.ravel() - b.ravel())
        # only x
        x, r = lu.solve(x=x, residuals=True)
        assert np.allclose(r.ravel(), A*x.ravel())

        # use multiple 'b' and 'x'
        x = lu.solve([b, b*2])
        assert np.allclose(x[0]*2, x[1])
        x, r = lu.solve([b, b*2], residuals=True)
        assert np.allclose(x[0]*2, x[1])
        x, r = lu.solve(x=[x[0], x[0]*2], residuals=True)
        assert np.allclose(r[0], r[1]/2.)
        x = x[0]
        x[bcs] = 2.
        x, r = lu.solve([b, b*2], x, residuals=True)
        assert np.allclose(r[0].ravel(), A*x[0].ravel() - b.ravel())
        assert np.allclose(r[1].ravel(), A*x[1].ravel() - (b*2).ravel())
        x = x[0]
        x[bcs] = 2.
        x, r = lu.solve(b, [x, x*2], residuals=True)
        assert np.allclose(r[0].ravel(), A*x[0].ravel() - b.ravel())
        assert np.allclose(r[1].ravel(), A*x[1].ravel() - b.ravel())
        x = x[0]
        x[bcs] = 2.
        x, r = lu.solve([b, b*2], [x, x*2], residuals=True)
        assert np.allclose(r[0].ravel(), A*x[0].ravel() - b.ravel())
        assert np.allclose(r[1].ravel(), A*x[1].ravel() - (b*2).ravel())
        x = x[0]
        x[bcs] = 2.
        with pytest.raises(AssertionError):
            x, r = lu.solve([b, b*2], [0.5*x, x, x*2], residuals=True)
        with pytest.raises(AssertionError):
            x, r = lu.solve([b, b, b*2], [0.5*x, x*2], residuals=True)

        # input and output types
        lu.bcs = Field(domain, lu.bcs)
        bb = np.asarray([b, b*2])
        bb = bb.reshape(bb.shape[0], -1).T
        x, r = lu.solve(bb, residuals=True)
        assert isinstance(x[0], Field)
        assert isinstance(r[0], Field)
        bb = np.asarray([b, b*2])
        bb = bb.reshape(bb.shape[0], -1).T
        x, r = lu.solve(bb, residuals=True, raw_output=True)
        assert x.shape == bb.shape
        assert r.shape == bb.shape
        x, r = lu.solve(b, residuals=True, raw_output=True)
        assert not isinstance(x, Field)

        # wrong b, x shape
        with pytest.raises(AssertionError):
            x, r = lu.solve(b[1:], residuals=True)
        with pytest.raises(AssertionError):
            x, r = lu.solve(b, x[1:], residuals=True)

    def field_solve_lagrange(self, Field, ndime=2, nnode=36):
        domain = DummyDomain(ndime=ndime, nnode=nnode)
        b = Field(domain, 1.)
        size = b.size
        A = self.get_matrix(size)
        B = np.random.rand(3, size)  # Three additional equations
        c = np.random.rand(3)  # right hand side for them
        bcs = np.zeros_like(b, dtype=np.bool)
        bcs[0] = True
        bcs[10] = True
        B[:, bcs.ravel()] = 0
        B[:, bcs.ravel()] = 0

        # Single b
        lu = direct.LUSolver(A, bcs)
        x, r = lu.solve(b, lagrange=(B, c), residuals=True)
        assert np.allclose(r.ravel(),
                           A*x.ravel() + np.dot(B.T, lu.lmbd) - b.ravel())
        x0 = x
        lmbd0 = lu.lmbd

        # Multiple b
        lu = direct.LUSolver(A, bcs)
        x, r = lu.solve([b, b*2], lagrange=(B, c), residuals=True)
        x = x[0]
        r = r[0]
        lmbd = lu.lmbd.T[0]
        assert np.allclose(x0, x)
        assert np.allclose(lmbd0, lmbd)
        assert np.allclose(r.ravel(),
                           A*x.ravel() + np.dot(B.T, lmbd) - b.ravel())

        # input bcs is ravelled Field

if __name__ == '__main__':
    # import pytest
    pytest.main(str(__file__) + ' -v')  # Run tests from current file
