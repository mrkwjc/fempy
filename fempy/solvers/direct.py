# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg


class Solver(object):
    def __init__(self, A, bcs, **kwargs):
        self.setup(A, bcs, **kwargs)

    def setup(self, A, bcs, **kwargs):
        bcsr = bcs.ravel()
        A0 = A[~bcsr]  # TODO: do this in place!
        A0 = A0[:, ~bcsr]
        self.bcs = bcs
        self.n = A.shape[0]
        self.nbcs = self.n - A0.shape[0]
        self.bcs_rows = A[bcsr]  # keep this for solve and residual recovery
        self.bcs_cols = A[:, bcsr]
        self._solver_setup(A0, **kwargs)

    def solve(self, b=None, x=None, residuals=False, raw_output=False):
        assert b is not None or x is not None, "b and/or x have to be given"
        if b is not None:
            bb = np.asarray(b)
        if x is not None:
            xx = np.asarray(x)
        if b is None:
            bb = np.zeros_like(xx)
        if x is None:
            xx = np.zeros_like(bb)
        bcs = self.bcs
        bcsr = bcs.ravel()
        # Prepare right hand side
        assert bb.size % bcs.size == 0, "Wrong right hand side shape"
        if bb.size == bcs.size:  # this is single 'b'
            bb = bb.ravel()
        else:  # assume this is multiple 'b'
            if bb.shape[0] != bcs.size:
                bb = bb.reshape(bb.shape[0], -1).T
        # Prepare left hand side
        assert xx.size % bcs.size == 0, "Wrong left hand side"
        if xx.size == bcs.size:
            xx = xx.ravel()
        else:
            if xx.shape[0] != bcs.size:
                xx = xx.reshape(xx.shape[0], -1).T
        # is bb and xx aligned?
        if (bb.ndim == 1 and xx.ndim == 1):
            pass
        elif (bb.ndim == 2 and xx.ndim == 2):
            print bb.shape, xx.shape
            assert bb.shape == xx.shape, "Left and right hand side not aligned"
        elif bb.ndim == 1 and xx.ndim == 2:
            bb = np.tile(bb[:, None], xx.shape[1])
        else:
            xx = np.tile(xx[:, None], bb.shape[1])
        # prepare bcs mask
        if bb.ndim == 2:
            bcsr = np.tile(bcsr[:, None], bb.shape[1])
        # Solve
        xxbcsT = xx[bcsr]
        if xx.ndim == 2:
            xxbcsT = xxbcsT.reshape(self.nbcs, -1)
        b0 = bb - self.bcs_cols * xxbcsT  # "Apply" bcs
        b0 = b0[~bcsr]
        if xx.ndim == 2:
            b0 = b0.reshape(self.n-self.nbcs, -1)
        x0 = self._solve(b0)  # here we call used defined solver
        ###
        xx[~bcsr] = x0.ravel()
        # Get residuals
        if residuals:
            rr = np.zeros_like(xx)
            bbbcs = bb[bcsr]
            if xx.ndim == 2:
                bbbcs = bbbcs.reshape(self.nbcs, -1)
            rr[bcsr] = (self.bcs_rows * xx - bbbcs).ravel()
        # Return if raw output requested
        if raw_output:
            if residuals:
                return xx, rr
            else:
                return xx
        # Else, prepare output
        if xx.ndim == 1:
            xres = xx.reshape(bcs.shape)
            if hasattr(bcs, 'factory'):
                xres = bcs.factory(xres)
        else:
            xres = xx.T
            xres = xres.reshape(xres.shape[0], *bcs.shape)
            if hasattr(bcs, 'factory'):
                xres = tuple([bcs.factory(xi) for xi in xres])
        if residuals:
            if rr.ndim == 1:
                rres = rr.reshape(bcs.shape)
                if hasattr(bcs, 'factory'):
                    rres = bcs.factory(rres)
            else:
                rres = rr.T
                rres = rres.reshape(rres.shape[0], *bcs.shape)
                if hasattr(bcs, 'factory'):
                    rres = tuple([bcs.factory(ri) for ri in xres])
        # Return finally
        if residuals:
            return xres, rres
        else:
            return xres

    def _solver_setup(self, A0, **kwargs):
        """
        User defined solver setup. By default this method simply assignes
        attribute A0 th the solver instance.
        """
        self.A0 = A0

    def _solve(self, b0):
        """
        User defined solve method. b0 can be 1D or 2D for single or multiple
        right hand side vectors. Both cases should be covered here.
        """
        raise NotImplementedError


class LUSolver(Solver):
    def _solver_setup(self, A0, **kwargs):
        self.splu = splinalg.splu(A0, **kwargs)

    def _solve(self, b0):
        return self.splu.solve(b0)

def lusolve(A, b, bcs, x=None, residuals=False, **kwargs):
    lu = LUSolver(A, bcs, **kwargs)
    return lu.solve(b, x, residuals)

# default direct solver
Direct = LUSolver
dsolve = lusolve


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
