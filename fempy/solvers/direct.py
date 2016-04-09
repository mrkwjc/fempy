# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg


class LU(object):
    def __init__(self, A, bcs, **kwargs):
        self.setup(A, bcs, **kwargs)

    def setup(self, A, bcs, **kwargs):
        bcsr = bcs.ravel()
        A0 = A[~bcsr]  # TODO: do this in place!
        A0 = A0[:, ~bcsr]
        lubcs = splinalg.splu(A0, **kwargs)
        self.bcs = bcs  # keep this for solve and residual recovery
        self.abcs = A[bcsr]  # keep this for solve and residual recovery
        self.abcsT = A[:, bcsr]
        self.lubcs = lubcs
        self.N = A.shape[0]
        self.n = A0.shape[0]
        self.nbcs = self.N - self.n

    def solve(self, b, x=None, residuals=False, raw_output=False):
        bcs = self.bcs
        bcsr = bcs.ravel()
        # Prepare right hand side
        bb = np.asarray(b)
        assert bb.size % bcs.size == 0, "Wrong right hand side shape"
        if bb.size == bcs.size:  # this is single 'b'
            bb = bb.ravel()
        else:  # assume this is multiple 'b'
            if bb.shape[0] != bcs.size:
                bb = bb.reshape(bb.shape[0], -1).T
        # Prepare left hand side
        if x is None:
            xx = np.zeros_like(bb)
        else:
            xx = np.asarray(x)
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
        b0 = bb - self.abcsT * xxbcsT  # "Apply" bcs
        b0 = b0[~bcsr]
        if xx.ndim == 2:
            b0 = b0.reshape(self.n, -1)
        x0 = self.lubcs.solve(b0)
        xx[~bcsr] = x0.ravel()
        # Get residuals
        if residuals:
            rr = np.zeros_like(xx)
            bbbcs = bb[bcsr]
            if xx.ndim == 2:
                bbbcs = bbbcs.reshape(self.nbcs, -1)
            rr[bcsr] = (self.abcs * xx - bbbcs).ravel()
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


def lusolve(A, b, bcs, x=None, residuals=False, **kwargs):
    lu = LU(A, bcs, **kwargs)
    return lu.solve(b, x, residuals)

# default direct solver
Direct = LU
dsolve = lusolve


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
