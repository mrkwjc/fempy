# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg


def is_tuple_of_arrays(a):
    if isinstance(a, (tuple, list)):
        a = np.array([np.asarray(ai).ravel() for ai in a])
        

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

    def solve(self, b, x=None, residuals=False):
        bcs = self.bcs
        bcsr = bcs.ravel()
        # Make tuple of Fields and multicolumn array possible
        bb = np.asarray(b)
        assert bb.size % bcs.size == 0, "Wrong right hand side shape"
        if bb.size == bcs.size:  # this is single 'b'
            bb = bb.ravel()
            bcsr = bcsr.ravel()
        else:  # assume this is multiple 'b'
            if bb.shape[0] != bcs.size:
                bb = bb.reshape(bb.shape[0], -1).T
        
        if x is not None:
            bb = bb - self.abcsT * x.ravel()[bcsr]
        else:
            x = np.zeros_like(b)
        b0 = bb[~bcsr]
        x0 = self.lubcs.solve(b0)
        x[~bcs] = x0
        if not residuals:
            return x
        else:
            r = np.zeros_like(x)
            r[bcs] = self.abcs * x.ravel() - b[bcs]  # 'Ku-f' at bcs only
            return x, r


def lusolve(A, b, bcs, x=None, residuals=False, **kwargs):
    lu = LU(A, bcs, **kwargs)
    return lu.solve(b, x, residuals)

# default direct solver
Direct = LU
dsolve = lusolve


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
