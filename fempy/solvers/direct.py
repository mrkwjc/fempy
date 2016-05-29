# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
import numpy as np
from scipy.sparse import linalg as splinalg


class Solver(object):
    def __init__(self, A, bcs=None, lagrange=None, **kwargs):
        self.setup(A, bcs, lagrange, **kwargs)

    def setup(self, A, bcs=None, lagrange=None, **kwargs):
        if bcs is None:
            bcs = np.ones(A.shape[0], dtype=np.bool)
        if hasattr(bcs, 'domain'):  # this is field
            oshape = bcs.pshape + bcs.sshape
            if bcs.shape != oshape:  # bcs was reshaped
                bcs = bcs.reshape(oshape)  # TODO: make this in Field?
        bcsr = bcs.ravel()
        A0 = A[~bcsr]  # TODO: do this in place!
        A0 = A0[:, ~bcsr]
        self.bcs = bcs
        self.n = A.shape[0]
        self.n0 = A0.shape[0]
        self.nbcs = self.n - A0.shape[0]
        self.bcs_rows = A[bcsr]  # keep this for solve and residual recovery
        self.bcs_cols = A[:, bcsr]
        self.lagrange = lagrange
        self._solver_setup(A0, **kwargs)

    def nsolve(self, A, b, x0=None, **kwargs):
        if self.lagrange is None:
            x = self._solve(b, x0, **kwargs)
        else:
            n0 = self.n0
            B, c = self.lagrange
            self.lagrange = B, b[n0:]
            b = b[:n0]
            #b = b0 - np.dot(self.B0T, b[self.n0:])
            if x0 is None:
                x0 = np.zeros_like(b)
            x = self._solve_lagrange(b, x0, self.lagrange, **kwargs)
            x = np.append(x, self.lmbd)
            print self.lmbd
        #print A(x)[100]
        return x, 0

    def solve(self, b=None, x=None, residuals=False,
              raw_output=False, **kwargs):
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
        x0 = xx[~bcsr]
        if xx.ndim == 2:
            b0 = b0.reshape(self.n-self.nbcs, -1)
            x0 = x0.reshape(self.n-self.nbcs, -1)
        # here we call used defined solver
        if self.lagrange is None:
            x0 = self._solve(b0, x0, **kwargs)
        else:
            x0 = self._solve_lagrange(b0, x0, self.lagrange, **kwargs)
        ###
        xx[~bcsr] = x0.ravel()
        # Get residuals
        if residuals:
            rr = np.zeros_like(xx)
            bbbcs = bb[bcsr]
            if xx.ndim == 2:
                bbbcs = bbbcs.reshape(self.nbcs, -1)
            rr[bcsr] = (self.bcs_rows * xx - bbbcs).ravel()
            if self.lagrange is not None:
                rr[~bcsr] -= np.dot(self.B0T, self.lmbd).ravel()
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
                    rres = tuple([bcs.factory(ri) for ri in rres])
        # Return finally
        if residuals:
            return xres, rres
        else:
            return xres

    def _solve_lagrange(self, b0, x0, lagrange, **kwargs):
        B, c = lagrange
        B0 = B[:, ~self.bcs.ravel()]  # dense matrix k x n
        B0T = B0.T
        xb = self._solve(B0T, x0 if x0.ndim==1 else x0[:, 0])  # x0 hacked
                                                              # for iterative s
        xf = self._solve(b0, x0)
        A_lmbd = np.dot(B0, xb)
        b_lmbd = (np.dot(B0, xf).T - c).T
        lmbd = np.linalg.solve(A_lmbd, b_lmbd)
        b1 = b0 - np.dot(B0T, lmbd)
        x0 = self._solve(b1, x0)
        self.B0 = B0
        self.B0T = B0T
        self.A_lmbd = A_lmbd
        self.b_lmbd = b_lmbd
        self.lmbd = lmbd
        return x0

    def _solver_setup(self, A0, **kwargs):
        """
        User defined solver setup. By default this method simply assignes
        attribute A0 th the solver instance.
        """
        self.A0 = A0

    def _solve(self, b0, x0, **kwargs):
        """
        User defined solve method. b0 can be 1D or 2D for single or multiple
        right hand side vectors. Both cases should be covered here.
        """
        raise NotImplementedError


class LUSolver(Solver):
    def _solver_setup(self, A0, **kwargs):
        self.splu = splinalg.splu(A0, **kwargs)

    def _solve(self, b0, x0, **kwargs):
        return self.splu.solve(b0)


class LgmresSolver(Solver):
    def _solver_setup(self, A0, **kwargs):
        self.A0 = A0
        spilu = splinalg.spilu(A0, **kwargs)
        self.M0 = splinalg.LinearOperator(A0.shape, matvec=spilu.solve)

    def _solve(self, b0, x0, **kwargs):
        if len(b0) == 0:
            return x0
        A0 = self.A0
        M0 = self.M0
        if 'M' in kwargs:
            del kwargs['M']
        if b0.ndim == 1:
            x, info = splinalg.lgmres(A0, b0, x0, M=M0, **kwargs)
            self.info = info
            return x
        else:
            xres = []
            ires = []
            if x0.ndim == 1:  # possible case when lagrange solving
                zipped = [(bi, x0) for bi in b0.T]
            else:
                zipped = zip(b0.T, x0.T)
            for bi, xi in zipped:
                x, info = splinalg.lgmres(A0, bi, xi, M=M0, **kwargs)
                xres += [x]
                ires += [info]
            self.info = ires
            return np.asarray(xres).T


def lusolve(A, b=None, x=None, bcs=None, residuals=False, **kwargs):
    lu = LUSolver(A, bcs, **kwargs)
    return lu.solve(b, x, residuals)

#
## default direct solver
#Direct = LUSolver
#dsolve = lusolve


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
