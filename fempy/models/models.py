# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.solvers.precon import LUPreconditioner
from fempy.solvers.linear import LGMRESSolver
from fempy.solvers.nonlin import NewtonKrylov
import numpy as np


class Model(object):
    def __init__(self, domain, **kwargs):
        self.domain = domain
        self.preconditioner = LUPreconditioner(self)
        self.lsolver = LGMRESSolver()
        self.nsolver = NewtonKrylov(self)
        self.init(domain, **kwargs)

    def init(self, domain, **kwargs):
        pass

#    def update(self):
#        pass

    @property
    def lhs(self):
        raise NotImplementedError

    @property
    def rhs(self):
        raise NotImplementedError

    @property
    def bcs(self):
        raise NotImplementedError

    @property
    def jac(self):
        return None

    @property
    def lop(self):
        J = self.jac
        if J is not None:
            x = self.lhs.ravel()
            return J*x
        else:
            raise NotImplementedError

    @property
    def jaclm(self):
        return None

    @property
    def rhslm(self):
        return None

    @property
    def loplm(self):
        B = self.jaclm
        if B is not None:
            c = self.rhslm
            lmbd = self.lmbd
            x = self.lhs.ravel()
            rx = np.dot(B.T, lmbd)
            rlmbd = np.dot(B, x) - c  # residuals
            return rx, rlmbd
        return None, None

    @property
    def lmbd(self):
        c = self.rhslm
        if c is not None:
            nl = len(c)
            if not hasattr(self, '_lmbd'):
                self._lmbd = np.zeros(nl)
            if self._lmbd is None:
                self._lmbd = np.zeros(nl)
            if len(self._lmbd) != nl:
                self._lmbd = np.zeros(nl)
        else:
            self._lmbd = None
        return self._lmbd

    @lmbd.setter
    def lmbd(self, lmbd):
        self._lmbd = lmbd

    @property
    def nlmbd(self):
        lmbd = self.lmbd
        if lmbd is None:
            return 0
        else:
            return len(lmbd)

    @property
    def nlhs(self):
        return self.lhs.size

    @property
    def nbcs(self):
        return self.bcs.sum()

    ######################################################
    @property
    def xall(self):
        x = self.lhs.ravel()
        lmbd = self.lmbd
        if lmbd is not None:
            xall = np.append(x, lmbd)
        else:
            xall = x
        return xall

    @xall.setter
    def xall(self, xall):
        n = self.nlhs
        x = xall[:n]
        lmbd = xall[n:]
        self.lhs[:] = x.reshape(self.lhs.shape)
        if len(lmbd) > 0:
            self.lmbd[:] = lmbd
        # self.update()  # UPDATE

    def resall(self, xall):
        self.xall = xall  # update variables
        r = self.lop.ravel() - self.rhs.ravel()
        r[self.bcs.ravel()] = 0.  # clear reactions
        rx, rlmbd = self.loplm
        if rx is None:
            return r
        return np.append(r + rx, rlmbd)

    def lsolve(self, precon=True, **opts):
        if precon:
            self.preconditioner.update()
        p = self.preconditioner
        x0 = self.lhs[~self.bcs]
        b0 = self.rhs[~self.bcs]
        if self.lsolver.__class__.__name__ == 'DirectSolver':
            xbcs = self.lhs[self.bcs]
            b0 -= (p.Jbcs * xbcs)[~p.bcsr]
        c = self.rhslm
        A0 = p.J0 if p.J0 is not None else p.A0
        M0 = p.M0
        B0 = p.B0
        # Solve
        x0 = self.lsolver.solve(A0, b0, x0, M0, B0, c, **opts)
        self.lhs[~self.bcs] = x0
        self.lmbd = self.lsolver.lmbd
        # self.update()  # UPDATE (lhs changed)
        return self.lhs.copy()

    def nsolve(self, **opts):
        xall = self.nsolver.solve(**opts)
        self.xall = xall
        return self.lhs.copy()

    def solve(self, **opts):
        return self.nsolve(**opts)


# if __name__ == '__main__':
#    from fempy.testing import testmodule
#    testmodule(__file__, '-v')
