# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 12:54:09 2016

@author: mwojc
"""

import pytest
import numpy as np
import fempy.solvers.linear as linear
import fempy.solvers.nonlin as nonlin
import test_linear as tlin


l = linear
# Linear solvers causing problems
tlin.blacklist = tlin.blacklist + \
                    [l.AmgBicgstabSolver,
                     l.AmgMinimalResidualSolver
                     ]


class Mscipy:
    info = "MODEL 1 - integro-differential equation from scipy docs"

    def __init__(self):
        n = 25
        self.n = n
        self.rhs = np.zeros((n, n))
        self.lhs = np.zeros((n, n))

    @property
    def lop(self):
        # parameters
        nx, ny = self.n, self.n
        hx, hy = 1./(nx-1), 1./(ny-1)

        P_left, P_right = 0, 0
        P_top, P_bottom = 1, 0

        P = self.lhs
        d2x = np.zeros_like(P)
        d2y = np.zeros_like(P)

        d2x[1:-1] = (P[2:]   - 2*P[1:-1] + P[:-2]) / hx/hx
        d2x[0]    = (P[1]    - 2*P[0]    + P_left)/hx/hx
        d2x[-1]   = (P_right - 2*P[-1]   + P[-2])/hx/hx
    
        d2y[:,1:-1] = (P[:,2:] - 2*P[:,1:-1] + P[:,:-2])/hy/hy
        d2y[:,0]    = (P[:,1]  - 2*P[:,0]    + P_bottom)/hy/hy
        d2y[:,-1]   = (P_top   - 2*P[:,-1]   + P[:,-2])/hy/hy

        return d2x + d2y - 10*np.cosh(P).mean()**2


class Test_NonLinear_Solvers(tlin.Test_Linear_Solvers):
    test_nonlinear_only = True
    models = [Mscipy]
    preconditioners = tlin.pc + [None]
    solvers = tlin.lsc
    nsolvers = tlin.nsc


if __name__ == '__main__':
    # import pytest
    pytest.main([str(__file__), '-v'])  # Run tests from current file
