# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

import fempy.solvers.nonlin as nonlin
#import fempy.solvers.linear as linear
#import fempy.solvers.precon as precon
#import numpy as np


class Model(object):
    solver = nonlin.NewtonKrylovSolver

    def __init__(self, domain, **kwargs):
        self.domain = domain
        self.init(domain, **kwargs)
        self.solver = self.solver(self)

    def init(self, domain, **kwargs):
        pass

    def solve(self, **opts):
        return self.solver.solve(**opts)


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
