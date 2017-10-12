# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

import inspect
import fempy.solvers.nonlin as nonlin
import fempy.solvers.linear as linear
#import fempy.solvers.precon as precon
#import numpy as np


class Model(object):
    default_solver = nonlin.NewtonKrylovSolver
    #default_solver = linear.IterativeSolver
    #default_solver = linear.DirectSolver

    def __init__(self, domain, **kwargs):
        self.domain = domain
        self.init(domain, **kwargs)
        self.solver = self.default_solver

    def init(self, domain, **kwargs):
        pass

#    def update(self, lhs=None, time=None):
#        n = self.lhs.nsize
#        if lhs is not None:
#            if len(lhs) == n:
#                self.lhs[:] = lhs
#            else:
#                lhs, lhslm = lhs[:n], lhs[n:]
#                self.lhs[:] = lhs
#                self.lhslm[:] = lhslm
#        if time is not None:
#            self.time = time
#        # This is really slow - something better is necessary
#        methods = inspect.getmembers(self, predicate=inspect.ismethod)
#        for name, method in methods:
#            if name.endswith('_update') or \
#                    (name.endswith('_') and not name.endswith('__')):
#                if len(inspect.getargspec(method).args) == 3:
#                    method(lhs, time)
#                elif len(inspect.getargspec(method).args) == 2:
#                    method(lhs)  # or method(self, time) ???
#                else:
#                    raise AttributeError("Wrong update method: %s" % name)

    def solve(self, **opts):
        if inspect.isclass(self.solver):
            self.solver = self.solver(self)
        self.solver.solve(**opts)
        return self.lhs

    def preview(self, what='lhs'):
        from fempy.geometry import gmsh_io
        gmsh_io.preview_model(self, what)




if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
