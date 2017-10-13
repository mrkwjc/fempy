# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

import inspect
import fempy.solvers.nonlin as nonlin


class Model(object):
    default_solver = nonlin.NewtonKrylovSolver

    def __init__(self, domain, **kwargs):
        self.domain = domain
        self.init(domain=None, **kwargs)
        self.solver = self.default_solver

    def init(self, domain, **kwargs):
        pass

    def update(self):
        names = [
                 name for name in self.__class__.__dict__.keys() if
                 (name.endswith('_update') or
                  (name.endswith('_') and not name.endswith('__')))
                ]
        for name in sorted(names):  # sorting is better here than nothing...
            attr = getattr(self, name)
            if callable(attr):
                attr()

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
