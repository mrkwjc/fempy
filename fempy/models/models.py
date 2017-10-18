# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

import inspect
import fempy.solvers.nonlin as nonlin
from fempy.domain.tools import cached_property


class Model(object):
    default_solver = nonlin.NewtonKrylovSolver

    def __init__(self, domain, *args, **kwargs):
        self.domain = domain
        self.solver = self.default_solver
        if hasattr(self, 'init'):
            self.init()
        if hasattr(self, 'setup'):
            self.setup(*args, **kwargs)

    def update(self):
        # get all names in model class and object
        c = self.__class__
        d = self.__dict__
        cdir = dir(c)
        dkeys = d.keys()
        for n in cdir:
            # find properties and invalidate them if they have been 'cached'
            if isinstance(getattr(c, n), cached_property) and n in dkeys:
                # property has been cached so we invalidate it
                del d[n]
            # now find all update functions and call them (without arguments)
            if (n.endswith('_update') or
                    (n.endswith('_') and not n.endswith('__'))):
                attr = getattr(self, n)
                if callable(attr):
                    attr()
#        properties = [n for n in cls_dir
#                      if isinstance(getattr(self.__class__, n), property)]
#        print properties
#        for p in properties:
#            print p
#            if p in obj_dir:  # property has been cached so we remove it
#                del self.__dict__[p]
#        # now find all update functions and call them (without arguments)
#        names = [
#                 n for n in cls_dir if
#                 (n.endswith('_update') or
#                  (n.endswith('_') and not n.endswith('__')))
#                ]
#        for name in sorted(names):  # sorting is better than nothing here...
#            attr = getattr(self, name)
#            if callable(attr):
#                attr()

    def solve(self, **opts):
        if inspect.isclass(self.solver):
            self.solver = self.solver(self)
        self.solver.solve(**opts)
        return self.lhs

    def preview(self, what='lhs'):
        from fempy.geometry import gmsh_io
        gmsh_io.preview_model(self, what)

    def dump(self, fname, what='lhs', ascii=False):
        from fempy.geometry import gmsh_io
        gmsh_io.dump_model(fname, self, what, ascii=ascii)


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
