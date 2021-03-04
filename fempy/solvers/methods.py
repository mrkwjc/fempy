# -*- coding: utf-8 -*-
"""
Created on Fri Apr  8 11:51:44 2016

@author: mwojc
"""
from fempy.backends import np
from fempy.backends import sparse
from fempy.solvers._solver import Solver


class linear(Solver):
    direct = False
    # We should define fallback solvers in backend
    # Here no 'if np.cupy' should occur, everything must be transparent
    if np.cupy is not None:
        method = staticmethod(sparse.linalg.bicgstab)
    else:
        method = staticmethod(sparse.linalg.lgmres)

    def getopts(self, options=None):
        options = Solver.getopts(self, options)
        if 'atol' not in options:
            if 'tol' in options:
                options['atol'] = options['tol']
            else:
                options['atol'] = 1e-5  # default tol in lgmres
        return options

    def solve(self, A, b, x0=None, M=None, **options):
        options = self.getopts(options)
        x, info = self.method(A, b, x0=x0, M=M, **options)
        self.info = info
        return x, info
    __call__ = solve


# ITERATIVE SOLVERS
class iterative(linear):
    pass


class bicgstab(iterative):
    default_options = {'atol': 'legacy'}  # old behavior
    method = staticmethod(sparse.linalg.bicgstab)


# class cg(iterative):
#     # default_options = {'atol': 'legacy'}  # old behavior
#     method = staticmethod(sparse.linalg.cg)


if np.cupy is None:
    class lgmres(iterative):
        # default_options = {'atol': 'legacy'}  # old behavior
        method = staticmethod(sparse.linalg.lgmres)


    class gmres(iterative):
        method = staticmethod(sparse.linalg.gmres)
        default_options = {'atol': 'legacy'}  # old behavior


    # Seems to not work without preconditioner
    #class cg(iterative):
    #    method = staticmethod(sparse.linalg.cg)


    class cgs(iterative):
        default_options = {'atol': 'legacy'}  # old behavior
        method = staticmethod(sparse.linalg.cgs)


    # This is solver only for symmetric systems - need to be tested
    # class Minres(IterativeSolver):
    #     method = staticmethod(sparse.linalg.minres)


# if pyamg is present
# try:
#     from pyamg import krylov
# Seems to not work if the system is not positively defined
#    class AmgCg(IterativeSolver):
#        method = staticmethod(krylov.cg)

# Seems to not work at all
#    class AmgSteepestDescent(IterativeSolver):
#        method = staticmethod(krylov.steepest_descent)

# This is solver only for symmetric systems - need to be tested
#    class AmgMinimalResidual(IterativeSolver):
#        method = staticmethod(krylov.minimal_residual)

# There are some exactness troubles in this solver it finishes before
# tol is reached
#    class amg_bicgstab(iterative):
#        method = staticmethod(krylov.bicgstab)

# Prints annoying warnings in testing
#    class amg_fgmres(iterative):
#        method = staticmethod(krylov.fgmres)

#    class amg_gmres(iterative):
#        method = staticmethod(krylov.gmres)
# except ImportError:
#     pass


# DIRECT SOLVER
class direct(linear):
    direct = True

    def method(self, A, b, x0=None, M=None, **options):
        if M is None:
            raise ValueError("No jacobian? Direct solver cannot handle this.")
        x = M*b
        return x, 0


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)


#    from fempy.backends import  np
#    A = np.random.rand(5,5)
#    b = np.random.rand(5)
#    s = iterative()
#    print s.solve(A, b)
