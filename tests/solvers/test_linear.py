# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 12:54:09 2016

@author: mwojc
"""

import pytest
import numpy as np
import scipy.sparse as sparse
import fempy.solvers.linear as linear
import fempy.solvers.precon as precon


pn = [p for p in dir(precon) if 'Preconditioner' in p]
pc = [getattr(precon, p) for p in pn]

lsn = [ls for ls in dir(linear) if 'Solver' in ls]
lsc = [getattr(linear, p) for p in lsn]


l = linear
# Preconditioners causing problems
# pblack = [precon.AmgPreconditioner, precon.Preconditioner]

# Preconditioners causing problems
pblacklist = {l.CgsSolver: (None, precon.DiagPreconditioner),
              l.CgSolver: (None, precon.DiagPreconditioner),
              l.BicgstabSolver: (None, precon.DiagPreconditioner),
              l.AmgBicgstabSolver: (None, precon.DiagPreconditioner),
              l.AmgMinimalResidualSolver: (None,
                                           precon.DiagPreconditioner),
              l.AmgGmresSolver: (None, precon.DiagPreconditioner),
              l.AmgFgmresSolver: (None, precon.DiagPreconditioner),
              l.GmresSolver: (precon.DiagPreconditioner,),
              }


# Solvers causing problems
blacklist = [l.MinresSolver,
             l.AmgSteepestDescentSolver,
             l.AmgCgSolver,
#             l.AmgBicgstabSolver,
#             l.AmgFgmresSolver,
#             l.AmgGmresSolver,
#             l.AmgMinimalResidualSolver,
#             l.BicgstabSolver,
#             l.CgSolver,
#             l.CgsSolver,
#             l.GmresSolver
             ]


# Dummy model
class M:
    info = "MODEL 1 - no bcs, no lm"

    def __init__(self, kind=''):
        n = 10
        rhs = np.random.rand(n)
        jac = sparse.csr_matrix(np.random.rand(n, n))
        if 'pos' in kind:
            jac = jac.dot(jac.T)       # positively definite
            jac /= jac.max()
        if 'sym' in kind:
            jac = (jac + jac.T)/2.          # symmetric

        jac0 = jac.copy()
        rhs0 = rhs.copy()
        ijac0 = np.linalg.inv(jac.toarray())
        lhs0 = ijac0.dot(rhs0)

        self.jac = jac
        self.rhs = rhs

        # solution
        self.jac0 = jac0
        self.ijac0 = ijac0
        self.lhs0 = lhs0
        self.rhs0 = rhs0


# Dummy model with bcs
class Mbcs:
    info = "MODEL 2 - with bcs, no lm"

    def __init__(self, kind=''):
        n = 10
        rhs = np.random.rand(n)
        jac = sparse.csr_matrix(np.random.rand(n, n))
        if 'pos' in kind:
            jac = jac.dot(jac.T)       # positively definite
            jac /= jac.max()
        if 'sym' in kind:
            jac = (jac + jac.T)/2.          # symmetric

        lhs = np.zeros_like(rhs)
        bcs = np.zeros_like(rhs, dtype=bool)
        bcs[[0, -1]] = True
        lhs[bcs] = [0, 1.]

        # Solve
        jac0 = jac.copy()
        jac0[bcs] = 0.
        jac0[bcs, bcs] = 1.
        rhs0 = rhs.copy()
        rhs0[bcs] = lhs[bcs]

        ijac0 = np.linalg.inv(jac0.toarray())
        lhs0 = ijac0.dot(rhs0)

        self.rhs = rhs
        self.jac = jac
        self.lhs = lhs
        self.bcs = bcs

        # solution
        self.jac0 = jac0
        self.ijac0 = ijac0
        self.lhs0 = lhs0
        self.rhs0 = rhs0


# Dummy model with lm
class Mlm:
    info = "MODEL 3 - with bcs, with lm"

    def __init__(self, kind=''):
        n = 10
        nlm = 3
        rhs = np.random.rand(n)
        jac = sparse.csr_matrix(np.random.rand(n, n))
        if 'pos' in kind:
            jac = jac.dot(jac.T)       # positively definite
            jac /= jac.max()
        if 'sym' in kind:
            jac = (jac + jac.T)/2.          # symmetric

        lhs = np.zeros_like(rhs)
        bcs = np.zeros_like(rhs, dtype=bool)
        bcs[[0, -1]] = True
        lhs[bcs] = [0, 1.]

        jaclm = np.random.rand(nlm, n)
        rhslm = np.random.rand(nlm)

        jac0 = jac.copy()
        jac0[bcs] = 0.
        jac0[bcs, bcs] = 1.
        jaclm0 = jaclm.copy()
        jaclm0T = jaclm0.T
        jaclm0T[bcs] = 0.

        jac0 = sparse.bmat([[jac0, jaclm0T], [jaclm0, None]]).tocsc()

        rhs0 = rhs.copy()
        rhs0[bcs] = lhs[bcs]
        rhs0 = np.append(rhs0, rhslm)

        ijac0 = np.linalg.inv(jac0.toarray())
        lhs0 = ijac0.dot(rhs0)

        self.rhs = rhs
        self.jac = jac
        self.lhs = lhs
        self.bcs = bcs
        self.jaclm = jaclm
        self.rhslm = rhslm

        # solution
        self.jac0 = jac0
        self.ijac0 = ijac0
        self.lhs0 = lhs0
        self.rhs0 = rhs0


class Mempty:
    info = "MODEL 4 - empty"


class Mrhs:
    info = "MODEL 5 - rhs only"

    n = 10
    rhs = np.random.rand(n)


class Mlop(Mlm):
    info = "MODEL 7 - lop only"

    def __init__(self, kind=''):
        Mlm.__init__(self)
        self.jac_for_lop = self.jac
        del self.jac

    @property
    def lop(self):
        return self.jac_for_lop * self.lhs


class Mclass:
    info = "MODEL 7 - class definition"

    n = 10
    rhs = np.random.rand(n)
    lhs = np.zeros(n)
    jac = sparse.csr_matrix(np.random.rand(n, n))
    # lop = property(lambda x: jac1*lhs)


class Test_Linear_Solvers:
    def solver_test(self, solver, model, p='default', kind='', n=1, **opts):
        import time
        T = 0.
        for i in range(n):
            m = model(kind)
            ls = solver(m)
            if p != 'default':
                ls.preconditioner = p
            p = ls.preconditioner

            if i == 0:
                lname = solver.__name__
                pname = "no preconditioner" if p is None \
                    else p.__class__.__name__
                print "    Testing %s with %s" % (lname, pname)

            t0 = time.time()
            ls.solve(**opts)
            T += time.time() - t0
            # Test if solution is as expected
            assert np.allclose(ls.x, m.lhs0)
            # Test if jacobian is OK (jacobian is assumed to be exact)
            assert np.allclose(ls.J*ls.x, m.rhs0)
            # Test if preconditioner is OK (only for exact precs)
            if p is not None and p.exact:
                assert np.allclose(ls.M*ls.b, m.lhs0)
        return T

    def test_all_solvers(self, capsys):
        N = 1  # NUMBER OF SOLVER PASSAGES FOR EVERY MODEL

        models = [M, Mbcs, Mlm]
        preconditioners = pc + [None]
        solvers = lsc  # [ls for ls in lsc if not ls.direct]

        with capsys.disabled():
            print "\n"
            for model in models:
                print model.info
                T = 100000000.
                bs = ''
                bp = ''
                for solver in solvers:
                    for p in preconditioners:
                        if solver.direct and (p is None or not p.exact):
                            continue
                        # if p in pblack:
                        #    continue
                        if solver in pblacklist and p in pblacklist[solver]:
                            continue
                        if solver not in blacklist:
                            t = self.solver_test(solver, model, p, '', N)
                            if t < T:
                                T = t
                                bs = solver.__name__
                                bp = p.__name__ if p is not None \
                                    else 'no preconditioner'
                print 'Best time: %s s' % T
                print 'Best solver: %s with %s\n' % (bs, bp)

    def test_empty_model(self):
        with pytest.raises(AttributeError):
            linear.LinearSolver(Mempty)

    def test_rhs_only_model(self):
        with pytest.raises(AttributeError):
            linear.LinearSolver(Mrhs).solve()

    def test_lop_only_model(self):
        self.solver_test(linear.IterativeSolver, Mlop)

    def test_class_model(self):
        linear.LinearSolver(Mclass).solve()

    # needed tests for different lhs shapes


if __name__ == '__main__':
    # import pytest
    pytest.main([str(__file__), '-v'])  # Run tests from current file
