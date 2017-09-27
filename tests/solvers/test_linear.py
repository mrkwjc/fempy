# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 12:54:09 2016

@author: mwojc


MISSING FUNCTIONALITIES AND TESTS

* only 'lop' should be sufficient to define model
* jacobian is a dense matrix?
* bcs in model changed?
* initialize solvers without model, handle model change properly
* possible lop types should be: method(x), property, LinearOperator,
  only property returning result is supported now
* possible jac types should be: method(x), property, LinearOperator, matrix,
  currently jac can be a sparse matrix or property returning it
* possible jaclm types should be as for jac
* it should be possible to define loplm instead of jaclm (be aware that
  loplm must implement B.T*x AND B*lm)
* test for custom 'ilop'
* test for custom 'ijac'


To be verified: maybe the 'method' in linear solvers should be used
inside M (in matvec defining M) on the reduced system instead of the
global use in 'solve' for the whole problem. That should work better
because the reduced problem is first smaller, secondly usually symmetric.
The problem is possibly the longer run whem lm are present...

"""

import pytest
import numpy as np
import scipy.sparse as sparse
import fempy.solvers.linear as linear
import fempy.solvers.precon as precon
import fempy.solvers.nonlin as nonlin

pn = [p for p in dir(precon) if 'Preconditioner' in p]
pc = [getattr(precon, p) for p in pn]

lsn = [ls for ls in dir(linear) if 'Solver' in ls]
lsc = [getattr(linear, p) for p in lsn]

nsn = [ns for ns in dir(nonlin) if 'Solver' in ns]
nsc = [getattr(nonlin, p) for p in nsn]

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
    info = "MODEL 6 - lop only"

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


class Mfield:
    info = "MODEL 8 - model with fempy fields"

    def __init__(self, Field, ndime, nnode):

        class DummyDomain(object):
            def __init__(self, **kwargs):
                self.__dict__.update(kwargs)
        domain = DummyDomain(ndime=ndime, nnode=nnode)
        rhs = Field(domain, 1.)
        n = rhs.size
        jac = sparse.csr_matrix(np.random.rand(n, n))
        # jac = np.random.rand(n, n)  # TODO: make dense to work

        self.rhs = rhs
        self.jac = jac


class Solver_Test:
    """
    This class will test all linear and nonlinear solvers, except the
    blacklisted, against linear models - non symmetric, non positive definite
    """
    def solver_test(self, solver, model, kind='', n=1, **opts):
        nsolver = 1 if hasattr(solver, 'lsolver') else 0

        import time
        T = 0.
        for i in range(n):
            if not hasattr(model, '__class__'):
                try:
                    m = model(kind)
                except:
                    m = model()
            else:
                m = model
            ls = solver(m)
            p = ls.preconditioner if not nsolver else \
                ls.lsolver.preconditioner

            if i == 0:
                if nsolver:
                    nname = ls.__class__.__name__
                    lname = ls.lsolver.__class__.__name__
                    pname = ls.lsolver.preconditioner.__class__.__name__ if \
                        p is not None else "no preconditioner"
                    print "    Testing %s with %s and %s" \
                        % (nname, lname, pname)
                else:
                    lname = solver.__name__
                    pname = "no preconditioner" if p is None \
                        else p.__class__.__name__
                    print "    Testing %s with %s" \
                        % (lname, pname)

            t0 = time.time()
            if not nsolver:
                ls.update()
            else:
                ls.lsolver.update()

            M = ls.M if not nsolver else ls.lsolver.M
            if M is None:
                print "        Warning: no preconditioner (no jacobian probably)"
            direct = ls.direct if not nsolver else ls.lsolver.direct
            if direct:
                print "        Direct solver cannot handle this"
            if p is None:
                exact = False
            else:
                exact = ls.preconditioner.exact if not nsolver \
                    else ls.lsolver.preconditioner.exact
            if exact:
                print "        Exact preconditioner cannot handle this"
            if M is None and (direct or exact):
                return T, 1

            ls.solve(**opts)
            T += time.time() - t0

            # Test solution
            x = linear._append(m.lhs.ravel(), m.lhslm)
            J = ls.J if hasattr(ls, 'J') else ls.lsolver.J
            M = ls.M if hasattr(ls, 'M') else ls.lsolver.M
            if hasattr(m, 'lhs0'):
                # Test if solution is as expected
                assert np.allclose(x, m.lhs0)
            if hasattr(m, 'rhs0'):
                # Test if jacobian is OK (jacobian is assumed to be exact)
                assert np.allclose(J.dot(x), m.rhs0)
                # Test if preconditioner is OK (only for exact precs)
                if p is not None and p.exact:
                    assert np.allclose(M.dot(m.rhs0), x)
        return T, 0


class Test_Linear_Solvers(Solver_Test):
    test_linear_only = False
    test_nonlinear_only = False
    models = [M, Mbcs, Mlm]
    preconditioners = pc + [None]
    solvers = lsc  # [ls for ls in lsc if not ls.direct]
    nsolvers = nsc

    def test_all_solvers(self, capsys):
        N = 1  # NUMBER OF SOLVER PASSAGES FOR EVERY MODEL

        models = self.models
        preconditioners = self.preconditioners
        solvers = self.solvers
        nsolvers = self.nsolvers

        with capsys.disabled():
            print "\n"
            for model in models:
                print model.info
                Tl = 100000000.
                bs = ''
                bp = ''
                Tn = 100000000.
                bn = ''
                bsn = ''
                bpn = ''
                for solver in solvers:
                    sname = solver.__name__
                    for p in preconditioners:
                        pname = 'no preconditioner' if p is None else p
                        if p == 'default':
                            pname = solver.preconditioner.__name__
                        if not isinstance(pname, str):
                            pname = pname.__name__
                        if solver.direct and p != 'default':
                            if p is None or not p.exact:
                                continue
                        if solver in pblacklist and p in pblacklist[solver]:
                            continue
                        if solver not in blacklist:
                            if p is not 'default':
                                solver.preconditioner = p
                            if not self.test_nonlinear_only:
                                tl, err = self.solver_test(solver, model,
                                                           kind='', n=N)
                                if tl < Tl and not err:
                                    Tl = tl
                                    bs = sname
                                    bp = pname
                            if not self.test_linear_only:
                                for nsolver in nsolvers:
                                    nsolver.lsolver = solver
                                    tn, err = self.solver_test(nsolver, model,
                                                               kind='', n=N,
                                                               inner_maxiter=10)
                                    if tn < Tn and not err:
                                        Tn = tn
                                        bsn = sname
                                        bpn = pname
                                        bn = nsolver.__name__
                if not self.test_nonlinear_only:
                    print 'Best linear time: %s s' % Tl
                    print 'Best linear solver: %s with %s' % (bs, bp)
                if not self.test_linear_only:
                    print 'Best non-linear time: %s s' % Tn
                    print 'Best non-linear solver: %s with %s and %s' \
                        % (bn, bsn, bpn)


class Test_Basic(Solver_Test):
    def test_empty_model(self):
        with pytest.raises(AttributeError):
            linear.LinearSolver(Mempty)

    def test_rhs_only_model(self):
        with pytest.raises(AttributeError):
            linear.LinearSolver(Mrhs).solve()

    def test_lop_only_model(self):
        linear.IterativeSolver(Mlop()).solve()

    def test_class_model(self):
        linear.LinearSolver(Mclass).solve()


class Test_Field_Solve(Solver_Test):
    def test_field_solve(self):
        from fempy.fields import nfields
        self.field_solve(nfields.nScalar, ndime=1)
        self.field_solve(nfields.nScalar, ndime=2)
        self.field_solve(nfields.nScalar, ndime=3)

        self.field_solve(nfields.nVector, ndime=1)
        self.field_solve(nfields.nVector, ndime=2)
        self.field_solve(nfields.nVector, ndime=3)

        self.field_solve(nfields.nTensor, ndime=1)
        self.field_solve(nfields.nTensor, ndime=2)
        self.field_solve(nfields.nTensor, ndime=3)

        self.field_solve(nfields.nTensor3, ndime=1)
        self.field_solve(nfields.nTensor3, ndime=2)
        self.field_solve(nfields.nTensor3, ndime=3)

        self.field_solve(nfields.nTensor4, ndime=1)
        self.field_solve(nfields.nTensor4, ndime=2)
        self.field_solve(nfields.nTensor4, ndime=3)

    def field_solve(self, Field, ndime=2, nnode=10):
        Solver = linear.DirectSolver

        # no bcs
        m = Mfield(Field, ndime, nnode)
        ls = Solver(m)
        xn = ls.solve()
        assert type(xn) is Field

        r = ls.residual()
        A = m.jac
        x = m.lhs.ravel()
        b = m.rhs.ravel()
        assert np.allclose(r, A.dot(x) - b)

        # with bcs
        m = Mfield(Field, ndime, nnode)
        m.bcs = np.zeros_like(m.rhs, dtype=bool)
        m.bcs[[0, -1]] = True
        ls = Solver(m)
        xn = ls.solve()
        assert type(xn) is Field

        r = ls.residual()
        A = m.jac
        x = m.lhs.ravel()
        b = m.rhs.ravel()
        # b at fixed nodes should remain???
        assert np.allclose(r, A.dot(x) - b)

#        # with bcs - all True
#        m = Mfield(Field, ndime, nnode)
#        m.bcs = np.zeros_like(m.rhs, dtype=bool)
#        m.bcs[:] = True
#        ls = Solver(m)
#        xn = ls.solve()
#        assert type(xn) is Field
#
#        r = ls.residual()
#        A = m.jac
#        x = m.lhs.ravel()
#        b = m.rhs.ravel()
#        # b at fixed nodes should remain???
#        assert np.allclose(r, A.dot(x) - b)

        # with lm
        m = Mfield(Field, ndime, nnode)
        m.bcs = np.zeros_like(m.rhs, dtype=bool)
        m.bcs[[0, -1]] = True
        m.jaclm = np.random.rand(3, m.bcs.size)
        ls = Solver(m)
        xn = ls.solve()
        assert type(xn) is Field

        r = ls.residual()
        A = m.jac
        x = m.lhs.ravel()
        b = m.rhs.ravel()
        B = m.jaclm
        lm = m.lhslm
        c = m.rhslm
        rx = A.dot(x) + B.T.dot(lm) - b
        rlm = B.dot(x) - c
        rall = np.concatenate((rx, rlm))

        assert np.allclose(r, rall)


if __name__ == '__main__':
    # import pytest
    pytest.main([str(__file__), '-v'])  # Run tests from current file
