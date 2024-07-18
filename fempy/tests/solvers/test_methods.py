# -*- coding: utf-8 -*-
"""
Created on Tue Jun 28 12:54:09 2016

@author: mwojc
"""
from __future__ import print_function
import pytest
import inspect
from fempy.backends import np
from fempy.backends import sparse
import fempy.solvers.methods as methods
import fempy.solvers.precon as precon

# List of linear solver methods
methods = [ls for ls in methods.__dict__.values()
           if inspect.isclass(ls) and issubclass(ls, methods.linear)]


class Test_Linear_Methods:
    def test_linear_methods(self, capsys):
        n = 20
        tol = 1e-10
        Ad = np.random.rand(n, n)
#        Ad = Ad.dot(Ad.T)       # positively definite
#        Ad /= Ad.max()
#        Ad = (Ad + Ad.T)/2.     # symmetric
        As = sparse.csc_matrix(Ad)
        b = np.random.rand(n)
        x0 = np.linalg.solve(Ad, b)
        with capsys.disabled():
            print("\n")
            for ls in methods:
                print("Testing {} method".format(ls.__name__))
                ls = ls()
                if not ls.direct and not ls.__class__.__name__ in ['cg']:  # iterative
                    x, _ = ls.solve(Ad, b, M=precon.ilu()(Ad), atol=tol)
                    assert np.allclose(x, x0)
                    x, _ = ls.solve(As, b, M=precon.lu()(Ad), atol=tol)
                    assert np.allclose(x, x0)
                    x, _ = ls.solve(As, b, maxiter=1000, atol=tol)
                    assert np.allclose(x, x0, 1e-4, 1e-4)
                elif not ls.direct and ls.__class__.__name__ in ['cg']:
                    Adcg = Ad.dot(Ad.T)  # positive definite
                    Ascg = sparse.csc_matrix(Adcg)
                    x0cg = np.linalg.solve(Adcg, b)
                    x, _ = ls.solve(Adcg, b, M=precon.ilu()(Adcg), tol=tol)
                    assert np.allclose(x, x0cg)
                    x, _ = ls.solve(Ascg, b, M=precon.lu()(Adcg), tol=tol)
                    assert np.allclose(x, x0cg)
                    x, _ = ls.solve(Ascg, b, maxiter=1000, tol=tol)
                    assert np.allclose(x, x0cg)
                else:  # direct
                    with pytest.raises(ValueError):
                        x, _ = ls.solve(Ad, b)
                    x, _ = ls.solve(Ad, b, M=precon.lu()(Ad))
                    assert np.allclose(x, x0)
                    x, _ = ls.solve(As, b, M=precon.lu()(As))
                    assert np.allclose(x, x0)
                print("OK")


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
