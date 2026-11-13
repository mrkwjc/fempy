# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.models.poisson import Poisson
from fempy.fields.gfields import gScalar, gField
from fempy.fields.operators import lform, operator, nabla_n, nabla, dot
from fempy.backends import np, sparse
from fempy.domain.tools import cached_property
from fempy.solvers import linear


class PoissonSVE(Poisson):
    default_solver = linear.PyPardisoSolver
    # default_solver = linear.BicgstabSolver
    # default_solver.default_preconditioner = None

    def setup(self):
        self.domain.update(-self.domain.XC)  # move to barycenter
        nd = self.domain.ndime
        VOL = self.domain.vol
        self.svesize = VOL**(1./nd)
        self.ell = self.svesize

    @cached_property
    def B(self):
        B = lform(gScalar(self.domain.boundary, 1.),
                  nabla_n(self.p.onboundary))
        return B.field

    @property
    def R(self):
        b = self.domain.boundary
        x = b.gcoors
        gvol = b.gvol
        R = np.einsum('eg,egl,egj,eg->jl', self.alpha, x, x, gvol)
        return R

    @property
    def G(self):
        b = self.domain.boundary
        opu = operator(self.p.onboundary)
        x = b.gcoors
        opb = np.einsum('egn,eg,egl->egnl', opu, self.alpha, x)
        G = lform(gScalar(b, 1.), opb)
        return G.field

    @property
    def AIJav(self):
        d = self.domain
        return np.einsum('egij,eg->ij', self.aij, d.gvol)/d.vol

    def _solve_direct(self, B, G):
        assert self.solver.preconditioner.exact
        self.solver.update()
        P = self.solver.P
        return P*B, P*G

    def _solve_cg(self, B, G):  #, A=None, M=None, Bstar0=None, Gstar0=None):
        A = self.jac

        M = sparse.diags(1/A.diagonal(), 0)
        Bstar = np.zeros_like(B)
        Gstar = np.zeros_like(G)

        for i, b in enumerate(B.T):
            Bstar[:, i] = sparse.linalg.cg(A, b, x0=Bstar[:, i], M=M)[0]
        for i, b in enumerate(G.T):
            Gstar[:, i] = sparse.linalg.cg(A, b, x0=Gstar[:, i], M=M)[0]
        return Bstar, Gstar

    def _solve_generalized(self, Pj=None, method='direct'):
        B = self.B
        G = self.G
        solver = {'direct': self._solve_direct,
                  'cg':    self._solve_cg}
        Bstar, Gstar = solver[method](B, G)
        R = self.R
        V = self.domain.vol
        IV = V*np.eye(self.domain.ndime)

        Mstar = np.linalg.inv(B.T @ Bstar)

        AIJ = (R - G.T @ Gstar +
               (G.T @ Bstar - IV) @ Mstar @ (B.T @ Gstar - IV))/V

        p = None
        if Pj is not None:
            H = Gstar + V*Bstar + Bstar @ Mstar @ (B.T @ Gstar)
            p = H @ np.asarray(Pj)
            self.lhs[:] = p

        return AIJ, p

    def solve_generalized(self, Pj=None, ell=None, **kwargs):
        ell = self.svesize if ell is None else ell
        aijb = self.aij.onboundary
        n = self.domain.boundary.normal
        self.alpha[:] = np.einsum('...ij,...i,...j', aijb, n, n)/ell
        return self._solve_generalized(Pj, **kwargs)

    def solve_kinematic_via_generalized(self, Pj=None, **kwargs):
        ell = self.svesize * 1e-4
        return self.solve_generalized(Pj, ell, **kwargs)

    def solve_static_via_generalized(self, Pj=None, **kwargs):
        ell = self.svesize * 1e4
        return self.solve_generalized(Pj, ell, **kwargs)

    def solve_self_consistent(self, Pj=None, ell=None,
                              maxiter=10, rtol=1e-4, **kwargs):
        ell = self.ell if ell is None else ell
        n = self.domain.boundary.normal
        AIJi, p = self.solve_generalized(Pj, ell, **kwargs)
        # AIJi = self.AIJav
        for i in range(maxiter):
            self.alpha[:] = np.einsum('ij,...i,...j',
                                      AIJi, n, n)/ell
            AIJ, p = self._solve_generalized(Pj, **kwargs)
            dAIJ = AIJi - AIJ
            err = np.sqrt(np.tensordot(dAIJ, dAIJ)/np.tensordot(AIJi, AIJi))
            print(f"S-C iteration {i}, relative error: {err}")
            if err <= rtol:
                break
            AIJi = AIJ
        return AIJ, p

    # def solve_self_consistent_ell(self, Pj=None, ell=None,
    #                            maxiter=100, rtol=1e-4, **kwargs):
    #     ell0 = self.ell if ell is None else ell
    #     n = self.domain.boundary.normal
    #     aijb = self.aij.onboundary
    #     alpha0 = np.einsum('...ij,...i,...j', aijb, n, n)
    #     self.alpha[:] = alpha0/ell0
    #     AIJi, p = self._solve_generalized(Pj, **kwargs)
    #     for i in range(maxiter):
    #         alphai = np.einsum('ij,...i,...j', AIJi, n, n)
    #         elli = ell0*alphai.average/alpha0.average
    #         self.alpha[:] = alpha0/elli
    #         AIJ, p = self._solve_generalized(Pj, **kwargs)
    #         dAIJ = AIJi - AIJ
    #         err = np.sqrt(np.tensordot(dAIJ, dAIJ)/np.tensordot(AIJi, AIJi))
    #         print(f"S-C iteration {i}, ell: {elli}, relative error: {err}")
    #         if err <= rtol:
    #             break
    #         AIJi = AIJ
    #         # ell0 = elli
    #     return AIJ, p

    def solve_periodic(self, Pj=None):
        # if not self.solver.preconditioner.exact:
        #     raise NotImplementedError
        # collect periodic nodes
        d = self.domain
        nn = self.domain.nnode
        nd = self.domain.ndime
        x = self.domain.coors
        if nd == 2:
            left = d.ngroups.ngroup('__left__', sortby='y').tolist()
            right = d.ngroups.ngroup('__right__', sortby='y').tolist()
            bottom = d.ngroups.ngroup('__bottom__', sortby='x').tolist()
            top = d.ngroups.ngroup('__top__', sortby='x').tolist()
            assert np.allclose(x[left, 1], x[right, 1])
            assert np.allclose(x[top, 0], x[bottom, 0])
            master, slave = left+bottom, right+top
            self.bcseq = [[master, slave, [1., -1., 0.]]]
            self.bcs['__left__*__bottom__'] = True
        else:
            left = d.ngroups.ngroup('__left__', sortby='yz').tolist()
            right = d.ngroups.ngroup('__right__', sortby='yz').tolist()
            bottom = d.ngroups.ngroup('__bottom__', sortby='xz').tolist()
            top = d.ngroups.ngroup('__top__', sortby='xz').tolist()
            front = d.ngroups.ngroup('__front__', sortby='xy').tolist()
            back = d.ngroups.ngroup('__back__', sortby='xy').tolist()
            assert np.allclose(x[left, 1], x[right, 1])
            assert np.allclose(x[left, 2], x[right, 2])
            assert np.allclose(x[top, 0], x[bottom, 0])
            assert np.allclose(x[top, 2], x[bottom, 2])
            assert np.allclose(x[front, 0], x[back, 0])
            assert np.allclose(x[front, 1], x[back, 1])

            master, slave = left+bottom+back, right+top+front
            self.bcseq = [[master, slave, [1., -1., 0.]]]
            self.bcs['__left__*__bottom__*__back__'] = True
        # Solve
        self.alpha[:] = 0.    # to be sure nothing is added to jac
        self.solver.update()  # WARNING: what if custom updates are done?
        Xp = np.zeros((nn, nd))
        Fp = np.zeros((nn, nd))
        N = nabla(self.p)
        for q in range(nd):
            c = gField(d, self.aij[..., q, :])
            Fp[..., q] = lform(c, N)
            self.f[:] = Fp[..., q]
            Xp[..., q] = self.solve()  # using default solver
        AIJ = self.AIJav - Xp.T @ Fp / self.domain.vol
        # Cleanup (for other methods to work)
        self.bcseq = None
        self.bcs[:] = False
        self.p[:] = 0.
        self.f[:] = 0.
        # Get p
        p = None
        if Pj is not None:
            p = Xp @ np.asarray(Pj)
            self.lhs[:] = p
        return AIJ, p

    def solve_kinematic(self, Pj=None):
        nd = self.domain.ndime
        nn = self.domain.nnode
        self.alpha[:] = 0.    # to be sure nothing is added to jac
        self.bcs['boundary'] = True  # fix boundary
        self.solver.update()  # jac is recreated with bcs added
        AIJ = np.empty((nd, nd))
        Xp = np.zeros((nn, nd))
        for j in range(nd):
            # Apply Pj unitary in j direction (Pj*xj)
            self.lhs['boundary'] = self.domain.coors['boundary', j]
            Xp[..., j] = self.solve()  # using default solver
            AIJ[j] = self.qi.average   # average flux gives conductions
        # Cleanup (for other methods to work)
        self.bcs[:] = False
        self.p[:] = 0.
        # Get p
        p = None
        if Pj is not None:
            p = Xp @ np.asarray(Pj)
            self.lhs[:] = p
        return AIJ, p

    def solve_static(self, Pj=None):
        nd = self.domain.ndime
        nn = self.domain.nnode
        self.alpha[:] = 0.    # to be sure nothing is added to jac
        corner = '__left__*__bottom__'
        if nd == 3:
            corner += '*__back__'
        self.bcs[corner] = True  # fix single point
        self.solver.update()  # jac is recreated with bcs added
        B = self.B
        Bstar = np.zeros((nn, nd))
        for j in range(nd):
            self.f[:] = B[..., j]
            Bstar[..., j] = self.solve()  # using default solver
        AIJ = np.linalg.inv(B.T @ Bstar) * self.domain.vol
        # Cleanup (for other methods to work)
        self.bcs[:] = False
        self.p[:] = 0.
        # Get p
        p = None
        if Pj is not None:
            p = Bstar @ (AIJ @ np.asarray(Pj))
            self.lhs[:] = p
        return AIJ, p

    # def solve_mkbc(self, Pj=[1,1,1]):
    #     self.alpha[:] = 0.    # to be sure nothing is added to jac
    #     self.bcs['__left__*__bottom__*__back__'] = True  # fix single point
    #     B = self.B
    #     self.jaclm = B.T
    #     self.rhslm = np.asarray(Pj)*self.domain.vol
    #     self.solver.update()  # jac is recreated with bcs added
    #     self.solve()
