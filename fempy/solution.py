# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 12:02:28 2014

@author: mwojc
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu, LinearOperator
from scipy.optimize.nonlin import newton_krylov, NoConvergence

from fempy.fields.operators import qform

class UpdatedLinearOperator(LinearOperator):
    def __init__(self, model):
        self.model = model
        self.update()

    def update(self, u=None, f=None):
        pass
        m = self.model
        m.cijklp[:] = m.cijklp_step
        m.K = qform(m.cijklp, m.bu, m.bu)
        ss = m.u.sshape
        d = m.d
        r = m.r
        ni = d.ni(ss)[~r].ravel()
        K = m.K
        Kr = K[ni]
        Kr = Kr[:, ni]
        lu = splu(Kr)
        LinearOperator.__init__(self, Kr.shape, matvec=lu.solve)


def isolve3(R, F, u, r, K, m, updated=True, **kwargs):
    ss = u.sshape
    d = u.domain
    ni = d.ni(ss)[~r].ravel()  # TODO: test for tensor u
    Kr = K[ni]
    Kr = Kr[:, ni]
    Fr = F[~r].ravel()
    ur = u[~r]
    urshape = ur.shape
    ur = ur.ravel()

    def Rr(ur):
        u[~r] = ur.reshape(urshape)
        return R(u)[~r].ravel() - Fr

    if updated:
        M = UpdatedLinearOperator(m)  # inverse of Kr
    else:
        lu = splu(Kr)
        M = LinearOperator(Kr.shape, matvec=lu.solve)
    try:
        Ur = newton_krylov(Rr, ur, inner_M=M, **kwargs)
    except NoConvergence as NoC:
        raise NoC
        #Ur = NoC.args[0]
    u[~r] = Ur.reshape(urshape)
    R = R(u) #(K*u.ravel()).reshape(u.shape)
    R = u.factory(R)

    return u, R


def isolve2(R, F, u, r, K, verbose=1, maxiter=20, f_tol=None):
    ss = u.sshape
    d = u.domain
    ni = d.ni(ss)[~r].ravel()  # TODO: test for tensor u
    Kr = K[ni]
    Kr = Kr[:, ni]
    Fr = F[~r].ravel()
    ur = u[~r]
    urshape = ur.shape
    ur = ur.ravel()

    def Rr(ur):
        u[~r] = ur.reshape(urshape)
        return R(u)[~r].ravel() - Fr

    lu = splu(Kr)
    # Ur = lu.solve(Fr)    
    M = LinearOperator(Kr.shape, matvec=lu.solve)  # inverse of Kr
    try:
        Ur = newton_krylov(Rr, ur, inner_M=M, verbose=verbose,
                           maxiter=maxiter, f_tol=f_tol)
    except NoConvergence as NoC:
        raise NoC
        #Ur = NoC.args[0]
    u[~r] = Ur.reshape(urshape)
    R = R(u) #(K*u.ravel()).reshape(u.shape)
    R = u.factory(R)

    return u, R


def isolve(K, F, u, r, verbose=1):
    ss = u.sshape
    d = u.domain
    ni = d.ni(ss)[~r].ravel()  # TODO: test for tensor u
    Kr = K[ni]
    Kr = Kr[:, ni]
    Fr = F[~r].ravel()
    ur = u[~r]
    urshape = ur.shape
    ur = ur.ravel()

    def func(ui):
        return Kr*ui - Fr

    lu = splu(Kr)
    # Ur = lu.solve(Fr)    
    M = LinearOperator(Kr.shape, matvec=lu.solve)  # inverse of Kr
    Ur = newton_krylov(func, ur, inner_M=M, verbose=verbose)

    u[~r] = Ur.reshape(urshape)
    R = (K*u.ravel()).reshape(u.shape)
    R = u.factory(R)

    return u, R


def solve(K, F, u, r, lagrange=None, ltangent=False, ldelta=1e-7, return_lu=False):
    ss = u.sshape
    d = u.domain

    # Dirichlet bcs
#    ni = d.ni(ss)[r].ravel()  # TODO: test for tensor u
#    Kr = K[ni, ni].copy()
#    F[r] = u[r] * Kr.A[0]
#    K[ni] = 0.
#    K[ni, ni] = Kr
#    F = F.ravel()

    LARGE = 1./np.spacing(K.max())**2
    ni = d.ni(ss)[r].ravel()  # TODO: test for tensor u
    F[r] = u[r] * LARGE
    Kr = K[ni, ni].copy()
    K[ni, ni] = LARGE
    F = F.ravel()  # Can be ravelled here

    if lagrange is not None:
        B, FB = lagrange
        Kt = sparse.bmat([[K, B], [B.transpose(), None]]).tocsr()
        lu = splu(Kt)
        # Rhs
        nl = len(FB)
        if ltangent:
            F = F[:, np.newaxis]
            FB = np.asarray(FB)[:, np.newaxis]
            Ft = np.repeat(F, nl, axis=1)
            FBt = np.repeat(FB, nl, axis=1)
            FBt[range(nl), range(nl)] += ldelta
            F = np.bmat([[F, Ft], [FB, FBt]])
            sol = lu.solve(F).view(np.ndarray)
            U = sol[:-nl, 0][d.ni(ss)]
            lmbd = sol[-nl:, 0].T
            tlmbd = sol[-nl:, 1:]
            tangent = np.linalg.solve(FBt.T, tlmbd.T)
        else:
            F = np.append(F, FB)  # ravelled
            sol = lu.solve(F)  # spsolve(K, F)
            U = sol[d.ni(ss)]
            lmbd = sol[-nl:]
    else:
        lu = splu(K)
        sol = lu.solve(F)  # spsolve(K, F)
        U = sol[d.ni(ss)]
    U = np.squeeze(U)  # if scalar
    u[:] = U

    # Reverse changes and get reactions
    # F = F.reshape(u.shape)
    # F[r] = 0.  # Any value set in F where bcs are given are cleared!
    K[ni, ni] = Kr
    R = (K*u.ravel()).reshape(u.shape)
    R = u.factory(R)

    app = ()
    if return_lu:
        app = (lu,)

    if lagrange is not None:
        if ltangent:
            return (u, lmbd, tangent) + app
        return (u, lmbd) + app
    ### Tangent for Lagrange multipliers
    ### iK = sparse.linalg.inv(K).todense()
#    iK = np.linalg.inv(K.todense())
#    itangent = np.einsum('ai, ij, jb -> ab', B.transpose(), iK, B)
#    tangent = np.linalg.inv(itangent)
    return (u, R) + app
