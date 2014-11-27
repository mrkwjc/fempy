# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 12:02:28 2014

@author: mwojc
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import splu


def solve(K, F, u, r, lagrange=None, ltangent=False, ldelta=1e-7):
    ss = u.sshape
    d = u.domain
    
    # Dirichlet bcs
    LARGE = 1./np.spacing(K.max())**2
    Fr = F[r].copy()
    F[r] = u[r] * LARGE
    ni = d.ni(ss)[r].ravel()  # TODO: test for tensor u
    Kr = K[ni, ni].copy()
    K[ni, ni] = LARGE
    F = F.ravel()  # Can be ravelled here

    if lagrange is not None:
        B, FB = lagrange
        K = sparse.bmat([[K, B], [B.transpose(), None]]).tocsr()
        lu = splu(K)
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
    F = F.reshape(u.shape)
    F[r] = 0.  # Any value set in F where bcs are given are cleared!
    K[ni, ni] = Kr
    R = (K*u.ravel()).reshape(u.shape)
    R = u.factory(R)
    
    if lagrange is not None:
        if ltangent:
            return u, lmbd, tangent
        return u, lmbd
    ### Tangent for Lagrange multipliers
    ### iK = sparse.linalg.inv(K).todense()
#    iK = np.linalg.inv(K.todense())
#    itangent = np.einsum('ai, ij, jb -> ab', B.transpose(), iK, B)
#    tangent = np.linalg.inv(itangent)
    return u, R
