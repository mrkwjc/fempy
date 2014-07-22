# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 12:02:28 2014

@author: mwojc
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, splu
from fempy.fields import nScalar, nVector


def qform(A, u=None, v=None):
    d = A.domain
    if len(A.shape) == 4:  # scalar problem
        if u is None:
            u = d.egnk
        if v is None:
            v = u
        A = np.einsum('egmk, egkl -> egml', u, A)
        k = np.einsum('egml, egnl -> egmn', A, v)
        k = np.einsum('egmn, eg -> emn', k, d.gvol)  # integrate
        d.superdomain.ndofs = 1
    elif len(A.shape) == 6:  # vector problem
        if u is None:
            u = d.egnijk
        if v is None:
            v = u
        A = np.einsum('egmipq, egpqrs -> egmirs', u, A)
        k = np.einsum('egmirs, egnjrs -> egminj', A, v)
        k = np.einsum('egminj, eg -> eminj', k, d.gvol)  # integrate
        d.superdomain.ndofs = 2
    else:
        raise ValueError("Wrong A shape")
    i, j = d.eij
    k = k.ravel()
    i = i.ravel()
    j = j.ravel()
    shape = (d.superdomain.size, d.superdomain.size)
    K = sparse.coo_matrix((k, (i, j)), shape=shape).tocsr()  # assemble
    return K


def lform(f, v=None):
    d = f.domain
    if len(f.shape) == 2:
        if v is None:
            v = d.egn
        f = np.einsum('eg, egn -> egn', f, v)
        f = np.einsum('egn, eg-> en', f, d.gvol)  # integrate
        d.superdomain.ndofs = 1
        F = nScalar(d.superdomain)
    elif len(f.shape) == 3:
        if v is None:
            v = d.egnij
        f = np.einsum('egj, egnij -> egni', f, v)
        f = np.einsum('egni, eg-> eni', f, d.gvol)  # integrate
        d.superdomain.ndofs = 2
        F = nVector(d.superdomain)
    else:
        raise ValueError("Wrong f shape")
    np.add.at(F, d.en, f)  # assemble
    return F


#def ilform(f=None, v=None):
#    d = f.domain
#    if len(f.shape) == 2:
#        if v is None:
#            v = d.egn
#        f = np.einsum('eg, egn -> egn', f, v)
#        f = np.einsum('egn, eg-> en', f, d.gvol)  # integrate
#        d.superdomain.ndofs = 1
#        F = nScalar(d.superdomain)
#    elif len(f.shape) == 3:
#        if v is None:
#            v = d.egnij
#        f = np.einsum('egj, egnij -> egni', f, v)
#        f = np.einsum('egni, eg-> eni', f, d.gvol)  # integrate
#        d.superdomain.ndofs = 2
#        F = nVector(d.superdomain)
#    else:
#        raise ValueError("Wrong f shape")
#    np.add.at(F, d.en, f)  # assemble
#    return F


def solve(K, F, dirichlet, lagrange=None, ltangent=False, delta=1e-7):
    cls = type(F)
    # Dirichlet bcs
    LARGE = 1./np.spacing(K.max())**2
    d = F.domain
    for k, v in dirichlet.iteritems():
        F[k] = v*LARGE
        # TODO: Make possible: K[k, k] = LARGE
        if isinstance(k, str):
            k = d.ngroups[k]
        ni = d.ni[k]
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
            FBt[range(nl), range(nl)] += delta
            F = np.bmat([[F, Ft], [FB, FBt]])
            sol = lu.solve(F).view(np.ndarray)
            U = sol[:-nl, 0][d.ni]
            lmbd = sol[-nl:, 0].T
            tlmbd = sol[-nl:, 1:]
            tangent = np.linalg.solve(FBt.T, tlmbd.T)
        else:
            F = np.append(F, FB)  # ravelled
            sol = lu.solve(F)  # spsolve(K, F)
            U = sol[d.ni]
            lmbd = sol[-nl:]
    else:
        lu = splu(K)
        sol = lu.solve(F)  # spsolve(K, F)
        U = sol[d.ni]
    U = np.squeeze(U)  # if scalar
    U = cls(d, U)
    if lagrange is not None:
        if ltangent:
            return U, lmbd, tangent
        return U, lmbd
    ### Tangent for Lagrange multipliers
    ### iK = sparse.linalg.inv(K).todense()
#    iK = np.linalg.inv(K.todense())
#    itangent = np.einsum('ai, ij, jb -> ab', B.transpose(), iK, B)
#    tangent = np.linalg.inv(itangent)
    return U
