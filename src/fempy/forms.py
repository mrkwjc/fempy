# -*- coding: utf-8 -*-
"""
Created on Wed Jul  9 12:02:28 2014

@author: mwojc
"""
import numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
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


def solve(K, F, bcs):
    # Dirichlet bcs
    LARGE = 1./np.spacing(K.max())**2
    d = F.domain
    for k, v in bcs.iteritems():
        F[k] = v*LARGE
        # TODO: Make possible: K[k, k] = LARGE
        if isinstance(k, str):
            k = d.ngroups[k]
        ni = d.ni[k]
        K[ni, ni] = LARGE
    U = spsolve(K, F.ravel())[d.ni]
    U = np.squeeze(U)  # if scalar
    U = type(F)(d, U)
    return U
