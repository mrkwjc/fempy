# -*- coding: utf-8 -*-
"""
Created on Wed Jul 13 18:34:42 2016

@author: mwojc
"""
from fempy.backends import  np


def cinv(C, ndime=2):
    S = C.reshape(ndime**2, ndime**2)
    if ndime == 2:
        idx = [0, 1, 3]
        S = S[idx]
        S = S[:, idx]
        K = np.linalg.inv(S)
        K[1] /= 2
        K[:, 1] /= 2
        D = np.array([K[0, 0], K[0, 1], K[0, 1], K[0, 2],
                      K[1, 0], K[1, 1], K[1, 1], K[1, 2],
                      K[1, 0], K[1, 1], K[1, 1], K[1, 2],
                      K[2, 0], K[2, 1], K[2, 1], K[2, 2]])
        return D.reshape((2, 2, 2, 2))
    else:
        raise NotImplementedError("3D not implemented")


def tangent_cijkl(m, rtol=1e-5):
    EPS = m.EPS.copy()
    SIGMA = m.SIGMA.copy()
    ndime = len(EPS)
    CIJKL = np.zeros((ndime,)*4)
    for i in range(ndime):
        for j in range(i, ndime):
            deps = np.linalg.norm(EPS) * rtol/float(EPS.size)
            dEPS = EPS.copy()
            dEPS[i, j] += deps
            dEPS[j, i] += deps
            m.EPS[:] = dEPS
            m.solve()
            dSIGMA = m.SIGMA - SIGMA
            CIJKL[..., i, j] = dSIGMA/deps/2.
            CIJKL[..., j, i] = dSIGMA/deps/2.
    m.EPS[:] = EPS
    m.solve()
    return CIJKL


def tangent_dijkl(m, rtol=1e-3):
    EPS = m.EPS.copy()
    SIGMA = m.SIGMA.copy()
    ndime = len(EPS)
    DIJKL = np.zeros((ndime,)*4)
    for i in range(ndime):
        for j in range(i, ndime):
            dsigma = np.linalg.norm(SIGMA) * rtol/float(SIGMA.size)
            # (abs(SIGMA)[i, j] + abs(SIGMA).min()) * rtol/2.
            dSIGMA = SIGMA.copy()
            dSIGMA[i, j] += dsigma
            dSIGMA[j, i] += dsigma
            m.SIGMA[:] = dSIGMA
            m.solve(precon=False)
            dEPS = m.EPS - EPS
            DIJKL[..., i, j] = dEPS/dsigma/2.
            DIJKL[..., j, i] = dEPS/dsigma/2.
    m.SIGMA[:] = SIGMA
    m.solve(precon=False)
    return cinv(DIJKL)


def homogenize(C, thetas=None, w=None):
    if w is None:
        w = 50
    if isinstance(w, int):
        w = np.ones(w) * 1/50.
    w = np.divide(w, w.sum())
    if thetas is None:
        thetas = 50
    if isinstance(thetas, int):
        thetas = np.linspace(0., 2*np.pi, thetas+1)[:-1]
    R = np.zeros((len(w), 2, 2))
    c = np.cos(thetas)
    s = np.sin(thetas)
    R[..., 0, 0] = c
    R[..., 1, 1] = c
    R[..., 0, 1] = -s
    R[..., 1, 0] = s
    CH = np.einsum('n,nip,njq,nkr,nls,pqrs->ijkl', w, R, R, R, R, C,
                   optimize=True)
    return CH
