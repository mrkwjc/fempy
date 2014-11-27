# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 23:24:04 2014

@author: mwojc
"""

import numpy as np
from scipy import sparse
from algebra import dot
from nfields import nField
from gfields import gField, Operator, Nabla

#############################################################################
# Operators for gfields, nfields


def onnodes(f):
    if isinstance(f, nField):
        n = f
    else:  # recovery from gauss to nodes (smoothing)
        nweights = f.domain.etype.nweights
        en = np.einsum('eg...,ng...->en...', f, nweights)
        n = nField(f.domain, np.zeros(f.sshape))
        np.add.at(n, f.domain.en, en)  # assemble
        n = dot(n, 1./f.domain.ndeg)
    return n


def onelems(f):
    n = onnodes(f)
    conec = f.domain.lconec
    en = n[conec]
    return en


def ongauss(f):
    if isinstance(f, gField):
        eg = f
    else:
        # gn = domain.etype.gshp
        egn = f.domain.egn
        eg = np.einsum('egn...,en...->eg...', egn, onelems(f))
        eg = gField(f.domain, eg)
    return eg


def onboundary(f):
    cls = type(f)
    d = f.domain.boundary
    field = onnodes(f)[d.n]
    return cls(d, field)


def grad(f):
    egnk = f.domain.egnk
    egk = np.einsum('egnk...,en...->eg...k', egnk, onelems(f))
    return gField(f.domain, egk)


def operator(f):
    egn = f.domain.egn
    prefix = len(egn.shape) + f.sufix
    if f.sufix > 0:
        ss = f.sshape
        eye = np.eye(np.prod(ss)).reshape(ss*2)
        egn = np.einsum('egn...,...->egn...', egn, eye)
        # TODO: use numpy as_strided here for memory saving
    return Operator(egn, prefix)


def nabla(f):
    egnk = f.domain.egnk
    prefix = len(egnk.shape) - 1 + f.sufix
    if f.sufix > 0:
        ss = f.sshape
        eye = np.eye(np.prod(ss, dtype=int)).reshape(ss*2)
        egnk = np.einsum('egnk...,...->egn...k', egnk, eye)
        # TODO: use numpy as_strided here for memory saving
    return Nabla(egnk, prefix)


def lform(f, v=None):
    d = f.domain
    eg = dot(ongauss(f), d.gvol)  # to gauss points and multiply by volumes
    if v is None:
        v = operator(eg)
    # TODO: checks for A, u, v shapes
    # i = 'ijklmopq'[:v.sufix]
    j = 'rstuvwxy'[:eg.sufix]
    #   # subscripts = 'eg%s,egn%s->en%s' % (j, i, j, i)
    subscripts = 'eg%s...,egn...%s->en...' % (j, j)
    en = np.einsum(subscripts, eg, v)  # integrate to nodes, to be assembled
    # F = nField(d.superdomain, np.zeros(f.sshape))
    F = nField(d.superdomain, np.zeros(en.shape[2:]))
    np.add.at(F, d.en, en)  # assemble
    return F


def qform(A, u, v=None):
    d = A.domain
    A = dot(ongauss(A), d.gvol)  # to gauss points and multiply by volumes
    if v is None:
        v = u
    # TODO: checks for A, u, v shapes
    sfx = u.sufix
    i = 'abcd'[:sfx-1]
    j = 'fhyz'[:sfx-1]
    pq = 'ijklopq'[:sfx]
    rs = 'rstuvwx'[:sfx]
    A = np.einsum('egm%s%s, eg%s%s -> egm%s%s' % (i, pq, pq, rs, i, rs), u, A)
    k = np.einsum('egm%s%s, egn%s%s -> em%sn%s' % (i, rs, j, rs, i, j), A, v)
    sshp = u.sshape[:-1]
    i, j = d.eij(sshp)
    k = k.ravel()
    i = i.ravel()
    j = j.ravel()
    shape = (d.superdomain.size(sshp), d.superdomain.size(sshp))
    K = sparse.coo_matrix((k, (i, j)), shape=shape).tocsr()  # assemble
    return K


def dirichlet(f):
    return f.__class__(f.domain, False)


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
