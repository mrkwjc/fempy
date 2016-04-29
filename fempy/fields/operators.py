# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 23:24:04 2014

@author: mwojc
"""

import numpy as np
from scipy import sparse
from algebra import dot, trace, tensordot, transpose
from fields import Field
from nfields import nField
from gfields import gField, Nabla

#############################################################################
# Operators for gfields, nfields


class BaseOperator(Field):
    def __new__(cls, field, operator):
        assert isinstance(field, nField), "nField must be provided"
        f = field
        d = f.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nn = d.etype.nnode
        prefix = len(f.shape) + 2  # +2 for gn
        assert operator.shape[:prefix] == (ne, ng, nn) + f.sshape
        operator = Field.__new__(cls, operator, prefix=prefix)
        operator.field = field
        return operator

    def __array_finalize__(self, op):
        if op is None:
            return
        Field.__array_finalize__(self, op)
        self.field = getattr(op, 'field', None)

    @property
    def groups(self):
        return self.field.domain.egroups

    @property
    def values(self):
        fs = 'abcdefgh'[:self.field.sufix]  # sshape of underlaying field
        os = 'pqrstuvw'[:self.sufix]  # sshape of operator (and values)
        vals = np.einsum('egn%s%s,en%s->eg%s' % (fs, os, fs, os),
                         self, self.field)
        return vals


class Operator(BaseOperator):
    def __new__(cls, field):
        f = field
        egn = f.domain.egn
        if f.sufix > 0:
            ss = f.sshape
            pss = np.prod(ss, dtype=int)
            op = np.zeros((pss, pss) + egn.shape)
            op[range(pss), range(pss)] = egn
            ax = range(len(op.shape))
            op = op.transpose(ax[2:] + [0, 1])
            op = op.reshape(op.shape[:-2] + ss*2)
            egn = op
            # ss = f.sshape
            # eye = np.eye(np.prod(ss)).reshape(ss*2)
            # egn = np.einsum('egn...,...->egn...', egn, eye)
            # TODO: use numpy as_strided here for memory saving
        egn = BaseOperator.__new__(cls, field, egn)
        return egn
operator = Operator


### TO WORK ON NABLA, correct qform
### Remove some attributes from gField
### Finish using fields on Domain



def onnodes(f, order=2, power=3):
    if isinstance(f, nField):
        return f
    # Get weights
    d = f.domain
    ec = d.ecoors
    gc = d.gcoors
    egni = np.einsum('eni,g->egni', ec, np.ones(d.etype.ngauss))
    egni = (egni.transpose(2, 0, 1, 3) - gc).transpose(1, 2, 0, 3)  # egni
    egn = np.linalg.norm(egni, axis=-1)  # egn, distance
    egn = 1./egn**power
    e1n = egn.sum(1, keepdims=True)
    egn = egn/e1n  # normalized weights
    # Calculate nodal values using weights
    en = np.einsum('eg...,egn...->en...', f, egn)
    n = nField(d, np.zeros(f.sshape))
    np.add.at(n, d.conec, en)  # assemble
    # And average them (not weighted here)
    n = dot(n, 1./d.ndeg)
    nres = n
    # if order > 1 calculate derivatives and update
    for i in range(order):
        egi = grad(nres)  # interpolated field derivatives (with shape func.)
        df = np.einsum('eg...i,egni->egn...', egi, egni)
        df = np.einsum('egn...,egn...->en...', df, egn)
        dn = nField(d, np.zeros(f.sshape))
        np.add.at(dn, d.conec, df)  # assemble
        dn = dot(dn, 1./d.ndeg)
        nres = n + dn
    return nres


def onelems(f):
    n = onnodes(f)
    conec = f.domain.conec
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
    return onnodes(f)[f.d.boundary.nconec]
#    f = onnodes(f)
#    cls = type(f)
#    d = f.domain.boundary
#    field = onnodes(f)[d.n]
#    return cls(d, field)


#def operator(f):
#    egn = f.domain.egn
#    prefix = len(egn.shape) + f.sufix
#    if f.sufix > 0:
#        ss = f.sshape
#        pss = np.prod(ss, dtype=int)
#        op = np.zeros((pss, pss) + egn.shape)
#        op[range(pss), range(pss)] = egn
#        ax = range(len(op.shape))
#        op = op.transpose(ax[2:] + [0, 1])
#        op = op.reshape(op.shape[:-2] + ss*2)
#        egn = op
#        # ss = f.sshape
#        # eye = np.eye(np.prod(ss)).reshape(ss*2)
#        # egn = np.einsum('egn...,...->egn...', egn, eye)
#        # TODO: use numpy as_strided here for memory saving
#    return Operator(egn, prefix)


def nabla(f):
    egnk = f.domain.egnk
    prefix = len(egnk.shape) - 1 + f.sufix
    if f.sufix > 0:
        ss = f.sshape
        pss = np.prod(ss, dtype=int)
        op = np.zeros((pss, pss) + egnk.shape)
        op[range(pss), range(pss)] = egnk
        ax = range(len(op.shape))
        op = op.transpose(ax[2:-1] + [0, 1, -1])
        op = op.reshape(op.shape[:-3] + ss*2 + (op.shape[-1],))
        egnk = op
        # ss = f.sshape
        # eye = np.eye(np.prod(ss, dtype=int)).reshape(ss*2)
        # egnk = np.einsum('egnk...,...->egn...k', egnk, eye)
        # TODO: use numpy as_strided here for memory saving
    return Nabla(egnk, prefix)


def grad(f):
    egnk = f.domain.egnk
    egk = np.einsum('egnk...,en...->eg...k', egnk, onelems(f))
    return gField(f.domain, egk)


def integrate(f):
    d = f.domain
    eg = dot(ongauss(f), d.gvol)  # to gauss points and multiply by volumes
    en = np.einsum('eg...k,egn...k->en...', eg, d.egnk)
    # F = nField(d.superdomain, np.zeros(f.sshape[:-1]))
    # np.add.at(F, d.en, en)  # assemble
    F = nField(d, np.zeros(f.sshape[:-1]))
    np.add.at(F, d.conec, en)  # assemble
    return F


def lform(f, v=None):
    d = f.domain
    if v is None:
        v = operator(f)
    eg = dot(ongauss(f), d.gvol)  # to gauss points and multiply by volumes
    # TODO: checks for A, u, v shapes
    # i = 'ijklmopq'[:v.sufix]
    j = 'rstuvwxy'[:eg.sufix]
    #   # subscripts = 'eg%s,egn%s->en%s' % (j, i, j, i)
    subscripts = 'eg%s...,egn...%s->en...' % (j, j)
    en = np.einsum(subscripts, eg, v)  # integrate to nodes, to be assembled
    # F = nField(d.superdomain, np.zeros(f.sshape))
    #F = nField(d.superdomain, np.zeros(en.shape[2:]))
    #np.add.at(F, d.en, en)  # assemble
    F = nField(d, np.zeros(en.shape[2:]))
    np.add.at(F, d.conec, en)  # assemble
    return F


def qform(A, u, v=None):
    d = A.domain
    A = dot(ongauss(A), d.gvol)  # to gauss points and multiply by volumes
    if v is None:
        v = u  ## TODO
    # TODO: checks for A, u, v shapes
    sfx = u.sufix
    i = 'abcd'[:sfx-1]
    j = 'fhyz'[:sfx-1]
    pq = 'ijklopq'[:sfx]
    rs = 'rstuvwx'[:sfx]
    A = np.einsum('egm%s%s, eg%s%s -> egm%s%s' % (i, pq, pq, rs, i, rs), u, A)
    k = np.einsum('egm%s%s, egn%s%s -> em%sn%s' % (i, rs, j, rs, i, j), A, v)
    sshp = u.sshape[:-1]
    if len(sshp) == 2:   # TODO: this have to be taken from operator u
        from fempy.fields.nfields import nTensor
        t = nTensor(d)
        i, j = t.eij
        shape = (t.size,)*2
    elif len(sshp) == 1:
        i, j = d.coors.eij #(sshp)
        shape = (d.coors.size,)*2
    else:
        from fempy.fields.nfields import nScalar
        s = nScalar(d)
        i, j = s.eij
        shape = (s.size,)*2
    k = k.ravel()
    i = i.ravel()
    j = j.ravel()
    #shape = (d.superdomain.size(sshp), d.superdomain.size(sshp))
    #shape = (d.coors.size,)*2
    K = sparse.coo_matrix((k, (i, j)), shape=shape).tocsc()  # assemble
    return K


def dirichlet(f):
    return f.__class__(f.domain, False)


def polar(F):
    W, S, V = np.linalg.svd(F)
    R = dot(W, V)
    VS = np.einsum('...ij, ...i->...ij', V, S)  # S is diagonal
    U = dot(V.T, VS)
    return F.factory(R), F.factory(U)


def principal(S):  # for tensors
    evals, evecs = np.linalg.eig(S)
    return S.factory(evals), S.factory(evecs)


def meandev(S):  # for tensors
    n = S.sshape[-1]
    mean = trace(S)/n
    dev = S.copy()
    for i in range(n):
        dev[..., i, i] -= mean
    return mean, dev


#def meandev2(S):  # for tensors
#    n = S.sshape[-1]
#    mean = trace(S)/n
#    dev = S - dot(identity_like(S), mean)
#    return mean, dev

def i1(S):
    return trace(S)


def i2(S):
    return 0.5*(trace(S)**2 - tensordot(S, transpose(S)))


def i3(S):
    return np.linalg.det(S)


def invariants(S, dev=False):  # for tensors
    # in 2D case: I2 == I3
    I1 = trace(S)
    I2 = 0.5*(I1**2 - tensordot(S, transpose(S)))  # - trace(dot(S, S)))
    I3 = np.linalg.det(S)
    if not dev:
        return I1, I2, I3
    else:
        mean, D = meandev(S)
        J1, J2, J3 = invariants(D)
        return I1, I2, I3, J1, J2, J3


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
