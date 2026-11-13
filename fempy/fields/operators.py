# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 23:24:04 2014

@author: mwojc
"""
import math
from fempy.backends import np
from fempy.backends import sparse
from fempy.fields.algebra import dot, transpose
from fempy.fields.fields import Field
from fempy.fields.nfields import nField, nScalar, nVector, nTensor, nTensor3, \
                                 nTensor4
from fempy.fields.gfields import gField, gScalar, gVector, gTensor, gTensor3, \
                                 gTensor4
from fempy.fields.efields import eField


#class ScalarOperators(object):
#    def __init__(self, field):
#        self.field = field
#
#    @property
#    def op(self):
#        return self.field.domain.operators.scalar.op
#
#    @property
#    def nabla(self):
#        return self.field.domain.operators.scalar.nabla
#    
#
#class Operators(object):
#    def __init__(self, domain):
#        self.domain = domain
#        self.scalar = ScalarOperators(domain)
#        self.vector = VectorOperators(domain)
#        self.tensor = TensorOperators(domain)

class BaseOperator(Field):
    def __new__(cls, nfield, operator):
        assert isinstance(nfield, nField), "nField must be provided"
        f = nfield
        d = f.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nn = d.etype.nnode
        prefix = len(f.shape) + 2  # +2 for gn
        assert operator.shape[:prefix] == (ne, ng, nn) + f.sshape
        operator = Field.__new__(cls, operator, prefix=prefix)
        operator.nfield = nfield
        return operator

    # def __array_finalize__(self, op):
    #     if op is None:
    #         return
    #     Field.__array_finalize__(self, op)
    #     self.nfield = getattr(op, 'nfield', None)

    @property
    def groups(self):
        return self.nfield.domain.egroups

    @property
    def gfield(self):
        fs = 'abcdefgh'[:self.nfield.sufix]  # sshape of underlaying field
        os = 'pqrstuvw'[:self.sufix]  # sshape of operator (and values)
        vals = np.einsum('egn%s%s,en%s->eg%s' % (fs, os, fs, os),
                         self, onconec(self.nfield))
        return gField(self.nfield.domain, vals)

    def eij(self, other):
        return self.nfield.eij(other.nfield)

    def factory(self, data=None):
        if data is None:
            data = np.zeros(self.shape)
        op = BaseOperator.__new__(self.__class__, self.nfield, data)
        return op

    def copy(self):
        copied_data = self.field.copy()
        cp = BaseOperator.__new__(self.__class__, self.nfield, copied_data)
        return cp


class TensorOperator(BaseOperator):
    def __new__(cls, field, operator=None):
        assert isinstance(field, nField), "nField must be provided"
        f = field
        d = f.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nn = d.etype.nnode
        nd = d.ndime
        oshape = (ne, ng, nn) + f.sshape + (nd, nd)
        if operator is None:
            operator = np.zeros(oshape)
        assert operator.shape == oshape
        return BaseOperator.__new__(cls, field, operator)


class Operator(BaseOperator):
    def __new__(cls, field):
        f = field
        egn = f.domain.egn
        if f.sufix > 0:
            ss = f.sshape
            pss = math.prod(ss)
            op = np.zeros((pss, pss) + egn.shape)
            op[np.arange(pss), np.arange(pss)] = egn
            ax = list(range(len(op.shape)))
            op = op.transpose(ax[2:] + [0, 1])
            op = op.reshape(op.shape[:-2] + ss*2)
            egn = op
            # ss = f.sshape
            # eye = np.eye(math.prod(ss)).reshape(ss*2)
            # egn = np.einsum('egn...,...->egn...', egn, eye)
            # TODO: use numpy as_strided here for memory saving
        egn = BaseOperator.__new__(cls, field, egn)
        return egn
operator = Operator


class Nabla(BaseOperator):
    def __new__(cls, field):
        f = field
        egnk = f.domain.egnk
        if f.sufix > 0:
            ss = f.sshape
            pss = math.prod(ss)
            op = np.zeros((pss, pss) + egnk.shape)
            op[np.arange(pss), np.arange(pss)] = egnk
            ax = list(range(len(op.shape)))
            op = op.transpose(ax[2:-1] + [0, 1, -1])
            op = op.reshape(op.shape[:-3] + ss*2 + (op.shape[-1],))
            egnk = op
            # ss = f.sshape
            # eye = np.eye(math.prod(ss)).reshape(ss*2)
            # egnk = np.einsum('egnk...,...->egn...k', egnk, eye)
            # TODO: use numpy as_strided here for memory saving
        egnk = BaseOperator.__new__(cls, field, egnk)
        return egnk
nabla = Nabla


class SmallStrain(BaseOperator):
    def __new__(cls, field):
        assert isinstance(field, nVector), \
            "SmallStrain can only be applied to nVector"
        nbl = Nabla(field)
        sstr = 0.5*(nbl + transpose(nbl))
        # sstr = sstr.view(cls)
        sstr = BaseOperator.__new__(cls, field, sstr)
        return sstr
small_strain = SmallStrain


class SmallRotation(BaseOperator):
    def __new__(cls, field):
        assert isinstance(field, nVector), \
            "SmallRotation can only be applied to nVector"
        nbl = Nabla(field)
        sstr = 0.5*(nbl - transpose(nbl))
        # sstr = sstr.view(cls)
        sstr = BaseOperator.__new__(cls, field, sstr)
        return sstr
small_rotation = SmallRotation


class NablaN(BaseOperator):
    def __new__(cls, field):
        n = field.domain.normal
        opu = Operator(field)
        opb = np.einsum('egn...,egk->egn...k', opu, n)
        opn = BaseOperator.__new__(cls, field, opb)
        return opn
nabla_n = NablaN


class SmallStrainN(BaseOperator):
    def __new__(cls, field):
        assert isinstance(field, nVector), \
            "SmallStrainN can only be applied to nVector"
        nbl = NablaN(field)
        sstr = 0.5*(nbl + transpose(nbl))
        # sstr = sstr.view(cls)
        sstr = BaseOperator.__new__(cls, field, sstr)
        return sstr
small_strain_n = SmallStrainN


class Divergence(BaseOperator):
    def __new__(cls, field):
        assert isinstance(field, (nVector, nTensor, nTensor3, nTensor4) +
                                 (gVector, gTensor, gTensor3, gTensor4)), \
            "Divergence can be computed for vectors and tensors only"
        nbl = Nabla(field)
        # dv = div(nbl)
        dv = np.einsum('egn...ii->egn...', nbl)  # just like in div
        # dv = dv.view(cls)
        dv = BaseOperator.__new__(cls, field, dv)
        return dv
divergence = Divergence


def onnodes(f, order=0, power=0):
    if isinstance(f, nField):
        return f
    elif isinstance(f, eField):
        f = ongauss(f)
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
    np.addat(n, d.conec, en)  # assemble  # CC addat
    # And average them (not weighted here)
    n = dot(n, 1./d.ndeg)
    nres = n
    # if order > 1 calculate derivatives and update
    for i in range(order):
        egi = grad(nres)  # interpolated field derivatives (with shape func.)
        df = np.einsum('eg...i,egni->egn...', egi, egni)
        df = np.einsum('egn...,egn...->en...', df, egn)
        dn = nField(d, np.zeros(f.sshape))
        np.addat(dn, d.conec, df)  # assemble  # CC addat
        dn = dot(dn, 1./d.ndeg)
        nres = n + dn
    return nres


def ongauss(f):
    if isinstance(f, gField):
        eg = f
    elif isinstance(f, eField):
        d = f.domain
        ne = len(f)
        ng = d.etype.ngauss
        eg = gField(d, np.empty((ne, ng, *f.sshape)))
        for i in range(ng):
            eg[:, i] = f
        # eg = np.repeat(f, ng).reshape(-1, ng, *f.sshape).view(np.ndarray)
        # eg = gField(d, eg)
    else:  # nField
        egn = f.domain.egn
        eg = np.einsum('egn...,en...->eg...', egn, onconec(f))
        eg = gField(f.domain, eg)
    return eg


def onelems(f):
    if isinstance(f, eField):
        return f
    elif isinstance(f, gField):
        # average from Gauss points
        return eField(f.domain, np.asarray(np.mean(f, axis=1)))
    else:
        # average from nodes
        return eField(f.domain, onconec(f).mean(1))


def onconec(f):
    return onnodes(f)[f.domain.conec]


def onboundary(f):
    # assert isinstance(f, nField), "nField must be provided"
    if isinstance(f, nField):
        return nField(f.domain.boundary, f['boundary'])
    else:
        ff = onfaces(f)
        return ff.__class__(f.domain.boundary, ff['boundary'])


def onfaces(f):
    if isinstance(f, nField):
        return nField(f.domain.faces, f)
    elif isinstance(f, eField):
        d = f.domain
        nf = len(d.etype.faces)
        return eField(d.faces, np.repeat(f, nf, axis=0))
    else:
        return ongauss(onfaces(onelems(f)))


def grad(f):
    egnk = f.domain.egnk
    egk = np.einsum('egnk...,en...->eg...k', egnk, onconec(f))
    return gField(f.domain, egk)


def div(f):
    # assert f.sufix and f.shape[-1] == f.domain.ndime, \
    #     "Last field axis must be equal to the domain dimension."
    assert isinstance(f, (nVector, nTensor, nTensor3, nTensor4) +
                         (gVector, gTensor, gTensor3, gTensor4)), \
        "Divergence can be computed for vectors and tensors only"
    g = grad(f)
    d = np.einsum('eg...ii->eg...', g)
    return gField(f.domain, d)


def integrate(f):
    # TODO: This function should be removed or renamed because its name is
    #       misleading. It actually assembles divergence of the field,
    #       equivalent to:
    #       lform(f, v=nabla(f))
    d = f.domain
    eg = dot(ongauss(f), d.gvol)  # to gauss points and multiply by volumes
    en = np.einsum('eg...k,egn...k->en...', eg, d.egnk)
    F = nField(d, np.zeros(f.sshape[:-1]))
    np.addat(F, d.conec, en)  # CC instead of np.add.at
#    if isinstance(f, gField):
#        print 'aaa'
#        fn = nField(f.domain, np.zeros(f.sshape))
#        print fn.shape
#    else:
#        fn = f
#    F = lform(f, nabla(fn))
    return F


def integrate2(f):
    f = ongauss(f)
    v = f.domain.gvol
    return np.einsum('eg...,eg->...', f, v)


def lform(f, v=None):
    # R_enA = F_egBA * N_egnAB
    # A = i_1 ... i_n
    # B = j_1 ... j_n
    d = f.domain if v is None else v.nfield.domain
    # Use 'operator' by default
    if v is None:
        fn = f
        if isinstance(f, (gField, eField)):
            fn = nField(f.domain, np.zeros(f.sshape))
        v = operator(fn)
    eg = dot(ongauss(f), d.gvol)  # to gauss points and multiply by volumes
    # TODO: checks for f, v shapes
    j = 'rstuvwxy'[:eg.sufix]
    subscripts = 'eg%s...,egn...%s->en...' % (j, j)
    en = np.einsum(subscripts, eg, v)  # integrate to nodes, to be assembled
    # Assemble
    F = nField(d.assemble.domain, np.zeros(en.shape[2:]))  #
    np.addat(F, d.assemble.conec, en)  # CC instead of np.add.at
    return F


def lformu(f):
    d = f.domain
    gf = ongauss(f)
    gvals = np.einsum('eg...,eg->eg...', gf, d.gvol)
    evals = gvals.sum(1)
    envals = np.zeros((d.nelem, d.etype.nnode)+f.sshape)
    envals[:] = evals[:, None]/d.etype.nnode
    F = nField(d.assemble.domain, np.zeros(f.sshape))  #
    np.addat(F, d.assemble.conec, envals)  # CC instead of np.add.at
    return F


def _element_matrices(u, A, v, nu, nv):
    """
    Element matrices k[e, M, N] = sum_g u[e, g, M, P] A[e, g, P, R] v[e, g, N, R]

    u: (e, g, n, *I, *P), A: (e, g, *P, *R), v: (e, g, n, *J, *R), where
    nu = len(P) and nv = len(R). Result has shape (e, n*prod(I), n*prod(J)),
    i.e. raveled in the same order as einsum 'em{I}n{J}'.

    Equivalent to two einsums, but uses batched BLAS matmul (~8x faster).
    """
    ne, ng = u.shape[:2]
    P = math.prod(u.shape[u.ndim - nu:])
    R = math.prod(v.shape[v.ndim - nv:])
    M = math.prod(u.shape[2:u.ndim - nu])
    N = math.prod(v.shape[2:v.ndim - nv])
    U = u.reshape(ne, ng, M, P)
    V = v.reshape(ne, ng, N, R)
    B = U @ A.reshape(ne, ng, P, R)                       # (e, g, M, R)
    B = B.transpose(0, 2, 1, 3).reshape(ne, M, ng * R)    # (e, M, g*R)
    V = V.transpose(0, 1, 3, 2).reshape(ne, ng * R, N)    # (e, g*R, N)
    return B @ V                                          # (e, M, N)


class QformPattern(object):
    """
    Sparsity pattern of the matrix assembled by qform, computed once.

    Maps every entry of the element matrices to its slot in the CSC
    data array, so the assembly reduces to a single bincount.
    """
    def __init__(self, ei, ej, shape):
        n, m = shape
        i = np.ravel(ei)
        j = np.ravel(ej)
        key = j.astype(np.int64) * n + i  # column-major -> CSC order
        ukey, slot = np.unique(key, return_inverse=True)
        # int32 when possible: slot is the largest array kept in the cache
        itype = np.int32 if max(len(slot), n, m) < 2**31 - 1 else np.int64
        self.slot = slot.ravel().astype(itype)
        self.indices = (ukey % n).astype(itype)
        self.indptr = np.searchsorted(ukey // n, np.arange(m + 1)).astype(itype)
        self.shape = shape
        self.nnz = len(ukey)
        self.size = len(self.slot)

    def assemble(self, k):
        k = np.ravel(k)
        assert k.size == self.size, "Element matrices do not fit the pattern"
        data = np.bincount(self.slot, weights=k, minlength=self.nnz)
        # indices/indptr are copied: callers may modify K's structure in place
        K = sparse.csc_matrix((data, self.indices.copy(), self.indptr.copy()),
                              shape=self.shape)
        K.has_sorted_indices = True
        return K


def _qform_pattern(u, v):
    """Get QformPattern for operators u, v (cached on the assemble info)."""
    nu, nv = u.nfield, v.nfield
    cache = nu.domain.assemble.qform_patterns
    key = (nu.sshape, nv.sshape)
    hit = cache.get(key)
    if hit is not None and hit[0] is nv.domain:
        return hit[1]
    pattern = QformPattern(*u.eij(v), shape=(nu.nsize, nv.nsize))
    cache[key] = (nv.domain, pattern)
    return pattern


def qform(A, u=None, v=None):
    d = A.domain
    # Use 'nabla' by default
    if u is None:
        An = A
        if isinstance(A, (gField, eField)):
            An = nField(A.domain, np.zeros(A.sshape[A.sufix//2+1:]))
        u = nabla(An)
    if v is None:
        v = u
    if not isinstance(u, BaseOperator):
        u = BaseOperator(v.nfield, u)
    if not isinstance(v, BaseOperator):
        v = BaseOperator(u.nfield, v)
    # assert u.nfield is v.nfield
    # We are ready to integrate and assemble
    A = dot(ongauss(A), d.gvol)  # to gauss points and multiply by volumes
    k = _element_matrices(np.asarray(u), np.asarray(A), np.asarray(v),
                          u.sufix, v.sufix)
    pattern = _qform_pattern(u, v)
    return pattern.assemble(k)


def dirichlet(f):
    return f.__class__(f.domain, False)


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
