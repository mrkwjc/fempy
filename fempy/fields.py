# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import numpy as np


def _newfield(cls, domain, shape, default):
    default = np.asarray(default)
    if default.shape == shape:
        field = default.view(cls)
    else:
        field = np.empty(shape, dtype=default.dtype).view(cls)
        field[:] = default
    field.domain = domain
    return field


class Field(np.ndarray):
    def __new__(cls, domain, default=0.):
        default = np.asarray(default)
        shape = default.shape
        return _newfield(cls, domain, shape, default)

    def __array_finalize__(self, field):
        if field is None:
            return
        self.domain = getattr(field, 'domain', None)

    def __getslice__(self, i, j):
        return np.ndarray.__getslice__(self, i, j).view(np.ndarray)
        ### TODO: get subdomain here?

    @property
    def prefix_axes(self):
        return (0,)

    @property
    def field_axes(self):
        lpa = len(self.prefix_axes)
        return tuple(range(lpa, len(self.shape)))

    @property
    def prefix_shape(self):
        return self.shape[:len(self.prefix_axes)]

    @property
    def field_shape(self):
        return self.shape[len(self.prefix_axes):]

    @property
    def prefix_length(self):
        return len(self.prefix_axes)

    @property
    def field_length(self):
        return len(self.field_axes)

#    def transpose(self, axes=None):
#        if axes is None:
#            axes = self.prefix_axes + tuple(reversed(self.field_axes))
#        return np.ndarray.transpose(self, axes)

    @property
    def T(self):
        if len(self.field_axes) >= 2:
#            return self.transpose()
            axes = self.prefix_axes + tuple(reversed(self.field_axes))
            return np.ndarray.transpose(self, axes)
        else:
            return self


class nField(Field):
    def __new__(cls, domain, default=0.):
        default = np.asarray(default)
        shape = default.shape
        nn = domain.nnode
        nd = domain.ndime
        if shape == (nn,) or shape == ():
            field = nScalar(domain, default)
        elif shape == (nn, nd) or shape == (nd,):
            field = nVector(domain, default)
        elif shape == (nn, nd, nd) or shape == (nd, nd):
            field = nTensor(domain, default)
        elif shape == (nn, nd, nd, nd) or shape == (nd, nd, nd):
            field = nTensor3(domain, default)
        elif shape == (nn, nd, nd, nd, nd) or shape == (nd, nd, nd, nd):
            field = nTensor4(domain, default)
        else:
            if shape[:1] != (nn,):
                shape = (nn,) + shape
            field = _newfield(cls, domain, shape, default)
        return field

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self.domain.ngroups.keys():
                key = self.domain.ngroups[key]
            else:
                raise ValueError("No such group: %s" % key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)
        ### TODO: get subdomain here?

    def __setitem__(self, key, value):
        if isinstance(key, str):
            if key in self.domain.ngroups.keys():
                key = self.domain.ngroups[key]
            else:
                raise ValueError("No such group: %s" % key)
        return np.ndarray.__setitem__(self, key, value)  # .view(np.ndarray)
        ### TODO: get subdomain here?

#    @property
#    def prefix_axes(self):
#        return (0,)

    @property
    def n(self):
        return self

    @property
    def en(self):
        conec = self.domain.lconec
        return self.n[conec]

    @property
    def eg(self):
        # gshp = domain.etype.gshp
        egn = self.domain.egn
        eg = np.einsum('egn...,en...->eg...', egn, self.en)
        return gField(self.domain, eg)

    @property
    def egk(self):
        egnk = self.domain.egnk
        egk = np.einsum('egnk...,en...->eg...k', egnk, self.en)
        return gField(self.domain, egk)


class nScalar(nField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nnode,)
        return _newfield(cls, domain, shape, default)

    @property
    def operator(self):
        return ScalarOperator(self.domain, self.domain.egn)

    @property
    def nabla(self):
        return ScalarNabla(self.domain, self.domain.egnk)


class nVector(nField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nnode, domain.ndime)
        return _newfield(cls, domain, shape, default)

    @property
    def operator(self):
        return VectorOperator(self.domain, self.domain.egnij)

    @property
    def nabla(self):
        return VectorNabla(self.domain, self.domain.egnijk)


class nTensor(nField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nnode,) + (domain.ndime,)*2
        return _newfield(cls, domain, shape, default)

    @property
    def operator(self):
        return TensorOperator(self.domain, self.domain.egnijpq)

    @property
    def nabla(self):
        return TensorNabla(self.domain, self.domain.egnijpqk)


class nTensor3(nField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nnode,) + (domain.ndime,)*3
        return _newfield(cls, domain, shape, default)


class nTensor4(nField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nnode,) + (domain.ndime,)*4
        return _newfield(cls, domain, shape, default)


###############################################################################
class gField(Field):
    def __new__(cls, domain, default=0.):
        default = np.asarray(default)
        shape = default.shape
        ne = domain.nelem
        ng = domain.etype.ngauss
        nd = domain.ndime
        if shape == (ne, ng) or shape == ():
            field = gScalar(domain, default)
        elif shape == (ne, ng, nd) or shape == (nd,):
            field = gVector(domain, default)
        elif shape == (ne, ng, nd, nd) or shape == (nd, nd):
            field = gTensor(domain, default)
        elif shape == (ne, ng, nd, nd, nd) or shape == (nd, nd, nd):
            field = gTensor3(domain, default)
        elif shape == (ne, ng, nd, nd, nd, nd) or shape == (nd, nd, nd, nd):
            field = gTensor4(domain, default)
        else:
            if shape[:2] != (ne, ng):
                shape = (ne, ng) + shape
            field = _newfield(cls, domain, shape, default)
        return field

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self.domain.egroups.keys():
                key = self.domain.egroups[key]
            else:
                raise ValueError("No such group: %s" % key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)
        ### TODO: get subdomain here?

    def __setitem__(self, key, value):
        if isinstance(key, str):
            if key in self.domain.egroups.keys():
                key = self.domain.egroups[key]
            else:
                raise ValueError("No such group: %s" % key)
        return np.ndarray.__setitem__(self, key, value)  # .view(np.ndarray)
        ### TODO: get subdomain here?

    @property
    def prefix_axes(self):
        return (0, 1)

    @property
    def n(self):  # recovery from gauss to nodes
        nweights = self.domain.etype.nweights
        en = np.einsum('eg...,ng...->en...', self, nweights)
        nfield = nField(self.domain, np.zeros(self.shape[2:]))
        np.add.at(nfield, self.domain.en, en)  # assemble
        nfield = np.einsum('n...,n...->n...', nfield, 1./self.domain.ndeg)
        nfield = nField(self.domain, nfield)  # einsum above returns ndarray
        return nfield

    @property
    def en(self):
        conec = self.domain.lconec
        return self.n[conec]

    @property
    def eg(self):
        return self

    @property
    def egk(self):
        egnk = self.domain.egnk
        egk = np.einsum('egnk...,en...->eg...k', egnk, self.en)
        return gField(self.domain, egk)


class gScalar(gField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nelem, domain.etype.ngauss)
        return _newfield(cls, domain, shape, default)


class gVector(gField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nelem, domain.etype.ngauss, domain.ndime)
        return _newfield(cls, domain, shape, default)


class gTensor(gField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nelem, domain.etype.ngauss) + (domain.ndime,)*2
        return _newfield(cls, domain, shape, default)


class gTensor3(gField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nelem, domain.etype.ngauss) + (domain.ndime,)*3
        return _newfield(cls, domain, shape, default)


class gTensor4(gField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nelem, domain.etype.ngauss) + (domain.ndime,)*4
        return _newfield(cls, domain, shape, default)


###############################################################################
class Operator(gField):
    def __new__(cls, domain, field):
        return gField.__new__(cls, domain, field).view(cls)

    def __getitem__(self, key):
        return gField.__getitem__(self, key)

    def __setitem__(self, key, value):
        return gField.__setitem__(self, key, value)

#class Operator(gField):
    @property
    def assembly(self):
        integral = np.einsum('egn...,eg...->en...', self, self.domain.gvol)
        assembly = nField(self.domain.superdomain, np.zeros(self.field_shape))
        np.add.at(assembly, self.domain.en, integral)  # assemble
        return assembly


class ScalarOperator(Operator):
    @property
    def prefix_axes(self):
        return (0, 1, 2)


class VectorOperator(Operator):
    @property
    def prefix_axes(self):
        return (0, 1, 2, 3)


class TensorOperator(Operator):
    @property
    def prefix_axes(self):
        return (0, 1, 2, 3, 4)


class Nabla(Operator):
    pass


class ScalarNabla(ScalarOperator):
    pass


class VectorNabla(VectorOperator):
    pass


class TensorNabla(TensorOperator):
    pass


###############################################################################
def tensordot(a, b):
    # assert type(a) == type(b)
    #assert len(a.shape) >= len(b.shape)
    if not isinstance(a, Field):
        if not isinstance(b, Field):
            return np.tensordot(a, b)
        else:
            a, b = b, a
    if isinstance(a, nField):
        cls = nField
        if not isinstance(b, Field):
            b = nField(a.domain, b)

    if isinstance(a, gField):
        cls = gField
        if not isinstance(b, Field):
            b = gField(a.domain, b)

    if len(b.shape) > len(a.shape):
        a, b = b, a
    p = 'abcdefgh'[:len(b.prefix_axes)]  # prefix
    s = 'ijklmnop'[:len(b.field_axes)]   # sufix
    subscripts = '%s...%s,%s%s...->%s...' % (p, s, p, s, p)
    r = np.einsum(subscripts, a, b)
#    pa = 'abcdefgh'[:len(a.prefix_axes)]  # prefix
#    pb = 'pqrstuvw'[:len(b.prefix_axes)]  # prefix
#    s =  'ijklmno'[:len(b.field_axes)]   # sufix
#    subscripts = '%s...%s,%s%s...->%s...' % (pa, s, pb, s, pa)
#    r = np.einsum(subscripts, a, b)
    #return type(b).__bases__[-1](b.domain, r)
    return cls(b.domain, r)


def dot(a, b):
    # assert type(a) == type(b)
    # assert len(a.shape) >= len(b.shape)
    if not isinstance(a, Field):
        if not isinstance(b, Field):
            return np.dot(a, b)
        else:
            a, b = b, a
    if isinstance(a, nField):
        cls = nField
        if not isinstance(b, Field):
            b = nField(a.domain, b)

    if isinstance(a, gField):
        cls = gField
        if not isinstance(b, Field):
            b = gField(a.domain, b)
    if len(b.shape) > len(a.shape):
        a, b = b, a
    p = 'abcdefgh'[:len(b.prefix_axes)]  # prefix
    sa = 'ijklmnop'[:len(a.field_axes)]   # sufix a
    sb = 'qrstuvwx'[:len(b.field_axes)]   # sufix b
    # Summation over Last axis of a and second to last axis of b
    if len(sb) > 1:
        sa = sa[:-1] + sb[-2]
        sr = sa[:-1] + sb[:-2] + sb[-1]
    elif len(sb) == 1:
        sa = sa[:-1] + sb
        sr = sa[:-1]
    else:
        sr = sa
    subscripts = '%s%s,%s%s->%s%s' % (p, sa, p, sb, p, sr)
    r = np.einsum(subscripts, a, b)
    return cls(b.domain, r)


def transpose(a):
    return a.T


def grad(a):
    return a.egk


def operator(a):
    return a.operator


def nabla(a):
    return a.nabla


#def integrate(a):
#    return np.einsum('eg...,eg...->e...', a, a.domain.gvol)


def assemble(a):
    return a.assembly


def polar(F):
    W, S, V = np.linalg.svd(F)
    R = dot(W, V)
    VS = np.einsum('...ij, ...i->...ij', V, S)  # S is diagonal
    U = dot(V.T, VS)
    return R, U


def principal(S):
    evals, evecs = np.linalg.eig(S)
    return gVector(S.domain, evals), gTensor(S.domain, evecs)


if __name__ == '__main__':
    from fempy.geometry import Rectangle
    domain = Rectangle().gmsh.domain()
    s = nScalar(domain)
    v = nVector(domain)
    g = gVector(domain)
    t = gTensor(domain, 2.)
