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
    def __array_finalize__(self, field):
        if field is None:
            return
        self.domain = getattr(field, 'domain', None)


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


class nVector(nField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nnode, domain.ndime)
        return _newfield(cls, domain, shape, default)


class nTensor(nField):
    def __new__(cls, domain, default=0.):
        shape = (domain.nnode,) + (domain.ndime,)*2
        return _newfield(cls, domain, shape, default)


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
def _ndot(a, b):
    if len(b.shape) > len(a.shape):
        a, b = b, a
    if isinstance(b, nScalar):
        r = np.einsum('n...,n...->n...', a, b)
    elif isinstance(b, nVector):
        r = np.einsum('n...j,nj...->n...', a, b)  # dot
    elif isinstance(b, nTensor):
        r = np.einsum('n...kl,nkl...->n...', a, b)  # tensordot
    else:
        r = np.dot(a, b)
    return nField(a.domain, r)


def _gdot(a, b):
    if len(b.shape) > len(a.shape):
        a, b = b, a
    if isinstance(b, gScalar):
        r = np.einsum('eg...,eg...->eg...', a, b)
    elif isinstance(b, gVector):
        r = np.einsum('eg...j,egj...->eg...', a, b)  # dot
    elif isinstance(b, gTensor):
        r = np.einsum('eg...kl,egkl...->eg...', a, b)  # tensordot
    else:
        r = np.dot(a, b)
    return gField(a.domain, r)


def dot(a, b):
    if not isinstance(a, Field):
        if not isinstance(b, Field):
            raise ValueError("At least one operand have to be of 'Field' type")
        else:
            a, b = b, a

    if isinstance(a, nField):
        if not isinstance(b, Field):
            b = nField(a.domain, b)
        return _ndot(a.n, b.n)

    if isinstance(a, gField):
        if not isinstance(b, Field):
            b = gField(a.domain, b)
        return _gdot(a.eg, b.eg)


def grad(a):
    return a.egk


if __name__ == '__main__':
    from fempy.geometry import Rectangle
    domain = Rectangle().gmsh.domain()
    s = nScalar(domain)
    v = nVector(domain)
    g = gVector(domain)
    t = gTensor(domain, 2.)
