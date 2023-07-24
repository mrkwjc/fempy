# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 13:49:09 2014

@author: mwojc
"""
import math
from fempy.backends import np
from fempy.fields.fields import Field


class nField(Field):
    def __new__(cls, domain, data):
        if hasattr(data, 'domain'):
            if domain is data.domain:
                if isinstance(data, nField):
                    return data
                else:
                    from fempy.fields.operators import onnodes
                    return onnodes(data)
        nn = domain.nnode
        nd = domain.ndime
        data = np.asarray(data)
        prefix = 1
        if not data.shape[:prefix] == (nn,):
            default = data
            data = np.empty((nn,) + data.shape, dtype=data.dtype)
            data[:] = default
        # Field factory
        sshape = data.shape[prefix:]
        if sshape == ():
            cls = nScalar
        elif len(sshape) == 1 and sshape == (nd,):
            cls = nVector
        elif len(sshape) == 1 and sshape != (nd,):
            cls = nList
        elif len(sshape) == 2 and sshape == (nd,)*2:
            cls = nTensor
        elif len(sshape) == 2 and sshape != (nd,)*2:
            cls = nMatrix
        elif sshape == (nd,)*3:
            cls = nTensor3
        elif sshape == (nd,)*4:
            cls = nTensor4
        else:
            pass
        f = Field.__new__(cls, data, prefix=prefix)
        f.domain = domain
        return f

    def __array_finalize__(self, field):
        if field is None:
            return
        Field.__array_finalize__(self, field)
        self.domain = getattr(field, 'domain', None)

    @property
    def average(self):
        IDX = 'IJKLMNOPQR'[:self.prefix]
        idx = 'ijklmnopqr'[:self.sufix]
        subs = f'{IDX}{idx},{IDX}->{idx}'
        jvol = self.domain.nvol
        vol = self.domain.vol
        return np.einsum(subs, self, jvol)/vol

    @property
    def ndofs(self):
        return math.prod(self.sshape)

    @property
    def edofs(self):
        return self.domain.etype.nnode * self.ndofs

    @property
    def nsize(self):
        return self.domain.assemble.nnode * self.ndofs

    @property
    def nipos(self):
        idx = self.domain.assemble.nlst
        return nField(self.domain,
                      np.arange(self.nsize).reshape(-1, self.ndofs)[idx])

    @property
    def eipos(self):
        return self.nipos[self.domain.conec].reshape(-1, self.edofs)

    def eij(self, other=None):
        other = self if other is None else other
        # assert self.domain is other.domain  # sorry domain must be the same!
        as_strided = np.lib.stride_tricks.as_strided
        if self is other:
            eipos = self.eipos
            m, n = eipos.shape
            sz = eipos.itemsize
            ei = as_strided(eipos, shape=(m, n, n), strides=(n*sz, sz, 0))
            ej = as_strided(eipos, shape=(m, n, n), strides=(n*sz, 0, sz))
            return ei, ej
        else:
            eipos1 = self.eipos
            eipos2 = other.eipos
            m, n1 = eipos1.shape
            m, n2 = eipos2.shape
            sz = eipos1.itemsize
            ei = as_strided(eipos1, shape=(m, n1, n2), strides=(n1*sz, sz, 0))
            ej = as_strided(eipos2, shape=(m, n1, n2), strides=(n2*sz, 0, sz))
            return ei, ej

    @property
    def groups(self):
        return self.domain.ngroups

    @property
    def onnodes(self):
        return self
    n = onnodes

    @property
    def onelems(self):
        from fempy.fields import operators
        return operators.onelems(self)
    e = onelems

    @property
    def ongauss(self):
        from fempy.fields import operators
        return operators.ongauss(self)
    eg = ongauss

    @property
    def onconec(self):
        from fempy.fields import operators
        return operators.onconec(self)
    en = onconec

    @property
    def onfaces(self):
        from fempy.fields import operators
        return operators.onfaces(self)
    f = onfaces

    @property
    def onboundary(self):
        from fempy.fields import operators
        return operators.onboundary(self)
    b = onboundary

    def __intersection__(self, other):
        sd = self.domain
        od = other.domain
        if sd.index.nidx.root is od.index.nidx.root:  # same root domain
            nlist = np.intersect1d(sd.index.nlst_r,
                                   od.index.nlst_r,
                                   assume_unique=True)
            sidx = sd.index.nidx.fromroot(nlist)
            oidx = od.index.nidx.fromroot(nlist)
            return sidx, oidx
        else:
            raise ValueError("Fields are defined on different root domains")

    def __add__(self, other):
        if isinstance(other, nField):
            if self.domain is not other.domain:  # different domains
                sidx, oidx = self.__intersection__(other)
                res = self.copy()
                res[sidx] += other[oidx]
                return res
        return Field.__add__(self, other)

    def __iadd__(self, other):
        if isinstance(other, nField):
            if self.domain is not other.domain:  # different domains
                sidx, oidx = self.__intersection__(other)
                res = self
                res[sidx] += other[oidx]
                return res
        return Field.__iadd__(self, other)

    def factory(self, data=None):
        if data is None:
            data = np.zeros(self.sshape)
        return nField(self.domain, data)

    def copy(self):
        copied_data = self.field.copy()
        return nField(self.domain, copied_data)

    def subfield(self, key):
        subdomain = self.domain[key]
        idx = subdomain.index.nidx.lst
        subdata = self[idx]
        return nField(subdomain, subdata)

    def preview(self, name=None):
        from fempy.geometry.gmsh_io import preview_field
        preview_field(self, name=name)


class nScalar(nField):
    def __new__(cls, domain, data=None):
        nn = domain.nnode
        if data is None:
            data = np.zeros((nn,))
        data = np.asarray(data)
        assert data.shape == (nn,) or data.shape == ()
        return nField.__new__(cls, domain, data)


class nList(nField):
    def __new__(cls, domain, data):
        nn = domain.nnode
        if isinstance(data, int):
            data = np.zeros((nn, data))
        else:
            data = np.asarray(data)
            assert len(data.shape) in (1, 2)
            if len(data.shape) == 2:
                assert data.shape[0] == nn
        return nField.__new__(cls, domain, data)


class nVector(nList):
    def __new__(cls, domain, data=None):
        nn = domain.nnode
        nd = domain.ndime
        if data is None:
            data = np.zeros((nn, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, nd)
        assert data.shape == (nn, nd) or data.shape == (nd,)
        return nField.__new__(cls, domain, data)


class nMatrix(nField):
    def __new__(cls, domain, data):
        nn = domain.nnode
        if isinstance(data, int):
            data = np.zeros((nn, data, data))
        else:
            data = np.asarray(data)
            assert len(data.shape) in (1, 2, 3)
            if len(data.shape) == 1:
                assert data.dtype == int and data.shape[0] == 2
                data = np.zeros(tuple(np.asnumpy(data)))  ## CC asnumpy
            if len(data.shape) == 3:
                assert data.shape[0] == nn
        return nField.__new__(cls, domain, data)


class nTensor(nMatrix):
    def __new__(cls, domain, data=None):
        nn = domain.nnode
        nd = domain.ndime
        if data is None:
            data = np.zeros((nn, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd))
        assert data.shape == (nn, nd, nd) or data.shape == (nd,)*2
        return nField.__new__(cls, domain, data)


class nTensor3(nField):
    def __new__(cls, domain, data=None):
        nn = domain.nnode
        nd = domain.ndime
        if data is None:
            data = np.zeros((nn, nd, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd, nd))
        assert data.shape == (nn, nd, nd, nd) or data.shape == (nd,)*3
        return nField.__new__(cls, domain, data)


class nTensor4(nField):
    def __new__(cls, domain, data=None):
        nn = domain.nnode
        nd = domain.ndime
        if data is None:
            data = np.zeros((nn, nd, nd, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd, nd, nd))
        assert data.shape == (nn, nd, nd, nd, nd) or data.shape == (nd,)*4
        return nField.__new__(cls, domain, data)


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
