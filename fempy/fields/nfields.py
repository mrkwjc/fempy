# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 13:49:09 2014

@author: mwojc
"""
import collections
import numpy as np
from fields import Field


class NDict(collections.MutableMapping):
    """A dictionary for storing node groups"""

    def __init__(self, domain, *args, **kwargs):
        self.domain = domain
        d = self.domain
        sd = d.superdomain
        sd.ngroups.update(dict(*args, **kwargs))

    def __getitem__(self, key):
        d = self.domain
        sd = d.superdomain
        svalue = dict.__getitem__(sd.ngroups, key)
        value = d.npos[svalue]
        value = value[value >= 0].tolist()
        return value

    def __setitem__(self, key, value):
        d = self.domain
        sd = d.superdomain
        svalue = d.nlist[value]
        svalue.sort()
        svalue = svalue.tolist()
        dict.__setitem__(sd.ngroups, key, svalue)

    def __delitem__(self, key):
        d = self.domain
        sd = d.superdomain
        dict.__delitem__(sd.ngroups, key)

    def __iter__(self):
        d = self.domain
        sd = d.superdomain
        return dict.__iter__(sd.ngroups)

    def __len__(self):
        d = self.domain
        sd = d.superdomain
        return dict.__len__(sd.ngroups)


class nField(Field):
    def __new__(cls, domain, data):
        if isinstance(data, nField):
            if domain is data.domain:
                return data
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
        #
        f = Field.__new__(cls, data, prefix=prefix)
        f.domain = domain
        f._groups = domain.eidx.nidx  # NDict(domain)
        return f

    def __array_finalize__(self, field):
        if field is None:
            return
        Field.__array_finalize__(self, field)
        self.domain = getattr(field, 'domain', None)
        self._groups = getattr(field, '_groups', None)

#    def __getitem__(self, key):
#        key = self._get_key(key)
#        subdomain = self.domain[key[0]]
#        subvalues = np.ndarray.__getitem__(self, key)
#        return nField(subdomain, subvalues)

#        value = np.ndarray.__getitem__(self, key)
#        if len(key) > 1:
#            value = value.view(np.ndarray)
#        return value

    def _get_key(self, key):
        if isinstance(key, str):
            key = (key,)
        if isinstance(key, tuple) and isinstance(key[0], str):
            # d = self.domain
            # i = self._groups # domain.index
            key = (self.groups[key[0]], ) + key[1:]
        return key

    @property
    def ndofs(self):
        return np.prod(self.sshape, dtype=int)

    @property
    def edofs(self):
        return self.domain.etype.nnode * self.ndofs

    @property
    def nsize(self):
        return self.domain.superdomain.nnode * self.ndofs

    @property
    def nipos(self):
        idx = self.domain.superdomain.npos[self.domain.nlist]
        return np.arange(self.nsize).reshape(-1, self.ndofs)[idx]

    @property
    def eipos(self):
        return self.nipos[self.domain.nconec].reshape(-1, self.edofs)

    @property
    def eij(self):
        as_strided = np.lib.stride_tricks.as_strided
        eipos = self.eipos
        m, n = eipos.shape
        sz = eipos.itemsize
        ei = as_strided(eipos, shape=(m, n, n), strides=(n*sz, sz, 0))
        ej = as_strided(eipos, shape=(m, n, n), strides=(n*sz, 0, sz))
        return ei, ej

    @property
    def groups(self):
        return self._groups

    def __add__(self, other):
        sd = self.domain
        od = other.domain
        if isinstance(other, nField):
            if sd.coors is od.coors:  # the same space
                nlist = np.intersect1d(sd.nlist, od.nlist, assume_unique=True)
                sidx = sd.npos[nlist]
                oidx = od.npos[nlist]
                res = self.copy()
                res[sidx] += other[oidx]
                return res
            raise ValueError("Fields are defined of different point spaces")
        return Field.__add__(self, other)

    def __iadd__(self, other):
        sd = self.domain
        od = other.domain
        if isinstance(other, nField):
            if sd.coors is od.coors:  # the same space
                nlist = np.intersect1d(sd.nlist, od.nlist, assume_unique=True)
                sidx = sd.npos[nlist]
                oidx = od.npos[nlist]
                res = self
                res[sidx] += other[oidx]
                return res
            raise ValueError("Fields are defined of different point spaces")
        return Field.__add__(self, other)

    def factory(self, data=None, superdomain=False):
        if data is None:
            data = np.zeros(self.sshape)
        if superdomain:
            return nField(self.domain.superdomain, data)
        return nField(self.domain, data)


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
                data = np.zeros(tuple(data))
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


# class nTensor6(nField):
#    def __new__(cls, domain, data=None):
#        nn = domain.nnode
#        nd = domain.ndime
#        if data is None:
#            data = np.zeros((nn,) + (nd,)*6)
#        data = np.asarray(data)
#        if data.shape == ():
#            data = np.tile(data, (nd,)*6)
#        assert data.shape == (nn,) + (nd,)*6 or data.shape == (nd,)*6
#        return nField.__new__(cls, domain, data)


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')

