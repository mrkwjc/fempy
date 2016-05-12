# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 13:49:09 2014

@author: mwojc
"""
import numpy as np
from fields import Field


class ngdict(dict):
    def __init__(self, domain):
        self.domain = domain
        groups = dict(domain.ngroups)
        if domain.boundary is not None:
            groups.update(domain.boundary.ngroups)
        dict.__init__(self, groups)

    def __getitem__(self, key):
        d = self.domain
        value = dict.__getitem__(self, key)
        return d.npos[value]

    def __setitem__(self, key, value):
        d = self.domain
        value2 = d.nlist[value]
        dict.__setitem__(self, key, value2)
        d.ngroups[key] = value2


class nField(Field):
    def __new__(cls, domain, data):
        # TODO: What if data is nField or gField?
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
        return f

    def __array_finalize__(self, field):
        if field is None:
            return
        Field.__array_finalize__(self, field)
        self.domain = getattr(field, 'domain', None)

    @property
    def nlist(self):
        return self.domain.nlist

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
        return ngdict(self.domain)

    def __add__(self, other):
        if isinstance(other, nField):
            sd = self.domain
            od = other.domain
            if sd.coors is od.coors:  # the same space
                if sd.nnode == sd.npoints:  # self is on domain
                    if sd.nnode > od.nnode:  # other is subdomain
                        res = self.copy()
                        res[od.nlist] += other
                        return res
                if od.nnode == od.npoints:  # other is domain
                    if sd.nnode < od.nnode:  # self is subdomain
                        res = self.copy()
                        res[:] += other[sd.nlist]
                        return res
        return Field.__add__(self, other)

    def __iadd__(self, other):
        if isinstance(other, nField):
            sd = self.domain
            od = other.domain
            if sd.coors is od.coors:  # the same space
                if sd.nnode == sd.npoints:  # self is on domain
                    if sd.nnode > od.nnode:  # other is subdomain
                        self[od.nlist] += other
                        return self
                if od.nnode == od.npoints:  # other is domain
                    if sd.nnode < od.nnode:  # self is subdomain
                        return Field.__iadd__(self, other[sd.nlist])
        return Field.__add__(self, other)

#    @property
#    def n(self):
#        from operators import onnodes
#        return onnodes(self)
#
#    @property
#    def en(self):
#        from operators import onelems
#        return onelems(self)
#
#    @property
#    def eg(self):
#        from operators import ongauss
#        return ongauss(self)
#
#    @property
#    def egk(self):
#        from operators import grad
#        return grad(self)
#
#    @property
#    def egn(self):
#        from operators import operator
#        return operator(self)
#
#    @property
#    def egnk(self):
#        from operators import nabla
#        return nabla(self)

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


#class nTensor6(nField):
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


#    coors = np.loadtxt('../tests/data/paraboloid6n.coors')
#    conec = np.loadtxt('../tests/data/paraboloid6n.conec', dtype=int)
#    from fempy.domain import Surface3D
#    d = Surface3D(coors, conec, 'tria6')
#
#    r = np.random.rand(2000, 3, 3)
#    fn = nVector(d, 2.)
