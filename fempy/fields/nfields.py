# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 13:49:09 2014

@author: mwojc
"""
import numpy as np
from fields import Field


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
        if cls is nField:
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
    def groups(self):
        return self.domain.ngroups

    @property
    def n(self):
        return self

    @property
    def en(self):
        conec = self.domain.lconec
        return self.n[conec]

    @property
    def eg(self):
        from gfields import gField
        # gn = domain.etype.gshp
        egn = self.domain.egn
        eg = np.einsum('egn...,en...->eg...', egn, self.en)
        return gField(self.domain, eg)

    @property
    def egk(self):
        from gfields import gField
        egnk = self.domain.egnk
        egk = np.einsum('egnk...,en...->eg...k', egnk, self.en)
        return gField(self.domain, egk)

    @property
    def egn(self):
        from operators import operator
        return operator(self)

    @property
    def egnk(self):
        from operators import nabla
        return nabla(self)

    def factory(self, data):
        return nField(self.domain, data)


class nScalar(nField):
    def __new__(cls, domain, data=None):
        nn = domain.nnode
        if data is None:
            data = np.zeros((nn,))
        data = np.asarray(data)
        assert data.shape == (nn,) or data.shape == ()
        return nField.__new__(cls, domain, data)


class nVector(nField):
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

    #    ni = nField.n
    #    eni = nField.en
    #    egi = nField.eg
    #    egik = nField.egk


class nList(nField):
    def __new__(cls, domain, data=None):
        if data is None:
            return nVector.__new__(cls, domain, data)
        nn = domain.nnode
        if isinstance(data, int):
            data = np.zeros((nn, data))
        else:
            data = np.asarray(data)
            assert len(data.shape) in (1, 2)
            if len(data.shape) == 2:
                assert data.shape[0] == nn
        return nField.__new__(cls, domain, data)

    @property
    def eg(self):
        from gfields import gList
        return super(nList, self).eg.view(gList)

    @property
    def egk(self):
        from gfields import gMatrix
        return super(nList, self).egk.view(gMatrix)


class nTensor(nField):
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


class nMatrix(nField):
    def __new__(cls, domain, data=None):
        if data is None:
            return nTensor.__new__(cls, domain, data)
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

    @property
    def eg(self):
        from gfields import gMatrix
        return super(nMatrix, self).eg.view(gMatrix)

    @property
    def egk(self):
        from gfields import gField
        return super(nMatrix, self).egk.view(gField)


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
