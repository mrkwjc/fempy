# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import numpy as np


class Field(np.ndarray):
    def __new__(cls, data, prefix=1):
        data = np.asarray(data)
        shape = data.shape
        assert len(shape) >= prefix
        field = data.view(cls)
        field.prefix = prefix
        return field

    def __array_finalize__(self, field):
        if field is None:
            return
        self.prefix = getattr(field, 'prefix', 1)

    def __getslice__(self, i, j):
        return np.ndarray.__getslice__(self, i, j).view(np.ndarray)

    def __getitem__(self, key):
        return np.ndarray.__getitem__(self, key).view(np.ndarray)

    @property
    def sufix(self):
        return len(self.shape) - self.prefix

    @property
    def pshape(self):
        return self.shape[:self.prefix]

    @property
    def paxes(self):
        return tuple(range(self.prefix))

    @property
    def sshape(self):
        return self.shape[self.prefix:]

    @property
    def saxes(self):
        return tuple(range(self.prefix, len(self.shape)))

    def factory(self, data):
        return Field(data, prefix=self.prefix)


class nField(Field):
    def __new__(cls, domain, data):
        # Data is None, scalar, sequence, or nField or gField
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


def transpose(a, *axes):
    '''
    Transposes only field axes
    '''
    if not isinstance(a, Field):
        return np.transpose(a, *axes)
    if a.sufix < 2:
        return a
    if len(axes) == 0:
        axes = tuple(reversed(a.saxes))
    axes = a.paxes + axes
    return np.transpose(a, axes)


def get_prefixes(a, b):
    if not isinstance(a, Field) and not isinstance(b, Field):
        a = np.asarray(a)
        b = np.asarray(b)
        ap = 0
        bp = 0
        rp = 0
    elif isinstance(a, Field) and not isinstance(b, Field):
        b = np.asarray(b)
        ap = a.prefix
        bp = 0
        if len(b.shape) >= ap:
            if b.shape[:ap] == a.pshape:
                bp = a.prefix
        rp = ap
    elif not isinstance(a, Field) and isinstance(b, Field):
        a = np.asarray(a)
        bp = b.prefix
        ap = 0
        if len(a.shape) >= bp:
            if a.shape[:bp] == b.pshape:
                ap = b.prefix
        rp = bp
    else:
        ap = a.prefix
        bp = b.prefix
        if a.pshape != b.pshape:
            raise ValueError("Inconsistent fields: %s, %s)"
                             % (a.pshape, b.pshape))
        rp = ap
    return ap, bp, rp


def tensordot(a, b, axes=2):
    ap, bp, rp = get_prefixes(a, b)

    # If not fields make regular tensordot
    if ap == 0 and bp == 0:
        return np.tensordot(a, b, axes)

    # If there are fields use einsum
    pa = 'abcdefgh'[:ap]   # prefix
    pb = 'abcdefgh'[:bp]
    pr = 'abcdefgh'[:rp]
    sa = 'ijklmnop'[:(len(a.shape) - ap)]   # sufix
    sb = 'qrstuvwx'[:(len(b.shape) - bp)]

    if isinstance(axes, int):
        axes = np.asarray([range(-axes, 0), range(0, axes)])
    else:
        axes = np.asarray(axes)
        if len(axes.shape) == 1:
            axes.shape = (2, 1)
    sar = sa
    sbr = sb
    for ai, bi in axes.T:
        sar = sar.replace(sa[ai], '')
        sbr = sbr.replace(sb[bi], '')
        sa = sa.replace(sa[ai], sb[bi])

    subscripts = '%s%s,%s%s->%s%s' % (pa, sa, pb, sb, pr, sar+sbr)
    r = np.einsum(subscripts, a, b)

    # Return type from field factory
    if hasattr(a, 'factory'):
        return a.factory(r)
    else:
        return b.factory(r)


def dot(a, b):
    if not isinstance(a, Field):
        if not isinstance(b, Field):
            return np.dot(a, b)
    return tensordot(a, b, axes=[[-1], [-2]])


import pytest


class Test_Field:
    r0 = np.random.rand(10)
    r1 = np.random.rand(10, 3)
    r2 = np.random.rand(10, 2, 2)
    r3 = np.random.rand(10, 3, 3, 3)
    r4 = np.random.rand(10, 4, 4, 4, 6)

    def test_scalar_field_creation(self):
        f = Field(self.r0)
        assert f.base is self.r0
        assert f.pshape == (10,)
        assert f.paxes == (0,)
        assert f.sshape == ()
        assert f.saxes == ()
        assert (f == transpose(f)).all()
        f = Field(self.r1, 2)
        assert f.base is self.r1
        assert f.pshape == (10, 3)
        assert f.paxes == (0, 1)
        assert f.sshape == ()
        assert f.saxes == ()
        assert (f == transpose(f)).all()

    def test_vector_field_creation(self):
        f = Field(self.r1)
        assert f.base is self.r1
        assert f.pshape == (10,)
        assert f.paxes == (0,)
        assert f.sshape == (3,)
        assert f.saxes == (1,)
        assert (f == transpose(f)).all()
        f = Field(self.r2, 2)
        assert f.base is self.r2
        assert f.pshape == (10, 2)
        assert f.paxes == (0, 1)
        assert f.sshape == (2,)
        assert f.saxes == (2,)
        assert (f == transpose(f)).all()

    def test_tensor_field_creation(self):
        f = Field(self.r2)
        assert f.base is self.r2
        assert f.pshape == (10,)
        assert f.paxes == (0,)
        assert f.sshape == (2, 2)
        assert f.saxes == (1, 2)
        fT = np.transpose(self.r2, (0, 2, 1))
        assert (fT == transpose(f)).all()
        f = Field(self.r3, 2)
        assert f.base is self.r3
        assert f.pshape == (10, 3)
        assert f.paxes == (0, 1)
        assert f.sshape == (3, 3)
        assert f.saxes == (2, 3)
        fT = np.transpose(self.r3, (0, 1, 3, 2))
        assert (fT == transpose(f)).all()

    def test_any_field_creation(self):
        f = Field(self.r4, 2)
        assert f.base is self.r4
        assert f.pshape == (10, 4)
        assert f.paxes == (0, 1)
        assert f.sshape == (4, 4, 6)
        assert f.saxes == (2, 3, 4)
        fT = np.transpose(self.r4, (0, 1, 4, 3, 2))
        assert (fT == transpose(f)).all()


class Test_Operations:
    s = np.random.rand(1)[0]
    v = np.random.rand(3)
    t = np.random.rand(3, 3)
    t3 = np.random.rand(3, 3, 3)
    t4 = np.random.rand(3, 3, 3, 3)
    a = np.random.rand(3, 2)

    s = np.random.rand(1)[0]
    v = np.random.rand(3)
    t = np.random.rand(3, 3)
    t3 = np.random.rand(3, 3, 3)
    t4 = np.random.rand(3, 3, 3, 3)
    a = np.random.rand(3, 2)

    fs = Field(np.random.rand(20, 10), 2)
    fv = Field(np.random.rand(20, 10, 3), 2)
    ft = Field(np.random.rand(20, 10, 3, 3), 2)
    ft3 = Field(np.random.rand(20, 10, 3, 3, 3), 2)
    ft4 = Field(np.random.rand(20, 10, 3, 3, 3, 3), 2)
    fa = Field(np.random.rand(20, 2, 3), 1)

    def test_tanspose(self):
        tr = transpose
        nptr = np.transpose
        assert np.allclose(tr(self.t4), nptr(self.t4))
        assert np.allclose(tr(self.t3, (0, 2, 1)), nptr(self.t3, (0, 2, 1)))
        assert np.allclose(tr(self.ft4)[0, 0], nptr(self.ft4[0, 0]))
        assert np.allclose(tr(self.fa)[5], nptr(self.fa[5]))

    def test_tensordot(self):
        f = tensordot
        npf = np.tensordot
        assert np.allclose(f(self.t4, self.t), npf(self.t4, self.t))
        assert np.allclose(f(self.ft4, self.ft)[0, 0],
                           npf(self.ft4[0, 0], self.ft[0, 0]))
        assert np.allclose(f(self.fa, self.a, [-1, 0])[0],
                           npf(self.fa[0], self.a, [-1, 0]))
        assert np.allclose(f(self.fa, self.a, [[-1, -2], [0, 1]])[0],
                           npf(self.fa[0], self.a, [[-1, -2], [0, 1]]))
        assert np.allclose(f(self.fa, transpose(self.fa), [-1, -2])[0],
                           np.dot(self.fa[0], transpose(self.fa[0])))
        assert type(f(self.ft4, self.ft)) == Field
        assert type(f(self.t4, self.t)) == np.ndarray


class Test_nField:
    coors = np.loadtxt('tests/data/paraboloid6n.coors')
    conec = np.loadtxt('tests/data/paraboloid6n.conec', dtype=int)
    from fempy.domain import Surface3D
    domain = Surface3D(coors, conec, 'tria6')

    def test_scalar_field_creation(self):
        d = self.domain
        f = nScalar(d)
        assert type(f) == nScalar
        assert f.shape == (d.nnode,)
        assert np.allclose(f, 0.)
        assert f.domain is d
        f = nScalar(d, 1.)
        assert type(f) == nScalar
        assert f.shape == (d.nnode,)
        assert np.allclose(f, 1.)
        f = nScalar(d, f)
        assert type(f) == nScalar
        with pytest.raises(AssertionError):
            f = nScalar(d, [2.])
        with pytest.raises(AssertionError):
            f = nScalar(d, [[2.], [1]])
        f = nScalar(d, 'test')
        assert f.dtype == 'S4'

    def test_vector_field_creation(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime

        f = nVector(d)
        assert type(f) == nVector
        assert f.shape == (nn, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nVector(d, 1.)
        assert f.shape == (nn, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        f = nVector(d, [1., 1., 0.])
        assert f.shape == (nn, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = nVector(d, f)
        assert f.shape == (nn, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = nVector(d, [2., 2.])
        with pytest.raises(AssertionError):
            f = nVector(d, [[2.], [1]])
        f = nVector(d, 'test')
        assert f.dtype == 'S4'

    def test_tensor_field_creation(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime

        f = nTensor(d)
        assert type(f) == nTensor
        assert f.shape == (nn, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nTensor(d, 1.)
        assert f.shape == (nn, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        f = nTensor(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert f.shape == (nn, nd, nd)
        assert np.allclose(f[..., -1, 0], 2.)
        assert f.domain is d

        f = nTensor(d, f)
        assert f.shape == (nn, nd, nd)
        assert np.allclose(f[..., 0, 0], 1.)
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = nTensor(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = nTensor(d, [[2., 1]])
        f = nTensor(d, 3)
        assert f.dtype == int

    def test_tensor3_field_creation(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime

        f = nTensor3(d)
        assert type(f) == nTensor3
        assert f.shape == (nn, nd, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nTensor3(d, 1.)
        assert f.shape == (nn, nd, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        r = np.random.rand(3, 3, 3)
        f = nTensor3(d, r)
        assert f.shape == (nn, nd, nd, nd)
        assert np.allclose(f[..., 1, 1, 1], r[1, 1, 1])
        assert f.domain is d

        f = nTensor3(d, f)
        assert f.shape == (nn, nd, nd, nd)
        assert np.allclose(f[..., 0, 0, 0], r[0, 0, 0])
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = nTensor3(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = nTensor3(d, [[2., 1]])
        f = nTensor3(d, 3)
        assert f.dtype == int

    def test_tensor4_field_creation(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime

        f = nTensor4(d)
        assert type(f) == nTensor4
        assert f.shape == (nn, nd, nd, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nTensor4(d, 1.)
        assert f.shape == (nn, nd, nd, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        r = np.random.rand(3, 3, 3, 3)
        f = nTensor4(d, r)
        assert f.shape == (nn, nd, nd, nd, nd)
        assert np.allclose(f[..., 1, 1, 1, 1], r[1, 1, 1, 1])
        assert f.domain is d

        f = nTensor4(d, f)
        assert f.shape == (nn, nd, nd, nd, nd)
        assert np.allclose(f[..., 0, 0, 0, 0], r[0, 0, 0, 0])
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = nTensor4(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = nTensor4(d, [[2., 1]])
        f = nTensor4(d, 3)
        assert f.dtype == int

    def test_list_creation(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime

        f = nList(d)
        assert type(f) == nList
        assert f.shape == (nn, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nList(d, [1., 1., 0.])
        assert type(f) == nList
        assert f.shape == (nn, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = nList(d, nVector(d, [1., 1., 0.]))
        assert type(f) == nList
        assert f.shape == (nn, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = nList(d, 5)
        assert type(f) == nList
        assert f.shape == (nn, 5)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nList(d, [3, 2])
        assert type(f) == nList
        assert f.shape == (nn, 2)
        assert np.allclose(f[..., 0], 3)
        assert f.domain is d
        assert f.dtype == int

        with pytest.raises(AssertionError):
            f = nList(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = nList(d, [[2., 1]])
        with pytest.raises(AssertionError):
            f = nList(d, 1.)

    def test_matrix_creation(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime

        f = nMatrix(d)
        assert type(f) == nMatrix
        assert f.shape == (nn, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nMatrix(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert type(f) == nMatrix
        assert f.shape == (nn, nd, nd)
        assert np.allclose(f[..., -1, 0], 2.)
        assert f.domain is d

        f = nMatrix(d, nTensor(d))
        assert type(f) == nMatrix
        assert f.shape == (nn, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nMatrix(d, (5, 2))
        assert type(f) == nMatrix
        assert f.shape == (nn, 5, 2)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = nMatrix(d, [[3, 2], [2, 1]])
        assert type(f) == nMatrix
        assert f.shape == (nn, 2, 2)
        assert np.allclose(f[..., 0, 0], 3)
        assert f.domain is d
        assert f.dtype == int

        with pytest.raises(AssertionError):
            f = nMatrix(d, [2., 1])
        with pytest.raises(AssertionError):
            f = nMatrix(d, [[[2., 1]]])
        with pytest.raises(AssertionError):
            f = nMatrix(d, 1.)

    def test_nfield_creation(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime

        with pytest.raises(TypeError):
            f = nField(d)

        f = nField(d, 2.)
        assert type(f) == nScalar

        f = nField(d, [1, 2, 3])
        assert type(f) == nVector
        assert f.dtype == int

        f = nField(d, [1, 2, 3, 4.])
        assert type(f) == nList

        f = nField(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert type(f) == nTensor

        f = nField(d, [[1., 1., 0.], [1., 1., 0.]])
        assert type(f) == nMatrix

        r = np.random.rand(3, 3, 3)
        f = nField(d, r)
        assert type(f) == nTensor3

        r = np.random.rand(3, 3, 3, 3)
        f = nField(d, r)
        assert type(f) == nTensor4

        r = np.random.rand(3, 2, 3, 4)
        f = nField(d, r)
        assert type(f) == nField

        r = np.random.rand(nn, nd, nd)
        f = nField(d, r)
        assert type(f) == nTensor


if __name__ == '__main__':
    pytest.main(str(__file__) + ' -v')  # Run tests from current file
    class Domain:
        nnode = 100
        ndime = 3
    d = Domain()
    r = np.random.rand(2000, 3, 3)
    f = Field(r, 1)
    fn = nVector(d, 2.)
#    r2 = np.random.rand(3,3)
#    tensordot(f, r2)