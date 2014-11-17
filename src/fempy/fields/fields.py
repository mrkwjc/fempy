# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import numpy as np


class Field(np.ndarray):
    def __new__(cls, data, prefix=1, groups=None):
        data = np.asarray(data)
        shape = data.shape
        assert len(shape) >= prefix
        field = data.view(cls)
        field.prefix = prefix
        if not isinstance(groups, dict):
            groups = {}
        if not hasattr(cls, 'groups'):
            field.groups = groups
        return field

    def __array_finalize__(self, field):
        if field is None:
            return
        self.prefix = getattr(field, 'prefix', 1)
        if not hasattr(self.__class__, 'groups'):
            self.groups = getattr(field, 'groups', {})

    def __getslice__(self, i, j):
        return np.ndarray.__getslice__(self, i, j).view(np.ndarray)

    def __getitem__(self, key):
        key = self.__get_key(key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)
        ### TODO: get subdomain here?

    def __setitem__(self, key, value):
        key = self.__get_key(key)
        return np.ndarray.__setitem__(self, key, value)

    def __get_key(self, key):
        if isinstance(key, str):
            key = (key,)
        if isinstance(key, tuple) and isinstance(key[0], str):
            if key[0] in self.groups.keys():
                k = self.groups[key[0]]
            else:
                raise ValueError("No such group: %s" % key[0])
            key = (k,) + key[1:]
        return key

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

#############################################
import tools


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


def tensordot(a, b, axes=2):
    ap, af, bp, bf, rp = tools.get_prefixes(a, b)

    # If not fields make regular tensordot
    if ap == 0 and bp == 0:
        return np.tensordot(a, b, axes)

    # If there are fields use einsum
    pa = 'abcdefgh'[:ap]   # prefix
    pb = 'abcdefgh'[:bp]
    pr = 'abcdefgh'[:rp]
    sa = 'ijklmnop'[:af]   # sufix
    sb = 'qrstuvwx'[:bf]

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
    # If not fields use regular np.dot
    if not isinstance(a, Field):
        if not isinstance(b, Field):
            return np.dot(a, b)
    # If fields use einsum (via tensordot)
    ap, af, bp, bf, rp = tools.get_prefixes(a, b)
    if af == 0 or bf == 0:  # scalar
        return tensordot(a, b, 0)
    if bf == 1:  # vector on the right
        return tensordot(a, b, 1)
    return tensordot(a, b, np.array([[-1], [-2]]))

##########################################################
import pytest


class Test_Field:
    r0 = np.random.rand(10)
    r1 = np.random.rand(10, 3)
    r2 = np.random.rand(10, 2, 2)
    r3 = np.random.rand(10, 3, 3, 3)
    r4 = np.random.rand(10, 4, 4, 4, 6)

    def test_getitem(self):
        f = Field(self.r4, groups={'a': [1, 2, 3], 'b': [5, 4]})
        assert np.allclose(f['a'], self.r4[[1, 2, 3]])
        assert np.allclose(f['a', 0], self.r4[[1, 2, 3], 0])
        assert np.allclose(f['b'][0], self.r4[5])

        # Groups work only on first axis
        f = Field(self.r4, prefix=2, groups={'a': [1, 2, 3], 'b': [5, 4]})
        assert np.allclose(f['a'], self.r4[[1, 2, 3]])
        assert np.allclose(f['a', 0], self.r4[[1, 2, 3], 0])
        assert np.allclose(f['b'][0], self.r4[5])        

    def test_setitem(self):
        f = Field(self.r2, groups={'a': [1, 2, 3], 'b': [5, 4]})
        f['a'] = 3.
        assert np.allclose(f['a'], 3.)
        f['b'] = [[1, 2], [3, 4]]
        assert np.allclose(f['b', 1, 1], 4.)
        assert np.allclose(f['b'][0], [[1, 2], [3, 4]])
        f['b'] = [4, 5]
        assert np.allclose(f['b'][0], [[4, 5], [4, 5]])
        f['b', 0] = 7.
        assert np.allclose(f['b'][0], [[7, 7], [4, 5]])
        f['b', 1, 0] = 17.
        assert np.allclose(f['b'][0], [[7, 7], [17, 5]])        

        # Groups work only on first axis
        f = Field(self.r2, prefix=2, groups={'a': [1, 2, 3], 'b': [5, 4]})
        f['b'] = [[1, 2], [3, 4]]
        assert np.allclose(f['b', 1, 1], 4.)
        assert np.allclose(f['b'][0], [[1, 2], [3, 4]])
        f['b'] = [4, 5]
        assert np.allclose(f['b'][0], [[4, 5], [4, 5]])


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

        with pytest.raises(IndexError):
            f(self.fs, self.fv)
        assert np.allclose(f(self.fs, self.fv, 0), f(self.fv, self.fs, 0))
        assert np.allclose(f(self.fv, self.v, 1), f(self.v, self.fv, 1))

    def test_dot(self):
        f = dot
        npf = np.dot
        assert np.allclose(f(self.t4, self.t), npf(self.t4, self.t))
        assert np.allclose(f(self.ft4, self.ft)[0, 0],
                           npf(self.ft4[0, 0], self.ft[0, 0]))
        assert np.allclose(f(self.fa, self.a)[0],
                           npf(self.fa[0], self.a))
        assert np.allclose(f(self.ft, self.fv)[0, 0],
                           npf(self.ft[0, 0], self.fv[0, 0]))
        assert np.allclose(f(self.ft, self.v)[0, 0],
                           npf(self.ft[0, 0], self.v))
        assert np.allclose(f(self.v, self.ft)[0, 0],
                           npf(self.v, self.ft[0, 0]))
        assert np.allclose(f(self.v, self.fv)[0, 0],
                           npf(self.v, self.fv[0, 0]))

        assert np.allclose(f(self.fs, self.fv), f(self.fv, self.fs))
        assert np.allclose(f(self.fv, self.v), f(self.v, self.fv))
        assert np.allclose(f(self.fs, self.v)[0, 0],
                           npf(self.v, self.fs[0, 0]))


if __name__ == '__main__':
    pytest.main(str(__file__) + ' -v')  # Run tests from current file

    class Domain:
        nnode = 100
        ndime = 3
        ngroups = {'123':[1,2,3]}

    d = Domain()
    r = np.random.rand(2000, 2, 2)
    f = Field(r, 2, groups={'a': [1, 2, 3], 'b': [5, 4]})
#    print tools.get_prefixes(f, np.random.rand(3))