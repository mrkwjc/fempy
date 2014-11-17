# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 13:49:09 2014

@author: mwojc
"""
import numpy as np
import fields
import nfields


class gField(fields.Field):
    def __new__(cls, domain, data):
        ne = domain.nelem
        ng = domain.etype.ngauss
        nd = domain.ndime
        data = np.asarray(data)
        prefix = 2
        if not data.shape[:prefix] == (ne, ng):
            default = data
            data = np.empty((ne, ng) + data.shape, dtype=data.dtype)
            data[:] = default
        if cls is gField:
            # Field factory
            sshape = data.shape[prefix:]
            if sshape == ():
                cls = gScalar
            elif len(sshape) == 1 and sshape == (nd,):
                cls = gVector
            elif len(sshape) == 1 and sshape != (nd,):
                cls = gList
            elif len(sshape) == 2 and sshape == (nd,)*2:
                cls = gTensor
            elif len(sshape) == 2 and sshape != (nd,)*2:
                cls = gMatrix
            elif sshape == (nd,)*3:
                cls = gTensor3
            elif sshape == (nd,)*4:
                cls = gTensor4
            else:
                pass
            #
        f = fields.Field.__new__(cls, data, prefix=prefix)
        f.domain = domain
        return f

    def __array_finalize__(self, field):
        if field is None:
            return
        fields.Field.__array_finalize__(self, field)
        self.domain = getattr(field, 'domain', None)

    @property
    def groups(self):
        return self.domain.egroups

    @property
    def n(self):  # recovery from gauss to nodes
        nweights = self.domain.etype.nweights
        en = np.einsum('eg...,ng...->en...', self, nweights)
        nfield = nfields.nField(self.domain, np.zeros(self.sshape))
        np.add.at(nfield, self.domain.en, en)  # assemble
        nfield = fields.dot(nfield, 1./self.domain.ndeg)
        return nfield

    def factory(self, data):
        return gField(self.domain, data)


class gScalar(gField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        ng = domain.etype.ngauss
        if data is None:
            data = np.zeros((ne, ng))
        data = np.asarray(data)
        assert data.shape == (ne, ng) or data.shape == ()
        return gField.__new__(cls, domain, data)


class gVector(gField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        ng = domain.etype.ngauss
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, ng, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, nd)
        assert data.shape == (ne, ng, nd) or data.shape == (nd,)
        return gField.__new__(cls, domain, data)


class gList(gField):
    def __new__(cls, domain, data=None):
        if data is None:
            return gVector.__new__(cls, domain, data)
        ne = domain.nelem
        ng = domain.etype.ngauss
        if isinstance(data, int):
            data = np.zeros((ne, ng, data))
        else:
            data = np.asarray(data)
            assert len(data.shape) in (1, 3)
            if len(data.shape) == 3:
                assert data.shape[:2] == (ne, ng)
        return gField.__new__(cls, domain, data)


class gTensor(gField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        ng = domain.etype.ngauss
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, ng, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd))
        assert data.shape == (ne, ng, nd, nd) or data.shape == (nd,)*2
        return gField.__new__(cls, domain, data)


class gMatrix(gField):
    def __new__(cls, domain, data=None):
        if data is None:
            return gTensor.__new__(cls, domain, data)
        ne = domain.nelem
        ng = domain.etype.ngauss
        if isinstance(data, int):
            data = np.zeros((ne, ng, data, data))
        else:
            data = np.asarray(data)
            assert len(data.shape) in (1, 2, 4)
            if len(data.shape) == 1:
                assert data.dtype == int and data.shape[0] == 2
                data = np.zeros(tuple(data))
            if len(data.shape) == 4:
                assert data.shape[:2] == (ne, ng)
        return gField.__new__(cls, domain, data)


class gTensor3(gField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        ng = domain.etype.ngauss
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, ng, nd, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd, nd))
        assert data.shape == (ne, ng, nd, nd, nd) or data.shape == (nd,)*3
        return gField.__new__(cls, domain, data)


class gTensor4(gField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        ng = domain.etype.ngauss
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, ng, nd, nd, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd, nd, nd))
        assert data.shape == (ne, ng, nd, nd, nd, nd) or data.shape == (nd,)*4
        return gField.__new__(cls, domain, data)

###############################################################


###############################################################
import pytest


class Test_gField_Basic:
    class MockDomain:
        nelem = 100

        class Etype:
            ngauss = 3

        etype = Etype()
        ndime = 3
        egroups = {'123': [1, 2, 3], 'test': [23, 42, 2, 52]}
    domain = MockDomain()

    def test_getitem(self):
        d = self.domain
        f = gTensor(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert d.egroups == f.groups
        d.egroups['test2'] = slice(10, 20, 2)
        assert f.groups['test2'] == slice(10, 20, 2)
        f.groups['test3'] = slice(40, 60)
        assert d.egroups['test3'] == slice(40, 60)
        f['test2']

        with pytest.raises(AttributeError):
            f.groups = {}
        eg = d.egroups.copy()
        d.egroups = {}
        assert f.groups == {}
        d.egroups = eg

    def test_setitem(self):
        d = self.domain
        f = gTensor(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        f['123'] = 5.
        assert np.allclose(f['123', 0, 0], [[5., 5., 5.]]*3)

    def test_scalar_field_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        f = gScalar(d)
        assert type(f) == gScalar
        assert f.shape == (ne, ng)
        assert np.allclose(f, 0.)
        assert f.domain is d
        f = gScalar(d, 1.)
        assert type(f) == gScalar
        assert f.shape == (ne, ng)
        assert np.allclose(f, 1.)
        f = gScalar(d, f)
        assert type(f) == gScalar
        with pytest.raises(AssertionError):
            f = gScalar(d, [2.])
        with pytest.raises(AssertionError):
            f = gScalar(d, [[2.], [1]])
        f = gScalar(d, 'test')
        assert f.dtype == 'S4'

    def test_vector_field_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nd = d.ndime

        f = gVector(d)
        assert type(f) == gVector
        assert f.shape == (ne, ng, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gVector(d, 1.)
        assert f.shape == (ne, ng, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        f = gVector(d, [1., 1., 0.])
        assert f.shape == (ne, ng, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = gVector(d, f)
        assert f.shape == (ne, ng, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = gVector(d, [2., 2.])
        with pytest.raises(AssertionError):
            f = gVector(d, [[2.], [1]])
        f = gVector(d, 'test')
        assert f.dtype == 'S4'

    def test_tensor_field_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nd = d.ndime

        f = gTensor(d)
        assert type(f) == gTensor
        assert f.shape == (ne, ng, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gTensor(d, 1.)
        assert f.shape == (ne, ng, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        f = gTensor(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert f.shape == (ne, ng, nd, nd)
        assert np.allclose(f[..., -1, 0], 2.)
        assert f.domain is d

        f = gTensor(d, f)
        assert f.shape == (ne, ng, nd, nd)
        assert np.allclose(f[..., 0, 0], 1.)
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = gTensor(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = gTensor(d, [[2., 1]])
        f = gTensor(d, 3)
        assert f.dtype == int

    def test_tensor3_field_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nd = d.ndime

        f = gTensor3(d)
        assert type(f) == gTensor3
        assert f.shape == (ne, ng, nd, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gTensor3(d, 1.)
        assert f.shape == (ne, ng, nd, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        r = np.random.rand(3, 3, 3)
        f = gTensor3(d, r)
        assert f.shape == (ne, ng, nd, nd, nd)
        assert np.allclose(f[..., 1, 1, 1], r[1, 1, 1])
        assert f.domain is d

        f = gTensor3(d, f)
        assert f.shape == (ne, ng, nd, nd, nd)
        assert np.allclose(f[..., 0, 0, 0], r[0, 0, 0])
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = gTensor3(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = gTensor3(d, [[2., 1]])
        f = gTensor3(d, 3)
        assert f.dtype == int

    def test_tensor4_field_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nd = d.ndime

        f = gTensor4(d)
        assert type(f) == gTensor4
        assert f.shape == (ne, ng, nd, nd, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gTensor4(d, 1.)
        assert f.shape == (ne, ng, nd, nd, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        r = np.random.rand(3, 3, 3, 3)
        f = gTensor4(d, r)
        assert f.shape == (ne, ng, nd, nd, nd, nd)
        assert np.allclose(f[..., 1, 1, 1, 1], r[1, 1, 1, 1])
        assert f.domain is d

        f = gTensor4(d, f)
        assert f.shape == (ne, ng, nd, nd, nd, nd)
        assert np.allclose(f[..., 0, 0, 0, 0], r[0, 0, 0, 0])
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = gTensor4(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = gTensor4(d, [[2., 1]])
        f = gTensor4(d, 3)
        assert f.dtype == int

    def test_list_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nd = d.ndime

        f = gList(d)
        assert type(f) == gList
        assert f.shape == (ne, ng, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gList(d, [1., 1., 0.])
        assert type(f) == gList
        assert f.shape == (ne, ng, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = gList(d, gVector(d, [1., 1., 0.]))
        assert type(f) == gList
        assert f.shape == (ne, ng, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = gList(d, 5)
        assert type(f) == gList
        assert f.shape == (ne, ng, 5)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gList(d, [3, 2])
        assert type(f) == gList
        assert f.shape == (ne, ng, 2)
        assert np.allclose(f[..., 0], 3)
        assert f.domain is d
        assert f.dtype == int

        with pytest.raises(AssertionError):
            f = gList(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = gList(d, [[2., 1]])
        with pytest.raises(AssertionError):
            f = gList(d, 1.)

    def test_matrix_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nd = d.ndime

        f = gMatrix(d)
        assert type(f) == gMatrix
        assert f.shape == (ne, ng, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gMatrix(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert type(f) == gMatrix
        assert f.shape == (ne, ng, nd, nd)
        assert np.allclose(f[..., -1, 0], 2.)
        assert f.domain is d

        f = gMatrix(d, gTensor(d))
        assert type(f) == gMatrix
        assert f.shape == (ne, ng, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gMatrix(d, (5, 2))
        assert type(f) == gMatrix
        assert f.shape == (ne, ng, 5, 2)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = gMatrix(d, [[3, 2], [2, 1]])
        assert type(f) == gMatrix
        assert f.shape == (ne, ng, 2, 2)
        assert np.allclose(f[..., 0, 0], 3)
        assert f.domain is d
        assert f.dtype == int

        with pytest.raises(AssertionError):
            f = gMatrix(d, [2., 1])
        with pytest.raises(AssertionError):
            f = gMatrix(d, [[[2., 1]]])
        with pytest.raises(AssertionError):
            f = gMatrix(d, 1.)

    def test_gfield_creation(self):
        d = self.domain
        ne = d.nelem
        ng = d.etype.ngauss
        nd = d.ndime

        with pytest.raises(TypeError):
            f = gField(d)

        f = gField(d, 2.)
        assert type(f) == gScalar

        f = gField(d, [1, 2, 3])
        assert type(f) == gVector
        assert f.dtype == int

        f = gField(d, [1, 2, 3, 4.])
        assert type(f) == gList

        f = gField(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert type(f) == gTensor

        f = gField(d, [[1., 1., 0.], [1., 1., 0.]])
        assert type(f) == gMatrix

        r = np.random.rand(3, 3, 3)
        f = gField(d, r)
        assert type(f) == gTensor3

        r = np.random.rand(3, 3, 3, 3)
        f = gField(d, r)
        assert type(f) == gTensor4

        r = np.random.rand(3, 2, 3, 4)
        f = gField(d, r)
        assert type(f) == gField

        r = np.random.rand(ne, ng, nd, nd)
        f = gField(d, r)
        assert type(f) == gTensor

    def test_tensordot_dot(self):
        d = self.domain
        t4 = gTensor4(d, 1.)
        t2 = gTensor(d, 3.)
        v = gVector(d, 4.)

        assert type(fields.tensordot(t4, t2)) == gTensor
        assert type(fields.tensordot(t2, t2)) == gScalar
        assert type(fields.dot(t2, v)) == gVector
        assert type(fields.dot(v, v)) == gScalar
        assert type(fields.dot(t2, t2)) == gTensor


class Test_gField_Domain:
    coors = np.loadtxt('../tests/data/paraboloid6n.coors')
    conec = np.loadtxt('../tests/data/paraboloid6n.conec', dtype=int)
    from fempy.domain import Surface3D
    domain = Surface3D(coors, conec, 'tria6')

    def get_fields(self):
        d = self.domain
        s = gScalar(d)
        v = gVector(d)
        l = gList(d, [1, 2, 3, 4, 5])
        t = gTensor(d)
        m = gMatrix(d, (2, 3))
        t3 = gTensor3(d)
        t4 = gTensor4(d, 1.)
        return s, v, l, t, m, t3, t4

    def get_dims(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime
        ng = d.etype.ngauss
        ne = d.nelem
        return nn, nd, ne, ng

    def test_n(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4 = self.get_fields()

        assert type(s.n) == nfields.nScalar
        assert type(l.n) == nfields.nList
        assert np.allclose(l.n[0], [1, 2, 3, 4, 5.])


if __name__ == '__main__':
    pytest.main(str(__file__) + ' -v')  # Run tests from current file

    coors = np.loadtxt('../tests/data/paraboloid6n.coors')
    conec = np.loadtxt('../tests/data/paraboloid6n.conec', dtype=int)
    from fempy.domain import Surface3D
    d = Surface3D(coors, conec, 'tria6')

    r = np.random.rand(2000, 3, 3)
    fg = gVector(d, 2.)
