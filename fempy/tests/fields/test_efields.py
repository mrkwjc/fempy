# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 11:25:01 2014

@author: mwojc
"""
from fempy.backends import np
from fempy.fields.efields import eField, eScalar, eVector, eList
from fempy.fields.efields import eTensor, eMatrix, eTensor3, eTensor4
from fempy.fields.algebra import dot, tensordot
from fempy.tests import testdata, common
import pytest


class Test_eField(common.Simple3D):
    @property
    def domain(self):
        return self.domain3D

    def test_getitem(self):
        d = self.domain
        f = eTensor(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        for k, v in d.egroups.items():
            assert (v == f.groups[k]).all()
        d.egroups['test2'] = slice(1, 6, 2)
        assert (f['test2'] == f[1:6:2]).all()

        with pytest.raises(AttributeError):
            f.groups = {}
        eg = d.egroups
        d.egroups = {}
        assert f.groups == {}
        d.egroups = eg

    def test_setitem(self):
        d = self.domain
        f = eTensor(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        f['bottome'] = 5.
        assert np.allclose(f['bottome', 0], [[5., 5., 5.]]*4)

    def test_scalar_field_creation(self):
        d = self.domain
        ne = d.nelem
        f = eScalar(d)
        assert type(f) == eScalar
        assert f.shape == (ne,)
        assert np.allclose(f, 0.)
        assert f.domain is d
        f = eScalar(d, 1.)
        assert type(f) == eScalar
        assert f.shape == (ne,)
        assert np.allclose(f, 1.)
        f = eScalar(d, f)
        assert type(f) == eScalar
        with pytest.raises(AssertionError):
            f = eScalar(d, [2.])
        with pytest.raises(AssertionError):
            f = eScalar(d, [[2.], [1]])
        # f = eScalar(d, 'test')  # CC not supported by cupy
        # assert f.dtype in ('S4', '<U4')

    def test_vector_field_creation(self):
        d = self.domain
        ne = d.nelem
        nd = d.ndime

        f = eVector(d)
        assert type(f) == eVector
        assert f.shape == (ne, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = eVector(d, 1.)
        assert f.shape == (ne, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        f = eVector(d, [1., 1., 0.])
        assert f.shape == (ne, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = eVector(d, f)
        assert f.shape == (ne, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = eVector(d, [2., 2.])
        with pytest.raises(AssertionError):
            f = eVector(d, [[2.], [1]])
        # f = eVector(d, 'test')  # CC not supported by cupy
        # assert f.dtype in ('S4', '<U4')

    def test_tensor_field_creation(self):
        d = self.domain
        ne = d.nelem
        nd = d.ndime

        f = eTensor(d)
        assert type(f) == eTensor
        assert f.shape == (ne, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = eTensor(d, 1.)
        assert f.shape == (ne, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        f = eTensor(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert f.shape == (ne, nd, nd)
        assert np.allclose(f[..., -1, 0], 2.)
        assert f.domain is d

        f = eTensor(d, f)
        assert f.shape == (ne, nd, nd)
        assert np.allclose(f[..., 0, 0], 1.)
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = eTensor(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = eTensor(d, [[2., 1]])
        f = eTensor(d, 3)
        assert f.dtype == int

    def test_tensor3_field_creation(self):
        d = self.domain
        ne = d.nelem
        nd = d.ndime

        f = eTensor3(d)
        assert type(f) == eTensor3
        assert f.shape == (ne, nd, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = eTensor3(d, 1.)
        assert f.shape == (ne, nd, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        r = np.random.rand(3, 3, 3)
        f = eTensor3(d, r)
        assert f.shape == (ne, nd, nd, nd)
        assert np.allclose(f[..., 1, 1, 1], r[1, 1, 1])
        assert f.domain is d

        f = eTensor3(d, f)
        assert f.shape == (ne, nd, nd, nd)
        assert np.allclose(f[..., 0, 0, 0], r[0, 0, 0])
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = eTensor3(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = eTensor3(d, [[2., 1]])
        f = eTensor3(d, 3)
        assert f.dtype == int

    def test_tensor4_field_creation(self):
        d = self.domain
        ne = d.nelem
        nd = d.ndime

        f = eTensor4(d)
        assert type(f) == eTensor4
        assert f.shape == (ne, nd, nd, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = eTensor4(d, 1.)
        assert f.shape == (ne, nd, nd, nd, nd)
        assert np.allclose(f, 1.)
        assert f.domain is d

        r = np.random.rand(3, 3, 3, 3)
        f = eTensor4(d, r)
        assert f.shape == (ne, nd, nd, nd, nd)
        assert np.allclose(f[..., 1, 1, 1, 1], r[1, 1, 1, 1])
        assert f.domain is d

        f = eTensor4(d, f)
        assert f.shape == (ne, nd, nd, nd, nd)
        assert np.allclose(f[..., 0, 0, 0, 0], r[0, 0, 0, 0])
        assert f.domain is d

        with pytest.raises(AssertionError):
            f = eTensor4(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = eTensor4(d, [[2., 1]])
        f = eTensor4(d, 3)
        assert f.dtype == int

    def test_list_creation(self):
        d = self.domain
        ne = d.nelem
        nd = d.ndime

        f = eList(d, [1., 1., 0.])
        assert type(f) == eVector
        assert f.shape == (ne, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = eList(d, eVector(d, [1., 1., 0.]))
        assert type(f) == eVector
        assert f.shape == (ne, nd)
        assert np.allclose(f[..., -1], 0.)
        assert f.domain is d

        f = eList(d, 5)
        assert type(f) == eList
        assert f.shape == (ne, 5)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = eList(d, [3, 2])
        assert type(f) == eList
        assert f.shape == (ne, 2)
        assert np.allclose(f[..., 0], 3)
        assert f.domain is d
        assert f.dtype == int

        with pytest.raises(AssertionError):
            f = eList(d, [[2., 2.], [1., 1.]])
        with pytest.raises(AssertionError):
            f = eList(d, [[2., 1]])
        with pytest.raises(AssertionError):
            f = eList(d, 1.)

    def test_matrix_creation(self):
        d = self.domain
        ne = d.nelem
        nd = d.ndime

        f = eMatrix(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert type(f) == eTensor
        assert f.shape == (ne, nd, nd)
        assert np.allclose(f[..., -1, 0], 2.)
        assert f.domain is d

        f = eMatrix(d, eTensor(d))
        assert type(f) == eTensor
        assert f.shape == (ne, nd, nd)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = eMatrix(d, (5, 2))
        assert type(f) == eMatrix
        assert f.shape == (ne, 5, 2)
        assert np.allclose(f, 0.)
        assert f.domain is d

        f = eMatrix(d, [[3, 2], [2, 1]])
        assert type(f) == eMatrix
        assert f.shape == (ne, 2, 2)
        assert np.allclose(f[..., 0, 0], 3)
        assert f.domain is d
        assert f.dtype == int

        with pytest.raises(AssertionError):
            f = eMatrix(d, [2., 1])
        with pytest.raises(AssertionError):
            f = eMatrix(d, [[[2., 1]]])
        with pytest.raises(AssertionError):
            f = eMatrix(d, 1.)

    def test_efield_creation(self):
        d = self.domain
        ne = d.nelem
        nd = d.ndime

        with pytest.raises(TypeError):
            f = eField(d)

        f = eField(d, 2.)
        assert type(f) == eScalar

        f = eField(d, [1, 2, 3])
        assert type(f) == eVector
        assert f.dtype == int

        f = eField(d, [1, 2, 3, 4.])
        assert type(f) == eList

        f = eField(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        assert type(f) == eTensor

        f = eField(d, [[1., 1., 0.], [1., 1., 0.]])
        assert type(f) == eMatrix

        r = np.random.rand(3, 3, 3)
        f = eField(d, r)
        assert type(f) == eTensor3

        r = np.random.rand(3, 3, 3, 3)
        f = eField(d, r)
        assert type(f) == eTensor4

        r = np.random.rand(3, 2, 3, 4)
        f = eField(d, r)
        assert type(f) == eField

        r = np.random.rand(ne, nd, nd)
        f = eField(d, r)
        assert type(f) == eTensor

    def test_nfield_creation(self):
        coors = np.loadtxt(testdata + 'paraboloid6n.coors')
        conec = np.loadtxt(testdata + 'paraboloid6n.conec', dtype=int)
        from fempy.domain.domain import Surface3D
        d = Surface3D(coors, conec, 'tria6')
        ne = d.nelem
        nd = d.ndime

        from fempy.fields.nfields import nVector
        v = nVector(d)
        f = eField(d, v)

        assert type(f) == eVector
        assert f.shape == (ne, nd)

    def test_initialize_with_nfield(self):
        from fempy.fields.nfields import nVector
        d = self.domain
        fn = nVector(d, 2.)
        fe = eField(d, fn)
        assert np.allclose(fe, 2.)
        assert fe.__class__ is eVector

    def test_initialize_with_gfield(self):
        from fempy.fields.gfields import gVector
        d = self.domain
        fg = gVector(d, 2.)
        fe = eField(d, fg)
        assert np.allclose(fe, 2.)
        assert fe.__class__ is eVector

    def test_tensordot_dot(self):
        d = self.domain
        t4 = eTensor4(d, 1.)
        t2 = eTensor(d, 3.)
        v = eVector(d, 4.)

        assert type(tensordot(t4, t2)) == eTensor
        assert type(tensordot(t2, t2)) == eScalar
        assert type(dot(t2, v)) == eVector
        assert type(dot(v, v)) == eScalar
        assert type(dot(t2, t2)) == eTensor

    def test_average(self):
        d = self.domain
        f = eField(d, [2, 3, 4.])  # scalar
        assert np.allclose(f.average, [2, 3, 4])
        f[0] = 0
        assert not np.allclose(f.average, [2, 3, 4])
        f = eField(d, [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])  # tensor
        assert np.allclose(f.average,
                           [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])
        f[0] = 0
        assert not np.allclose(f.average,
                               [[1., 1., 0.], [1., 1., 0.], [2., 2., 1.]])


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
