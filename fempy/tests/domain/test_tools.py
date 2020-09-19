# -*- coding: utf-8 -*-
from fempy.backends import  np
from fempy.domain.tools import *
import pytest


class TestCacheTools(object):
    def test_hierarchical_field(self):
        from fempy.domain.domain import Surface
        from fempy.tests.common import Simple2D
        from fempy.fields.gfields import gScalar
        from fempy.fields.nfields import nScalar

        class SurfaceH(Surface):
            a = FieldFactory(gScalar, 'a', 1.)
            u = FieldFactory(nScalar, 'u', 1.)

            @hierarchical_field
            def u1(self):
                return nScalar(self, 1.)

            @hierarchical_field
            def a1(self):
                return gScalar(self, 1.)

            @hierarchical_field
            def a2(self):
                return np.asarray(gScalar(self, 1.))  # ndarray

            @root_property
            def b(self):
                if not hasattr(self, '_b'):
                    self._b = 3
                return self._b

            @b.setter
            def b(self, value):
                self._b = value

            @b.deleter
            def b(self):
                del self._b


        s = Simple2D()
        d = SurfaceH(s.coors, s.conec2D)
        d.egroups.update_g(s.egroups2D)
        d.ngroups.update_g(s.ngroups)

        # FieldFactory
        # a
        assert np.allclose(d.a, 1.)
        d.a = 3
        assert np.allclose(d.a, 3.)
        q4 = d['q4']
        q4.a = [[5], [6]]
        assert np.allclose(q4.a, [[5], [6]])
        assert np.allclose(d.a['q4'], [[5], [6]])
        assert np.allclose(d.a['~q4'], 3.)
        # u
        assert np.allclose(d.u, 1.)
        d.u = 3
        assert np.allclose(d.u, 3.)
        q4 = d['q4']
        q4.u = [5, 6, 7, 8]
        assert np.allclose(q4.u, [5, 6, 7, 8])
        assert np.allclose(d.u['q4'], [5, 6, 7, 8])
        assert np.allclose(d.u['~q4'], 3.)

        # hierarchical_field
        # a1
        assert np.allclose(d.a1, 1.)
        d.a1 = 3
        assert np.allclose(d.a1, 3.)
        q4 = d['q4']
        q4.a1 = [[5], [6]]
        assert np.allclose(q4.a1, [[5], [6]])
        assert np.allclose(d.a1['q4'], [[5], [6]])
        assert np.allclose(d.a1['~q4'], 3.)
        # u1
        assert np.allclose(d.u1, 1.)
        d.u1 = 3
        assert np.allclose(d.u1, 3.)
        q4 = d['q4']
        q4.u1 = [5, 6, 7, 8]
        assert np.allclose(q4.u1, [5, 6, 7, 8])
        assert np.allclose(d.u1['q4'], [5, 6, 7, 8])
        assert np.allclose(d.u1['~q4'], 3.)

        # hierarchical field - regular ndarray
        # a2
        assert np.allclose(d.a2, 1.)
        d.a2 = 3
        assert np.allclose(d.a2, 3.)
        q4 = d['q4']
        q4.a2 = [[5], [6]]
        assert np.allclose(q4.a2, [[5], [6]])
        assert np.allclose(d.a2[d.egroups['q4']], [[5], [6]])
        assert np.allclose(d.a2[d.egroups['~q4']], 3.)

        # delete
        del d.a2
        assert np.allclose(d.a2, 1.)

        # setting to None
        d.a1 = None
        assert d.a1 is None
        d.a1 = 7.
        assert np.allclose(d.a1, 7.)

        # hierarchical value
        assert np.allclose(d.b, 3.)
        d.b = 2.
        assert np.allclose(d.b, 2.)
        q4 = d['q4']
        assert np.allclose(d.b, 2.)
        q4.b = 4.
        assert np.allclose(q4.b, 4.)
        assert np.allclose(d.b, 4.)
        with pytest.raises(AttributeError):
            q4._b
        del q4.b
        assert np.allclose(d.b, 3.)


class TestIndexingTools(object):
    def test_unique_rows_lex(self):
        a = np.arange(12).reshape(4, 3)
        b = np.arange(12)[::-1].reshape(4, 3)
        c = np.concatenate((a, b))
        idx, msk = unique_rows_lex(c, sort=True, strict=False)
        assert np.allclose(idx, [0, 7, 1, 6, 2, 5, 3, 4])
        assert np.allclose(msk, [1, 0, 1, 0, 1, 0, 1, 0])
        # float
        c = c.astype(np.float)
        idx, msk = unique_rows_lex(c, sort=True, strict=False)
        assert np.allclose(idx, [0, 7, 1, 6, 2, 5, 3, 4])
        assert np.allclose(msk, [1, 0, 1, 0, 1, 0, 1, 0]) 
        c[:4] += 1e-9
        idx, msk = unique_rows_lex(c, sort=True, strict=False)
        # assert np.allclose(idx, [0, 7, 1, 6, 2, 5, 3, 4])
        assert np.allclose(msk, [1, 0, 1, 0, 1, 0, 1, 0])

    def test_unique_rows(self):
        a = np.arange(12).reshape(4, 3)
        b = np.arange(12)[::-1].reshape(4, 3)
        c = np.concatenate((a, b))
        c2 = np.concatenate((b, a))
        assert np.allclose(unique_rows(c), True)
        assert np.allclose(unique_rows(c, strict=False), True)
        assert np.allclose(unique_rows(c, sort=True), False)
        assert np.allclose(unique_rows(c, sort=True, strict=False),
                           [True]*4 + [False]*4)
        assert np.allclose(unique_rows(c2, sort=True, strict=False),
                           [True]*4 + [False]*4)
        assert len(unique_rows(np.array([], dtype=np.int))) == 0

    def test_duplicate_rows(self):
        a = np.arange(12).reshape(4, 3)
        b = np.arange(12)[::-1].reshape(4, 3)
        c = np.concatenate((a, b))
        assert np.allclose(np.sort(duplicate_rows(c)),
                           [1, 2, 3, 4, 5, 6, 7, 8])
        assert np.allclose(duplicate_rows(c, sort=True),
                           [1, 2, 3, 4, 4, 3, 2, 1])
        assert len(duplicate_rows(np.array([], dtype=np.int))) == 0

    def test_in2d(self):
        a = np.arange(12).reshape(4, 3)
        b = np.arange(12)[::-1].reshape(4, 3)
        c = np.concatenate((a, b))
        np.allclose(in2d(c, a[:2]), [True]*2 + [False]*6)
        np.allclose(in2d(c, a[:2], sort=True),
                    [True]*2 + [False]*4 + [True]*2)

    def test_sum_rows(self):
        # integer arr
        arr = np.array([1, 2, 3, 4, 5, 6, 7, 8], dtype=np.uint)  # CC uint
        mask = np.array([True, False, False, True, True,
                         False, True, False])
        res = np.array([1+2+3, 4, 5+6, 7+8])
        assert np.allclose(res, uneven_sum(arr, mask))
        # with keepshape
        res = np.array([6, 6, 6, 4, 11, 11, 15, 15])
        assert np.allclose(res, uneven_sum(arr, mask, keepshape=True))

        # boolean arr  #CC not working in cupy with booleans
        # arr = np.array([True, False, True, False, False, True, False, True])
        # mask = np.array([True, False, False, True, True, False, True, False])
        # res = np.array([True, False, True, True])
        # assert np.allclose(res, uneven_sum(arr, mask))
        # res2 = np.add.reduceat(arr, np.nonzero(mask)[0])
        # assert np.allclose(res2 > 0, uneven_sum(arr, mask))
        # # with keepshape
        # res = np.array([True, True, True, False, True, True, True, True])
        # assert np.allclose(res, uneven_sum(arr, mask, keepshape=True))

    def test_agree_rows(self):
        a = np.arange(12).reshape(4, 3)
        b = np.arange(12)[::-1].reshape(4, 3)
        aidx, bidx = agree_rows(a, a[::-1])
        assert np.allclose(a[aidx], a[::-1][bidx])
        with pytest.raises(ValueError):
            aidx, bidx = agree_rows(a, b)
        # sorted
        a2 = a.copy()
        a2[:, [1, 2]] = a[:, [2, 1]]
        aidx, bidx = agree_rows(a, a2, sort=True)        
        # float
        a = np.arange(12).reshape(4, 3).astype(float)
        aidx, bidx = agree_rows(a, a[::-1] + 1e-9)
        assert np.allclose(a[aidx], a[::-1][bidx])
        with pytest.raises(ValueError):
            agree_rows(a, a+1e-7)

#    def test_create_faces(self):
#        from fempy.domain.index import create_faces
#        from fempy.tests.common import SquareWithCircle
#        d = SquareWithCircle()
#        f = create_faces(d)
#        f['BOUNDARY']


if __name__ == '__main__':
    # Run tests from current file
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
