# -*- coding: utf-8 -*-
import pytest
from fempy.domain.tools import *
import fempy.testing as testing


class TestTools(object):
    def test_sum_rows(self):
        # integer arr
        arr = np.array([1, 2, 3, 4, 5, 6, 7, 8])
        mask = np.array([True, False, False, True, True,
                         False, True, False])
        res = np.array([1+2+3, 4, 5+6, 7+8])
        assert np.allclose(res, sum_rows(arr, mask))
        # with keepshape
        res = np.array([6, 6, 6, 4, 11, 11, 15, 15])
        assert np.allclose(res, sum_rows(arr, mask, keepshape=True))

        # boolean arr
        arr = np.array([True, False, True, False, False, True, False, True])
        mask = np.array([True, False, False, True, True, False, True, False])
        res = np.array([True, False, True, True])
        assert np.allclose(res, sum_rows(arr, mask))
        # with keepshape
        res = np.array([True, True, True, False, True, True, True, True])
        assert np.allclose(res, sum_rows(arr, mask, keepshape=True))

    def test_create_faces(self):
        d = testing.common.SquareWithCircle()
        f = create_faces(d)


if __name__ == '__main__':
    pytest.main([str(__file__), '-v'])  # Run tests from current file
