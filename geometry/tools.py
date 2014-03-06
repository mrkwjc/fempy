# -*- coding: utf-8 -*-
"""
Created on Fri Feb 21 18:08:22 2014

@author: mwojc
"""
import numpy as np


def coors3D(coors):
    if isinstance(coors, (int, float)):
        coors = [coors]
    coors = np.array(coors, dtype=float)
    shape = coors.shape
    if len(shape) == 1:
        s0 = shape[0]
        if s0 == 3:
            coors3D = coors.copy()
        elif s0 < 3:
            coors3D = np.zeros((3,))
            coors3D[:s0] = coors
        else:
            raise ValueError('Wrong coordinates shape %s' % coors.shape)
    elif len(shape) == 2:
        s0 = shape[0]
        s1 = shape[1]
        if s1 == 3:
            coors3D = coors.copy()
        elif s1 < 3:
            coors3D = np.zeros((s0, 3))
            coors3D[:, :s1] = coors
        else:
            raise ValueError('Wrong coordinates shape %s' % coors.shape)
    else:
        raise ValueError('Wrong coordinates shape %s' % coors.shape)
    return coors3D


def rank(coors, tol=1e-7):
    coors = coors3D(coors)
    center = coors.mean(axis=0)
    return np.linalg.matrix_rank(coors - center, tol=tol)


def coplanar(coors, tol=1e-7):
    if rank(coors, tol) == 2:
        return True
    return False


def colinear(coors, tol=1e-7):
    if rank(coors, tol) == 1:
        return True
    return False


def contains_points(polygon, points, tol=1e-7):
    ### polygon should be counterclockwise as matplotlib tests works better
    polygon = coors3D(polygon)
    points = coors3D(points)
    if coplanar(np.vstack((polygon, points))):
        from matplotlib.path import Path
        for plane in [(0, 1), (0, 2), (1, 2)]:
            poly = polygon[:, plane]
            pts = points[:, plane]
            if not colinear(poly, tol):
                p = Path(poly).contains_points(pts)
                return p
    raise ValueError('Polygon and points are not coplanar')


def multi_linspace(starts, stops, **kwargs):
    assert len(starts) == len(stops)  # starts and stops should be equal in len
    space = []
    for st, sp in zip(starts, stops):
        space += [np.linspace(st, sp, **kwargs)]
    return np.asarray(space).T


def signed_angle(v1, v2):
    dot = np.dot(v1, v2)  # (v1 * v2).sum()
    slen = np.linalg.norm(v1) * np.linalg.norm(v2)
    if slen == 0:
        raise ValueError("Zero length vector.")
    angle = np.arccos(round(dot/slen, 15))
    cross = np.cross(v1, v2)
    sign = np.sign(cross.sum())  # cross.sum(1): dot product with [1,1,1]
    if not sign:
        sign = np.sign(dot)
    return angle*sign


import pytest


class TestTools:
    def test_make3D(self):
        np.testing.assert_almost_equal(coors3D([1.]), [1, 0, 0])
        np.testing.assert_almost_equal(coors3D(1.), [1, 0, 0])
        np.testing.assert_almost_equal(coors3D([[1], [2.]]),
                                       [[1, 0, 0], [2, 0, 0]])
        with pytest.raises(ValueError):
            coors3D([1., 2, 3, 4])
            coors3D([[1., 2, 3, 4], [1., 2, 3, 4]])
            coors3D([[[1]]])

    def test_contains_points(self):
        polygon = [[0, 0, 0], [1, 1, 0], [0, 0, 1]]
        points1 = [[0.2, 0.2, 0.2], [0.3, 0.3, 0.3]]
        points2 = [[0.2, 0.2, -0.2], [0.3, 0.3, 0.3]]
        # points3 = [[0.5, 0.5, 0.5]]
        assert contains_points(polygon, points1).all()
        assert not contains_points(polygon, points2).all()
        assert contains_points(polygon, points2).any()
        
        # assert not contains_points(polygon, points3) # when on border 


if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file

