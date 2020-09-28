#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Imports numpy/cupy namespace


Known cupy bugs:
    1. np.unique fails on 0-length array
    2. a.__setitem__ fails when value is an object with
       __cuda_array_interface__
"""

import numpy
from numpy import *
from numpy import abs, min, max, all, any
from builtins import int, float, bool
from numpy import lib
from numpy import testing
cupy = None


def asnumpy(a):
    return asanyarray(a)

def addat(a, indices, b=None):
    return add.at(a, indices, b)


try:
    import cupy
    import cupyx
    cupy.empty((1,))  # Test if cupy works
    from cupy import ndarray
    from cupy import (empty, empty_like, eye, identity, ones,
                      ones_like, zeros, zeros_like, full, full_like)
    from cupy import (array, asarray, asanyarray, ascontiguousarray,
                      copy, fromfile, asnumpy)
    from cupy import (arange, linspace, logspace, meshgrid, mgrid,
                      ogrid, ix_)
    from cupy import (diag, diagflat, tri, tril, triu)
    from cupy import random
    from cupy import lib
    from cupy import testing
    testing.assert_almost_equal = testing.assert_array_almost_equal
    
    # Wrap asnumpy for field handling
    _asnumpy0 = asnumpy
    def asnumpy(a):
        return _asnumpy0(a.field if hasattr(a, 'field') else a)
    cupy.asnumpy = asnumpy

    # Functions not supported by cupy
    def loadtxt(*args, **kwargs):
        npa = numpy.loadtxt(*args, **kwargs)
        return asarray(npa)

    def savetxt(fname, a, **kwargs):
        numpy.savetxt(fname, asnumpy(a), **kwargs)

    def addat(a, indices, b=None):
        # return cupyx.scatter_add(a, indices, b)
        # TODO: use here general wrapping as in __array_function__
        wrap = None
        if hasattr(a, 'field'):
            a = a.field
        if hasattr(indices, 'field'):
            indices = indices.field
        if hasattr(b, 'field'):
            b = b.field
        cupyx.scatter_add(a, indices, b)
        # return res  # cupyx.scatter_add(a, indices, b)

    # Cupy has very poor implementation of in1d so we need to replace it
    # with numpy-like implementation
    def in1d(ar1, ar2, assume_unique=False, invert=False):
        ar1 = asarray(ar1).ravel()
        ar2 = asarray(ar2).ravel()
        
        # Use cupy.in1d if we fit easily in memory
        if len(ar1)*len(ar2) < 0.1*ar1.device.mem_info[0]:
           return cupy.in1d(ar1, ar2, assume_unique, invert)

        # Otherwise use sorting
        if not assume_unique:
            ar1, rev_idx = unique(ar1, return_inverse=True)
            ar2 = unique(ar2)

        ar = concatenate((ar1, ar2))
        order = ar.argsort()  # cupy always gives stable sort
        sar = ar[order]
        if invert:
            bool_ar = (sar[1:] != sar[:-1])
        else:
            bool_ar = (sar[1:] == sar[:-1])
        flag = concatenate((bool_ar, asarray([invert])))
        ret = empty(ar.shape, dtype=bool)
        ret[order] = flag

        if assume_unique:
            return ret[:len(ar1)]
        else:
            return ret[rev_idx]

    def intersect1d(a, b, assume_unique=False):
        a = a[in1d(a, b, assume_unique=assume_unique).reshape(a.shape)]
        if len(a):  # bug in cupy, unique not accepting empty array
            a = unique(a)
        return a

    # Cupy <8.0.0 has very poor cupy.linalg.det implementation, we use numpy
    # _det_numpy = linalg.det
    # def _det(a):
    #     f = a.field if hasattr(a, "field") else a
    #     return (a.factory(asarray(_det_numpy(asnumpy(f))))
    #             if hasattr(a, "factory") else f)
    # linalg.det = _det

except Exception as e:
    cupy = None
    import traceback
    msg = traceback.format_exception_only(type(e), e)[0]
    print('Cupy not imported!')
    print(msg)
