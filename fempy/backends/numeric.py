#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Imports numpy/cupy namespace


Known cupy bugs:
    1. np.unique fails on 0-length array
    2. a.__setitem__ fails when value is an object with
       __cuda_array_interface__
"""

import os
import numpy
from numpy import *
from numpy import abs, min, max, all, any
from builtins import int, float, bool
from numpy import lib
from numpy import testing

# Check FEMPY_BACKEND environment variable
backend = 'cupy'
# backend = os.environ.get('FEMPY_BACKEND', 'numpy')


if backend in ['cupy', 'Cupy', 'CUPY']:
    try:
        import cupy
        import cupyx
        # import cupyx.scipy.sparse.linalg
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
        def in1d(ar1, ar2, assume_unique=False, invert=False):
            ar1 = asarray(ar1).ravel()
            ar2 = asarray(ar2).ravel()

            if ar1.size == 0 or ar2.size == 0:
                if invert:
                    return cupy.ones(ar1.shape, dtype=cupy.bool_)
                else:
                    return cupy.zeros(ar1.shape, dtype=cupy.bool_)
            # Use brilliant searchsorted trick
            ar2 = cupy.sort(ar2)
            v1 = cupy.searchsorted(ar2, ar1, 'left')
            v2 = cupy.searchsorted(ar2, ar1, 'right')
            return v1 == v2 if invert else v1 != v2

        # Cupy has no intersect1d
        def intersect1d(a, b, assume_unique=False):
            a = a[in1d(a, b, assume_unique=assume_unique).reshape(a.shape)]
            if len(a):  # bug in cupy, unique not accepting empty array
                a = unique(a)
            return a

        # Cupy has no interp - numpy fallback
        def interp(x, xp, fp, left=None, right=None, period=None):
            x1 = _asnumpy0(x)
            xp1 = _asnumpy0(xp)
            fp1 = _asnumpy0(fp)
            f = numpy.interp(x1, xp1, fp1, left, right, period)
            f = asarray(f)
            if hasattr(x, 'factory'):
                f = x.factory(f)
            return f

    except Exception as e:
        import warnings
        warnings.warn("Cupy is not working because of the error: %s: %s. "
                      "Falling back to numpy." % (type(e).__name__, e.args[0]))
        backend = 'numpy'
        # import traceback
        # msg = traceback.format_exception_only(type(e), e)[0]
        # print('Cupy not imported!')
        # print(msg)


if backend in ['numpy', 'Numpy', 'NUMPY']:
    cupy = None
    cupyx = None

    def asnumpy(a):
        return asanyarray(a)

    def addat(a, indices, b=None):
        return add.at(a, indices, b)
