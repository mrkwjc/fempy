#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Imports numpy/cupy namespace


Known cupy bugs (corrected in newer versions):
    1. np.unique fails on 0-length array
    2. a.__setitem__ fails when value is an object with
       __cuda_array_interface__
"""

import os
import numpy
from numpy import *
from numpy import abs, min, max, all, any
from numpy import lib
from numpy import testing

# Check FEMPY_BACKEND environment variable
# backend = os.environ.get('FEMPY_BACKEND', 'numpy')
backend = 'cupy'


if backend in ['cupy', 'Cupy', 'CUPY']:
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
        from cupy import (savetxt, loadtxt)
        from cupy import random
        from cupy import lib
        from cupy import testing
        testing.assert_almost_equal = testing.assert_array_almost_equal

        # Wrap asnumpy for field handling
        _asnumpy0 = asnumpy

        def asnumpy(a):
            return _asnumpy0(a.field if hasattr(a, 'field') else a)
        cupy.asnumpy = asnumpy

        # Cupy has no add.at
        def addat(a, indices, b=None):
            if hasattr(a, 'field'):
                a = a.field
            if hasattr(indices, 'field'):
                indices = indices.field
            if hasattr(b, 'field'):
                b = b.field
            cupyx.scatter_add(a, indices, b)

        # Cupy has no intersect1d
        def intersect1d(a, b, assume_unique=False):
            a = a[in1d(a, b, assume_unique=assume_unique).reshape(a.shape)]
            return unique(a)

    except Exception as e:
        import warnings
        warnings.warn("Cupy is not working because of the error: %s: %s. "
                      "Falling back to numpy." % (type(e).__name__, e.args[0]))
        backend = 'numpy'


if backend in ['numpy', 'Numpy', 'NUMPY']:
    cupy = None
    cupyx = None

    def asnumpy(a):
        return asanyarray(a)

    def addat(a, indices, b=None):
        return add.at(a, indices, b)
