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


# try:
#     import cupy
#     import cupyx
#     cupy.empty((1,))  # Test if cupy works
#     from cupy import ndarray
#     from cupy import (empty, empty_like, eye, identity, ones,
#                       ones_like, zeros, zeros_like, full, full_like)
#     from cupy import (array, asarray, asanyarray, ascontiguousarray,
#                       copy, fromfile, asnumpy)
#     from cupy import (arange, linspace, logspace, meshgrid, mgrid,
#                       ogrid, ix_)
#     from cupy import (diag, diagflat, tri, tril, triu)
#     from cupy import random
#     from cupy import lib
#     from cupy import testing
#     testing.assert_almost_equal = testing.assert_array_almost_equal

#     # Functions not supported by cupy
#     def loadtxt(*args, **kwargs):
#         npa = numpy.loadtxt(*args, **kwargs)
#         return asarray(npa)

#     def savetxt(fname, a, **kwargs):
#         numpy.savetxt(fname, asnumpy(a), **kwargs)

#     def intersect1d(a, b, assume_unique=False):
#         a = a[isin(a, b, assume_unique=assume_unique)]
#         if len(a):  # bug in cupy, unique not accepting empty array
#             a = unique(a)
#         return a

#     def addat(a, indices, b=None):
#         # return cupyx.scatter_add(a, indices, b)
#         # TODO: use here general wrapping as in __array_function__
#         wrap = None
#         if hasattr(a, 'field'):
#             a = a.field
#         if hasattr(indices, 'field'):
#             indices = indices.field
#         if hasattr(b, 'field'):
#             b = b.field
#         cupyx.scatter_add(a, indices, b)
#         # return res  # cupyx.scatter_add(a, indices, b)

# except Exception as e:
#     cupy = None
#     import traceback
#     msg = traceback.format_exception_only(type(e), e)[0]
#     print('Cupy not imported!')
#     print(msg)
