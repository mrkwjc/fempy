#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 18:40:27 2020

@author: mwojc
"""

from . import numeric as np
numpy = np.numpy
cupy = np.cupy


if cupy is not None:
    import cupyx
    import cupyx.scipy.sparse.linalg
    sparse = cupyx.scipy.sparse
    # add custom functions to cupyx.scipy.sparse
    from . import _sparse
    from ._sparse import linalg
    sparse.linalg.LinearOperator = _sparse.linalg.LinearOperator
    sparse.linalg.aslinearoperator = _sparse.linalg.aslinearoperator
    sparse.linalg.cg = _sparse.linalg.cg
    sparse.linalg.bicgstab = _sparse.linalg.bicgstab
    sparse.linalg.spilu = _sparse.linalg.spilu
    sparse.linalg.splu = _sparse.linalg.splu
    sparse.linalg.usplu = _sparse.linalg.usplu
    # Add fallback scipy interpolate
    from . import _interpolate as interpolate
else:
    import scipy.sparse as sparse
    import scipy.sparse.linalg
    try:
        from scikits import umfpack
        sparse.linalg.usplu = umfpack.splu
    except:
        sparse.linalg.usplu = None
    import scipy.interpolate as interpolate
