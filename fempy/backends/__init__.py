#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 18:40:27 2020

@author: mwojc
"""

__all__ = ['np', 'sparse', 'interpolate']


from . import _np as np


if np.cupy is not None:
    import cupyx
    import cupyx.scipy.sparse.linalg
    sparse = cupyx.scipy.sparse
    # add custom functions to cupyx.scipy.sparse
    from ._sparse import usplu, psplu, bicgstab
    sparse.linalg.bicgstab = bicgstab
    sparse.linalg.usplu = usplu
    sparse.linalg.psplu = psplu
    # Add fallback scipy interpolate
    from . import _interpolate as interpolate
else:
    import scipy.sparse as sparse
    import scipy.sparse.linalg
    from ._sparse import usplu, psplu
    sparse.linalg.usplu = usplu
    sparse.linalg.psplu = psplu
    import scipy.interpolate as interpolate
