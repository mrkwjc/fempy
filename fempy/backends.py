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
    sparse = np.cupyx.scipy.sparse
else:
    import scipy.sparse as sparse
