#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Sep 14 18:40:27 2020

@author: mwojc
"""

import numpy
try:
    import cupy
    cupy.empty((1,))  # Test if cupy works
except ImportError:
    cupy = None

# np = cupy if cupy is not None else numpy
np = numpy
