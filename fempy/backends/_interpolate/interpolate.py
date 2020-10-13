#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Oct 13 09:28:46 2020

@author: mwojc
"""
import scipy.interpolate
import numpy
import cupy



# Cupyx has no scipy.interpolate.interp1d - WRAP IT
class interp1d(scipy.interpolate.interp1d):
    __doc__ = scipy.interpolate.interp1d.__doc__
    
    def __init__(self, x, y, **kwargs):
        x = cupy.asnumpy(x)
        y = cupy.asnumpy(y)
        super().__init__(x, y, **kwargs)

    def __call__(self, x):
        if numpy.isscalar(x):
            return super().__call__(x)
        x = cupy.asnumpy(x)
        y = super().__call__(x)
        return cupy.asarray(y, dtype=x.dtype)
