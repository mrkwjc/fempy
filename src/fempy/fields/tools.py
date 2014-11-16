# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import numpy as np


def get_prefixes(a, b):
    if not isinstance(a, Field) and not isinstance(b, Field):
        a = np.asarray(a)
        b = np.asarray(b)
        ap = 0
        bp = 0
        rp = 0
    elif isinstance(a, Field) and not isinstance(b, Field):
        b = np.asarray(b)
        ap = a.prefix
        bp = 0
        if len(b.shape) >= ap:
            if b.shape[:ap] == a.pshape:
                bp = a.prefix
        rp = ap
    elif not isinstance(a, Field) and isinstance(b, Field):
        a = np.asarray(a)
        bp = b.prefix
        ap = 0
        if len(a.shape) >= bp:
            if a.shape[:bp] == b.pshape:
                ap = b.prefix
        rp = bp
    else:
        ap = a.prefix
        bp = b.prefix
        if a.pshape != b.pshape:
            raise ValueError("Inconsistent fields: %s, %s)"
                             % (a.pshape, b.pshape))
        rp = ap
    return ap, bp, rp