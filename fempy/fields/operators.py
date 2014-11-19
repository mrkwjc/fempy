# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 23:24:04 2014

@author: mwojc
"""

import numpy as np
from algebra import dot
from nfields import nField

#############################################################################
# Operators for gfields, nfields


def grad(a):
    return a.egk


def operator(f):
    egn = f.domain.egn
    if f.sufix == 0:
        return egn  # scalar field
    ss = f.sshape
    eye = np.eye(np.prod(ss)).reshape(ss*2)
    return np.einsum('egn...,...->egn...', egn, eye)
    # TODO: use numpy as_strided here for memory saving


def nabla(f):
    egnk = f.domain.egnk
    if f.sufix == 0:
        return egnk  # scalar field
    ss = f.sshape
    eye = np.eye(np.prod(ss)).reshape(ss*2)
    return np.einsum('egnk...,...->egn...k', egnk, eye)
    # TODO: use numpy as_strided here for memory saving


def lform(f, v=None):
    d = f.domain
    f = dot(f.eg, d.gvol)  # multiply by volumes
    if not v:
        v = f.egn
    if v.shape != f.shape + f.sshape:
        raise TypeError("Incompatibile shapes of 'f' and 'v'")
    i = 'ijklmopq'[:f.sufix]
    j = 'rstuvwxy'[:f.sufix]
    subscripts = 'eg%s,egn%s%s->en%s' % (j, i, j, i)
    f = np.einsum(subscripts, f, v)  # to be assembled now
    F = nField(d.superdomain, np.zeros(f.sshape))
    # TODO: above will create vector and tensor even if 'f' was list or matrix
    #       try to avoid direct call of nField here. f.factory should be used?
    np.add.at(F, d.en, f)  # assemble
    return F


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
