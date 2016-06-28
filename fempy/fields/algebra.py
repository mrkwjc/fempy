# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 23:24:04 2014

@author: mwojc
"""
#############################################################################
# Algebra of fields

import numpy as np
import tools
from fempy.fields.fields import Field


def transpose(a, *axes):
    '''
    Transposes only field axes
    '''
    if not isinstance(a, Field):
        return np.transpose(a, *axes)
    if a.sufix < 2:
        return a
    if len(axes) == 0:
        axes = tuple(reversed(a.saxes))
    axes = a.paxes + axes
    return np.transpose(a, axes)


def tensordot(a, b, axes=2):
    ap, af, bp, bf, rp = tools.get_prefixes(a, b)

    # If not fields make regular tensordot
    if ap == 0 and bp == 0:
        return np.tensordot(a, b, axes)

    # If there are fields use einsum
    pa = 'abcdefgh'[:ap]   # prefix
    pb = 'abcdefgh'[:bp]
    pr = 'abcdefgh'[:rp]
    sa = 'ijklmnop'[:af]   # sufix
    sb = 'qrstuvwx'[:bf]

    if isinstance(axes, int):
        axes = np.asarray([range(-axes, 0), range(0, axes)])
    else:
        axes = np.asarray(axes)
        if len(axes.shape) == 1:
            axes.shape = (2, 1)
    sar = sa
    sbr = sb
    for ai, bi in axes.T:
        sar = sar.replace(sa[ai], '')
        sbr = sbr.replace(sb[bi], '')
        sa = sa.replace(sa[ai], sb[bi])

    subscripts = '%s%s,%s%s->%s%s' % (pa, sa, pb, sb, pr, sar+sbr)
    r = np.einsum(subscripts, a, b)

    # Return type from field factory
    if hasattr(a, 'factory'):
        return a.factory(r)
    else:
        return b.factory(r)


def dot(a, b):
    # If not fields use regular np.dot
    if not isinstance(a, Field):
        if not isinstance(b, Field):
            return np.dot(a, b)
    # If fields use einsum (via tensordot)
    ap, af, bp, bf, rp = tools.get_prefixes(a, b)
    if af == 0 or bf == 0:  # scalar
        return tensordot(a, b, 0)
    if bf == 1:  # vector on the right
        return tensordot(a, b, 1)
    return tensordot(a, b, np.array([[-1], [-2]]))


def norm(a, ord=None, axis=None, keepdims=False):
    if not isinstance(a, Field):
        return np.linalg.norm(a, ord=ord, axis=axis, keepdims=keepdims)
    ax = a.saxes
    if axis is not None:
        ax = np.asarray(ax)[axis]
        if not isinstance(ax, int):
            ax = tuple(ax)
    norm = np.linalg.norm(a, ord=ord, axis=ax, keepdims=keepdims)
    return a.factory(norm)


def normalize(a, ord=2, axis=-1):
    return a/norm(a, ord=ord, axis=axis, keepdims=True)


def flatten(a):
    return a.reshape(a.pshape + (np.prod(a.sshape, dtype=int),))


def trace(a):
    return np.trace(a, axis1=-2, axis2=-1)  # Valid for 2D arrays


def diagonal(a):  # Valid for 2D arrays
    return np.diagonal(a, axis1=-2, axis2=-1)


def identity_like(a):  # Valid for 2D fields
    n = a.sshape[-1]
    i = np.identity(n, dtype=a.dtype)
    return np.zeros_like(a) + i


def eye_like(a, k=0):  # Valid for 2D fields
    i = np.eye(*a.sshape, k=k, dtype=a.dtype)
    return np.zeros_like(a) + i


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
