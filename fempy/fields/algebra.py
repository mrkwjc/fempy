# -*- coding: utf-8 -*-
"""
Created on Tue Nov 18 23:24:04 2014

@author: mwojc
"""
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


def polar(F):
    W, S, V = np.linalg.svd(F)
    R = dot(W, V)
    VS = np.einsum('...ij, ...i->...ij', V, S)  # S is diagonal
    U = dot(V.T, VS)
    return F.factory(R), F.factory(U)


def principal(S):  # for tensors
    evals, evecs = np.linalg.eig(S)
    return S.factory(evals), S.factory(evecs)


def meandev(S):  # for tensors
    n = S.sshape[-1]
    mean = trace(S)/n
    dev = S.copy()
    for i in range(n):
        dev[..., i, i] -= mean
    return mean, dev


def inv1(S):
    return trace(S)


def inv2(S):
    return 0.5*(trace(S)**2 - tensordot(S, transpose(S)))


def inv3(S):
    return np.linalg.det(S)


def invariants(S, dev=False):  # for tensors
    # in 2D case: I2 == I3
    I1 = trace(S)
    I2 = 0.5*(I1**2 - tensordot(S, transpose(S)))  # - trace(dot(S, S)))
    I3 = np.linalg.det(S)
    if not dev:
        return I1, I2, I3
    else:
        mean, D = meandev(S)
        J1, J2, J3 = invariants(D)
        return I1, I2, I3, J1, J2, J3


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
