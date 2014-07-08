# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.geometry import Rectangle
from fempy.physics import LinearElastic
from fempy.fields import nVector, gScalar, gVector, gTensor4
from scipy import sparse
from scipy.sparse.linalg import spsolve
import numpy as np


def qform(u, A, v, assemble=True):
    d = A.domain  # TODO: domain check
    A = np.einsum('egmipq, egpqrs -> egmirs', u, A)
    k = np.einsum('egmirs, egnjrs -> egminj', A, v)
    k = np.einsum('egminj, eg -> eminj', k, d.gvol)
    if assemble:
        d.ndofs = v.shape[-1]
        i, j = d.eij
        k = sparse.coo_matrix((k.ravel(), (i.ravel(), j.ravel()))).tocsr()
    return k


def lform(f, v, assemble=True):
    d = f.domain
    f = np.einsum('egj, egnij -> egni', f, v)
    f = np.einsum('egni, eg-> eni', f, d.gvol)
    if assemble:
        d.ndofs = v.shape[-1]
        F = nVector(d.superdomain)
        np.add.at(F, d.en, f)
        f = F
    return f


d = Rectangle(elsize=0.05).gmsh.domain()

## Assemble stiffness matrix
cijkl = gTensor4(d, LinearElastic(20000., 0.3).c(2))
epso = 0.5*(d.egnijk + d.egnikj)  # small strain tensor operator
K = qform(epso, cijkl, epso)

## Assemble body forces - weight
rho = gScalar(d, 2.)
gravity = gVector(d, [0., -9.81])
F = lform((rho.T*gravity.T).T, d.egnij)

## Assemble boundary pressure
s = d.boundary['left + right']
p = gScalar(s, 10.)
n = s.normal
F += lform((p.T*n.T).T, s.egnij)

## Dirichlet BC's
LARGE = 1./np.spacing(K.max())**2
b = d.boundary['bottom']
bn = b.n
bni = b.ni.ravel()

u0 = nVector(b, 0.)
F[bn] = u0 * LARGE
K[bni, bni] = LARGE

## Solve
U = spsolve(K, F.ravel())[d.ni]

###     View
from fempy.view import FempyView
view = FempyView(d.coors + U*500, d.conec, mesh_visible=True)
view.point_scalars(np.sqrt((U**2).sum(1)), name='|u|')
#    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
