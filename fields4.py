# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.geometry import Rectangle
from fempy.physics import LinearElastic
from scipy import sparse
from scipy.sparse.linalg import spsolve
import numpy as np


def integrate(domain, field):
    return np.einsum('eg...,eg...->e...', field, domain.gvol)


def qform(domain, u, A, v, integral=True):
    d = domain
    A = np.einsum('egmipq, egpqrs -> egmirs', u, A)
    k = np.einsum('egmirs, egnjrs -> egminj', A, v)
    if integral:
        k = integrate(d, k)
        k = k.reshape((d.nelem, d.esize, d.esize))
    return k

geometry = Rectangle(elsize=0.05)
domain = geometry.gmsh.domain4()
domain.ndofs = domain.ndime

d = domain
b = d.boundary

## Assemble global matrix
duo = d.gshpdo(d.ndime)  # egnijk
epso = 0.5*(duo + duo.transpose(0, 1, 2, 3, 5, 4))
cijkl = d.gfield('tensor4', LinearElastic(E=20000., v=0.35).c(2))
k = qform(domain, epso, cijkl, epso)
i, j = d.eij
K = sparse.coo_matrix((k.ravel(), (i.ravel(), j.ravel()))).tocsr()


### Assemble right hand side
#p = b.nfield('scalar')  # pressure normal to boundary at gauss p points
#pe = p[b.conec]
#pe[b.egroups['left'] + b.egroups['right']] = 10.
#po = d.boundary.gshpo(1)  # egnij - operator for pressure  i,j are 1
#pg = np.einsum('egnij, en -> egn', po, pe)
#f = np.einsum('egn, egk -> egnk', pg, b.normal)
#f = integrate(b, f)  # enk
#
#F = d.nfield('vector')
#np.add.at(F, b.en, f) #.reshape((b.nelem, b.esize)))

from fempy.nfields import nScalar, nVector
from fempy.gfields import egVector


## Assemble right hand side
sides = b['left + right']
#p = sides.nfield('scalar', 10.)  # pressure normal to boundary
#pe = p[sides.lconec]
#po = sides.gshpo(1)  # egnij - operator for pressure  i,j are 1
#pg = np.einsum('egnij, en -> egn', po, pe)

p = nScalar(sides, 10.)  # nScalar
n = egVector(sides, sides.normal)  # egVector

f = p*n  # egnVector

#f = n*p  # gVector...

# f = np.einsum('egn, egk -> egnk', p.egn, sides.normal)
# f = integrate(sides, f)  # enk

#f = nVector(sides, p.eg * n)
F = nVector(domain)  # d.nfield('vector')
F.assemble(p*n)
#np.add.at(F, sides.en, f) #.reshape((b.nelem, b.esize)))



### Dirichlet BC's
bottomi = d.boundary.nipos[d.boundary.ngroups['bottom']]
bottom = d.boundary.npos[d.boundary.ngroups['bottom']]
LARGE = K.max()**2 #1./np.spacing(np.array(K[bottom.ravel(), bottom.ravel()])[0])
U = d.nfield('vector')  # np.zeros_like(bottom, dtype=float)
F.n[bottom] = U[bottom] * LARGE  # well we assig zeros, could be ommited
K[bottomi.ravel(), bottomi.ravel()] = LARGE


### Solve
U = spsolve(K, F.n.ravel())[d.ni]




###     View
from fempy.view import FempyView
view = FempyView(d.coors + U*500, d.conec, mesh_visible=True)
view.point_scalars(np.sqrt((U**2).sum(1)), name='|u|')
##    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
