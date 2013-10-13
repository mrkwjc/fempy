# -*- coding: utf-8 -*-
import numpy as np
from numpy import *
from numpy import testing
from scipy import linalg
from scipy import sparse
from scipy.sparse import linalg as splinalg
from fempy.elems import Tria3n1g

## Load coors and conec
#from fempy.femgeom.geom.meshutils import mesh
#m = mesh()
#m.readmsh2('meshes/rve2D.msh')
#coors = np.array(m.nodes)[:,1:3]
#conec = np.array(m.elements)[:,2:] -1
#ncoors = len(coors)
#nconec = len(conec)
#ndof = 2
#ndime = 2
#
## coors filtering ### possibly necessary!
#ok = []
#notok = []
#for i in range(ncoors-1, -1, -1):
#    if i not in conec:
#        conec = where(conec >= i, conec-1, conec)
#        notok += [i]
#    else:
#        ok += [i]
#ok.reverse()
#coors = coors[ok]
#ncoors = len(coors)

d50 = 0.25  # mm
hc = 300  # mm
rc = 14./hc  # http://pl.wikipedia.org/wiki/Zjawiska_kapilarne

r = d50/2.
h = rc/2.

print r, h

from fempy.meshes import rve2D
m = rve2D(r=r, h=h, elSizeFactor=h, elType=2, dofsPerNode=2)
coors = m.coors
conec = m.conec
ncoors = m.ncoors
nconec = m.nconec
ndof = m.ndof
ndime = m.ndime

#conec = np.array(m.elements)[:,2:] -1
#ncoors = len(coors)
#nconec = len(conec)
#ndof = 2
#ndime = 2


#from fempy.pycalfem.pycalfem_mesh import GmshMesher
#g = GmshMesher('meshes/rve2D.geo')
#res = g.create()

# Stiffness - randomized!
def cfun():
    c = zeros((ndime,)*4)
    lam = random.uniform(.1, 10.); mu = random.uniform(0.05, 0.5)
    #lam = 2.; mu=0.2
    for i in xrange(ndime):
        for j in xrange(ndime):
            c[i,i,j,j]+=lam
            c[j,i,j,i]+=mu
            c[j,i,i,j]+=mu
    return c

call = []
for i in xrange(nconec): call += [cfun()] # collect c (for testing)

# Assembly global K (again) and B matrix - for RVE
# WARNING: this eats 1.5 GB of RAM for 10 node elements
K = zeros((ncoors, ncoors, ndof, ndof))
B = zeros((ncoors, ndime, ndime, ndime))
vol = 0.
xall = coors[conec]
for con, x, c in zip(conec, xall, call):
    e = Tria3n1g(x)
    M, N = meshgrid(con,range(ndime))
    B[M.T, N.T] += e.ib
    k = e.ke(c)
    M, N = meshgrid(con,con) # meshgrid gives transposed indexes! use numpy.ix_ intead?
    K[M.T, N.T] += k
    vol += e.vol

LARGE = K.max() * 1e15
K[1, 1] = LARGE*eye(ndof)
K[500, 500, 0, 0] = LARGE

# Solve MKBC problem
K = einsum('MNij -> MiNj', K).reshape((ncoors*ndof, ncoors*ndof))
#B = einsum('MKij -> MiKj', B).reshape((ncoors*ndof, ndime*ndof))
B = B.reshape((ncoors*ndof, ndime*ndof))
Borig = B.copy()
# Get only independent equations (otherwise SINGULAR MATRIX!)
beqs = [0, 1, 3] # skipped (2) for  2-1
B = B[:, beqs] #rep=(3,6,7); delete(B, rep, 1)

# Stack Lagrange multipliers part
LKg = zeros((ncoors*ndof + 3, ncoors*ndof + 3)) ## Too big for Tetr10n4g
LKg[:ncoors*ndof, :ncoors*ndof] = K
LKg[ncoors*ndof:, :-3] = B.T #bottom
LKg[:ncoors*ndof, -3:] = B #right side

f = zeros(ncoors*ndof + 3)
EPS = array([[-0.01,  0.015],
             [ 0.015, 0.1]])/50. # arbitrary deformation

EPSr = EPS.reshape(2*2)[beqs]
f[-3:] = EPSr * vol 

# Solve
ug = splinalg.spsolve(LKg, f)
u = ug[:-3].reshape((ncoors,ndof))
lmbd = ug[-3:]
print lmbd # Lagrange multipliers calculated - THEY ARE AVERAGED STRESSES - SIGMA!!!!!!!!

#r = einsum('MNij,Mi->Nj', Korig, u) #nodal reactions

# View
from fempy.view import FempyView
bconec = np.concatenate(m.bconec.values())
view = FempyView(coors+100*u, conec, mesh_visible=True)
view.point_scalars(sqrt((u**2).sum(1)), name='|u|')
#view.point_scalars(sqrt(np.zeros(len(u))), name='|u|')

# test integrated IEPS, ISIGMA
IEPS = zeros((ndime, ndime))
ISIGMA = zeros((ndime, ndime))
for con, x, c in zip(conec, xall, call):
    e = Tria3n1g(x)
    ieps = einsum('nk, nkij -> ij', u[con], e.ib)
    isigma = einsum('ijkl, kl -> ij', c, ieps)
    IEPS += ieps
    ISIGMA += isigma

IEPS = IEPS/vol
ISIGMA = ISIGMA/vol

# Effective elastic tensor - condensation - needed nice 
# Get boundary part od stifness # Wrong here!
#M, N = meshgrid(bdi,bdi) # meshgrid gives transposed indexes!
#Kg = einsum('MNij -> MiNj', K[M.T, N.T]).reshape((len(bdi)*ndof, len(bdi)*ndof))
#Bg = B[bdi].reshape((len(bdi)*ndof, ndime*ndof))




Kg = LKg[:-3, :-3]
Bg = Borig
iKg = np.linalg.inv(Kg)  #SLOW!!!!! # Should be taken only boundary lines???...
iCij = np.einsum('ai, ij, jb -> ab', Bg.T, iKg, Bg)/vol
iCij2 = np.delete(iCij, 2, 0)
iCij2 = np.delete(iCij2, 2, 1)
Cij2 = np.linalg.inv(iCij2)
#print np.einsum('ij, j -> i', Cij2, [EPS[0,0], EPS[0,1], EPS[1,1]])
Cij2[1] /= 2
Cij2[:, 1] /= 2
#Cij2[1,1] *=2
Cij = np.insert(Cij2, 2, Cij2[1], axis=0)
Cij = np.insert(Cij, 2, Cij[:, 1], axis=1)
#print np.einsum('ij, j -> i', Cij, EPS.reshape(4))
C = Cij.reshape((ndime, ndime, ndime, ndime))
ISIGMA_C = np.einsum('ijkl, kl -> ij', C, EPS)
print C
print ISIGMA, lmbd
print ISIGMA_C

