# -*- coding: utf-8 -*-
from numpy import *
from numpy import testing
from scipy import linalg
from scipy import sparse
from scipy.sparse import linalg as splinalg
from fempy.elems import Tetr4n1g, Tetr10n4g

# Load coors and conec
coors = loadtxt('meshes/cylinder10n.coors'); ncoors = len(coors)
conec = loadtxt('meshes/cylinder10n.conec', dtype='int'); nconec = len(conec)
#coors = loadtxt('meshes/cylinder4n.coors'); ncoors = len(coors)
#conec = loadtxt('meshes/cylinder4n.conec', dtype='int'); nconec = len(conec)
ndof = 3; ndime = 3

# Stiffness - randomized!
def cfun():
    c = zeros((ndime,)*4)
    #lam = random.uniform(1.,2.); mu = random.uniform(0.1,0.2)
    lam = 2.; mu=0.2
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
    e = Tetr10n4g(x)
    #e = Tetr4n1g(x.T)
    M, N = meshgrid(con,range(ndime))
    B[M.T, N.T] += e.ib
    k = e.ke(c)
    M, N = meshgrid(con,con) # meshgrid gives transposed indexes! use numpy.ix_ intead?
    K[M.T, N.T] += k
    vol += e.vol
#Korig = K.copy()

# Find boundary nodes
x, y, z = coors.T
r = sqrt(x**2 + y**2)
rc = abs(x.max())
side = where(rc-r <= 1e-7)[0]
top = where(abs(z-z.max()) <= 1e-7)[0]
bottom = where(abs(z-z.min()) <= 1e-7)[0]
boundary = append(side, append(top, bottom)) #there are repeating nodes!

#rbdi1 = where(abs(coors[bdi][:,1] - 1.) <= 1e-7)[0]; rbdi1 = bdi[rbdi1] #top
#rbdi2 = where(abs(coors[bdi][:,0] + 1.) <= 1e-7)[0]; rbdi2 = bdi[rbdi2] #left
LARGE = K.max() * 1e15
K[1, 1] = LARGE*eye(3)
K[100, 100, 0, 0] = LARGE
K[100, 100, 1, 1] = LARGE
K[200, 200, 2, 2] = LARGE
#print rbdi1
#print rbdi2

# Solve MKBC problem
K = einsum('MNij -> MiNj', K).reshape((ncoors*ndof, ncoors*ndof))
#B = einsum('MKij -> MiKj', B).reshape((ncoors*ndof, ndime*ndof))
B = B.reshape((ncoors*ndof, ndime*ndof))
# Get only independent equations (otherwise SINGULAR MATRIX!)
beqs = [0, 1, 2, 4, 5, 8] # skipped (3,6,7) for  2-1, 3-1, 3-2
B = B[:, beqs] #rep=(3,6,7); delete(B, rep, 1)

# Stack Lagrange multipliers part
### Appending is OK, but copy of the array is made anyway
#K = append(K, Bg, axis=1)
#K = append(K, append(Bg.T, zeros((6,6)), axis=1))
LKg = zeros((ncoors*ndof + 6, ncoors*ndof + 6)) ## Too big for Tetr10n4g
LKg[:ncoors*ndof, :ncoors*ndof] = K
LKg[ncoors*ndof:, :-6] = B.T #bottom
LKg[:ncoors*ndof, -6:] = B #right side
del K
#testing.assert_almost_equal(LKg, LKg.T)
# Create right hand side "vector" and apply load - MACRO EPSILON
#f = zeros((ncoors+ndime, ndof))
f = zeros(ncoors*ndof + 6)
EPS = array([[-0.01,  0.015,  0.07 ],
             [ 0.015, 0.005, -0.011],
             [ 0.07, -0.011, -0.003]])/10. # arbitrary deformation
#EPS = array([[-0.01,  0.0,  0.0 ],
             #[ 0.0, 0.0, -0.0],
             #[ 0.0, -0.0, -0.0]])
EPSr = EPS.reshape(3*3)[beqs]  #delete(EPS.reshape(3*3), rep)
f[-6:] = EPSr * vol 

# Solve
ug = splinalg.spsolve(LKg, f, use_umfpack='True')
u = ug[:-6].reshape((ncoors,ndof))
lmbd = ug[-6:]
print lmbd # Lagrange multipliers calculated - THEY ARE AVERAGED STRESSES - SIGMA!!!!!!!!

#r = einsum('MNij,Mi->Nj', Korig, u) #nodal reactions

###Plotting
#from mayavi import mlab
#x = coors.T[0] + u.T[0]*5
#y = coors.T[1] + u.T[1]*5
#z = coors.T[2] + u.T[2]*5
#triangles = conec[:, :3]
#
#mlab.triangular_mesh(x, y, z, triangles)

from fempy.view import FempyView
view = FempyView(coors, conec)
view.show_scalars(sqrt((u**2).sum(1)), name='|u|')
#view.show_scalars(u.T[0], name='ux')
