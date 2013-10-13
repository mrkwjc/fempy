# -*- coding: utf-8 -*-
from numpy import *
from numpy import testing
from scipy import linalg
from scipy import sparse
from scipy.sparse import linalg as splinalg
from fempy.elems import Tetr4n1g, Tetr10n4g

# Load coors and conec
coors = loadtxt('meshes/cylinder4n.coors'); ncoors = len(coors)
conec = loadtxt('meshes/cylinder4n.conec', dtype='int'); nconec = len(conec)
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
    e = Tetr4n1g(x)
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

# Block rigid move at three arbitrary points
LARGE = K.max() * 1e15
K[1, 1] = LARGE*eye(3)
K[100, 100, 0, 0] = LARGE
K[100, 100, 1, 1] = LARGE
K[200, 200, 2, 2] = LARGE
#print rbdi1
#print rbdi2

# Solve MKBC problem
Kg = einsum('MNij -> MiNj', K).reshape((ncoors*ndof, ncoors*ndof))
#Bg = einsum('MKij -> MiKj', B).reshape((ncoors*ndof, ndime*ndof))
Bg = B.reshape((ncoors*ndof, ndime*ndof))
# Stack Lagrange multipliers part
LKg = zeros((ncoors*ndof + ndime*ndof, ncoors*ndof + ndime*ndof)) ## Too big for Tetr10n4g
LKg[:ncoors*ndof, :ncoors*ndof] = Kg
LKg[ncoors*ndof:, :-ndime*ndof] = Bg.T #bottom
LKg[:ncoors*ndof, -ndime*ndof:] = Bg #right side
#testing.assert_almost_equal(LKg, LKg.T)
# Create right hand side "vector" and apply load - MACRO EPSILON
f = zeros((ncoors+ndime, ndof))
#EPS = array([[0, 0.02], [0.02, 0]]) # pure shear
#EPS = array([[0.02, 0], [0, 0.02]]) # uniform expansion
#EPS = array([[-0.02, 0], [0, 0]])   # x direction squeeze
EPS = array([[-0.01,  0.015,  0.07 ],
             [ 0.015, 0.005, -0.011],
             [ 0.07, -0.011, -0.003]])/10. # arbitrary deformation
#EPS = array([[-0.01,  0.0,  0.0 ],
             #[ 0.0, 0.0, -0.0],
             #[ 0.0, -0.0, -0.0]]) 
f[-ndime:] = EPS*vol 
fg = f.reshape((ncoors+ndime)*ndof)
# Remove repeated (shear) equation (otherwise SINGULAR MATRIX!)
#idx = s_[(-2,-3,-4)] # 3-2, 3-1, 2-1 equations ### not working negative indices - bug in numpy?
idx = len(LKg) + array((-2,-3,-6))

print LKg.shape, idx
LKg = delete(LKg, idx, 0)
LKg = delete(LKg, idx, 1)
fg = delete(fg, idx)
print LKg.shape

# Solve
ug = splinalg.spsolve(LKg, fg)
#ug = linalg.solve(LKg, fg)
u = ug[:-6].reshape((ncoors,ndof))
lmbd = ug[-6:]
print lmbd # Lagrange multipliers calculated - THEY ARE AVERAGED STRESSES - SIGMA!!!!!!!!

#r = einsum('MNij,Mi->Nj', Korig, u) #nodal reactions

##Plotting
#from mayavi import mlab
#x = coors.T[0] + u.T[0]*5
#y = coors.T[1] + u.T[1]*5
#z = coors.T[2] + u.T[2]*5
#triangles = conec[:, :3]
#
#mlab.triangular_mesh(x, y, z, triangles)

from fempy.view import FempyView
view = FempyView(coors, conec)
view.point_scalars(sqrt((u**2).sum(1)), name='|u|')
#view.show_scalars(u.T[0], name='ux')
