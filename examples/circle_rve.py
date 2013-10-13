# -*- coding: utf-8 -*-
from numpy import *
from numpy import testing
from scipy import linalg
from fempy.elems import Tria6n3g

# Load coors and conec
coors = loadtxt('meshes/circle.coors')
conec = loadtxt('meshes/circle.conec', dtype='int')
ncoors = len(coors)
nconec = len(conec)
ndof = 2
ndime = 2

m = Mesh(coors, conec, elType='tri6')
m.

# Stiffness
c = zeros((ndime,) * 4)
lam = 2.
mu = 0.2
for i in xrange(ndime):
    for j in xrange(ndime):
        c[i, i, j, j] += lam
        c[j, i, j, i] += mu
        c[j, i, i, j] += mu

# Assembly global K (again) and B matrix - for RVE
K = zeros((ncoors, ncoors, ndof, ndof))
B = zeros((ncoors, ndime, ndime, ndime))
vol = 0.
xall = coors[conec]
for con, x in zip(conec, xall):
    e = Tria6n3g(x)
    #e = Tria3n1g(x.T)
    M, N = meshgrid(con,range(ndime))
    B[M.T, N.T] += e.ib
    k = e.ke(c)
    M, N = meshgrid(con,con) # meshgrid gives transposed indexes!
    K[M.T, N.T] += k
    vol += e.vol

# Fix rigid movement
bdi = where(abs((coors**2).sum(1) - 1.) <= 1e-7)[0] #boundary nodes
rbdi1 = where(abs(coors[bdi][:,1] - 1.) <= 1e-7)[0]; rbdi1 = bdi[rbdi1] #top
rbdi2 = where(abs(coors[bdi][:,0] + 1.) <= 1e-7)[0]; rbdi2 = bdi[rbdi2] #left
LARGE = K.max() * 1e15
K[rbdi2, rbdi2] = LARGE*eye(2)
K[rbdi1, rbdi1, 1, 1] = LARGE
#print rbdi1
#print rbdi2

# Solve MKBC problem
Kg = einsum('MNij -> MiNj', K).reshape((ncoors*ndof, ncoors*ndof))
#Bg = einsum('MKij -> MiKj', B).reshape((ncoors*ndof, ndime*ndof))
Bg = B.reshape((ncoors*ndof, ndime*ndof))
# Stack Lagrange multipliers part
LKg = zeros((ncoors*ndof + ndime*ndof, ncoors*ndof + ndime*ndof))
LKg[:ncoors*ndof, :ncoors*ndof] = Kg
LKg[ncoors*ndof:, :-ndime*ndof] = Bg.T #bottom
LKg[:ncoors*ndof, -ndime*ndof:] = Bg #right side
testing.assert_almost_equal(LKg, LKg.T)
# Create right hand side "vector" and apply load - MACRO EPSILON
f = zeros((ncoors+ndime, ndof))
#EPS = array([[0, 0.02], [0.02, 0]]) # pure shear
#EPS = array([[0.02, 0], [0, 0.02]]) # uniform expansion
EPS = array([[-0.02, 0], [0, 0]])   # x direction squeeze
#EPS = array([[-0.01, 0.015], [0.015, 0.005]]) # arbitrary deformation
print EPS
f[-2:] = EPS*vol
fg = f.reshape((ncoors+ndime)*ndof)
# Remove repeated (shear) equation (otherwise SINGULAR MATRIX!)
LKg = delete(LKg, -2, 0)
LKg = delete(LKg, -2, 1)
fg = delete(fg, -2)

# Solve
#ug = splinalg.spsolve(LKg, fg)
ug = linalg.solve(LKg, fg)
u = ug[:-3].reshape((ncoors,ndof))
lmbd = ug[-3:]
#print lmbd # Lagrange multipliers calculated


#Plotting
from fempy.view import pylab_plot
z = sqrt((u**2).sum(1))  # displacement norms
bcs = rbdi1.tolist() + rbdi2.tolist()
pylab_plot(coors, z, u=u*5, n=1000, bcs=bcs, label='Total displacements')

