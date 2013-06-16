# -*- coding: utf-8 -*-
from numpy import *
from numpy import testing
from scipy import linalg
from fem.fempy.elems import Tria6n3g

# Load coors and conec
coors = loadtxt('meshes/circle.coors'); ncoors = len(coors)
conec = loadtxt('meshes/circle.conec', dtype='int'); nconec = len(conec)
ndof = 2; ndime = 2

# Stiffness
c = zeros((ndime,)*4)
lam = 1.; mu = 0.1
for i in xrange(ndime):
    for j in xrange(ndime):
        c[i,i,j,j]+=lam
        c[j,i,j,i]+=mu
        c[j,i,i,j]+=mu

# Assemble global K matrix !!BEAUTIFULLY SIMPLE!!
K = zeros((ncoors, ncoors, ndof, ndof))
xall = coors[conec]
for con, x in zip(conec, xall):
    k = Tria6n3g(x.T).ke(c)
    M, N = meshgrid(con,con) # meshgrid gives transposed indexes!
    K[M.T, N.T] += k
# TEST IT
print K.shape
Kt = einsum('MNij -> NMji', K) # transposed
testing.assert_almost_equal(K, Kt) # test for symmetry
# Speed testing
#def assemble():
#  for cn, x in zip(conec, xall):
#    k = Tria6n3g(x.T).ke(c)
#    idx = meshgrid(cn,cn)
#    K[idx] += k
#%timeit assemble()

# Define a BVP
tol = 1e-2
bdi = where(abs((coors**2).sum(1) - 1.) <= tol)[0] #boundary nodes
fbdi = where(coors[bdi][:,1] <= tol )[0] 
fbdi = bdi[fbdi]# fixed boundary nodes (bottom half)
lbdi = where(abs(coors[bdi][:,1] - 1.) <= tol)[0]; lbdi = bdi[lbdi]  # kinematically loaded nodes (top point)
# Manipulate stiffness matrix (eliminate equations for fixed nodes)
LARGE = K.max()*1e15
#K[fbdi]=0.; K[:,fbdi]=0.; 
K[fbdi, fbdi] = LARGE*eye(2)
# The same for kinematically loaded nodes
K[lbdi, lbdi] = LARGE*eye(2)
# Create right hand side "vector" and apply load :)
f = zeros((ncoors, ndof))
f[lbdi] = [0., LARGE*(-0.001)]

# And solve it! BEAUTIFULLY SIMPLE AGAIN :)
Kg = einsum('MNij -> MiNj', K).reshape((ncoors*ndof, ncoors*ndof))
fg = f.reshape(ncoors*ndof)
ug = linalg.solve(Kg, fg)
u = ug.reshape((ncoors,ndof))

# Plot the result
from matplotlib import pyplot as plt
from matplotlib.mlab import griddata
#from scipy.interpolate import griddata

# Gridding solution to regular mesh
x = coors.T[0] + u.T[0]*5
y = coors.T[1] + u.T[1]*5
z = sqrt((u**2).sum(1)) #u[:,1] # vertical displacement
xi = linspace(x.min(), x.max(), 500)
yi = linspace(y.min(), y.max(), 500)
zi = griddata(x, y, z, xi, yi) #,interp='linear')

pylab.imshow(zi, interpolation='bicubic', origin='lower', cmap=pylab.cm.RdYlGn_r,
                  extent=(x.min(), x.max(), y.min(), y.max()))
plt.contour(xi,yi,zi, 10, colors=['black'])
plt.scatter(coors[fbdi].T[0], coors[fbdi].T[1], c='r')
plt.scatter(coors[lbdi].T[0], coors[lbdi].T[1], c='b', marker='v', s=30)
plt.axis('scaled')
plt.xlim(x.min()-0.2*abs(x.min()), x.max()+0.2*abs(x.max()))
plt.ylim(y.min()-0.2*abs(y.min()), y.max()+0.2*abs(y.max()))
plt.xlabel('Total displacement')


# test above plot
#idx = where(abs(coors.T[0]) <= 1e-5)[0]
#plt.scatter(coors[idx].T[1], u[idx].T[1])


