# -*- coding: utf-8 -*-
from numpy import *
from numpy import testing
from scipy import linalg
from scipy import sparse
from scipy.sparse import linalg as splinalg
from fem.fempy.elems import Tria6n3g, Tria3n1g

# Load coors and conec
#coors = loadtxt('meshes/square.coors'); ncoors = len(coors)
#conec = loadtxt('meshes/square.conec', dtype='int'); nconec = len(conec)
#coors = loadtxt('meshes/circle3n.coors'); ncoors = len(coors)
#conec = loadtxt('meshes/circle3n.conec', dtype='int'); nconec = len(conec)
coors = loadtxt('meshes/circle.coors'); ncoors = len(coors)
conec = loadtxt('meshes/circle.conec', dtype='int'); nconec = len(conec)
ndof = 2; ndime = 2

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
K = zeros((ncoors, ncoors, ndof, ndof))
B = zeros((ncoors, ndime, ndime, ndime))
vol = 0.
xall = coors[conec]
for con, x, c in zip(conec, xall, call):
    e = Tria6n3g(x.T)
    #e = Tria3n1g(x.T)
    ib = e.ib; ib = einsum('ijkn -> nkij', ib) # TODO: rearrange in element definition!
    M, N = meshgrid(con,range(ndime))
    B[M.T, N.T] += ib
    k = e.ke(c)
    M, N = meshgrid(con,con) # meshgrid gives transposed indexes!
    K[M.T, N.T] += k
    vol += e.vol
Korig = K.copy()

# Fix rigid movement
bdi = where(abs((coors**2).sum(1) - 1.) <= 1e-7)[0] #boundary nodes
rbdi1 = where(abs(coors[bdi][:,1] - 1.) <= 1e-7)[0]; rbdi1 = bdi[rbdi1] #top
rbdi2 = where(abs(coors[bdi][:,0] + 1.) <= 1e-7)[0]; rbdi2 = bdi[rbdi2] #left
LARGE = K.max() * 1e15
K[rbdi2, rbdi2] = LARGE*eye(2)
K[rbdi1, rbdi1, 1, 1] = LARGE
print rbdi1
print rbdi2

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
#EPS = array([[-0.02, 0], [0, 0]])   # x direction squeeze
EPS = array([[-0.01, 0.015], [0.015, 0.005]]) # arbitrary deformation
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
print lmbd # Lagrange multipliers calculated - THEY ARE AVERAGED STRESSES - SIGMA!!!!!!!!

r = einsum('MNij,Mi->Nj', Korig, u) #nodal reactions

#Plotting
x = coors.T[0] + u.T[0]*5
y = coors.T[1] + u.T[1]*5
z = sqrt((u**2).sum(1)) #u[:,1] # vertical displacement
xi = linspace(x.min(), x.max(), 500)
yi = linspace(y.min(), y.max(), 500)
zi = griddata(x, y, z, xi, yi) #,interp='linear')

pylab.imshow(zi, interpolation='bicubic', origin='lower', cmap=pylab.cm.RdYlGn_r,
                  extent=(x.min(), x.max(), y.min(), y.max()))
plt.contour(xi,yi,zi, 10, colors=['black'])
plt.scatter(coors[rbdi1].T[0], coors[rbdi1].T[1], c='r')
plt.scatter(coors[rbdi2].T[0], coors[rbdi2].T[1], c='r')
plt.axis('scaled')
plt.xlim(x.min()-0.2*abs(x.min()), x.max()+0.2*abs(x.max()))
plt.ylim(y.min()-0.2*abs(y.min()), y.max()+0.2*abs(y.max()))
plt.xlabel('Total displacement')


# test integrated IEPS, ISIGMA
IEPS = zeros((ndime, ndime))
ISIGMA = zeros((ndime, ndime))
C = zeros((ndime,)*4)
for con, x, c in zip(conec, xall, call):
    e = Tria6n3g(x.T)
    ieps = einsum('kn, ijkn -> ij', u[con].T, e.ib)
    isigma = einsum('ijkl, kl -> ij', c, ieps)
    IEPS += ieps
    ISIGMA += isigma

print IEPS/vol
print ISIGMA/vol
