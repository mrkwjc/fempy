# -*- coding: utf-8 -*-
import numpy as np
from numpy import *
from numpy import testing
from scipy import linalg
from scipy import sparse
from scipy.sparse import linalg as splinalg
from fempy.elems import Tria3n1g

# Load coors and conec
from fempy.femgeom.geom.meshutils import mesh
m = mesh()
m.readmsh2('meshes/rve2D.msh')
coors = np.array(m.nodes)[:,1:3]
conec = np.array(m.elements)[:,2:] -1
ncoors = len(coors)
nconec = len(conec)
ndof = 2
ndime = 2

# coors filtering
ok = []
notok = []
for i in range(ncoors-1, -1, -1):
    if i not in conec:
        conec = where(conec >= i, conec-1, conec)
        notok += [i]
    else:
        ok += [i]
ok.reverse()
coors = coors[ok]
ncoors = len(coors)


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
K[100, 100, 0, 0] = LARGE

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
             [ 0.015, 0.1]])/10. # arbitrary deformation

EPSr = EPS.reshape(2*2)[beqs]
f[-3:] = EPSr * vol 

# Solve
ug = splinalg.spsolve(LKg, f)
u = ug[:-3].reshape((ncoors,ndof))
lmbd = ug[-3:]
print lmbd # Lagrange multipliers calculated - THEY ARE AVERAGED STRESSES - SIGMA!!!!!!!!

#r = einsum('MNij,Mi->Nj', Korig, u) #nodal reactions

##Plotting
#import matplotlib.pyplot as plt
#from matplotlib.mlab import griddata
#x = coors.T[0] + u.T[0]*10
#y = coors.T[1] + u.T[1]*10
#z = sqrt((u**2).sum(1)) #u[:,1] # vertical displacement
#xi = linspace(x.min(), x.max(), 500)
#yi = linspace(y.min(), y.max(), 500)
#zi = griddata(x, y, z, xi, yi) #,interp='linear')
#
#plt.imshow(zi, interpolation='bicubic', origin='lower', cmap=plt.cm.RdYlGn_r,
#                  extent=(x.min(), x.max(), y.min(), y.max()))
#plt.contour(xi,yi,zi, 10, colors=['black'])
##plt.scatter(x, y)
#plt.scatter(coors[1].T[0], coors[1].T[1], c='r')
#plt.scatter(coors[100].T[0], coors[100].T[1], c='r')
#for con in conec:
#    con = con.tolist(); con += [con[0]]
#    xp = x[con]; yp=y[con] 
#    plt.plot(xp, yp, 'k-')
#plt.axis('scaled')
#plt.xlim(x.min()-0.2*abs(x.min()), x.max()+0.2*abs(x.max()))
#plt.ylim(y.min()-0.2*abs(y.min()), y.max()+0.2*abs(y.max()))
#plt.xlabel('Total displacement')
#plt.show()

#from tvtk.api import tvtk
## The numpy array data.
#points = zeros((ncoors, 3))
#points[:,:2] += (coors + 10*u)
#triangles = conec
#
## The TVTK dataset.
#mesh = tvtk.PolyData(points=points, polys=triangles)
#mesh.point_data.scalars = sqrt((u**2).sum(1))
#mesh.point_data.scalars.name = '|u|'
#mesh.point_data.scalars = u.T[0]
#mesh.point_data.scalars.name = 'ux'
#
##mesh.point_data.add_array('ux', u.T[0])
#
##from mayavi import mlab
##mlab.pipeline.surface(mesh)
#
#from mayavi.sources.api import VTKDataSource
#src = VTKDataSource(data=mesh)
#from mayavi.api import Engine
#en = Engine()
#en.start()
#sc = en.new_scene()
#sc.scene.background = (1.0, 1.0, 1.0)
#sc.scene.foreground = (0.0, 0.0, 0.0)
#
#en.add_source(src)
#
#from mayavi.modules.api import Surface
#surface1 = Surface()
#surface2 = Surface()
#en.add_module(surface1)
#en.add_module(surface2)
#surface2.actor.property.representation = 'wireframe'
#surface2.actor.property.line_width = 1
#surface2.actor.mapper.scalar_visibility = False

from fempy.view import FempyView
view = FempyView(coors + 10*u, conec)
view.show_scalars(sqrt((u**2).sum(1)), name='|u|')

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
iKg = np.linalg.inv(Kg)  # Should be taken only boundary lines???...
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

