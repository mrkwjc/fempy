# -*- coding: utf-8 -*-
"""
Created on Fri Jun 27 21:30:46 2014

@author: mwojc
"""

from fempy.physics import LinearElastic
from fempy.fields.nfields import nVector
from fempy.fields.gfields import gScalar, gVector, gTensor4
from fempy.fields.operators import dot, grad, nabla, operator, onboundary
from fempy.fields.operators import qform, lform
from fempy.fields.algebra import transpose, tensordot
from scipy.sparse import linalg as splinalg


class Model(object):
    def __init__(self, domain, *args, **kwargs):
        self.domain = domain
        self.init(*args, **kwargs)
        self.setup(*args, **kwargs)

    def init(self, *args, **kwargs):
        pass

    @property
    def lhs(self):
        raise NotImplementedError

    @property
    def rhs(self):
        raise NotImplementedError

    @property
    def jac(self):
        return None

    def setup(self, *args, **kwargs):
        pass

    def update(self):
        raise NotImplementedError

    def lusetup(self, *args, **kwargs):
        # Grab data
        A = self.jac
        bcs = self.bcs.ravel()
        A2 = A[~bcs]
        A2 = A2[:, ~bcs]
        self._A = A
        self._lu = splinalg.splu(A2, *args, **kwargs)
        self._abcs = A[:, bcs]
        return self._A, self._lu, self._abcs

    def lusolve(self):
        self.res[:] = 0.
        rhs = self.rhs.ravel()
        lhs = self.lhs.ravel()
        bcs = self.bcs.ravel()
        b = rhs - self._abcs * lhs[bcs]
        b2 = b[~bcs]
        x2 = self._lu.solve(b2)
        self.lhs[~self.bcs] = x2
        self.res[self.bcs] = self._abcs.T * self.lhs.ravel() - rhs[bcs]
        return self.lhs, self.res

    def dsolve(self, *args, **kwargs):
        self.lusetup(*args, **kwargs)
        return self.lusolve()


class LinearElasticModel(Model):
    def init(self):
        d = self.domain
        b = self.domain.boundary
        # on domain nodes
        self.u = nVector(d)           # unknown displacements
        self.f = nVector(d)           # right hand side forces
        self.res = nVector(d)         # residuals
        self.bcs = nVector(d, False)  # Dirichlet boundary conditions
        # on domain integration points
        self.cijkl = gTensor4(d)      # material tensor
        self.rho = gScalar(d)         # material density
        self.gravity = gVector(d)     # gravity vector
        # on boundary integration points
        self.p = gScalar(b)           # normal pressures on boundary
        self.t = gScalar(b)           # tangential pressures on boundary

    @property
    def lhs(self):
        return self.u

    @property
    def rhs(self):
        u = self.u
        b = self.domain.boundary
        # Assemble body forces - weight
        weight = dot(self.rho, self.gravity)
        fw = lform(weight, operator(u))
        # Assemble normal boundary pressures
        npress = dot(self.p, b.normal)
        fn = lform(npress, operator(onboundary(u)))
        # Assemble tangential boundary pressures
        tpress = dot(self.t, b.tangent)
        ft = lform(tpress, operator(onboundary(u)))
        return self.f + fw + fn + ft

    @property
    def jac(self):
        # Assemble stiffness matrix
        nu = nabla(self.u)
        bu = 0.5*(nu + transpose(nu))     # small strain operator
        return qform(self.cijkl, bu, bu)  # the same trial and test

    @property
    def epsigma(self):
        du = grad(self.lhs)
        eps = 0.5*(du + transpose(du))
        sigma = tensordot(self.cijkl, eps)
        return eps, sigma

#    def residual(self, u):
#        nu = nabla(self.u)
#        bu = 0.5*(nu + transpose(nu))  # small strain operator
#        return lform(self.sigma, bu)

from fempy.geometry.shapes import Rectangle
d = Rectangle(elsize_factor=0.5).gmsh.domain(1)
m = LinearElasticModel(d)
m.cijkl[:] = LinearElastic(20000., 0.3).c(2)

m.rho[:] = 2.
m.gravity[:] = [0., -9.81]
m.p['left, right'] = 10.

m.u['top', 1] = -0.0005
m.bcs['top', 1] = True
m.bcs['bottom'] = True

u, res = m.dsolve()

# Assemble stiffness matrix
#u = nVector(d)  # trial and test vector (on the same function space 'd')
#nu = nabla(u)
#bu = 0.5*(nu + transpose(nu))  # small strain operator
#cijkl = gTensor4(d, LinearElastic(20000., 0.3).c(2))
#K = qform(cijkl, bu, bu)  # the same trial and test
#
## Assemble body forces - weight
#rho = gScalar(d, 2.)
#gravity = gVector(d, [0., -9.81])
#weight = dot(rho, gravity)
#f = lform(weight, operator(u))
#
## Assemble boundary pressure
#p = gScalar(d.boundary)
#p['left, right'] = 10.
#n = d.boundary.normal
#fp = dot(p, n)
#f += lform(fp, operator(onboundary(u)))  # u.boundary.operator
#
## Dirichlet BC's
#r = dirichlet(u)
#u['top', 1] = -0.0005
#r['top', 1] = True
#r['bottom'] = True
#
## Solve
#def residual(u):
#    u = f.factory(u.reshape(f.shape))
#    du = grad(u)
#    eps = 0.5*(du + transpose(du))
#    sigma = tensordot(cijkl, eps)
#    fr = lform(sigma, nu)
#    return fr - f
#
#from scipy.optimize import newton_krylov
#u = newton_krylov(residual, u.ravel(), verbose = 1, x_rtol=1e-8)

#def preconditioner():
#    nu = nabla(u)
#    bu = 0.5*(nu + transpose(nu))  # small strain operator
#    K = qform(cijkl, bu, bu)
#    mask = r.ravel()
#    Kt = K[mask]
#    Kt = Kt[:, mask]
#    from scipy.sparse.linalg import splu, spilu
#    ilu = spilu(Kt)
    


#class Jacobian(LinearOperator):
#    q
#
#
#class Preconditioner(LinearOperator):
#    
#    def matvec(self, f):
#        ni = d.ni(ss)[~r].ravel()  # TODO: test for tensor u
#        Kr = K[ni]
#        Kr = Kr[:, ni]
#        pu = u.copy().ravel()
#        if pre == 'ilu':
#            lu = spilu(Kr)
#        elif pre == 'lu':
#            lu = splu(Kr)
#
#        def matvec(pr):
#            pur = lu.solve(pr[~r.ravel()])
#            pu[~r.ravel()] = pur
#            return pu
#
#def preconditioner(K, bcs):
    



# Solve (linear)
#u, R = solve(K, f, u, r)
#solver = Solver(K, f, u, r)
#u, R = solver.solve()
#R = solver.residual()
#def R(u):
#    return (K*u.ravel()).reshape(u.shape)
#U, R = isolve5(R, F, u, r, K, pre='ilu', 
#               ilu_kwargs={'drop_tol':None, 'fill_factor':5}, verbose=1)

#def R(su):
#    rr = r.ravel()
#    su1 = su[rr].copy()
#    su[rr] = u[r]
#    res = K*su - F.ravel()   
#    su[rr] = su1 # recover
#    return res
#U, R = isolve4(R, u, r, K, pre='ilu', verbose=1)


# Strains and stresses
du = grad(u)
eps = 0.5*(du + transpose(du))
sigma = tensordot(m.cijkl, eps)

# View
from fempy.view import FempyView
#d.coors += u*500  # add displacements to mesh
view = FempyView(d, mesh_visible=True)
view.cell_scalars(sigma[:, 0, 1, 1], name='Syy', legend=True)
# view.point_scalars(onnodes(sigma)[:, 1, 1], name='Syy')
