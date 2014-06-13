# -*- coding: utf-8 -*-
import numpy as np


class Field(np.ndarray):
    def __new__(cls, domain, default=0., name='field'):
        tmp = np.zeros(0).view(cls)
        tmp.domain = domain
        shape = tmp.field_shape()
        obj = np.zeros(shape).view(cls)
        obj[:] = default
        obj.domain = domain
        obj.name = name
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.domain = getattr(obj, 'domain', None)
        self.name = getattr(obj, 'name', None)

    def __getitem__(self, key):
        if isinstance(key, str):
            key = self.get_group(key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)

    def field_shape(self):
        return 0

    def get_group(self, key):
        raise ValueError("No such group: %s" % key)


###
### Fields on Gauss points
###


class gField(Field):
    def get_group(self, key):
        if key in self.domain.conec.groups.keys():
            return self.domain.conec.groups[key]
        else:
            raise ValueError("No such group: %s" % key)


class gScalar(Field):
    def field_shape(self):
        d = self.domain
        return (d.nelem, d.elem.ngauss)

    def integrate(self):
        d = self.domain
        itg = np.einsum('eg, eg -> eg', self, d.gvol)
        return gScalar(itg)

    def tonodes(self):
        d = self.domain
        ongauss = self
        onelems = np.einsum('eg, ng -> en', ongauss, d.elem.nweights)
        onnodes = nScalar(d)
        np.add.at(onnodes, d.conec, onelems)
#        for con, vals in zip(d.conec, onelems):
#            onnodes[con] += vals
        return onnodes/d.ndeg  # unweighted average


class gVector(Field):
    def field_shape(self):
        d = self.domain
        return (d.nelem, d.elem.ngauss, d.ndime)

    def tonodes(self):
        d = self.domain
        ongauss = self
        onelems = np.einsum('egi, ng -> eni', ongauss, d.elem.nweights)
        onnodes = nVector(d)
        np.add.at(onnodes, d.conec, onelems)
        return onnodes/d.ndeg  # unweighted average


class gTensor(Field):
    def field_shape(self):
        d = self.domain
        return (d.nelem, d.elem.ngauss, d.ndime, d.ndime)

    def tonodes(self):
        d = self.domain
        ongauss = self
        onelems = np.einsum('egij, ng -> enij', ongauss, d.elem.nweights)
        onnodes = nTensor(d)
        np.add.at(onnodes, d.conec, onelems)
        return onnodes/d.ndeg  # unweighted average


class gTensor4(Field):
    def field_shape(self):
        d = self.domain
        return (d.nelem, d.elem.ngauss, d.ndime, d.ndime, d.ndime, d.ndime)

    def tonodes(self):
        d = self.domain
        ongauss = self
        onelems = np.einsum('egijkl, ng -> enijkl', ongauss, d.elem.nweights)
        onnodes = nTensor4(d)
        np.add.at(onnodes, d.conec, onelems)
        return onnodes/d.ndeg  # unweighted average


###
### Fields on nodes
###


class nField(Field):
    def get_group(self, key):
        if key in self.domain.coors.groups.keys():
            return self.domain.coors.groups[key]
        else:
            raise ValueError("No such group: %s" % key)


class nScalar(Field):
    def field_shape(self):
        d = self.domain
        return (d.nnode)

    def togauss(self, diff=0):
        d = self.domain
        onnodes = self
        onelems = onnodes[d.conec]
        if diff == 0:
            ongauss = np.einsum('en, gn -> eg', onelems, d.elem.gshp)
            return gScalar(d, ongauss)  # TODO: should be a view...
        elif diff == 1:
            ongauss = np.einsum('en, egnj -> egj', onelems, d.gshpd)
            return gVector(d, ongauss)
        else:
            raise NotImplemented

    def operator(self, diff=0):
        d = self.domain
        ij = np.eye(1)
        if diff == 0:
            op = d.gshp  # egn
        elif diff == 1:
            op = d.gshpd  # egnj
        else:
            raise NotImplemented
        return op


class nVector(Field):
    def field_shape(self):
        d = self.domain
        return (d.nnode, d.ndime)

    def togauss(self, diff=0):
        d = self.domain
        onnodes = self
        onelems = onnodes[d.conec]
        if diff == 0:
            ongauss = np.einsum('eni, gn -> egi', onelems, d.elem.gshp)
            return gVector(d, ongauss)
        elif diff == 1:
            ongauss = np.einsum('eni, egnj -> egij', onelems, d.gshpd)
            return gTensor(d, ongauss)
        else:
            raise NotImplemented

    def operator(self, diff=0):
        d = self.domain
        ij = np.eye(d.ndime)
        if diff == 0:
            op = np.einsum('egn, ij -> egnij', d.gshp, ij)
        elif diff == 1:
            op = np.einsum('egnk, ij -> egnijk', d.gshpd, ij)
        else:
            raise NotImplemented
        return op

class nTensor(Field):
    def field_shape(self):
        d = self.domain
        return (d.nnode, d.ndime, d.ndime)

    def togauss(self):
        d = self.domain
        onnodes = self
        onelems = onnodes[d.conec]
        ongauss = np.einsum('enij, gn -> egij', onelems, d.elem.gshp)
        return gTensor(d, ongauss)


class nTensor4(Field):
    def field_shape(self):
        d = self.domain
        return (d.nnode, d.ndime, d.ndime, d.ndime, d.ndime)

    def togauss(self):
        d = self.domain
        onnodes = self
        onelems = onnodes[d.conec]
        ongauss = np.einsum('enijkl, gn -> egijkl', onelems, d.elem.gshp)
        return gTensor4(d, ongauss)


class Fields(object):
    def __setattr__(self, name, value):
        if not isinstance(value, Field):
            raise ValueError("Only 'Field' objects can be assigned to Fields")
        object.__setattr__(self, name, value)

    def __iter__(self):
        fields = [attr for attr in dir(self)
                  if not callable(getattr(self, attr))
                  and not attr.startswith("__")]
        for f in fields:
            yield f


## Testing
#import pytest


#class TestFields(object):
#    from fempy.geometry import Rectangle
#    geometry = Rectangle()
#    domain = geometry.gmsh.domain2()
#    domain.coors.groups['ntest'] = [1, 2, 3]
#    domain.conec.groups['etest'] = [1, 2, 3]
#
#    def test_scalar(self):
#        n = nScalar(self.domain, 1.)
#        g = gScalar(self.domain, 1.)
#
#        ng = n.togauss()
#        assert np.allclose(g, ng)
#
#        gn = g.tonodes()
#        assert np.allclose(n, gn)


if __name__ == '__main__':
#    pytest.main(str(__file__) + ' -v')  # Run tests from current file
    from fempy.geometry import Rectangle
    from fempy.physics import LinearElastic
    from scipy import sparse
    from scipy.sparse.linalg import spsolve
    import pysparse, pysparse.direct


    geometry = Rectangle(elsize=0.1)
    domain = geometry.gmsh.domain2()


#    u = nVector(domain, np.random.rand(domain.nnode, domain.ndime)/100.)
#    duo = u.operator(1)  # egnkij
#    epso = 0.5*(duo + duo.transpose(0,1,2,3,5,4))  # egnijk
#    epso2 = 0.5*(duo + duo.swapaxes(-2, -1))  # egnkij
#    uo = u.operator()
#    eu = u[domain.conec]
#    gnu = np.einsum('eni, egn -> egi', eu, domain.gshp)
#    gu = np.einsum('egnij, enj -> egi', uo, eu)
#    dgu = np.einsum('egnijk, enj -> egik', duo, eu)
#    gu2 = u.togauss()
#    dgu2 = u.togauss(1)
#    u0=u
#
#    duo0 = duo

    d = domain
    b = d.boundary
    d.ndofs = 2

    ## Assemble global matrix
    duo = d.phi(1)  # egnijk
    epso = 0.5*(duo + duo.transpose(0, 1, 2, 3, 5, 4))
    cijkl = LinearElastic(E=20000., v=0.35).c(2)
#    ke = np.einsum('egmipq, pqrs, egnjrs, eg -> eminj',
#                   epso, cijkl, epso, d.gvol)  # integration
    A = np.einsum('egmipq, pqrs -> egmirs', epso, cijkl)
    B = np.einsum('egmirs, egnjrs -> egminj', A, epso)
    ke = np.einsum('egminj, eg -> eminj', B, d.gvol)

    i, j = d.eij
    i, j = i.ravel(), j.ravel()
    ker = ke.ravel()
    K = sparse.coo_matrix((ker, (i, j))).tocsr()
    K2 = pysparse.spmatrix.ll_mat(d.size, d.size)
    K2.update_add_at(ker, i, j)
    K3 = pysparse.spmatrix.ll_mat_sym(d.size, d.size)
    sym = i >= j
    K3.update_add_at(ker[sym], i[sym], j[sym])


    ## Assemble right hand side
    F = np.zeros(d.size)
    p = 10.*np.ones((b.nnode, 1))  # ni  - scalar field on boundary nodes
    f = np.einsum('egnij, eni, egk, eg -> enjk', b.phi(0, 1), p[b.conec],
                  b.normal, b.gvol) # times normal and integrated
    lr = b.egroups['left'] + b.egroups['right']
    np.add.at(F, d.ni[b.conec_[lr]].ravel(), f[lr].ravel())

    ## Dirichlet BC's
    bottom = d.ni[b.nlist_[b.ngroups['bottom']]].ravel()
    LARGE = 1./np.spacing(np.array(K[bottom, bottom])[0])
    u = np.zeros_like(bottom, dtype=float)
    F[bottom] = u * LARGE  # well we assig zeros, could be ommited
    K[bottom, bottom] = LARGE
    K2.put(LARGE, bottom, bottom)
    K3.put(LARGE, bottom, bottom)

    ## Solve
    def coo_solve():
        U = spsolve(K, F)[d.ni]
        return U

    def psp_solve_umf():
        U = np.zeros(d.size)
        UMF = pysparse.direct.umfpack.factorize(K2)
        UMF.solve(F, U)
        return U[d.ni]

    K2a = K2.to_csr()
    def psp_solve_slu():
        U = np.zeros(d.size)
        SLU = pysparse.direct.superlu.factorize(K2a)
        SLU.solve(F, U)
        return U[d.ni]

    def psp_solve_umf_sym():
        U = np.zeros(d.size)
        UMF = pysparse.direct.umfpack.factorize(K3, strategy='UMFPACK_STRATEGY_SYMMETRIC')
        UMF.solve(F, U)
        return U[d.ni]

    K3a = K3.to_csr()
    def psp_solve_slu_sym():
        U = np.zeros(d.size)
        SLU = pysparse.direct.superlu.factorize(K3a)
        SLU.solve(F, U)
        return U[d.ni]

    U = psp_solve_umf_sym()
#     View
    from fempy.view import FempyView
    view = FempyView(d.coors + U*500, d.conec, mesh_visible=True)
    view.point_scalars(np.sqrt((U**2).sum(1)), name='|u|')
#    view.cell_scalars(sigma[:, 0, 1, 1], name='Syy')
    
#    np.add.at(F, d.ni[b.])
#    f = np.einsum('egni, egj, eg -> egj', p*b.phi(0, 1), b.normal, b.gvol)
#    left = b.egroups['left']
#    F[d.ni[b.conec[left]]] += f[left]

#    left = domain.boundary.egroups['left']
#    norm = domain.boundary.normal[left]
#    
#    right = domain.boundary.egroups['right']
#
#    U = np.zeros(d.size)


#    def kcoo():  # 100x faster than lil
#        K = sparse.coo_matrix((ke.ravel(), (i.ravel(), j.ravel())))
#        K = K.tocsr()        
#    def klil():
#        ke2 = ke.reshape(d.nelem, d.esize, d.esize)    
#        K2 = sparse.lil_matrix((d.size, d.size))
#        for k in range(len(i)):
#            K2[i[k], j[k]] += ke2[k]
#        K = K2.tocsr()
    

#    u = np.random.rand(domain.nnode, domain.ndime)/100.  # ni
#    ue = u[domain.conec]  # eni
#    ug = np.einsum('egnij, eni -> egj', d.phi(0), ue)
#    ugd = np.einsum('egnijk, eni -> egjk', d.phi(1), ue)
    #ug2 = np.einsum('egn, eni -> egi', d.gshp, ue)
    #ugd2 = np.einsum('egnk, eni -> egik', d.gshpd, ue)
#    ugdo = d.phi(1)
#    epso3 = 0.5*(ugdo + ugdo.transpose(0,1,2,3,5,4))  # egnkij


#    duo = du.operator(diff=1)
#    b = 0.5*(duo + duo.transpose(0,1,2,3,5,4))

