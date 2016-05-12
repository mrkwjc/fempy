# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 11:15:18 2014

@author: mwojc
"""
import numpy as np
from fempy.fields.operators import onnodes, onelems, ongauss, onboundary
from fempy.fields.operators import grad, integrate, lform, qform
from fempy.fields.operators import operator, nabla
from fempy.fields.nfields import nField, nScalar, nVector, nList
from fempy.fields.nfields import nTensor, nMatrix, nTensor3, nTensor4
from fempy.fields.gfields import gField, gScalar, gVector, gList
from fempy.fields.gfields import gTensor, gMatrix, gTensor3, gTensor4
from fempy.testing import testdata


class SimpleDomain2D(object):
    """
      6 __7__ 8
       |\ |\ |
      3|_\4_\|5
       |\ |\ |
       |_\|_\|
      0   1   2

    """
    from fempy.domain import Curve2D, Surface
    coors = np.array([[0., 0], [1, 0], [2, 0], [0, 1], [1, 1], [2, 1], [0, 2],
                      [1, 2], [2, 2]], dtype=float)
    conec = np.array([[0, 1, 3], [1, 4, 3], [1, 2, 4], [2, 5, 4], [3, 4, 6],
                      [4, 7, 6], [4, 5, 7], [5, 8, 7]])
    bconec = np.array([[0, 1], [1, 2], [2, 5], [5, 8], [8, 7], [7, 6], [6, 3],
                       [3, 0]])

    boundary = Curve2D(coors, bconec, 'line2', ngroups={'right': [2, 5, 8]},
                                               egroups={'topn':[4, 5]})
    domain = Surface(coors, conec, 'tria3', egroups={'tope': [4,5,6,7]},
                     boundary=boundary)
    topboundary = boundary['topn']
    topdomain = domain['tope']
    topdomain.boundary = topboundary


class Test_Operators_nField:
    coors = np.loadtxt(testdata + 'paraboloid6n.coors')
    conec = np.loadtxt(testdata + 'paraboloid6n.conec', dtype=int)
    from fempy.domain import Surface3D
    domain = Surface3D(coors, conec, 'tria6')

    def get_fields(self):
        d = self.domain
        s = nScalar(d)
        v = nVector(d)
        l = nList(d, [1, 2, 3, 4, 5])
        t = nTensor(d)
        m = nMatrix(d, (2, 3))
        t3 = nTensor3(d)
        t4 = nTensor4(d, 1.)
        gf = m.view(nField)
        return s, v, l, t, m, t3, t4, gf

    def get_dims(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime
        ng = d.etype.ngauss
        ne = d.nelem
        return nn, nd, ne, ng

    def test_onboundary(self):
        d = SimpleDomain2D().domain
        u = nVector(d, 1.)
        ub = nVector(d.boundary, 1.)
        np.allclose(onboundary(u), ub)

    def test_onnodes(self):
        nn, nd, ne, ng = self.get_dims()
        fields = self.get_fields()

        for f in fields:
            assert np.allclose(f, onnodes(f))

    def test_ongauss(self):
        nn, nd, ne, ng = self.get_dims()
        fields = self.get_fields()
        s, v, l, t, m, t3, t4, gf = [ongauss(f) for f in fields]

        assert s.shape == (ne, ng)
        assert v.shape == (ne, ng, nd)
        assert l.shape == (ne, ng, 5)
        assert t.shape == (ne, ng, nd, nd)
        assert m.shape == (ne, ng, 2, 3)
        assert t3.shape == (ne, ng, nd, nd, nd)
        assert t4.shape == (ne, ng, nd, nd, nd, nd)
        assert type(s) == gScalar
        assert type(v) == gVector
        assert type(l) == gList
        assert type(t) == gTensor
        assert type(m) == gMatrix
        assert type(t3) == gTensor3
        assert type(t4) == gTensor4

        assert np.allclose(t4, 1.)

    def test_grad(self):
        nn, nd, ne, ng = self.get_dims()
        fields = self.get_fields()
        s, v, l, t, m, t3, t4, gf = [grad(f) for f in fields]

        assert s.shape == (ne, ng, nd)
        assert v.shape == (ne, ng, nd, nd)
        assert l.shape == (ne, ng, 5, nd)
        assert t.shape == (ne, ng, nd, nd, nd)
        assert m.shape == (ne, ng, 2, 3, nd)
        assert t3.shape == (ne, ng, nd, nd, nd, nd)
        assert t4.shape == (ne, ng, nd, nd, nd, nd, nd)
        assert type(s) == gVector
        assert type(v) == gTensor
        assert type(l) == gMatrix
        assert type(t) == gTensor3
        assert type(m) == gField
        assert type(t3) == gTensor4
        assert type(t4) == gField

        assert np.allclose(t4, 0.)

    def test_integrate(self):
        nn, nd, ne, ng = self.get_dims()
        fields = self.get_fields()
        s, v, l, t, m, t3, t4, gf = [integrate(grad(f)) for f in fields]

        assert s.shape == (nn,)
        assert v.shape == (nn, nd)
        assert l.shape == (nn, 5)
        assert t.shape == (nn, nd, nd)
        assert m.shape == (nn, 2, 3)
        assert t3.shape == (nn, nd, nd, nd)
        assert t4.shape == (nn, nd, nd, nd, nd)
        assert type(s) == nScalar
        assert type(v) == nVector
        assert type(l) == nList
        assert type(t) == nTensor
        assert type(m) == nMatrix
        assert type(t3) == nTensor3
        assert type(t4) == nTensor4

        assert np.allclose(t4, 0.)
        assert np.allclose(integrate(t4).sum(), 0.)

    def test_operator(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4, gf = self.get_fields()

        for f in s, v, l, t, m, t3, t4:
            f[:] = np.random.rand(*f.shape)
            i = 'ijklmopq'[:f.sufix]
            j = 'rstuvwxy'[:f.sufix]
            feg = np.einsum('egn%s%s,en%s->eg%s' % (i, j, j, i),
                            operator(f), onelems(f))
            assert np.allclose(feg, ongauss(f))

    def test_nabla(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4, gf = self.get_fields()

        for f in s, v, l, t, m, t3, t4:
            i = 'ijklmopq'[:f.sufix]
            j = 'rstuvwxy'[:f.sufix]
            fegk = np.einsum('egn%s%sd,en%s->eg%sd'
                             % (i, j, j, i), nabla(f), onelems(f))
            assert np.allclose(fegk, grad(f))

    def test_lform(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4, gf = self.get_fields()

        s[:] = 1.
        assert np.allclose(lform(s).sum(), s.domain.vol)
        v[:] = 1.
        assert np.allclose(lform(v).sum(), v.domain.vol*nd)
        t[:] = 1.
        assert np.allclose(lform(t).sum(), t.domain.vol*nd**2)
        l[:] = 1.
        assert np.allclose(lform(l).sum(), l.domain.vol*5)
        m[:] = 1.
        assert np.allclose(lform(m).sum(), m.domain.vol*6)
        #assert type(lform(m)) == nMatrix
        t3[:] = 1.
        assert np.allclose(lform(t3).sum(), t3.domain.vol*nd**3)
        t4[:] = 1.
        assert np.allclose(lform(t4).sum(), t4.domain.vol*nd**4)

        v[:] = np.random.rand(*v.shape)
        V = lform(v)
        r = V.sum(0)
        for i in range(nd):
            s[:] = v[..., i]
            assert np.allclose(lform(s).sum(), r[i])

    def test_qform(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4, gf = self.get_fields()

        u = nabla(s)
        A = t
        K = qform(A, u)
        assert K.shape == (nn,)*2

        u = nabla(v)
        A = t4
        K = qform(A, u)
        assert K.shape == (nn*nd,)*2

        u = nabla(t)
        A = gField(t.domain, np.random.rand(*(nd,)*6))  # sixth order
        K = qform(A, u)
        assert K.shape == (nn*nd*nd,)*2


class Test_Operators_gField:
    coors = np.loadtxt(testdata + 'paraboloid6n.coors')
    conec = np.loadtxt(testdata + 'paraboloid6n.conec', dtype=int)
    from fempy.domain import Surface3D
    domain = Surface3D(coors, conec, 'tria6')

    def get_fields(self):
        d = self.domain
        s = gScalar(d)
        v = gVector(d)
        l = gList(d, [1, 2, 3, 4, 5])
        t = gTensor(d)
        m = gMatrix(d, (2, 3))
        t3 = gTensor3(d)
        t4 = gTensor4(d, 1.)
        return s, v, l, t, m, t3, t4

    def get_dims(self):
        d = self.domain
        nn = d.nnode
        nd = d.ndime
        ng = d.etype.ngauss
        ne = d.nelem
        return nn, nd, ne, ng

    def test_ongauss(self):
        nn, nd, ne, ng = self.get_dims()
        fields = self.get_fields()

        for f in fields:
            assert np.allclose(f, ongauss(f))

    def test_onnodes(self):
        nn, nd, ne, ng = self.get_dims()
        fields = self.get_fields()
        s, v, l, t, m, t3, t4 = [onnodes(f) for f in fields]

        assert s.shape == (nn,)
        assert v.shape == (nn, nd)
        assert l.shape == (nn, 5)
        assert t.shape == (nn, nd, nd)
        assert m.shape == (nn, 2, 3)
        assert t3.shape == (nn, nd, nd, nd)
        assert t4.shape == (nn, nd, nd, nd, nd)
        assert type(s) == nScalar
        assert type(v) == nVector
        assert type(l) == nList
        assert type(t) == nTensor
        assert type(m) == nMatrix
        assert type(t3) == nTensor3
        assert type(t4) == nTensor4

        assert np.allclose(t4, 1.)

    def test_integrate(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4 = self.get_fields()
        v, t, t4 = [integrate(f) for f in (v, t, t4)]

        assert v.shape == (nn,)
        assert t.shape == (nn, nd)
        assert t4.shape == (nn, nd, nd, nd)
        assert type(v) == nScalar
        assert type(t) == nVector
        assert type(t4) == nTensor3

        assert np.allclose(t4.sum(), 0)

    def test_assemble(self):
        sd = SimpleDomain2D()
        u = nVector(sd.domain)
        cijkl = gTensor4(sd.domain, 1.)
        K1 = qform(cijkl, nabla(u))
        ut = nVector(sd.topdomain)
        cijklt = gTensor4(sd.topdomain, 1.)
        K2 = qform(cijklt, nabla(ut))
        ub = nVector(sd.boundary)
        cijklb = gTensor4(sd.boundary, 1.)
        K3 = qform(cijklb, nabla(ub))
        K = K1 + K2 + K3
        assert K.shape == (18, 18)

    def test_assemble_subdomain(self):
        sd = SimpleDomain2D()
        # CHANGE SUPERDOMAIN AGINST WHICH THINGS ARE ASSEMBLED
        sd.topdomain.superdomain = sd.topdomain
        ut = nVector(sd.topdomain)
        cijklt = gTensor4(sd.topdomain, 1.)
        K2 = qform(cijklt, nabla(ut))
        ub = nVector(sd.topdomain.boundary)
        cijklb = gTensor4(sd.topdomain.boundary, 1.)
        K3 = qform(cijklb, nabla(ub))
        K = K2 + K3
        assert K.shape == (12, 12)




#    def test_n(self):
#        nn, nd, ne, ng = self.get_dims()
#        s, v, l, t, m, t3, t4 = self.get_fields()
#
#        assert type(s.n) == nScalar
#        assert type(l.n) == nList
#        assert np.allclose(l.n[0], [1, 2, 3, 4, 5.])
#
#    def test_eg_egk(self):
#        nn, nd, ne, ng = self.get_dims()
#        s, v, l, t, m, t3, t4 = self.get_fields()
#
#        assert s.eg.shape == (ne, ng)
#        assert v.eg.shape == (ne, ng, nd)
#        assert l.eg.shape == (ne, ng, 5)
#        assert t.eg.shape == (ne, ng, nd, nd)
#        assert m.eg.shape == (ne, ng, 2, 3)
#        assert t3.eg.shape == (ne, ng, nd, nd, nd)
#        assert t4.eg.shape == (ne, ng, nd, nd, nd, nd)
#        assert type(s.eg) == gScalar
#        assert type(v.eg) == gVector
#        assert type(l.eg) == gList
#        assert type(t.eg) == gTensor
#        assert type(m.eg) == gMatrix
#        assert type(t3.eg) == gTensor3
#        assert type(t4.eg) == gTensor4
#
#        assert s.egk.shape == (ne, ng, nd)
#        assert v.egk.shape == (ne, ng, nd, nd)
#        assert l.egk.shape == (ne, ng, 5, nd)
#        assert t.egk.shape == (ne, ng, nd, nd, nd)
#        assert m.egk.shape == (ne, ng, 2, 3, nd)
#        assert t3.egk.shape == (ne, ng, nd, nd, nd, nd)
#        assert t4.egk.shape == (ne, ng, nd, nd, nd, nd, nd)
#        assert type(s.egk) == gVector
#        assert type(v.egk) == gTensor
#        assert type(l.egk) == gMatrix
#        assert type(t.egk) == gTensor3
#        assert type(m.egk) == gField
#        assert type(t3.egk) == gTensor4
#        assert type(t4.egk) == gField
#
#        assert np.allclose(t4.eg, 1.)
#        assert np.allclose(t4.egk, 0.)

#    def test_egn_egnk(self):
#        nn, nd, ne, ng = self.get_dims()
#        s, v, l, t, m, t3, t4 = self.get_fields()
#
#        for f in s, v, l, t, m, t3, t4:
#            f = onnodes(f)
#            f.egn.shape == f.shape + f.sshape
#            f.egnk == f.shape + f.sshape + (nd,)

#    def test_lform(self):
#        nn, nd, ne, ng = self.get_dims()
#        s, v, l, t, m, t3, t4 = self.get_fields()
#
#        s[:] = 1.
#        assert np.allclose(lform(s).sum(), s.domain.vol)
#        v[:] = 1.
#        assert np.allclose(lform(v).sum(), v.domain.vol*nd)
#        t[:] = 1.
#        assert np.allclose(lform(t).sum(), t.domain.vol*nd**2)
#        l[:] = 1.
#        assert np.allclose(lform(l).sum(), l.domain.vol*5)
#        m[:] = 1.
#        assert np.allclose(lform(m).sum(), m.domain.vol*6)
#        assert type(lform(m)) == nMatrix
#        t3[:] = 1.
#        assert np.allclose(lform(t3).sum(), t3.domain.vol*nd**3)
#        t4[:] = 1.
#        assert np.allclose(lform(t4).sum(), t4.domain.vol*nd**4)
#
#        v[:] = np.random.rand(*v.shape)
#        V = lform(v)
#        r = V.sum(0)
#        for i in range(nd):
#            s[:] = v[..., i]
#            np.allclose(lform(s).sum(), r[i])
#
#    def test_qform(self):
#        nn, nd, ne, ng = self.get_dims()
#        s, v, l, t, m, t3, t4 = self.get_fields()
#
#        u = nabla(s)
#        A = t
#        K = qform(A, u)
#        assert K.shape == (nn,)*2
#
#        u = nabla(v)
#        A = t4
#        K = qform(A, u)
#        assert K.shape == (nn*nd,)*2
#
#        u = nabla(t)
#        A = gField(t.domain, np.random.rand(*(nd,)*6))  # sixth order
#        K = qform(A, u)
#        assert K.shape == (nn*nd*nd,)*2


if __name__ == '__main__':
    import pytest
    pytest.main(str(__file__) + ' -v')  # Run tests from current file
