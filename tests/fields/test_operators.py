# -*- coding: utf-8 -*-
"""
Created on Wed Nov 19 11:15:18 2014

@author: mwojc
"""
import numpy as np
from fempy.fields.nfields import nField, nScalar, nVector, nList
from fempy.fields.nfields import nTensor, nMatrix, nTensor3, nTensor4
from fempy.fields.gfields import gField, gScalar, gVector, gList
from fempy.fields.gfields import gTensor, gMatrix, gTensor3, gTensor4
from fempy.testing import testdata


# TODO: Rewrite with operators which are called in fields.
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

    def test_eg_egk(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4, gf = self.get_fields()
        lv = nList(self.domain, [1, 2, 3])
        mt = nMatrix(self.domain, (3, 3))

        assert s.eg.shape == (ne, ng)
        assert v.eg.shape == (ne, ng, nd)
        assert l.eg.shape == (ne, ng, 5)
        assert t.eg.shape == (ne, ng, nd, nd)
        assert m.eg.shape == (ne, ng, 2, 3)
        assert t3.eg.shape == (ne, ng, nd, nd, nd)
        assert t4.eg.shape == (ne, ng, nd, nd, nd, nd)
        assert type(s.eg) == gScalar
        assert type(v.eg) == gVector
        assert type(l.eg) == gList
        assert type(lv.eg) == gList
        assert type(t.eg) == gTensor
        assert type(m.eg) == gMatrix
        assert type(mt.eg) == gMatrix
        assert type(t3.eg) == gTensor3
        assert type(t4.eg) == gTensor4

        assert s.egk.shape == (ne, ng, nd)
        assert v.egk.shape == (ne, ng, nd, nd)
        assert l.egk.shape == (ne, ng, 5, nd)
        assert t.egk.shape == (ne, ng, nd, nd, nd)
        assert m.egk.shape == (ne, ng, 2, 3, nd)
        assert t3.egk.shape == (ne, ng, nd, nd, nd, nd)
        assert t4.egk.shape == (ne, ng, nd, nd, nd, nd, nd)
        assert type(s.egk) == gVector
        assert type(v.egk) == gTensor
        assert type(l.egk) == gMatrix
        assert type(lv.egk) == gMatrix
        assert type(t.egk) == gTensor3
        assert type(m.egk) == gField
        assert type(mt.egk) == gField
        assert type(t3.egk) == gTensor4
        assert type(t4.egk) == gField

        assert np.allclose(t4.eg, 1.)
        assert np.allclose(t4.egk, 0.)

    def test_egn_egnk(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4, gf = self.get_fields()

        for f in s, v, l, t, m, t3, t4:
            f[:] = np.random.rand(*f.shape)
            i = 'ijklmopq'[:f.sufix]
            j = 'rstuvwxy'[:f.sufix]
            feg = np.einsum('egn%s%s,en%s->eg%s' % (i, j, j, i), f.egn, f.en)
            np.allclose(feg, f.eg)

        for f in s, v, l, t, m, t3, t4:
            i = 'ijklmopq'[:f.sufix]
            j = 'rstuvwxy'[:f.sufix]
            fegk = np.einsum('egn%s%sd,en%s->eg%sd'
                             % (i, j, j, i), f.egnk, f.en)
            np.allclose(fegk, f.egk)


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

    def test_n(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4 = self.get_fields()

        assert type(s.n) == nScalar
        assert type(l.n) == nList
        assert np.allclose(l.n[0], [1, 2, 3, 4, 5.])

    def test_egn_egnk(self):
        nn, nd, ne, ng = self.get_dims()
        s, v, l, t, m, t3, t4 = self.get_fields()

        for f in s, v, l, t, m, t3, t4:
            f.egn.shape == f.shape + f.sshape
            f.egnk == f.shape + f.sshape + (nd,)


if __name__ == '__main__':
    import pytest
    pytest.main(str(__file__) + ' -v')  # Run tests from current file
