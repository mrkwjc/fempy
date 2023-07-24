# -*- coding: utf-8 -*-
"""
Created on Sun Nov 16 13:49:09 2014

@author: mwojc
"""
from fempy.backends import  np
from fempy.fields.fields import Field


class eField(Field):
    def __new__(cls, domain, data):
        if hasattr(data, 'domain'):
            if domain is data.domain:
                if isinstance(data, eField):
                    return data
                else:
                    from fempy.fields.operators import onelems
                    return onelems(data)
        ne = domain.nelem
        nd = domain.ndime
        data = np.asarray(data)
        prefix = 1
        if not data.shape[:prefix] == (ne,):
            default = data
            data = np.empty((ne,) + data.shape, dtype=data.dtype)
            data[:] = default
        # Field factory
        sshape = data.shape[prefix:]
        if sshape == ():
            cls = eScalar
        elif len(sshape) == 1 and sshape == (nd,):
            cls = eVector
        elif len(sshape) == 1 and sshape != (nd,):
            cls = eList
        elif len(sshape) == 2 and sshape == (nd,)*2:
            cls = eTensor
        elif len(sshape) == 2 and sshape != (nd,)*2:
            cls = eMatrix
        elif sshape == (nd,)*3:
            cls = eTensor3
        elif sshape == (nd,)*4:
            cls = eTensor4
        else:
            pass
        #
        f = Field.__new__(cls, data, prefix=prefix)
        f.domain = domain
        return f

    def __array_finalize__(self, field):
        if field is None:
            return
        Field.__array_finalize__(self, field)
        self.domain = getattr(field, 'domain', None)

    @property
    def average(self):
        IDX = 'IJKLMNOPQR'[:self.prefix]
        idx = 'ijklmnopqr'[:self.sufix]
        subs = f'{IDX}{idx},{IDX}->{idx}'
        jvol = self.domain.evol
        vol = self.domain.vol
        return np.einsum(subs, self, jvol)/vol

    @property
    def groups(self):
        return self.domain.egroups

    @property
    def onnodes(self):
        from fempy.fields import operators
        return operators.onnodes(self)
    n = onnodes

    @property
    def onelems(self):
        from fempy.fields import operators
        return operators.onelems(self)
    e = onelems

    @property
    def ongauss(self):
        from fempy.fields import operators
        return operators.ongauss(self)
    eg = ongauss

    @property
    def onconec(self):
        from fempy.fields import operators
        return operators.onconec(self)
    en = onconec

    @property
    def onfaces(self):
        from fempy.fields import operators
        return operators.onfaces(self)
    f = onfaces

    @property
    def onboundary(self):
        from fempy.fields import operators
        return operators.onboundary(self)
    b = onboundary

    def factory(self, data):
        if data is None:
            data = np.zeros(self.sshape)
        return eField(self.domain, data)

    def copy(self):
        copied_data = self.field.copy()
        return eField(self.domain, copied_data)

    def subfield(self, key):
        subdomain = self.domain[key]
        subdata = self[key]
        return eField(subdomain, subdata)

    def preview(self, name=None):
        from fempy.geometry.gmsh_io import preview_field
        preview_field(self, name=name)


class eScalar(eField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        if data is None:
            data = np.zeros((ne,))
        data = np.asarray(data)
        assert data.shape == (ne,) or data.shape == ()
        return eField.__new__(cls, domain, data)


class eList(eField):
    def __new__(cls, domain, data):
        ne = domain.nelem
        if isinstance(data, int):
            data = np.zeros((ne, data))
        else:
            data = np.asarray(data)
            assert len(data.shape) in (1, 2)
            if len(data.shape) == 2:
                assert data.shape[0] == ne
        return eField.__new__(cls, domain, data)


class eVector(eList):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, nd)
        assert data.shape == (ne, nd) or data.shape == (nd,)
        return eField.__new__(cls, domain, data)


class eMatrix(eField):
    def __new__(cls, domain, data):
        ne = domain.nelem
        if isinstance(data, int):
            data = np.zeros((ne, data, data))
        else:
            data = np.asarray(data)
            assert len(data.shape) in (1, 2, 3)
            if len(data.shape) == 1:
                assert data.dtype == int and data.shape[0] == 2
                data = np.zeros(tuple(np.asnumpy(data)))  ## CC asnumpy
            if len(data.shape) == 3:
                assert data.shape[0] == ne
        return eField.__new__(cls, domain, data)


class eTensor(eMatrix):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd))
        assert data.shape == (ne, nd, nd) or data.shape == (nd,)*2
        return eField.__new__(cls, domain, data)


class eTensor3(eField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, nd, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd, nd))
        assert data.shape == (ne, nd, nd, nd) or data.shape == (nd,)*3
        return eField.__new__(cls, domain, data)


class eTensor4(eField):
    def __new__(cls, domain, data=None):
        ne = domain.nelem
        nd = domain.ndime
        if data is None:
            data = np.zeros((ne, nd, nd, nd, nd))
        data = np.asarray(data)
        if data.shape == ():
            data = np.tile(data, (nd, nd, nd, nd))
        assert data.shape == (ne, nd, nd, nd, nd) or data.shape == (nd,)*4
        return eField.__new__(cls, domain, data)


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
