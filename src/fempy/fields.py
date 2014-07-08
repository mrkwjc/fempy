# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import numpy as np


class Field(np.ndarray):
    def __new__(cls, domain, default=0., fshape=None, where='nodes'):
        default = np.asarray(default)
        if where == 'nodes':
            shape = (domain.nnode,)
        if where == 'elems':
            shape = (domain.nelem,)
        if where == 'gauss':
            shape = (domain.nelem, domain.etype.ngauss)
        # Create object
        if fshape is None:
            fshape = default.shape
        if len(fshape) >= len(shape):
            if fshape[0:len(shape)] == shape:
                shape = fshape
            else:
                shape = shape + fshape
        else:
            shape = shape + fshape
        obj = np.zeros(shape, dtype=default.dtype).view(cls)
        try:
            obj[:] = default
        except:
            raise ValueError("Wrong data shape")
        obj.domain = domain
        return obj

    def __array_finalize__(self, obj):
        if obj is None:
            return
        self.domain = getattr(obj, 'domain', None)


class nField(Field):
    def __new__(cls, domain, default=0., fshape=None):
        return Field.__new__(cls, domain, default, fshape, where='nodes')

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self.domain.ngroups.keys():
                key = self.domain.ngroups[key]
            else:
                raise ValueError("No such group: %s" % key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)
        ### TODO: get subdomain here?

    @property
    def fshape(self):
        return self.shape[1:]

    @property
    def en(self):
        conec = self.domain.lconec
        return self[conec]

    @property
    def eg(self):
        # gshp = domain.etype.gshp
        gshp = self.domain.gshp
        return np.einsum('egn,en...->eg...', gshp, self.en)

    @property
    def egk(self):
        gshpd = self.domain.gshpd
        return np.einsum('egnk,en...->eg...k', gshpd, self.en)


class nScalar(nField):
    def __new__(cls, domain, default=0.):
        fshape = ()
        return nField.__new__(cls, domain, default, fshape)

    @property
    def egn(self):
        gshp = self.domain.gshp
        return gshp

    @property
    def egnk(self):
        gshpd = self.domain.gshpd
        return gshpd


class nVector(nField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)
        return nField.__new__(cls, domain, default, fshape)

    @property
    def egnij(self):
        gshp = self.domain.gshp
        ij = np.eye(self.domain.ndime)
        return np.einsum('egn, ij -> egnij', gshp, ij)

    @property
    def egnijk(self):
        gshpd = self.domain.gshpd
        ij = np.eye(self.domain.ndime)
        return np.einsum('egnk, ij -> egnijk', gshpd, ij)

    @property
    def egnikj(self):
        # convenience property
        return self.egnijk.transpose(0, 1, 2, 3, 5, 4)


class nTensor(nField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)*2
        return nField.__new__(cls, domain, default, fshape)

    @property
    def egnijpq(self):
        gshp = self.domain.gshp
        nd = self.domain.ndime
        ijpq = np.eye(nd**2).reshape((nd,)*4)
        return np.einsum('egn, ijpk -> egnijpq', gshp, ijpq)

    @property
    def egnijpqk(self):
        gshpd = self.domain.gshpd
        nd = self.domain.ndime
        ijpq = np.eye(nd**2).reshape((nd,)*4)
        return np.einsum('egnk, ijpq -> egnijpqk', gshpd, ijpq)


class nTensor3(nField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)*3
        return nField.__new__(cls, domain, default, fshape)


class nTensor4(nField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)*4
        return nField.__new__(cls, domain, default, fshape)


###############################################################################
class gField(Field):
    def __new__(cls, domain, default=0., fshape=None):
        return Field.__new__(cls, domain, default, fshape, where='gauss')

    def __getitem__(self, key):
        if isinstance(key, str):
            if key in self.domain.egroups.keys():
                key = self.domain.egroups[key]
            else:
                raise ValueError("No such group: %s" % key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)
        ### TODO: get subdomain here?

    @property
    def fshape(self):
        return self.shape[2:]


class gScalar(gField):
    def __new__(cls, domain, default=0.):
        fshape = ()
        return gField.__new__(cls, domain, default, fshape)

    @property
    def n(self):  # recovery from gauss to nodes
        nweights = self.domain.etype.nweights
        en = np.einsum('eg, ng -> en', self, nweights)
        nfield = nScalar(self.domain, fshape=self.fshape)
        np.add.at(nfield, domain.en, en)  # assemble
        nfield = np.einsum('n,n->n', 1./self.domain.ndeg, nfield)
        return nfield


class gVector(gField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)
        return gField.__new__(cls, domain, default, fshape)

    @property
    def n(self):  # recovery from gauss to nodes
        nweights = self.domain.etype.nweights
        en = np.einsum('egi, ng -> eni', self, nweights)
        nfield = nVector(self.domain, fshape=self.fshape)
        np.add.at(nfield, domain.en, en)  # assemble
        nfield = np.einsum('n,ni->ni', 1./self.domain.ndeg, nfield)
        return nfield


class gTensor(gField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)*2
        return gField.__new__(cls, domain, default, fshape)

    @property
    def n(self):  # recovery from gauss to nodes
        nweights = self.domain.etype.nweights
        en = np.einsum('egij, ng -> enij', self, nweights)
        nfield = nTensor(self.domain, fshape=self.fshape)
        np.add.at(nfield, domain.en, en)  # assemble
        nfield = np.einsum('n,nij->nij', 1./self.domain.ndeg, nfield)
        return nfield


class gTensor3(gField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)*3
        return gField.__new__(cls, domain, default, fshape)

    @property
    def n(self):  # recovery from gauss to nodes
        nweights = self.domain.etype.nweights
        en = np.einsum('egijp, ng -> enijp', self, nweights)
        nfield = nTensor3(self.domain, fshape=self.fshape)
        np.add.at(nfield, domain.en, en)  # assemble
        nfield = np.einsum('n,nijp->nijp', 1./self.domain.ndeg, nfield)
        return nfield


class gTensor4(gField):
    def __new__(cls, domain, default=0.):
        fshape = (domain.ndime,)*4
        return gField.__new__(cls, domain, default, fshape)

    @property
    def n(self):  # recovery from gauss to nodes
        nweights = self.domain.etype.nweights
        en = np.einsum('egijpq, ng -> enijpq', self, nweights)
        nfield = nTensor4(self.domain, fshape=self.fshape)
        np.add.at(nfield, domain.en, en)  # assemble
        nfield = np.einsum('n,nijpq->nijpq', 1./self.domain.ndeg, nfield)
        return nfield


if __name__ == '__main__':
#    class DummyDomain(object):
#        nnode=100
#        ngroups = {'a':[0,1,2]}
#    domain = DummyDomain()
    from fempy.geometry import Rectangle
    domain = Rectangle().gmsh.domain()
    s = nScalar(domain)
    v = nVector(domain)
    g = gVector(domain)
