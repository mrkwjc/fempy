# -*- coding: utf-8 -*-
"""
Created on Fri Feb 10 11:07:43 2017

@author: mwojc
"""
from fempy.compat import collections
import numpy as np
import fempy.domain.tools as tools


class LocalIndex(collections.abc.MutableMapping):
    def __init__(self, n):
        self.n = n
        self.loc = {}
        self.glb = None

    def __setitem__(self, key, value):
        if not tools.is_valid_variable_name(key):
            raise KeyError("Key not allowed: '%s'" % key)
        self.loc[key] = self._nums(value)
        if self.glb is not None:
            self.glb.clear_caches(key, loc=True)

    def __getitem__(self, key):
        if not isinstance(key, str):
            return self._bool(key)
        return self._bool(self.loc[key])

    def __delitem__(self, key):
        del self.loc[key]

    def __iter__(self):
        return iter(self.loc)

    def __len__(self):
        return len(self.loc)

    def _bool(self, value):
        # if isinstance(value, np.ndarray) and value.dtype == np.bool and \
        #         len(value) == self.n and len(value.shape) == 1:
        #     return value
        msk = np.zeros(self.n, dtype=bool)
        if not isinstance(value, slice):
            value = np.asarray(value).ravel()
            if value.dtype != np.bool and value.dtype != np.int:
                value = value.astype(np.int)
        msk[value] = True
        return msk

    def _nums(self, value):
        nums = np.nonzero(self._bool(value))[0]
        return nums


class HierarchicalIndex(LocalIndex):
    """ Hierarchical index """
    def __init__(self, parent, lst=None, **kwargs):
        if isinstance(parent, int):
            N = parent
            n, lst, pos, msk = tools.renumbering_data(N, lst)
            self.root = self
            is_superroot = kwargs.get('is_superroot', False)
            if n == N and is_superroot:
                parent = LocalIndex(n)
                parent.childs = []
                self.superroot = self
            else:
                kwargs['is_superroot'] = True
                parent = self.__class__(N, **kwargs)
                parent.root = self.root
                self.superroot = parent.superroot
        else:
            n, lst, pos, msk = tools.renumbering_data(parent.n, lst)
            self.root = parent.root
            self.superroot = parent.superroot
        self.parent = parent
        self.childs = []
        self.parent.childs += [self]
        self.local = LocalIndex(n)
        self.n, self.lst, self.pos, self.msk = n, lst, pos, msk
        self.N = len(msk)
        self.cache = {}

    def clear_caches(self, key=None, loc=False):
        base = self.superroot if not loc else self
        for child in base.childs_walk(include_self=True):
            if key is None:
                child.cache.clear()
            else:
                knames = tools.get_names_from_expression(key)
                cachenames = [(k, tools.get_names_from_expression(k))
                              for k in child.cache.keys()]
                for kname in knames:
                    if kname not in child.local:
                        for k, cnames in cachenames:
                            if kname in cnames:
                                child.cache.pop(k)  # remove
                                break
                    else:
                        if loc and child is self:
                            child.cache.pop(k)  # remove
                            break

    def childs_walk(self, include_self=False):
        childs = [self] if include_self else self.childs
        for child in childs:
            for c in child.childs_walk():
                yield c
            else:
                yield child

    def parents_walk(self):
        parent = self
        while parent is not parent.superroot:
            parent = parent.parent
            yield parent

    @property
    def hierarchy(self):
        h = [self]
        while not h[0] is h[0].superroot:
            h = [h[0].parent] + h
        return h

    @property
    def is_superroot(self):
        return self is self.superroot

    @property
    def is_root(self):
        return self is self.root

    def __setitem__(self, key, value):
        self.parent[key] = self.lst[self._bool(value)]
        # self.clear_caches(key)

    def __getitem__(self, key):
        v = None
        if isinstance(key, str):
            v = self.cache.get(key, None)
        v = self.local.get(key, None) if v is None else v
        return self.parent[key][self.msk] if v is None else v

    def __delitem__(self, key):
        self.local.pop(key, None)
        self.parent.pop(key, None)

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

#    def __del__(self):
#        print 'aaa'
#        try:
#            super(self.__class__, self).__del__()
#        except AttributeError:
#            pass

#    def cleanup(self):
#        # Clean up in childs
#        for c in self.childs_walk():
#            c.parent = None
#            if self.is_root:
#                c.root = None
#            if self.is_superroot:
#                c.root = None
#                c.superroot = None
#            c.childs = []
#        # Clean in self and parents
#        self.childs = []
#        self.parent.childs.remove(self)
#        if self.is_root:
#            self.root = None
#            for p in self.parents_walk():
#                p.root = None
#        if self.is_superroot:
#            self.root = None
#            self.superroot = None

#    def __repr__(self):
#        return dict(self.items()).__repr__()

    def keys(self):
        return list(set(list(self.local.keys()) + list(self.parent.keys())))

    def subindex(self, key=None):
        lst = np.nonzero(self[key])[0] if key is not None else None
        return self.__class__(self, lst)

    def onroot(self, lst=None, superroot=False):
        root = self.root if not superroot else self.superroot
        lst = np.arange(self.n) if lst is None else lst
        self['__tmp__'] = lst
        v = root['__tmp__']
        del root['__tmp__']
        return v

    def onloc(self, lst, superroot=False):
        root = self.root if not superroot else self.superroot
        root['__tmp__'] = lst
        v = self['__tmp__']
        del root['__tmp__']
        return v

    def onsuperroot(self, lst=None):
        return self.onroot(lst, superroot=True)

    def onsuperloc(self, lst=None):
        return self.onloc(lst, superroot=True)

    def on(self, other):
        assert self.superroot is other.superroot
        return other.onsuperloc(self.onsuperroot())

    def key_levels(self, key):
        """Returns list which is True if key is set on the hierarchy level"""
        klst = []
        for i, h in enumerate(self.hierarchy):
            if i == 0:
                torf = (key in h.local) or (key in h.parent)
            else:
                torf = key in h.local
            klst += [torf]
        return klst


class NIndex(HierarchicalIndex):
    def __init__(self, coors, conec=None, domain=None, **kwargs):
        if isinstance(coors, (NIndex, int, np.int)):
            super(NIndex, self).__init__(coors, conec, **kwargs)
        else:
            super(NIndex, self).__init__(len(coors), conec, **kwargs)
            self.superroot._coors = np.asarray(coors, dtype=float)
        self.domain = domain
        self.cache = {}

    @property
    def coors(self):
        if self.is_superroot:
            return self._coors
        return self.parent.coors[self.msk]  # get it from root directly?

    def coors_update(self, disp):
        self.superroot.coors[self.onsuperroot()] += disp


class EIndex(HierarchicalIndex):
    def __init__(self, conec, lst=None, **kwargs):
        if isinstance(conec, (EIndex, int, np.int)):
            super(EIndex, self).__init__(conec, lst, **kwargs)
        else:
            # lst = tools.unique_rows(conec, sort=True, strict=False)
            super(EIndex, self).__init__(len(conec), lst, **kwargs)
            self.superroot._conec = conec
        # self.cache = {}

    @property
    def conec(self):
        if self.is_superroot:
            return self._conec
        gconec = self.parent.conec[self.msk]
        nods = np.unique(gconec)
        npos = np.zeros(nods.max()+1, dtype=int)
        npos[nods] = np.arange(len(nods))
        return npos[gconec]

    @property
    def conec_root(self):
        return self.root.conec[self.onroot()]

    @property
    def conec_superroot(self):
        return self.superroot.conec[self.onsuperroot()]

    @property
    def conec_g(self):
        return self.conec_superroot

    def set_value_by_conec(self, key, conec, sort=True):
        value = tools.in2d(self.conec, conec, sort=sort)
        self[key] = value

    def update_by_conec(self, ceidx, sort=True):
        for k, v in ceidx.items():
            self.set_value_by_conec(k, v, sort=sort)


def create_faces(domain):
    if domain.etype.btype is None:
        return None
    if domain.parent is None:
        # create new faces
        fconec = domain.conec[:, domain.etype.faces]
        fconec = fconec.reshape(-1, fconec.shape[-1])  # reshape to 2D
        faces = domain.btype(domain.nidx.subindex(), fconec, domain.etype.btype)
        faces.domain = domain  # only in root faces ther is domain
        # handle boundary
        cbool = tools.unique_rows(faces.conec, sort=True, strict=True)
        faces.eidx['BOUNDARY'] = cbool
        faces.eidx.local['boundary'] = cbool
        faces.eidx.local['cut'] = []
        faces.eidx.local['CUT'] = []
    else:
        # create subfaces
        lst = domain.eidx.lst
        fconec = domain.parent.conec[lst][:, domain.parent.etype.faces]
        fconec = fconec.reshape(-1, fconec.shape[-1])  # reshape to 2D
        flst = tools.in2d(domain.parent.faces.conec, fconec)
        faces = domain.parent.faces.subdomain(flst)
        # handle boundary
        rbool = faces.eidx['BOUNDARY']  # root boundary
        pbool = faces.eidx['boundary']  # previous boundary
        cbool = tools.unique_rows(faces.conec, sort=True, strict=True)
        faces.eidx.local['boundary'] = cbool
        faces.eidx.local['cut'] = cbool ^ pbool
        faces.eidx.local['CUT'] = cbool ^ rbool
    return faces


def search_nodes_in_nidx(domain, key):
    return domain.nidx.get(key, None)


def search_nodes_in_eidx(domain, key):
    # test eidx (at the level where key is defined)
    b = None
    klevels = np.asarray(domain.eidx.key_levels(key))
    if klevels.sum():  # same effect as with key in eidx.keys()
        level = np.nonzero(klevels)[0][-1]  # last level with key
        leidx = domain.eidx.hierarchy[level]
        b = leidx[key]
        b = leidx.conec_root[b].ravel()
#        lnidx = domain.nidx.hierarchy[level+1]  
#        b = lnidx.onroot(b)
        b = domain.nidx.onloc(b)
#    b = domain.eidx.get(key, None)  # check locally only
#    if b is not None:
#        b = domain.eidx.conec[b]
#        b = domain.nidx[b]
    return b


def search_nodes_in_faces_domain(domain, key):
    # if domain is a faces domain than search also in its domain
    b = None
    if hasattr(domain.root, 'domain'):  # this is faces domain
        faces = domain
        klevels = np.asarray(faces.root.domain.eidx.key_levels(key))
        if klevels.sum():  # same effect as with key in eidx.keys()
            level = np.nonzero(klevels)[0][-1]  # last level with key
            leidx = faces.root.domain.eidx.hierarchy[level]
            b = leidx[key]
            b = leidx.conec_root[b].ravel()
            b = domain.nidx.onloc(b)
    return b


def search_nodes_in_faces(domain, key):
    b = None
    if domain.faces is not None:
        b = search_nodes_in_nidx(domain.faces, key)
        b = search_nodes_in_eidx(domain.faces, key) if b is None else b
    return b


def nbool(domain, key):
    b = search_nodes_in_nidx(domain, key)
    b = search_nodes_in_eidx(domain, key) if b is None else b
    b = search_nodes_in_faces_domain(domain, key) if b is None else b
    b = search_nodes_in_faces(domain, key) if b is None else b
    while domain.faces is not None and b is None:
        b = search_nodes_in_faces(domain.faces, key)
        domain = domain.faces
    return b


def nvar(domain, key):
    # if hasattr(domain, 'nvar') and key in domain.nvar:
    #     return domain.nvar[key]
    if key in 'xyzXYZ':
        coorsT = domain.coors.T
        if key in 'xX' and len(coorsT) >= 1:
            return coorsT[0]
        if key in 'yY' and len(coorsT) >= 2:
            return coorsT[1]
        if key in 'zZ' and len(coorsT) >= 3:
            return coorsT[2]


def nvalue(domain, key):
    v = nbool(domain, key)
    if v is None:
        v = nvar(domain, key)
    return v


def nexpr(domain, key):
    if not isinstance(key, str):
        value = nbool(domain, key)
    else:
        value = tools._expr(lambda x: nvalue(domain, x), key)
    if not isinstance(value, np.ndarray) or \
        not value.dtype == np.bool or \
            not value.shape == (domain.nidx.n,):
        raise KeyError("Key expression does not evaluate "
                       "to proper boolean mask: '%s, %s'" % (key, value))
    return value


#def nexpr(domain, key):
#    if not isinstance(key, str):
#        return domain.nidx[key]
#    try:
#        return domain.nidx.cache[key]
#    except KeyError:
#        value = tools._expr(lambda x: nvalue(domain, x), key)
#        if not isinstance(value, np.ndarray) or \
#            not value.dtype == np.bool or \
#                not value.shape == (domain.nidx.n,):
#            raise KeyError("Key expression does not evaluate "
#                           "to proper boolean mask: '%s, %s'" % (key, value))
#        domain.nidx.cache[key] = value
#        return value


def search_elems_in_eidx(domain, key):
    return domain.eidx.get(key, None)


def search_elems_in_faces_domain(domain, key, sort=True):
    b = None
    if hasattr(domain.root, 'domain'):  # domain is a face domain
        faces = domain
        klevels = np.asarray(faces.root.domain.eidx.key_levels(key))
        if klevels.sum():  # same effect as with key in eidx.keys()
            level = np.nonzero(klevels)[0][-1]  # last level with key
            leidx = faces.root.domain.eidx.hierarchy[level]
            db = leidx[key]
            dfconec = faces.root.domain.eidx.conec_root[db]
            dfconec = dfconec[:, faces.root.domain.etype.faces]
            dfconec = dfconec.reshape(-1, dfconec.shape[-1])  # reshape to 2D
            fconec = faces.eidx.conec_root
            b = tools.in2d(fconec, dfconec, sort=sort)
    return b


def search_elems_in_faces(domain, key):
    b = None
    if domain.faces is not None:
        faces = domain.faces
        fb = faces.eidx.get(key, None)
        if fb is None:
            fb = search_elems_in_faces(domain.faces, key)
        else:
            fbr = faces.eidx.onroot(fb)
            fbr = fbr.reshape(-1, len(domain.etype.faces))
            dbr = fbr.all(1)
            b = domain.eidx.onloc(dbr)
    return b


def search_elems_in_nodes(domain, key):
    b = nbool(domain, key)
    b = search_nodes_in_nidx(domain, key)
    while domain.faces is not None and b is None:
        b = search_nodes_in_nidx(domain.faces, key)
        domain = domain.faces
    if b is not None:
        b = b[domain.eidx.conec].all(1)
    return b


def ebool(domain, key):
    b = search_elems_in_eidx(domain, key)
    b = search_elems_in_faces_domain(domain, key) if b is None else b
    b = search_elems_in_faces(domain, key) if b is None else b
    b = search_elems_in_nodes(domain, key) if b is None else b
    return b


def evar(domain, key):
    # if hasattr(domain, 'evar') and key in domain.evar:
    #     return domain.evar[key]
    if key in 'xyzXYZ' or key in ['xmin', 'xmax',
                                  'ymin', 'ymax',
                                  'zmin', 'zmax',
                                  'xmean', 'ymean', 'zmean']:
        coors = domain.coors
        ecoors = coors[domain.conec]
        if key in ['x', 'X', 'xmean'] and coors.shape[1] >= 1:
            return ecoors.mean(1)[:, 0]
        if key in ['y', 'Y', 'ymean'] and coors.shape[1] >= 2:
            return ecoors.mean(1)[:, 1]
        if key in ['z', 'Z', 'zmean'] and coors.shape[1] >= 3:
            return ecoors.mean(1)[:, 2]
        if key == 'xmin' and coors.shape[1] >= 1:
            return ecoors.min(1)[:, 0]
        if key == 'xmax' and coors.shape[1] >= 1:
            return ecoors.max(1)[:, 0]
        if key == 'ymin' and coors.shape[1] >= 2:
            return ecoors.min(1)[:, 1]
        if key == 'ymax' and coors.shape[1] >= 2:
            return ecoors.max(1)[:, 1]
        if key == 'zmin' and coors.shape[1] >= 3:
            return ecoors.min(1)[:, 2]
        if key == 'zmax' and coors.shape[1] >= 3:
            return ecoors.max(1)[:, 2]


def evalue(domain, key):
    v = ebool(domain, key)
    if v is None:
        v = evar(domain, key)
    return v


def eexpr(domain, key):
    if not isinstance(key, str):
        value = ebool(domain, key)
    else:
        value = tools._expr(lambda x: evalue(domain, x), key)
    if not isinstance(value, np.ndarray) or \
        not value.dtype == np.bool or \
            not value.shape == (domain.eidx.n,):
        raise KeyError("Key does not evaluate "
                       "to proper boolean mask: '%s, %s'" % (key, value))
    return value


#def eexpr(domain, key):
#    if not isinstance(key, str):
#        return domain.eidx[key]
#    try:
#        return domain.eidx.cache[key]
#    except KeyError:
#        value = tools._expr(lambda x: evalue(domain, x), key)
#        if not isinstance(value, np.ndarray) or \
#            not value.dtype == np.bool or \
#                not value.shape == (domain.eidx.n,):
#            raise KeyError("Key does not evaluate "
#                           "to proper boolean mask: '%s, %s'" % (key, value))
#        domain.eidx.cache[key] = value
#        return value


class NGroups(collections.abc.MutableMapping):
    def __init__(self, domain):
        self.domain = domain

    def __getitem__(self, key):
        return nexpr(self.domain, key)

    def __setitem__(self, key, value):
        self.domain.nidx[key] = value

    def __delitem__(self, key):
        del self.domain.nidx[key]

    def __iter__(self):
        return iter(self.domain.nidx)

    def __len__(self):
        return len(self.domain.nidx.keys())

    def nums(self, key=None, sortby=None, reverse=False):
        # Valid keys are: str and array-like of bool or int type
        # idx = np.nonzero(self[key])[0]
        if key is None:
            idx = np.arange(self.domain.nnode)
        elif isinstance(key, str):
            idx = np.nonzero(self[key])[0]
        else:
            key = np.asarray(key)
            if key.dtype == np.bool:
                idx = np.nonzero(self[key])[0]
            else:  # integer array
                idx = key
        if sortby is not None:
            coors = self.domain.coors[idx]
            for sc in sortby:
                c = 0 if sc in (0, 'x') else None
                c = 1 if c is None and sc in (1, 'y') else c
                c = 2 if c is None and sc in (2, 'z') else c
                assert c is not None, "Wrong sorting definition"
                assert c < coors.shape[1], "Sorry, cannot sort by {}-th "
                "dimension".format(c)
                si = coors[:, c].argsort()
                idx = idx[si]
                coors = coors[si]
        if reverse:
            idx = idx[::-1]
        return idx


class EGroups(collections.abc.MutableMapping):
    def __init__(self, domain):
        self.domain = domain

    def __getitem__(self, key):
        return eexpr(self.domain, key)

    def __setitem__(self, key, value):
        self.domain.eidx[key] = value

    def __delitem__(self, key):
        del self.domain.eidx[key]

    def __iter__(self):
        return iter(self.domain.eidx)

    def __len__(self):
        return len(self.domain.eidx.keys())


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
