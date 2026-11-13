# -*- coding: utf-8 -*-
"""
Created on Fri Feb 10 11:07:43 2017

@author: mwojc
"""
from fempy.compat import collections, builtins
from fempy.backends import  np
import fempy.domain.tools as tools


class LocalIndex(collections.abc.MutableMapping):
    """
    A dictionary-like with string keys and boolean 1D arrays
    of length `n` as values. Initialized as: `LocalIndex(n)`. The keys
    have to be valid python variable names otherwise KeyError is returned.
    Items can be set as: boolean array of lengt `n`, array-like with
    index numbers (lower than `n` otherwise IndexError is raised), or a slice.
    Items are returned always as boolean 1D numpy arrays.

    Examples:
        idx = LocalIndex(10)
        idx['A'] = np.random.randint(2, size=10, dtype=bool)
        idx['B'] = [0, 2, 2, 7]  # repeated indices are compressed
        idx['C'] = slice(None, None, 2)
        print(idx['B'])
            [ True False  True False False False False  True False False]
        print(idx.loc['B'])
            [0 2 7]
        # The following is also possible but discouraged
        print(idx[[0, 2, 7]])
            [ True False  True False False False False  True False False]

    Note:
        Internally values are stored as integers in the dict attribute `loc`.
    """
    def __init__(self, n):
        # self.data = np.arange(n) if isinstance(n, int) else np.asarray(n)
        # self.n = len(self.data)
        self.n = n
        self.loc = {}

    def __setitem__(self, key, value):
        if not tools.is_valid_variable_name(key):
            raise KeyError("Key not allowed: '%s'" % key)
        self.loc[key] = tools.num_index(self.n, value)

    def __getitem__(self, key):
        if not isinstance(key, str):
            try:
                return tools.bool_index(self.n, key)
            except Exception:
                raise KeyError('%s' % key)
        return tools.bool_index(self.n, self.loc[key])

    def __delitem__(self, key):
        del self.loc[key]

    def __iter__(self):
        return iter(self.loc)

    def __len__(self):
        return len(self.loc)


class HierarchicalIndex(collections.abc.MutableMapping):
    def __init__(self, parent, lst=None):
        self.N = parent if isinstance(parent, int) else parent.n
        self.parent = None if isinstance(parent, int) else parent
        self.n, self.lst, self.pos, self.msk = \
            tools.renumbering_data(self.N, lst)
        self.local = LocalIndex(self.n)
        self.glob = LocalIndex(self.N) if self.parent is None else self.parent
        # glob should be special GlobalIndex with onglob and so on?

    @property
    def levels(self):
        levels = [self]
        while not (levels[0].parent is None):
            levels = [levels[0].parent] + levels
        return levels

    @property
    def root(self):
        return self.levels[0]

    def __setitem__(self, key, value):
        value = self[value] if isinstance(value, str) else value
        if hasattr(value, 'field'):  # CC handle Fields
            value = value.field
        lst = self.lst[value] if value is not None else self.lst
        self.glob[key] = lst  # Assigns recursively to self.root.glob

    def __getitem__(self, key):
        v = self.local.get(key, None)
        if v is None:
            v = self.glob[key][self.msk]  # Go down until key is found
        return v

    def __delitem__(self, key):
        self.local.pop(key, None)
        self.glob.pop(key, None)  # Clear everything to the ground

    def __iter__(self):
        return iter(self.keys())

    def __len__(self):
        return len(self.keys())

    def keys(self):
        """
        Set of available keys
        """
        lkeys = list(self.local.keys())
        gkeys = list(self.glob.keys())
        return set(lkeys + gkeys)

    def keylevel(self, key):
        levels = self.levels
        kbools = np.asarray([key in l.local for l in levels])
        knums = np.nonzero(kbools)[0]
        if len(knums):
            return levels[int(knums[-1])]  # CC int
        if key in levels[0].glob:
            return levels[0].glob

    def subindex(self, kov=None):
        """
        Create subindex - next hierarchy level
        kov - key or value, if None, then slice(None, None, None) is used
        """
        lst = self[kov] if kov is not None else None
        return self.__class__(self, lst)

    def on(self, other, kov=None, nums=False):
        assert (self.root.glob is other) or (self.root.glob is other.root.glob)
        tmpstr = tools.random_string()
        self[tmpstr] = kov
        v = other[tmpstr]
        del other[tmpstr]  # important - to not clutter names...
        return np.nonzero(v)[0] if nums else v

    def onroot(self, kov=None, nums=False):
        return self.on(self.root, kov, nums)

    def onglob(self, kov=None, nums=False):
        return self.on(self.root.glob, kov, nums)

    def fromroot(self, kov=None, nums=False):
        return self.root.on(self, kov, nums)

    def fromglob(self, kov=None, nums=False):
        root = self.root
        v = root.glob[kov][root.msk]
        return root.on(self, v, nums)


class CoorsIndex(HierarchicalIndex):
    def __init__(self, coors, lst=None):
        if coors.__class__ is not self.__class__:
            parent = len(coors)
            super(CoorsIndex, self).__init__(parent, lst)
            self.glob.coors = coors
        else:
            parent = coors
            super(CoorsIndex, self).__init__(parent, lst)

    @property
    def coors(self):
        return self.glob.coors[self.lst]

    def coors_update(self, disp):
        nlst_g = self.onglob()
        self.root.glob.coors[nlst_g] += disp


class DomainIndex(HierarchicalIndex):
    def __init__(self, coors, conec, domain):
        if coors.__class__ is not self.__class__:
            super(DomainIndex, self).__init__(len(conec))
            self.glob.conec_g = conec
            if not isinstance(coors, CoorsIndex):
                self.nidx = CoorsIndex(coors, conec)
            else:
                self.nidx = coors.subindex()  # used when faces are created
            self.superdomain = None  # will be updated when faces are created
        else:
            parent = coors
            lst = conec
            super(DomainIndex, self).__init__(parent, lst)
            self.nidx = parent.nidx.subindex(parent.conec[self.lst])
            self.superdomain = parent.superdomain
        self.domain = domain

    def subindex(self, kov, subdomain):
        lst = self[kov] if kov is not None else None
        subindex = self.__class__(self, lst, subdomain)
        return subindex

    @property
    def is_face_index(self):
        return self.superdomain is not None

    @property
    def coors(self):
        return self.nidx.coors
        # self.nidx.glob.coors[self.nlst_g]

    @property
    def conec_g(self):
        return self.conec_on(self.root.glob)

    @property
    def conec_r(self):
        return self.conec_on(self.root)

    @property
    def conec(self):
        return self.conec_on(self)

    @property
    def nlst_g(self):
        return self.nlst_on(self.root.glob)

    @property
    def nlst_r(self):
        return self.nlst_on(self.root)

    @property
    def nlst(self):
        # return self.nlst_on(self.root)
        return np.arange(self.nidx.n)

    def conec_on(self, other):
        conec = self.glob.conec_g[self.lst]  # This line is a clue!
        if other is self.root.glob:
            return conec
        assert other.nidx.root is self.nidx.root
        for level in other.nidx.levels:
            conec = level.pos[conec]
        assert np.all(conec >= 0), 'Nodes from self are not used on other'
        return conec

    def nlst_on(self, other):
        return np.unique(self.conec_on(other).ravel())

    def search_nodes_in_nidx(self, key):
        # test nidx
        b = self.nidx.get(key, None)
        return b

    def search_nodes_in_eidx(self, key):
        b = None
        keidx = self.keylevel(key)
        if keidx is not None:
            b = self.nidx.fromglob(keidx.conec_g[keidx[key]])
        return b

    def search_nodes_in_superdomain(self, key):
        # only eidx is searched, nidx is shared between domains
        b = None
        superdomain = self.superdomain
        while superdomain is not None and b is None:
            index = superdomain.index
            b = index.search_nodes_in_eidx(key)
            superdomain = index.superdomain
        return b

    def search_nodes_in_faces(self, key):
        b = None
        domain = self.domain
        while domain.faces is not None and b is None:
            index = domain.faces.index
            b = index.search_nodes_in_nidx(key)
            if b is None:
                b = index.search_nodes_in_eidx(key)
            if b is not None:
                b = index.nidx.on(self.nidx, b)
            domain = domain.faces
        return b

    def nbool(self, key):
        index = self
        b = index.search_nodes_in_nidx(key)                 # try nidx
        if b is None:
            b = index.search_nodes_in_eidx(key)             # try eidx
            if b is None:
                b = index.search_nodes_in_superdomain(key)  # try superdomain
                if b is None:
                    b = index.search_nodes_in_faces(key)    # try faces
        return b

    def nvar(self, key):
        # nvars probably should be another dict-like!
        if key in 'xyzXYZ':
            coors = self.domain.coors
            if key in 'xX' and coors.shape[1] >= 1:
                return coors[:, 0]
            if key in 'yY' and coors.shape[1] >= 2:
                return coors[:, 1]
            if key in 'zZ' and coors.shape[1] >= 3:
                return coors[:, 2]

    def nvalue(self, key):
        v = self.nbool(key)
        if v is None:
            v = self.nvar(key)
        return v

    def nexpr(self, key):
        if not isinstance(key, str):
            value = self.search_nodes_in_nidx(key)
        else:
            value = tools.expr(self.nvalue, key)
        if not isinstance(value, np.ndarray) or \
            not value.dtype == bool or \
                not value.shape == (self.nidx.n,):
            raise KeyError("Key expression does not evaluate "
                           "to proper boolean mask: '%s, %s'" % (key, value))
        return value

    def ngroup(self, kov=None):
        # Valid keys are: None, str and array-like of bool or int type
        # idx = np.nonzero(self[key])[0]
        n = self.nidx.n
        if (kov is None) or (kov is Ellipsis):
            idx = np.arange(n)
        elif isinstance(kov, slice):
            idx = np.arange(n)[kov]
        elif isinstance(kov, str):
            idx = np.nonzero(self.nexpr(kov))[0]
        else:  # bool or int
            kov = np.asarray(kov)
            if kov.dtype == bool:
                assert len(kov) == n, 'Invalid boolean index length'
                idx = np.nonzero(kov)[0]
            else:  # integer array
                assert kov.max() < n, 'Invalid integer index entry'
                idx = kov
        return idx

    def search_elems_in_eidx(self, key):
        b = self.get(key, None)
        return b

    def search_elems_in_superdomain(self, key, sort=True):
        b = None
        if self.superdomain is not None:  # domain is a face domain
            keidx = self.superdomain.index.keylevel(key)
            if keidx is not None:
                superconec_g = keidx.conec_g[keidx[key]]
                conec_g = superconec_g[:, self.superdomain.etype.faces]
                conec_g = conec_g.reshape(-1, conec_g.shape[-1])  # to 2D
                b = tools.in2d(self.conec_g, conec_g, sort=sort)
        return b

    def search_elems_in_faces(self, key, search_type='all'):
        b = None
        if self.domain.faces is not None:
            fidx = self.domain.faces.index
            # faces = self.domain.faces
            fb = fidx.get(key, None)
            if fb is None:
                fb = fidx.search_elems_in_faces(key)  # faces of faces...
            else:
                if search_type == 'all':
                    b = fb.reshape(-1, len(self.domain.etype.faces)).all(1)
                elif search_type == 'any':
                    b = fb.reshape(-1, len(self.domain.etype.faces)).any(1)
                else:
                    raise ValueError('Unknown search type: %s.' % search_type)
        return b

    def search_elems_in_nodes(self, key, search_type='all'):
        b = self.nbool(key)
        if b is not None:
            if search_type == 'all':
                b = b[self.conec].all(1)
            elif search_type == 'any':
                b = b[self.conec].any(1)
            else:
                raise ValueError('Unknown search type: %s.' % search_type)
        return b

    def ebool(self, key, sort=True):
        b = self.search_elems_in_eidx(key)
        if b is None:
            b = self.search_elems_in_superdomain(key, sort=sort)
            if b is None:
                b = self.search_elems_in_faces(key)
                if b is None:
                    b = self.search_elems_in_nodes(key)
        return b

    def evar(self, key):
        domain = self.domain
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

    def evalue(self, key, sort=True):
        v = self.ebool(key, sort=sort)
        if v is None:
            v = self.evar(key)
        return v

    def eexpr(self, key, sort=True):
        if not isinstance(key, str):
            value = self.search_elems_in_eidx(key)
        else:
            # value = tools._expr(lambda x: evalue(domain, x), key)
            value = tools.expr(self.evalue, key, sort=sort)
        if not isinstance(value, np.ndarray) or \
            not value.dtype == bool or \
                not value.shape == (self.n,):
            raise KeyError("Key does not evaluate "
                           "to proper boolean mask: '%s, %s'" % (key, value))
        return value

    def egroup(self, kov, sort=True):
        # Valid keys are: None, str and array-like of bool or int type
        # idx = np.nonzero(self[key])[0]
        n = self.n
        if (kov is None) or (kov is Ellipsis):
            idx = np.arange(n)
        elif isinstance(kov, slice):
            idx = np.arange(n)[kov]
        elif isinstance(kov, str):
            idx = np.nonzero(self.eexpr(kov, sort=sort))[0]
        else:  # bool or int
            kov = np.asarray(kov)
            if kov.dtype == bool:
                assert len(kov) == n, 'Invalid boolean index length'
                idx = np.nonzero(kov)[0]
            else:  # integer array
                if kov.shape == () or len(kov) > 0:
                    assert kov.max() < n, 'Invalid integer index entry'
                idx = kov  # What if no integer?  TODO
        return idx

    def create_faces(self):
        domain = self.domain
        if domain.btype is None:
            return None
        if self.parent is None:
            # create new faces
            fconec = domain.index.conec_g[:, domain.etype.faces]
            fconec = fconec.reshape(-1, fconec.shape[-1])  # reshape to 2D
            faces = domain.btype(self.nidx, fconec, domain.etype.btype)
            # handle boundary
            fidx = faces.index
            cbool = tools.unique_rows(faces.index.conec,
                                      sort=True, strict=True)
            fidx['BOUNDARY'] = cbool
            fidx.local['boundary'] = cbool
            fidx.local['cut'] = []
            fidx.local['CUT'] = []
        else:
            # create subfaces
            lst = self.lst
            # pdomain = domain.parent
            pdomain = self.parent.domain
            # if len(lst) == 0:  # CUPY needs this, numpy does not
            #     shape = (0,) + pdomain.etype.faces.shape
            #     dtype = pdomain.index.conec.dtype
            #     fconec = np.empty(shape, dtype=dtype)
            # else:
            #     fconec = pdomain.index.conec[lst][:, pdomain.etype.faces]
            # fconec = fconec.reshape(-1, fconec.shape[-1])  # reshape to 2D
            # flst = tools.in2d(pdomain.faces.index.conec, fconec)
            i = self.N  # or self.parent.n
            j = self.domain.etype.nfaces
            fidxarr = np.arange(i*j).reshape(i, j)
            flst = fidxarr[lst].ravel()
            faces = pdomain.faces.subdomain(flst)
            # handle boundary
            fidx = faces.index
            rbool = fidx['BOUNDARY']  # root boundary
            pbool = fidx['boundary']  # parent boundary
            cbool = tools.unique_rows(faces.index.conec,
                                      sort=True, strict=True)
            fidx.local['boundary'] = cbool
            fidx.local['cut'] = cbool ^ pbool
            fidx.local['CUT'] = cbool ^ rbool
        faces.index.superdomain = domain  # assign superdomain for faces domain
        return faces


class NGroups(collections.abc.MutableMapping):
    def __init__(self, domain):
        self.domain = domain
        self.local = self.domain.index.nidx.local

    def _get_idx_from_domain_or_index(self, key):
        if hasattr(key, 'subdomain'):  # key is domain instance
            return key.index.nidx.on(self.domain.index.nidx)
        if hasattr(key, 'subindex'):  # key is index instance
            return key.nidx.on(self.domain.index.nidx)
        return key

    def __getitem__(self, key):
        key = self._get_idx_from_domain_or_index(key)
        return self.domain.index.ngroup(key)

    def __setitem__(self, key, value):
        value = self._get_idx_from_domain_or_index(value)
        self.domain.index.nidx[key] = value

    def __delitem__(self, key):
        del self.domain.index.nidx[key]

    def __iter__(self):
        return iter(self.domain.index.nidx)

    def __len__(self):
        return len(self.domain.index.nidx.keys())

    def setitem_g(self, key, value=None):
        self.domain.index.nidx.root.glob[key] = value

    def update_g(self, kdict):
        for key, value in kdict.items():
            self.setitem_g(key, value)

    def ngroup(self, kov=None, sortby=None, reverse=False, boolean=False):
        idx = self[kov]  # boolean should be here?
        if boolean:
            return tools.bool_index(self.domain.index.nidx.n, idx)
        if sortby is not None:
            coors = self.domain.coors[idx]
            nd = self.domain.ndime
            for sc in sortby:
                c = 0 if sc in (0, 'x') else None
                c = 1 if c is None and sc in (1, 'y') else c
                c = 2 if c is None and sc in (2, 'z') else c
                assert c is not None, "Wrong sorting definition"
                assert c < nd, f"Sorry, cannot sort by {c}-th dimension"
                var = coors[:, c]
                var += (1e-10*coors).sum(1)  # this allows for unique sort
                si = var.argsort()
                idx = idx[si]
                coors = coors[si]
        if reverse:
            idx = idx[::-1]
        return idx


class EGroups(collections.abc.MutableMapping):
    def __init__(self, domain):
        self.domain = domain
        self.local = self.domain.index.local

    def _get_idx_from_domain_or_index(self, key):
        if hasattr(key, 'subdomain'):  # key is domain instance
            return key.index.on(self.domain.index)
        if hasattr(key, 'subindex'):  # key is index instance
            return key.on(self.domain.index)
        return key

    def __getitem__(self, key):
        key = self._get_idx_from_domain_or_index(key)
        return self.domain.index.egroup(key)

    def __setitem__(self, key, value):
        value = self._get_idx_from_domain_or_index(value)
        self.domain.index[key] = value

    def __delitem__(self, key):
        del self.domain.index[key]

    def __iter__(self):
        return iter(self.domain.index)

    def __len__(self):
        return len(self.domain.index.keys())

    def setitem_g(self, key, value=None):
        self.domain.index.root.glob[key] = value

    def update_g(self, kdict):
        for key, value in kdict.items():
            self.setitem_g(key, value)

    def setitem_by_conec_g(self, key, conec_g, sort=True):
        glob = self.domain.index.root.glob
        glob[key] = tools.in2d(glob.conec_g, conec_g, sort=sort)

    def update_by_conec_g(self, cdict, sort=True):
        for k, v in cdict.items():
            self.setitem_by_conec_g(k, v, sort=sort)

    def map_by_conec_g(self, kdict, conec_g, sort=True):
        for k, v in kdict.items():
            self.setitem_by_conec_g(k, conec_g[v], sort=sort)

    def egroup(self, kov, sort=True, boolean=False):
        kov = self._get_idx_from_domain_or_index(kov)
        idx = self.domain.index.egroup(kov, sort)  # boolean should be here?
        if boolean:
            return tools.bool_index(self.domain.index.n, idx)
        return idx


class AssembleInfo(object):
    def __init__(self, index, assemble_domain=None):
        self.index = index
        self._domain = assemble_domain

    @builtins.property
    def domain(self):
        if self._domain is None:
            if self.index.superdomain is None:
                return self.index.root.domain
            else:
                return self.index.superdomain.root
        return self._domain

    @domain.setter
    def domain(self, value):
        self._domain = value
        self.invalidate_caches()

    @domain.deleter
    def domain(self):
        self._domain = None
        self.invalidate_caches()

    @tools.cached_property
    def nlst(self):
        return np.unique(self.conec.ravel())

    @tools.cached_property
    def conec(self):
        return self.index.conec_on(self.domain.index)

    @tools.cached_property
    def nnode(self):
        return self.domain.nnode

    @tools.cached_property
    def qform_patterns(self):
        """Cache of sparsity patterns used by qform (see QformPattern)."""
        return {}

    def invalidate_caches(self):
        tools.invalidate_caches(self)


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
