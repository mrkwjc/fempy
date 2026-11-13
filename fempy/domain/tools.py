# -*- coding: utf-8 -*-
"""
Created on Mon Jun  5 15:03:58 2017

@author: mwojc
"""
from fempy.backends import  np
import ast
import uuid


class cached_property(object):
    """
    A property that is only computed once per instance and then replaces itself
    with an ordinary attribute. Deleting the attribute resets the property.
    Source: https://github.com/bottlepy/bottle/
        commit/fa7733e075da0d790d809aa3d2f53071897e6f76

    This class can be used as a decorator replacing the built-in python
    'property'
    """
    def __init__(self, func):
        self.__doc__ = getattr(func, '__doc__')
        self.func = func

    def __get__(self, obj, cls):
        if obj is None:
            return self
        value = obj.__dict__[self.func.__name__] = self.func(obj)
        return value


class FieldFactory(object):
    def __init__(self, func, fname, default=None):
        self.__doc__ = getattr(func, '__doc__')
        self.func = func  # can be a func or class initialized with domain
        self.fname = fname
        self.default = default

    def __get_idx(self, domain, root, root_value):
        if len(root_value) == root.index.n:  # efield
            idx = domain.index.onroot()  # TODO: this should be faster
        else:  # nfield
            idx = domain.index.nidx.onroot()  # TODO: this should be faster
        return idx

    def __get_root_value(self, obj, copy=True):
        if self.fname not in obj.__dict__:
            res = self.func(obj)
            if self.default is not None and res is not None:
                res[:] = self.default
            obj.__dict__[self.fname] = res
            ## obj.invalidate_caches()
        value = obj.__dict__[self.fname]
        return value.copy() if (copy and value is not None) else value

    def __get_value(self, obj, root):
        root_value = self.__get_root_value(root, copy=False)
        if root_value is None:
            return root_value
        domain = obj.domain if hasattr(obj, 'domain') else obj
        idx = self.__get_idx(domain, root, root_value)
        value = root_value[idx]
        if hasattr(root_value, 'domain'):
            value = root_value.__class__(domain, value)  # only fields
        return value

    def __get__(self, obj, cls):
        if obj is None:
            return self
        root = obj.root
        if obj is root:
            value = self.__get_root_value(root, copy=True)
        else:
            value = self.__get_value(obj, root)
        return value

    def __set__(self, obj, value):
        if value is None:
            obj.__dict__[self.fname] = value
            ## obj.invalidate_caches()
            return
        root = obj.root
        root_value = self.__get_root_value(root, copy=False)
        if root_value is None:  # get fresh root_value
            self.__delete__(root)
            root_value = self.__get_root_value(root, copy=False)
        if obj is root:
            root_value[:] = value
        else:
            domain = obj.domain if hasattr(obj, 'domain') else obj
            idx = self.__get_idx(domain, root, root_value)
            root_value[idx] = value
        ## obj.invalidate_caches()

    def __delete__(self, obj):
        if obj is None:
            return self
        obj.root.__dict__.pop(self.fname)


class root_property(property):
    def __get__(self, obj, cls):
        if obj is None:
            return self
        return self.fget(obj.root)

    def __set__(self, obj, value):
        self.fset(obj.root, value)

    def __delete__(self, obj):
        self.fdel(obj.root)


class superroot_property(property):
    def __get__(self, obj, cls):
        if obj is None:
            return self
        return self.fget(obj.superroot)

    def __set__(self, obj, value):
        self.fset(obj.superroot, value)

    def __delete__(self, obj):
        self.fdel(obj.superroot)


class hierarchical_field(FieldFactory):
    # decorator for hierarchical fields
    def __init__(self, func):
        self.__doc__ = getattr(func, '__doc__')
        self.fname = func.__name__
        self.func = func
        self.default = None



def invalidate_caches(obj, names=None, blacklist=None):
    """
    Searches for cached_properties in 'obj' and resets them.
    """
    # get all names in model class and object
    c = obj.__class__
    d = obj.__dict__
    cdir = dir(c) if names is None else names
    dkeys = list(d.keys())
    blacklist = [] if blacklist is None else blacklist
    for n in cdir:
        # invalidate cached_properties if they have been used...
        if isinstance(getattr(c, n), cached_property) and \
           n in dkeys and \
           n not in blacklist:
            # property has been cached so we invalidate it
            del d[n]


def renumbering_data(n, lst):
    if lst is None:
        lst = np.arange(n)
        pos = lst.copy()
        msk = np.ones_like(lst, dtype=bool)
        return len(lst), lst, pos, msk
    if isinstance(lst, np.ndarray):
        if lst.dtype == bool:
            lst = np.nonzero(lst)[0]
        lst = [lst]
    lst = [np.asarray(l).ravel() for l in lst]
    lst = np.concatenate(lst)
    if len(lst):
        lst = np.unique(lst)  # CC unique does not accept empty arr
        assert n > np.max(lst)  # CC max(lst) works terribly slow
    pos = np.zeros(n, dtype=int) - 1
    pos[lst] = np.arange(lst.shape[0])
    msk = pos >= 0
    return len(lst), lst, pos, msk


def renumber(coors, conec):
    """
    Checks which coors are used by conec, and then renumber conec.

    Returns a tuple: (new_coors, new_conec, nlist), where nlist contains
    node numbers in original coors used by new_conec. The following is true
    for the returned values:
        new_coors = coors[nlist]
        conec = nlist[new_conec]
    """
    n, lst, pos, msk = renumbering_data(len(coors), conec)
    return coors[msk], pos[conec], lst
#    maxn = conec.max()
#    if maxn > len(coors) - 1:
#        raise ValueError("No such node: %i" % maxn)
#    nlist = np.unique(conec)
#    if len(nlist) < len(coors):
#        cnlist = np.zeros(len(coors), dtype=int) - 1
#        cnlist[nlist] = np.arange(len(nlist), dtype=int)
#        coors = coors[nlist]
#        conec = cnlist[conec]
#    return coors, conec, nlist


def uneven_sum(arr, mask, keepshape=False):
    """
    Sums 'arr' along 0-th axis with slices defined by boolean
    'mask'. If 'keepshape' is True the return array has the
    same dimension as 'arr' (with repeated entries)

    Note: similar functionality is achieved with

    >>> np.add.reduceat(arr, np.nonzero(mask)[0])
    """
    idx = np.cumsum(mask) - 1
    res_shape = (int(mask.sum()),) + arr.shape[1:]  # CC int
    res = np.zeros(res_shape, dtype=arr.dtype)
    np.addat(res, idx, arr)  # CC instead of np.add.at
    if keepshape:
        return res[idx]
    return res


def unique_rows_lex(a, sort=False, strict=True, tol=1e-8):
    """
    Sorts lexically 2D integer array and searches for duplicate rows

    Arguments:
        a       - 2D integer array
        sort    - if True, rows in 'a' are sorted first (default is False)
        strict  - if True (default) only the rows which appear once in 'a' are
                  treated as uniqe, if False, also the first occurence of
                  duplicated rows is added to the resulting mask

    Returns tuple (idx, mask) is returned where 'idx' are indices of lexical
    sort of 'a' and 'mask' is a boolean array pointing out the unique rows
    numbers in idx.
    """
    if len(a) == 0:
        return np.array([], dtype=int), np.array([], dtype=bool)
    a = np.asarray(a)
    if sort:
        a = np.sort(a)      # sort rows
    idx = np.lexsort(a.T)   # find indices which sort along last axis
    sa = a[idx]             # get lexically sorted version of a
    # mask is False if previous entry in sa is the same
    dsa = np.diff(sa, axis=0)
    if a.dtype != int:  # float
        dsa = np.abs(dsa) > tol
    mask = np.concatenate((np.array([True, ]), np.any(dsa, axis=1)))
    if strict:
        # if mask entry is False make also previous entry False
        mask[np.nonzero(~mask)[0] - 1] = False
        # now only entries which appear once are marked True in mask
    return idx, mask


def unique_rows(a, sort=False, strict=True, tol=1e-8):
    """
    Compute unique rows in 2D integer array

    Arguments like in unique_rows_lex.

    Returns boolean mask which points the unique rows in 'a'.
    """
    idx, mask = unique_rows_lex(a, sort=sort, strict=strict, tol=tol)
    # recover mask for original array from its lexical sort
    idx = idx[mask]
    mask[:] = False
    mask[idx] = True
    return mask


def duplicate_rows(a, sort=False, tol=1e-8):
    """
    Computes tags for the duplicate rows in 2D array

    Arguments like in unique_rows_lex.

    Returns 'dups' - an integer array with the same integer tag for duplicate
    rows in 'a'. Tags are numbered from 1 to the number of strictly unique
    (possibly sorted first). The order of tags is ruled by lexical sort
    of 'a.T'
    """
    idx, mask = unique_rows_lex(a, sort=sort, strict=False, tol=tol)
    # mark duplicates with subsequent integers
    dups = np.cumsum(mask)
    d = np.zeros_like(dups)
    d[idx] = dups
    return d


def duplicate_rows_mask(a, sort=False, tol=1e-8):
    """
    Computes tags for the duplicate rows in 2D array

    Arguments like in unique_rows_lex.

    Returns 'dups' - an integer array with the same integer tag for duplicate
    rows in 'a'. Tags are numbered from 1 to the number of strictly unique
    (possibly sorted first). The order of tags is ruled by lexical sort
    of 'a.T'
    """
    idx, mask = unique_rows_lex(a, sort=sort, strict=False, tol=tol)
    # mark duplicates with subsequent integers
    dups = np.cumsum(mask)
    d = np.zeros_like(dups)
    d[idx] = dups
    return d, idx[mask]  #[np.lexsort((mask, idx))]


def in2d(a, b, sort=False, tol=1e-8):
    """
    Test whether 'b' rows are present in 'a'.

    Returns boolean array of the same length as 'a' that is True where the
    row of 'a' is in 'b'. If sort=True the rows in both arrays are sorted
    first.
    """
    n = len(a)
    dp = duplicate_rows(np.concatenate([a, b]), sort=sort, tol=tol)
    return np.isin(dp[:n], dp[n:])


def agree_rows(a, b, sort=False, tol=1e-8):
    """
    Agree indices of same rows in a and b (which are 2D arrays).

    For a given 'a' and 'b' computes index arrays 'aidx', 'bidx', such that
    a[aidx] == b[bidx]. Input arrays must be of the same lengts and all 'a'
    rows must be present in 'b' otherwise ValueError is raised

    Returns tuple (aidx, bidx)
    """
    if sort:
        a = np.sort(a)
        b = np.sort(b)
    aidx = np.lexsort(a.T)
    bidx = np.lexsort(b.T)
    if np.allclose(a[aidx], b[bidx], atol=tol):
        return aidx, bidx
    else:
        raise ValueError("Rows indices cannot be agreed")


#def normal_sign(domain):
#    """
#    +1 out, -1 in
#    """
#    d = domain
#    if d.etype.btype is None or d.etype.ndime < 2:
#        return
#    from index import EIndex
#    fconec = d.index.conec_g[:, d.etype.faces[0]]  # global face conec
#    fidx = EIndex(fconec, nidx=d.eidx.nidx.g)
#    faces = d.btype(fidx, d.etype.btype)
#    n = faces.normal[:, 0]           # normal, only first Gauss point
#    p = faces.ecoors[:, 0]           # any (first) face point
#    v = d.ecoors_mean                # element center point
#    s = np.sign(np.einsum('ij,ij->i', n, v-p)).astype(int)  # +1 out, -1 in
#    return s


def bool_index(n, value):
    # if isinstance(value, np.ndarray) and value.dtype == bool and \
    #         len(value) == self.n and len(value.shape) == 1:
    #     return value
    msk = np.zeros(n, dtype=bool)
    if not isinstance(value, slice):
        value = np.asarray(value).ravel()
        if value.dtype != bool and value.dtype != int:
            value = value.astype(int)
    msk[value] = True
    return msk


def num_index(n, value):
    nums = np.nonzero(bool_index(n, value))[0]
    return nums


def is_valid_variable_name(name):
    if not isinstance(name, str):
        return False
    if '.' in name:  # or name.startswith('__'):  # or name in banned_keys:
        return False
    try:
        ast.parse('{} = None'.format(name))
        return True
    except Exception:
        return False


def get_names_from_expression(expr):
    symbols = ['+', '-', '*', '/', '^',
               '**',
               '~',
               '==', '!=', '<', '<=', '>', '>=',
               '(', ')']
    for s in symbols:
        expr = expr.replace(s, ' ')
    evars = []
    for ev in expr.split():
        ev = ev.strip()
        if is_valid_variable_name(ev):
            evars.append(ev)
    return evars


def expr(func, key, vdict=None, **kwargs):
    names = get_names_from_expression(key)
    vdict = {} if vdict is None else vdict
    if 'np' not in vdict:
        vdict['np'] = np
    for name in names:
        v = func(name, **kwargs)
        if v is not None:
            vdict[name] = v
    try:
        value = eval(key, vdict)
    except Exception as e:
        raise KeyError("Processing key '%s' returned the following error: "
                       "%s: %s" % (key, type(e).__name__, e.args[0]))
    return value


def random_string(length=8, prefix='tmp'):
    return prefix + uuid.uuid4().hex[:length]


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
