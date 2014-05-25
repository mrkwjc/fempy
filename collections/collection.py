# -*- coding: utf-8 -*-
"""
Created on Mon May 19 10:45:26 2014

@author: mwojc
"""
import numpy as np
import copy


def is_float(arg):
    if np.array(arg).dtype == float:
        return True
    return False


def are_equal_floats(arg1, arg2):
    arg1 = np.array(arg1)
    arg2 = np.array(arg2)
    if arg1.shape == arg2.shape:
        tol = np.spacing(arg1) + np.spacing(arg2)
        if (abs(arg1 - arg2) < tol).all():
            return True
    return False


class Item(object):
    def __init__(self, number, groups=[], **kwargs):
        self.number = number
        self.groups = groups
        for name, value in kwargs.iteritems():
            setattr(self, name, value)

    def eqattr(self, other, skip=[]):
        sattrs = [attr for attr in dir(self)
                  if not callable(getattr(self, attr))
                  and not attr.startswith("__")]
        oattrs = [attr for attr in dir(other)
                  if not callable(getattr(other, attr))
                  and not attr.startswith("__")]
        if set(sattrs) == set(oattrs):
            for attr in sattrs:
                if attr not in skip:
                    sa = getattr(self, attr)
                    oa = getattr(other, attr)
                    if is_float(sa) or is_float(oa):
                        if not are_equal_floats(sa, oa):
                            return False
                    if sa != oa:
                        return False
            return True
        return False


class Collection(object):
    attrs = ['items']

    def __init__(self, items, **kwargs):
        items = list(items)
        self.items = items
        for name, value in kwargs.iteritems():
            setattr(self, name, value)

    def __len__(self):
        return len(self.items)

    def __iter__(self):
        for i in self.items:
            yield i

    def __setattr__(self, name, value):
        if name in self.attrs: # + Collection.attrs:
            object.__setattr__(self, name, value)
        else:
            for i in self:
                setattr(i, name, value)

    def __getitem__(self, name):
        if isinstance(name, int):
            return self.__by_number(name)
        elif isinstance(name, str):
            return self.__by_group(name)

    def __by_number(self, number):
        sitems = self.filter('i.number == %i' % number)
        if len(sitems) == 0:
            raise ValueError("No item numbered: %i" % number)
        elif len(sitems) == 1:
            return sitems.items[0]
        else:
            raise ValueError("More then one item numbered: %i" % number)

    def __by_group(self, group):
        sitems = self.filter('"%s" in i.groups' % group)
        if len(sitems) == 0:
            raise ValueError("No such group: %s" % group)
        else:
            return sitems

    def append(self, item):
        self.items.append(item)

    def filter(self, cmd):
        items = []
        c = self
        for i in c:
            try:
                if eval(cmd):
                    items += [i]
            except AttributeError:  # skip if no attribute
                pass
        cp = copy.copy(self)
        cp.__init__(items)
        return cp

    def dictby(self, name):
        """
        Returns dictionary of items where keys are values of attribute 'name'.
        This is done only if possible, i.e. when all values are hashable.
        """
        idict = {}
        for item in self:
            if hasattr(item, name):
                key = getattr(item, name)
                try:
                    idict[key].append(item)
                except KeyError:
                    cp = copy.copy(self)
                    cp.__init__([item])
                    idict[key] = cp
        return idict


## Testing
import pytest


class TestCollection(object):
    e1 = Item(number=0, groups=['a', 'c'], conec=[1, 2, 3], var=100)
    e2 = Item(number=1, groups=['a'], conec=[3, 2, 1], var=200)
    e3 = Item(number=2, groups=['a'], conec=[1, 2, 4], var=300)
    e4 = Item(number=3, groups=['b'], conec=[3, 4, 1], var=100)
    e5 = Item(number=4, groups=['b'], conec=[1, 3, 4], var=500)
    e6 = Item(number=5, groups=['b'], conec=[1, 3, 4], var=700)
    elems1 = Collection([e1, e2, e3, e4, e5, e6], etype='lala')

    e1a = Item(number=0, groups=['a'], conec=[1, 2, 3], var=100, var2=200.)
    e1b = Item(number=0, groups=['b'], conec=[1, 2, 3], var=100, var2=200.)

    def test_item_eqattr(self):
        assert not self.e1a.eqattr(self.e1b)
        assert self.e1a.eqattr(self.e1b, skip=['groups'])

    def test_item_attr(self):
        assert self.e1.etype == 'lala'
        assert self.e1.var == 100
        assert self.e6.var == 700
        self.elems1.new = 1.
        assert self.e1.new == 1.
        assert self.e2.new == 1.

    def test_filter(self):
        assert self.elems1.filter('i.number == 5').items == [self.e6]
        assert self.elems1.filter('i.var == 500').items == [self.e5]
        assert self.elems1.filter('i.var == 100 and i.number > 2').items == \
            [self.e4]
        f1 = self.elems1.filter('i.var == 100')
        f2 = f1.filter('"c" in i.groups')
        assert f2.items == [self.e1]

    def test_getitem(self):
        assert self.elems1[0] == self.e1
        assert self.elems1['a'].items == [self.e1, self.e2, self.e3]

    def test_dictby(self):
        ld = self.elems1.dictby('var')
        assert ld[100].items == [self.e1, self.e4]


if __name__ == '__main__':
    pytest.main(str(__file__))  # Run tests from current file
