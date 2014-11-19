# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import numpy as np


class Field(np.ndarray):
    def __new__(cls, data, prefix=1, groups=None):
        data = np.asarray(data)
        shape = data.shape
        assert len(shape) >= prefix
        field = data.view(cls)
        field.prefix = prefix
        if not isinstance(groups, dict):
            groups = {}
        if not hasattr(cls, 'groups'):
            field.groups = groups
        return field

    def __array_finalize__(self, field):
        if field is None:
            return
        self.prefix = getattr(field, 'prefix', 1)
        if not hasattr(self.__class__, 'groups'):
            self.groups = getattr(field, 'groups', {})

    def __getslice__(self, i, j):
        return np.ndarray.__getslice__(self, i, j).view(np.ndarray)

    def __getitem__(self, key):
        key = self.__get_key(key)
        return np.ndarray.__getitem__(self, key).view(np.ndarray)
        # TODO: get subdomain here?

    def __setitem__(self, key, value):
        key = self.__get_key(key)
        return np.ndarray.__setitem__(self, key, value)

    def __get_key(self, key):
        if isinstance(key, str):
            key = (key,)
        if isinstance(key, tuple) and isinstance(key[0], str):
            if key[0] in self.groups.keys():
                k = self.groups[key[0]]
            else:
                raise ValueError("No such group: %s" % key[0])
            key = (k,) + key[1:]
        return key

    @property
    def sufix(self):
        return len(self.shape) - self.prefix

    @property
    def pshape(self):
        return self.shape[:self.prefix]

    @property
    def paxes(self):
        return tuple(range(self.prefix))

    @property
    def sshape(self):
        return self.shape[self.prefix:]

    @property
    def saxes(self):
        return tuple(range(self.prefix, len(self.shape)))

    def factory(self, data):
        return Field(data, prefix=self.prefix)


if __name__ == '__main__':
    from fempy.testing import testmodule
    testmodule(__file__, '-v')
