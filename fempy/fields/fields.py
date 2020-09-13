# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import numpy
import numpy as np


class Field(numpy.lib.mixins.NDArrayOperatorsMixin):
    def __new__(cls, data, prefix=1, groups=None):
        data = np.asarray(data)
        shape = data.shape
        assert len(shape) >= prefix
        field = super().__new__(cls)
        # field = data.view(cls)
        field.field = data
        field.prefix = prefix
        field.pshape = data.shape[:prefix]
        field.sshape = data.shape[prefix:]
        if not isinstance(groups, dict):
            groups = {}
        if not hasattr(cls, 'groups'):
            field.groups = groups
        return field

    # def __array_wrap__(self, out_arr, context=None):
    #     print('called')
    #     arr = out_arr.view(np.ndarray)
    #     if len(arr.shape) >= self.prefix:
    #         if arr.shape[:self.prefix] == self.pshape:
    #             arr = self.factory(arr)
    #     if arr.ndim == 0:
    #         arr = arr[()]
    #     return arr

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # Get backend fields from inputs
        npinputs = []
        for inp in inputs:
            if isinstance(inp, Field):
                inp = inp.field
            npinputs.append(inp)
        npkwargs = {}
        for key, val in kwargs.items():
            if isinstance(val, Field):
                val = val.field
            if isinstance(val, tuple):  # this happens for key 'out'
                val0 = val
                val = ()
                for v in val0:
                    if isinstance(v, Field):
                        v = v.field
                    val += (v,)
            npkwargs[key] = val
        # Compute result
        result = getattr(ufunc, method)(*npinputs, **npkwargs)
        # Cast result to our class (if possible) and return
        return self.wrap(result)

    def __array__(self, dtype=None):
        if dtype is not None:
            return self.field.astype(dtype)
        return self.field

    # def __eq__(self, other):
    #     return self.field == other

    # # Operators
    # def __iadd__(self, other):
    #     self.field.__iadd__(other)
    #     return self

    # def __add__(self, other):
    #     res = self.copy()
    #     res += other
    #     return res

    def copy(self):
        copied_data = self.field.copy()
        cp = self.__class__(copied_data, self.prefix, self.groups)
        return cp
    
    ################
    def all(self, *args, **kwargs):
        return self.wrap(np.all(self.field, *args, **kwargs))

    def sum(self, *args, **kwargs):
        return self.wrap(np.sum(self.field, *args, **kwargs))

    def max(self, *args, **kwargs):
        return self.wrap(np.max(self.field, *args, **kwargs))

    def min(self, *args, **kwargs):
        return self.wrap(np.min(self.field, *args, **kwargs))

    def mean(self, *args, **kwargs):
        return self.wrap(np.mean(self.field, *args, **kwargs))

    def __len__(self, *args, **kwargs):
        return len(self.field)
    
    def reshape(self, *args, **kwargs):
        # return self.wrap(np.reshape(self.field, *args, **kwargs))
        return self.wrap(self.field.reshape(*args, **kwargs))
    ################


    @property
    def size(self):
        return self.field.size

    @property
    def ndim(self):
        self.field.ndim

    @property
    def dtype(self):
        return self.field.dtype

    @property
    def base(self):
        return self.field
    
    @property
    def shape(self):
        return self.field.shape

    def __getitem__(self, key):
        key = self._get_key(key)
        return np.ndarray.__getitem__(self.field, key) #.view(np.ndarray)
        # TODO: get subdomain here?

    def __setitem__(self, key, value):
        key = self._get_key(key)
        return np.ndarray.__setitem__(self.field, key, value)

    def _get_key(self, key):
        if isinstance(key, slice):
            return key
        if not isinstance(key, tuple):
            key = (key,)
        if isinstance(key[0], str) or hasattr(key[0], 'root'):
            key = (self.groups[key[0]], ) + key[1:]
        return key

    @property
    def sufix(self):
        return len(self.shape) - self.prefix

    @property
    def ssize(self):
        return np.prod(self.sshape, dtype=int)

    @property
    def paxes(self):
        return tuple(range(self.prefix))

    @property
    def saxes(self):
        return tuple(range(self.prefix, len(self.shape)))

    def factory(self, data=None):
        if data is None:
            data = np.zeros(self.shape)
        return self.__class__(data, prefix=self.prefix, groups=self.groups)
    
    def wrap(self, data):
        data = np.asarray(data)
        if data.ndim == 0:
            return data.item()
        if data.shape[:self.prefix] != self.pshape:
            return data
        return self.factory(data)


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
