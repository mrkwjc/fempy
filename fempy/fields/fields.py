# -*- coding: utf-8 -*-
"""
Created on Fri Jul  4 11:39:16 2014

@author: mwojc
"""
import math
import numpy
from fempy.backends import np


alphabet = set('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
HANDLED_FUNCTIONS = {}


def _field_axis(field, axis):
    if axis is None:
        return field.saxes
    elif isinstance(axis, int):
        return axis + field.prefix
    else:
        return tuple(a + field.prefix for a in axis)


def implements(numpy_function):
    """Register an __array_function__ implementation for MyArray objects."""
    def decorator(func):
        HANDLED_FUNCTIONS[numpy_function] = func
        return func
    return decorator


# @implements(np.einsum)
# def einsum(subscripts, *operands, **kwargs):
#     insubs, outsub = subscripts.split('->')
#     insubs = insubs.split(',')
#     n = len(insubs)
#     assert n == len(operands)
#     psubs = ''.join(alphabet - set(insubs))
#     psub = ''
#     pshape = None
#     insubs2 = []
#     operands2 = []
#     for ins, op in zip(insubs, operands):
#         if issubclass(op.__class__, Field):
#             if pshape is None:
#                 prefix = op.prefix
#                 pshape = op.pshape
#                 psub = psubs[:prefix]
#             else:
#                 # maybe more sophisticated test here?
#                 assert op.pshape == pshape, "Inconsistent fields in function"
#             insubs2.append(psub + ins)
#             operands2.append(op.field)
#         else:
#             insubs2.append(ins)
#             operands2.append(op)
#     insubs2 = ','.join(insubs2)
#     outsub = psub + outsub
#     subscripts2 = insubs2 + '->' + outsub
#     return np.einsum(subscripts2, *operands2, **kwargs)
#     # work on numpy arrays only, returns np.array


# @implements(np.ravel)
# def ravel(a, **kwargs):
#     return np.reshape(a.field, a.pshape + (-1,), **kwargs)


# @implements(np.all)
# def all(a, axis=None, **kwargs):
#     axis = _field_axis(a, axis)
#     return np.all(a.field, axis=axis, **kwargs)


# @implements(np.sum)
# def sum(a, axis=None, **kwargs):
#     axis = _field_axis(a, axis)
#     return np.sum(a.field, axis=axis, **kwargs)


# def _field_wrapped_call(func, *inputs, **kwargs):
#     # Get backend fields from inputs
#     npinputs = []
#     for inp in inputs:
#         if isinstance(inp, Field):
#             inp = inp.field
#             wrap = inp.wrap
#         npinputs.append(inp)
#     npkwargs = {}
#     for key, val in kwargs.items():
#         if isinstance(val, Field):
#             val = val.field
#         if isinstance(val, tuple):  # this happens for key 'out'
#             val0 = val
#             val = ()
#             for v in val0:
#                 if isinstance(v, Field):
#                     v = v.field
#                 val += (v,)
#         npkwargs[key] = val
#     res = func(*npinputs, **npkwargs)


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
        if not hasattr(cls, 'groups'):  # groups as property
            field.groups = groups
        return field

    def __array_ufunc__(self, ufunc, method, *inputs, **kwargs):
        # Get backend fields from inputs
        npinputs = []
        for inp in inputs:
            if isinstance(inp, Field):
                inp = inp.field
            npinputs.append(inp)
        if len(npinputs) == 2:
            x1, x2 = npinputs
            types = (list, tuple, int, float, bool)
            x1 = np.asarray(x1) if isinstance(x1, types) else x1
            x2 = np.asarray(x2) if isinstance(x2, types) else x2
            if x1.ndim > x2.ndim:
                if x2.shape == x1.shape[:x2.ndim]:
                    x2 = x2.reshape(x2.shape + (1,)*(x1.ndim - x2.ndim))
            if x1.ndim < x2.ndim:
                if x1.shape == x2.shape[:x1.ndim]:
                    x1 = x1.reshape(x1.shape + (1,)*(x2.ndim - x1.ndim))
            npinputs = [x1, x2]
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

    def __array_function__(self, func, types, args, kwargs):
        # if func not in HANDLED_FUNCTIONS:
        #     return NotImplemented
        # # Note: this allows subclasses that don't override
        # # __array_function__ to handle DiagonalArray objects.
        # # if not all(issubclass(t, self.__class__) for t in types):
        # #     return NotImplemented
        # return self.wrap(HANDLED_FUNCTIONS[func](*args, **kwargs))
        if func in HANDLED_FUNCTIONS:
            func = HANDLED_FUNCTIONS[func]
        # Get backend fields from inputs
        npinputs = []
        for inp in args:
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
        return self.wrap(func(*npinputs, **npkwargs))

        # if 'cupy' not  in func.__module__:
        #     return self.wrap(func(*npinputs, **npkwargs))
        # else:
        #     return self.wrap(func(*args, **kwargs))

    def __array__(self, dtype=None, copy=None):
        if dtype is not None:
            return self.field.astype(dtype)
        return self.field

    @property
    def __cuda_array_interface__(self):
        try:
            return self.field.__cuda_array_interface__
        except AttributeError:
            # this is for creating cupy array from numpy field like this
            # cf = cupy.asarray(f)
            # import cupy
            # return cupy.asarray(self.field).__cuda_array_interface__
            pass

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

    def __repr__(self):
        s = 'Field type:   {}\n'.format(self.__class__.__name__)
        if hasattr(self, 'domain'):
            s += 'Field domain: {}\n'.format(
                self.domain.__class__.__name__)
            s += '    etype: {}\n'.format(self.domain.etype.__class__.__name__)
            s += '    nnode: {}\n'.format(self.domain.nnode)
            s += '    nelem: {}\n'.format(self.domain.nelem)
        s += 'Field data:\n'
        s += repr(self.field)

        return s

    def copy(self):
        copied_data = self.field.copy()
        cp = self.__class__(copied_data, self.prefix, self.groups)
        return cp

    ################
    def diagonal(self, *args, **kwargs):
        return self.field.diagonal(*args, **kwargs)

    def trace(self, *args, **kwargs):
        return self.field.trace(*args, **kwargs)

    def all(self, *args, **kwargs):
        return self.wrap(np.all(self.field, *args, **kwargs))

    def any(self, *args, **kwargs):
        return self.wrap(np.any(self.field, *args, **kwargs))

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

    def ravel(self, *args, **kwargs):
        # return self.wrap(np.reshape(self.field, *args, **kwargs))
        return self.wrap(np.ravel(self.field, *args, **kwargs))

    def swapaxes(self, *args, **kwargs):
        # return self.wrap(np.reshape(self.field, *args, **kwargs))
        return self.wrap(self.field.swapaxes(*args, **kwargs))

    def astype(self, dtype):
        # inefficient, data is copied twice, at copy and astype
        cp = self.copy()
        cp.field = cp.field.astype(dtype)
        return cp
    ################

    @property
    def flags(self):
        return self.field.flags

    @property
    def size(self):
        return self.field.size

    @property
    def ndim(self):
        return self.field.ndim

    @property
    def dtype(self):
        return self.field.dtype

    @property
    def base(self):
        return self.field

    @property
    def shape(self):
        return self.field.shape

    @property
    def average(self):
        return self.mean(axis=self.paxes)

    def __getitem__(self, key):
        key = self._get_key(key)
        return np.ndarray.__getitem__(self.field, key)
        # return self.wrap(np.ndarray.__getitem__(self.field, key))
        # TODO: get subdomain here?

    def __setitem__(self, key, value):
        key = self._get_key(key)
        # CC
        if hasattr(value, 'field'):
            value = value.field
        value = np.asarray(value)
        # CC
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
        return math.prod(self.sshape)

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
        if isinstance(data, np.dtype) or data is None:
            return data
        if not isinstance(data, tuple):
            data = np.asarray(data)
            if data.ndim == 0:
                return data.item()
            if data.shape[:self.prefix] != self.pshape:
                return data
            return self.factory(data)
        else:
            toreturn = ()
            for d in data:
                d = np.asarray(d)
                if d.ndim == 0:
                    toreturn += (data.item(),)
                if d.shape[:self.prefix] != self.pshape:
                    toreturn += (data,)
                else:
                    toreturn += (self.factory(d),)
            return toreturn

    def component(self, *sidx):
        assert len(sidx) == self.sufix
        return self.factory(self.field[..., *sidx])

    # def __reduce__(self):
    #     # Get the parent's __reduce__ tuple
    #     pickled_state = super(Field, self).__reduce__()
    #     # Create our own tuple to pass to __setstate__  (with custom __dict__)
    #     new_state = pickled_state[2] + (self.__dict__,)
    #     # Return a tuple that replaces the parent's __setstate__ tuple
    #     # with our own
    #     return (pickled_state[0], pickled_state[1], new_state)
    #
    # def __setstate__(self, state):
    #     self.__dict__.update(state[-1])  # Recover __dict__
    #     # Call the parent's __setstate__ with the other tuple elements.
    #     super(Field, self).__setstate__(state[0:-1])


# TESTS
if __name__ == '__main__':
    from fempy.tests import testmodule
    testmodule(str(__file__),
               opts=[],
               append_default_opts=True)
