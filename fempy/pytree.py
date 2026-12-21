"""
Objects that JAX treats as pytrees.

The objects of fempy, such as domains, fields, laws and models, are pytrees.
:func:`jax.jit`, :func:`jax.grad`, :func:`jax.vmap` and the other
transformations of JAX take them as arguments and return them, and they trace
their arrays. :class:`Pytree` is the base class of these objects, and of one's
own objects of this kind.
"""

import jax
from jax.tree_util import GetAttrKey

__all__ = ["Pytree"]


class Pytree:
    """
    Base class of objects that JAX treats as pytrees.

    A subclass is registered with JAX when it is defined. The attributes of its
    instances are of two kinds:

    - *Static* attributes, named in the class attribute ``_static`` (of the
      class and its bases together). They are the auxiliary data of the pytree,
      compared by equality, and should be hashable. A change of them traces and
      compiles again.
    - *Children*, all the other attributes. They are arrays, nested pytrees or
      None, which the transformations of JAX trace.

    The class attributes are not part of the pytree. Constants, such as the
    tables of a reference element, are thus kept there. An instance rebuilt by
    JAX is made without calling ``__init__``.

    Examples
    --------
    A spring is defined whose stiffness is traced and whose name is static. Its
    stiffness is the only leaf, and the spring passes through :func:`jax.jit`
    and :func:`jax.grad`:

    >>> import jax
    >>> import jax.numpy as jnp
    >>> from fempy.pytree import Pytree
    >>> class Spring(Pytree):
    ...     _static = ("name",)
    ...     def __init__(self, k, name):
    ...         self.k, self.name = k, name
    ...     def force(self, x):
    ...         return self.k * x
    >>> s = Spring(jnp.asarray(2.0), "a")
    >>> jax.tree_util.tree_leaves(s)
    [Array(2., dtype=float64, weak_type=True)]
    >>> float(jax.jit(lambda s: s.force(3.0))(s))
    6.0
    >>> float(jax.grad(lambda s: s.force(3.0))(s).k)
    3.0
    """

    _static = ()

    def __init_subclass__(cls, **kwargs):
        super().__init_subclass__(**kwargs)
        static = set()
        for c in cls.__mro__:
            static.update(c.__dict__.get("_static", ()))
        cls._static_names = frozenset(static)
        jax.tree_util.register_pytree_with_keys(
            cls,
            cls._tree_flatten_with_keys,
            cls._tree_unflatten,
            cls._tree_flatten,
        )

    def _tree_flatten(self):
        d = self.__dict__
        keys = sorted(d)
        dynamic = tuple(k for k in keys if k not in self._static_names)
        static = tuple((k, d[k]) for k in keys if k in self._static_names)
        return tuple(d[k] for k in dynamic), (dynamic, static)

    def _tree_flatten_with_keys(self):
        children, aux = self._tree_flatten()
        keyed = tuple((GetAttrKey(k), c) for k, c in zip(aux[0], children))
        return keyed, aux

    @classmethod
    def _tree_unflatten(cls, aux, children):
        dynamic, static = aux
        obj = object.__new__(cls)
        obj.__dict__.update(zip(dynamic, children))
        obj.__dict__.update(static)
        return obj

    def replace(self, **changes):
        """
        Return a copy of the object with some attributes replaced.

        Parameters
        ----------
        **changes
            New values of the attributes, by name.

        Returns
        -------
        Pytree
            Copy of the object, made without calling ``__init__``. The
            attributes not given are shared with the object.
        """
        obj = object.__new__(type(self))
        obj.__dict__.update(self.__dict__)
        obj.__dict__.update(changes)
        return obj


class _Ident:
    """An object in a value key, compared by identity (kept alive)."""

    __slots__ = ("obj",)

    def __init__(self, obj):
        self.obj = obj

    def __hash__(self):
        return id(self.obj)

    def __eq__(self, other):
        return isinstance(other, _Ident) and self.obj is other.obj


def value_key(x, _seen=None):
    """
    A hashable key of x by value, for the caches of compiled code keyed
    by objects that are rebuilt with the same contents (e.g. the
    constraints of a cell built again in each run): what tracing would
    bake in compares equal. Arrays by dtype, shape and bytes; pytrees
    (Domain, fields, Model: their structure and leaves); tuples, lists
    and dicts by their items; functions by their code, defaults and the
    keys of the cells they close over (a closure made again of equal
    values is equal); numbers, strings, None and classes as they are.
    Anything else, and traced values, by identity.
    """
    import types

    import numpy as np
    if x is None or isinstance(x, (bool, int, float, complex, str, bytes,
                                   type)):
        return x
    seen = set() if _seen is None else _seen
    if id(x) in seen:                       # (a cycle: by identity)
        return _Ident(x)
    if isinstance(x, jax.core.Tracer):
        return _Ident(x)
    if isinstance(x, (np.ndarray, np.generic, jax.Array)):
        a = np.asarray(x)
        if a.dtype == object:
            return _Ident(x)
        return ("array", a.dtype.str, a.shape,
                np.ascontiguousarray(a).tobytes())
    seen = seen | {id(x)}
    if isinstance(x, (tuple, list)):
        return (type(x).__name__,) + tuple(value_key(v, seen) for v in x)
    if isinstance(x, dict):
        try:
            items = sorted(x.items())
        except TypeError:
            return _Ident(x)
        return ("dict",) + tuple((k, value_key(v, seen)) for k, v in items)
    if isinstance(x, types.FunctionType):
        cells = ()
        if x.__closure__:
            try:
                cells = tuple(value_key(c.cell_contents, seen)
                              for c in x.__closure__)
            except ValueError:              # (an empty cell)
                return _Ident(x)
        return ("function", x.__code__, value_key(x.__defaults__, seen),
                value_key(x.__kwdefaults__, seen), cells)
    if isinstance(x, Pytree):
        leaves, treedef = jax.tree_util.tree_flatten(x)
        try:
            hash(treedef)
        except TypeError:
            return _Ident(x)
        return ("pytree", treedef) + tuple(value_key(v, seen)
                                           for v in leaves)
    return _Ident(x)
