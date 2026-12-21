import jax
import jax.numpy as jnp

import numpy as np

from fempy.pytree import Pytree, value_key


class Point(Pytree):
    _static = ("label",)

    def __init__(self, x, y, label):
        self.x = x
        self.y = y
        self.label = label


class Point3(Point):
    _static = ("dim",)

    def __init__(self, x, y, z, label):
        super().__init__(x, y, label)
        self.z = z
        self.dim = 3


def test_flatten_roundtrip():
    p = Point(jnp.array(1.), jnp.array([2., 3.]), "a")
    leaves, treedef = jax.tree_util.tree_flatten(p)
    assert len(leaves) == 2
    q = jax.tree_util.tree_unflatten(treedef, leaves)
    assert isinstance(q, Point)
    assert q.label == "a"
    assert jnp.allclose(q.y, p.y)


def test_static_inherited():
    p = Point3(1., 2., 3., "b")
    leaves = jax.tree_util.tree_leaves(p)
    assert len(leaves) == 3  # x, y, z; label and dim are static
    assert Point3._static_names == {"label", "dim"}


def test_jit_grad_and_keys():
    @jax.jit
    def f(p):
        return p.x*jnp.sum(p.y)

    p = Point(jnp.array(2.), jnp.array([1., 3.]), "c")
    assert jnp.allclose(f(p), 8.)
    g = jax.grad(f)(p)
    assert isinstance(g, Point) and g.label == "c"
    assert jnp.allclose(g.x, 4.) and jnp.allclose(g.y, 2.)
    paths = [jax.tree_util.keystr(k)
             for k, _ in jax.tree_util.tree_flatten_with_path(p)[0]]
    assert paths == [".x", ".y"]


def test_replace():
    p = Point(1., 2., "a")
    q = p.replace(x=5.)
    assert q.x == 5. and p.x == 1. and q.label == "a"


def make(a, b):
    """A closure of (a, b)."""
    def f(x):
        return a * x + b
    return f


def test_value_key():
    """Equal by value: arrays (numpy, jax), pytrees, closures made again
    of equal values; by identity: other objects, traced values."""
    from fempy import shapes
    a = np.arange(3.0)
    assert value_key(a) == value_key(jnp.arange(3.0))
    assert value_key(a) != value_key(a.astype(np.float32))
    assert value_key(a) != value_key(a + 1)
    assert value_key(make(a, 1.0)) == value_key(make(a.copy(), 1.0))
    assert value_key(make(a, 1.0)) != value_key(make(a, 2.0))
    assert hash(value_key(make(a, 1.0))) == hash(value_key(make(a, 1.0)))
    d = shapes.rectangle(1, 1, 2, 2)
    assert value_key(d.boundary) == value_key(d.boundary)
    assert value_key(d.boundary) != value_key(shapes.rectangle(
        2, 1, 2, 2).boundary)
    o = object()
    assert value_key([o, 1]) == value_key([o, 1])
    assert value_key(object()) != value_key(object())

    def traced(x):
        assert value_key(x) != value_key(x * 1.0)
        assert value_key(x) == value_key(x)
        return x
    jax.jit(traced)(1.0)
