import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import shapes, tensor as T
from fempy.assembly import (Matrix, Pattern, energy, load, residual,
                            set_method, tangent, weak)
from fempy.fields import eField, gField, nField
from fempy.solvers import dofs, newton, solve
from fempy.tests.test_fields import _to_quadratic, grid

allc = np.allclose


_DEFAULT_METHOD = set_method("point")  # module default, before any fixture
set_method(_DEFAULT_METHOD)


@pytest.fixture(autouse=True, params=["element", "point"])
def method(request):
    """Every test runs with both differentiation methods by default."""
    old = set_method(request.param)
    yield request.param
    set_method(old)


def laplace(v, gv, u, gu, x):
    return T.ddot(gu, gv) if gu.ndim == 2 else gu @ gv


def hexgrid(n=2):
    """Unit cube, n^3 hexa8 elements."""
    return shapes.box(1, 1, 1, n)


def test_laplace_matrix():
    d = grid(3, "quad4")
    u = nField(d, 0.0)
    K = tangent(d, weak(laplace), u)
    A = np.asarray(K.todense())
    assert isinstance(K, Matrix) and K.shape == (16, 16)
    assert allc(A, A.T) and allc(A.sum(1), 0)
    assert allc(K.to_scipy().toarray(), A)
    # energy form gives the same matrix
    Ke = tangent(d, energy(lambda u, gu, x: 0.5 * gu @ gu), u)
    assert allc(Ke.data, K.data)
    # residual of a linear form = K @ u
    w = nField(d, np.random.default_rng(0).random(d.nnode))
    r = residual(d, weak(laplace), w)
    assert isinstance(r, nField) and allc(r.data, A @ w.data)
    assert allc((K @ w).data, r.data)
    # chunked assembly
    assert allc(tangent(d, weak(laplace), u, batch_size=4).data,
                K.data)
    assert allc(residual(d, weak(laplace), w, batch_size=5).data,
                r.data)
    # pattern cached per topology and dofs per node
    assert Pattern.of(d) is K.pattern
    assert allc((K + K).data, 2 * K.data) and allc((2 * K - K).data, K.data)
    assert allc((K / 4).data, 0.25 * K.data) and allc((K * 2).data,
                                                       (2 * K).data)
    with pytest.raises(ValueError):
        K + tangent(d, weak(laplace), nField(d, [0.0, 0.0]))
    for other in (1.0, A, K.data):      # (sums of matrices only)
        for op in (lambda: K + other, lambda: K - other,
                   lambda: other - K):
            with pytest.raises(TypeError):
                op()


def test_chunk_memory():
    """A mesh above _CHUNK_MIN elements is assembled in chunks by the
    estimate of its kernel's intermediates within the chunk memory, the
    same residual and tangent as at once (None); a small mesh at once;
    the memory checked."""
    from fempy import assembly as A
    d = hexgrid(11)                     # 1331 elements
    u = nField(d, 0.0)
    w = nField(d, np.random.default_rng(0).random(d.nnode))
    old = A.set_chunk_memory(None)
    try:
        K, r = tangent(d, weak(laplace), u), residual(d, weak(laplace), w)
        A.set_chunk_memory(1)           # (chunks of _CHUNK_MIN: two)
        fn = weak(laplace)
        args = [jnp.zeros((d.nelem, 8, 3))]
        assert A._chunk_size(lambda x: x * 2.0, args, d.nelem) == \
            A._CHUNK_MIN
        assert A._chunk_size(lambda x: x, args, A._CHUNK_MIN) is None
        assert allc(tangent(d, fn, u).data, K.data)
        assert allc(residual(d, fn, w).data, r.data)
        with pytest.raises(ValueError, match="positive"):
            A.set_chunk_memory(0)
    finally:
        A.set_chunk_memory(old)
    assert A.set_chunk_memory(old) == old


def test_chunk_index_dtype():
    """The padded indices of the chunks keep the int32 of the pattern's
    slots: an int64 padding doubled their memory, a constant of the
    program, on the host and on the device."""
    from jax.extend.core import Jaxpr
    from fempy import assembly as A
    d = hexgrid(11)                     # 1331 elements
    u = nField(d, 0.0)

    def eqns(jaxpr):                    # (also those of inner jaxprs)
        for e in jaxpr.eqns:
            yield e
            for p in e.params.values():
                for q in (p if isinstance(p, (list, tuple)) else [p]):
                    q = getattr(q, "jaxpr", q)
                    if isinstance(q, Jaxpr):
                        yield from eqns(q)

    old = A.set_chunk_memory(1)         # (chunks of _CHUNK_MIN: two)
    try:
        jaxpr = jax.make_jaxpr(
            lambda u: tangent(d, weak(laplace), u).data)(u).jaxpr
    finally:
        A.set_chunk_memory(old)
    scans = [e for e in eqns(jaxpr) if e.primitive.name == "scan"]
    ints = [v.aval.dtype for e in scans for v in e.invars
            if jnp.issubdtype(v.aval.dtype, jnp.integer)]
    assert scans and ints and all(t == jnp.int32 for t in ints)


def test_chunk_point_input():
    """A parameter that is a pytree per element (a PointInput: the value
    and the gradient of a field and the coordinates at the points) is
    assembled in chunks too, the same as at once: by the estimate of a
    mesh above _CHUNK_MIN (also traced, as in a compiled step), in chunks
    of _CHUNK_MIN and by batch_size."""
    from fempy import assembly as A
    from fempy.assembly import PointInput

    class Sq(PointInput):
        def at(self, w, gw, x):
            return w ** 2 + gw @ gw

    kern = weak(lambda v, gv, u, gu, x, c: c * (gu @ gv))
    d = hexgrid(11)                     # 1331 elements
    rng = np.random.default_rng(0)
    u, w = nField(d, rng.random(d.nnode)), nField(d, rng.random(d.nnode))

    def r(wd, **kw):
        return residual(d, kern, u, Sq(nField(d, wd)), **kw).data

    def K(**kw):
        return tangent(d, kern, u, Sq(w), **kw).data

    old = A.set_chunk_memory(None)
    try:
        r0, K0 = r(w.data), K()
        A.set_chunk_memory(old)
        assert allc(jax.jit(r)(w.data), r0)
        assert allc(K(), K0)
        A.set_chunk_memory(1)           # (chunks of _CHUNK_MIN: two)
        assert allc(jax.jit(r)(w.data), r0)
        assert allc(K(), K0)
        A.set_chunk_memory(None)
        assert allc(r(w.data, batch_size=500), r0)
        assert allc(K(batch_size=500), K0)
    finally:
        A.set_chunk_memory(old)


def test_remat_reverse():
    """A reverse pass through the assembly keeps the inputs of the
    elements, not the intermediates of their kernel (rematerialized): the
    basis at the Gauss points alone would take 2 kB per hexahedron."""
    d = hexgrid(6)
    u = nField(d, jnp.linspace(0.0, 1.0, d.nnode))

    def form(v, gv, u, gu, x, k):
        return k * (gu @ gv)

    def f(k):
        return residual(d, weak(form), u, eField(d, k)).data
    r, back = jax.vjp(f, jnp.ones(d.nelem))
    kept = sum(np.asarray(a).nbytes for a in jax.tree_util.tree_leaves(back)
               if hasattr(a, "nbytes"))
    assert kept < 600 * d.nelem
    h = 1e-6
    e = np.zeros(d.nelem)
    e[3] = 1.0
    fd = (f(1.0 + h * e) - f(1.0 - h * e)) / (2 * h)
    c = np.random.default_rng(1).random(r.shape)
    assert allc(back(jnp.asarray(c))[0][3], np.sum(c * fd), rtol=1e-6)


def test_tangent_is_jacobian():
    d = grid(2, "tria3")

    def f(v, gv, u, gu, x, k):  # nonsymmetric, nonlinear
        b = jnp.array([1.0, 0.5])
        return (k + u ** 2) * gu @ gv + (b @ gu) * v * u

    k = eField(d, np.linspace(1, 2, d.nelem))
    u = nField(d, np.random.default_rng(1).random(d.nnode))
    K = tangent(d, weak(f), u, k)
    J = jax.jacfwd(lambda w: residual(d, weak(f), u._new(w), k)
                   .data)(u.data)
    assert allc(K.todense(), J)


def test_vector_unknowns_and_params():
    d = grid(2, "quad4")
    u = nField(d, np.random.default_rng(2).random((d.nnode, 2)))
    lam = 1.0
    mu = eField(d, np.arange(1.0, d.nelem + 1))
    mun = nField(d, 1.0) + 0 * d.x[:, 0]  # nField parameter

    def psi(u, gu, x, lam, mu):
        eps = T.sym(gu)
        return 0.5 * lam * T.tr(eps) ** 2 + mu * T.ddot(eps, eps)

    K = tangent(d, energy(psi), u, lam, mu)
    assert K.shape == (2 * d.nnode,) * 2
    assert allc(K.todense(), K.todense().T)
    # block layout: dense, scipy and products agree; tangent = jacobian
    A = np.asarray(K.todense())
    assert K.k == 2 and K.data.shape == (K.pattern.nnzb, 2, 2)
    assert allc(K.to_scipy().toarray(), A)
    x = np.random.default_rng(5).random(2 * d.nnode)
    assert allc(K @ x, A @ x)
    J = jax.jacfwd(lambda w: residual(d, energy(psi), u._new(w),
                                             lam, mu).data)(u.data)
    assert allc(J.reshape(A.shape), A)
    # rigid body motions are in the kernel
    for rb in ([1.0, 0.0], [0.0, 1.0]):
        assert allc(K @ np.tile(rb, d.nnode), 0)
    rot = np.c_[-d.coors[:, 1], d.coors[:, 0]].ravel()
    assert allc(K @ rot, 0)
    # node, element and Gauss point parameters agree for constants
    K1 = tangent(d, energy(psi), u, lam, mun)
    K2 = tangent(d, energy(psi), u, lam, gField(d, 1.0))
    K3 = tangent(d, energy(psi), u, lam, 1.0)
    assert allc(K1.data, K3.data) and allc(K2.data, K3.data)
    # a low level kernel: element parameters arrive per element
    def kern(etype, xe, ue, c):
        assert c.shape == ()
        return c * ue
    r = residual(d, kern, u, eField(d, 2.0))
    count = np.bincount(np.asarray(d.conec).ravel(), minlength=d.nnode)
    assert allc(r.data, 2 * count[:, None] * u.data)


def poisson_error(n, etype):
    base = "quad4" if etype in ("quad4", "quad8", "quad9") else "tria3"
    d = grid(n, base)
    if etype != base:
        d = _to_quadratic(d, etype)
    pi = np.pi

    def exact(x):
        return jnp.sin(pi * x[..., 0]) * jnp.sin(pi * x[..., 1])

    def f(v, gv, u, gu, x):
        return gu @ gv - 2 * pi ** 2 * exact(x) * v

    u = nField(d, 0.0)
    fixed = dofs(u, d.boundary.nodes)
    u = newton(lambda u: (residual(d, weak(f), u),
                          tangent(d, weak(f), u)), u, fixed)
    err = (u.ongauss - d.xg.map(exact)) ** 2
    return float(jnp.sqrt(err.integrate()))


@pytest.mark.parametrize("etype, rate", [("quad4", 2), ("tria3", 2),
                                         ("tria6", 3), ("quad9", 3)])
def test_poisson_convergence(etype, rate):
    e1, e2 = poisson_error(4, etype), poisson_error(8, etype)
    assert np.log2(e1 / e2) > rate - 0.3


def elastic(lam, mu):
    def psi(u, gu, x):
        eps = T.sym(gu)
        return 0.5 * lam * T.tr(eps) ** 2 + mu * T.ddot(eps, eps)
    return energy(psi)


@pytest.mark.parametrize("d", [grid(3, "quad4"), grid(3, "tria3"),
                               hexgrid(2)], ids=["quad4", "tria3", "hexa8"])
def test_patch_test(d):
    """Linear displacement on the boundary: exact inside."""
    H = np.random.default_rng(3).normal(size=(d.ndime, d.ndime)) * 0.1
    exact = np.asarray(d.coors) @ H.T
    kern = elastic(1.0, 0.7)
    u = nField(d, 0.0 * exact)
    b = d.boundary.nodes
    u = u.at[b].set(exact[b])
    u = newton(lambda u: (residual(d, kern, u),
                          tangent(d, kern, u)), u, dofs(u, b))
    assert allc(u.data, exact)


def test_tension_neumann():
    """Uniaxial tension: traction on the right edge, symmetry supports."""
    d = grid(4, "quad4")
    x = np.asarray(d.coors)
    d = d.with_groups(ngroups={"left": x[:, 0] == 0, "right": x[:, 0] == 1,
                               "bottom": x[:, 1] == 0})
    lam, mu, s = 1.0, 0.7, 0.01
    E, nu = mu * (3 * lam + 2 * mu) / (lam + mu), lam / (2 * (lam + mu))
    E, nu = E / (1 - nu ** 2), nu / (1 - nu)  # plane strain
    kern = elastic(lam, mu)
    right = d.boundary["right"]
    assert allc(right.vol, 1)
    u = nField(d, [0.0, 0.0])
    fext = load(right, [s, 0.0])
    assert allc(fext.data.sum(0), [s, 0])
    fixed = np.r_[dofs(u, "left", 0), dofs(u, "bottom", 1)]

    def system(u):
        return (residual(d, kern, u) - fext,
                tangent(d, kern, u))

    u = newton(system, u, fixed)
    assert allc(u.data[:, 0], s / E * x[:, 0])
    assert allc(u.data[:, 1], -nu * s / E * x[:, 1])


def test_nonlinear_newton(capsys):
    d = grid(4, "tria3")

    def f(v, gv, u, gu, x):
        return (1 + u ** 2) * gu @ gv - 10.0 * v

    u = nField(d, 0.0)
    fixed = dofs(u, d.boundary.nodes)

    def system(u):
        return residual(d, weak(f), u), tangent(d, weak(f), u)

    u = newton(system, u, fixed, verbose=True)
    out = capsys.readouterr().out.splitlines()
    assert 3 <= len(out) <= 7  # quadratic convergence
    r = residual(d, weak(f), u).data
    free = np.setdiff1d(np.arange(d.nnode), fixed)
    assert np.abs(r[free]).max() < 1e-9
    with pytest.raises(RuntimeError):
        newton(system, nField(d, 0.0), fixed, maxiter=1)


def test_subdomain_unused_nodes():
    d = grid(4, "quad4")
    s = d.subdomain(np.arange(8))  # two columns of elements
    u = nField(s, 0.0)
    K = tangent(s, weak(laplace), u)
    assert K.shape == (d.nnode, d.nnode)
    assert K.active.sum() == len(s.nodes)
    # mass: load of 1 sums to the area, the mass matrix too
    assert allc(load(s, 1.0).data.sum(), s.vol)
    M = tangent(s, weak(lambda v, gv, u, gu, x: u * v), u)
    assert allc(M.data.sum(), s.vol)
    # solve with unused nodes: they stay 0
    fixed = dofs(u, s.boundary.nodes)
    du = solve(K, -load(s, 1.0), fixed)
    unused = np.setdiff1d(np.arange(d.nnode), s.nodes)
    assert allc(du.data[unused], 0) and du.data.max() > 0
    # solve with prescribed values of the fixed dofs, flat arrays
    du2 = solve(K, np.zeros(d.nnode), fixed, du_fixed=1.0)
    assert allc(du2[s.nodes], 1)
    # nothing free
    du3 = solve(K, np.ones(d.nnode), dofs(u, s.nodes), du_fixed=2.0)
    assert allc(du3[s.nodes], 2) and allc(du3[unused], 0)


def test_load_compiled_as_the_residual():
    """load (one compiled program of the arrays, _load_arrays) equal to
    the residual of its weak form (the batched path) for every kind of
    f and F, on a domain and a boundary; axisymmetric: f times 2 pi r."""
    from fempy.assembly import _load_on
    d = shapes.rectangle(2.0, 1.0, nx=5, ny=3, etype="quad8")
    b = d.boundary["top"]
    rng = np.random.default_rng(1)
    g = (d.nelem, d.ngauss)
    cases = [(d, [1.0, -2.0], None), (d, 2.5, None),
             (d, nField(d, rng.normal(size=(d.nnode, 2))), None),
             (d, eField(d, rng.normal(size=(d.nelem, 2))), None),
             (d, gField(d, rng.normal(size=g + (2,))), None),
             (d, None, rng.normal(size=(2, 2))),
             (d, gField(d, rng.normal(size=g)),
              gField(d, rng.normal(size=g + (2,)))),
             (b, [0.0, -3.0], None), (b, -2.0 * b.normal, None)]
    for w, f, F in cases:
        ref = load(w, f, F, batch_size=10 ** 9).data
        assert allc(load(w, f, F).data, ref, atol=1e-15)
    r2 = 2 * np.pi * b.xg.data[..., 0]
    ref = load(b, gField(b, r2[..., None] * jnp.asarray([0.0, -3.0])),
               batch_size=10 ** 9).data
    ba = b.with_measure(axisymmetric=True)
    assert allc(_load_on(ba, [0.0, -3.0], None).data, ref,
                atol=1e-14)
    with pytest.raises(ValueError, match="F of value shape"):
        load(d, [1.0, 0.0], np.zeros((3, 2)))


def test_load():
    d = grid(2, "tria3")
    c = load(d, 2.0).data
    assert allc(load(d, nField(d, 2.0)).data, c)
    assert allc(load(d, eField(d, 2.0)).data, c)
    assert allc(load(d, gField(d, 2.0)).data, c)
    assert allc(load(d, [1.0, 2.0]).data, load(d, np.array([1.0, 2.0])).data)
    v = load(d, nField(d, [1.0, 2.0]))
    assert v.vshape == (2,) and allc(v.data.sum(0), [d.vol, 2 * d.vol])
    # gradient term: int F : grad N = - (internal forces of a stress F)
    s0 = np.array([[1.0, 0.2], [0.2, -0.5]])
    fF = load(d, F=s0)
    assert fF.vshape == (2,) and allc(fF.data.sum(0), 0)  # self-balanced
    kern = energy(lambda u, gu, x: T.ddot(jnp.asarray(s0), gu))
    assert allc(fF.data, residual(d, kern, nField(d, [0.0, 0.0])).data)
    # both terms
    assert allc(load(d, [1.0, 0.0], s0).data, load(d, [1.0, 0.0]).data
                + fF.data)
    # constant stress on the whole boundary = its traction s0 . n
    b = d.boundary
    assert allc(load(b, b.normal @ s0).data[b.nodes].sum(0), 0)
    # pressure with a node field (mixed kinds)
    p = nField(d, 1.0)
    assert allc(load(b, -p * b.normal).data.sum(0), 0, atol=1e-14)
    with pytest.raises(ValueError):
        load(d)
    with pytest.raises(ValueError):
        load(d, [1.0, 0.0], np.eye(3))


def test_jit_and_derivatives():
    d = grid(3, "quad4")
    u = nField(d, np.random.default_rng(4).random(d.nnode))

    def f(v, gv, u, gu, x, k):
        return k * gu @ gv

    @jax.jit
    def compliance(k, coors):
        dd = d.replace(coors=coors)
        r = residual(dd, weak(f), u._new(u.data), k)
        return r.data @ u.data

    k = eField(d, 1.0)
    g = jax.grad(compliance)(k, d.coors)
    assert isinstance(g, eField)
    eps = 1e-6
    k2 = k.at[3].add(eps)
    fd = (compliance(k2, d.coors) - compliance(k, d.coors)) / eps
    assert allc(g.data[3], fd, rtol=1e-4)
    gx = jax.grad(compliance, argnums=1)(k, d.coors)
    assert gx.shape == d.coors.shape and np.isfinite(gx).all()


def test_errors():
    d = grid(2, "quad4")
    with pytest.raises(TypeError):
        residual(d, weak(laplace), eField(d, 0.0))
    with pytest.raises(ValueError):
        residual(d, weak(laplace), nField(d, 0.0),
                        eField(grid(3, "quad4"), 0.0))
    with pytest.raises(ValueError):
        dofs(nField(d, [0.0, 0.0]), None, comps=[2])
    with pytest.raises(ValueError, match="scalar"):
        residual(d, weak(lambda v, gv, u, gu, x: gu * v),
                        nField(d, 0.0))


@pytest.mark.parametrize("vshape", [(), (2,), (2, 2)])
def test_methods_agree(vshape):
    """Element and point methods: same residuals and tangents."""
    d = _to_quadratic(grid(2, "tria3"), "tria6")
    rng = np.random.default_rng(6)
    u = nField(d, rng.random((d.nnode,) + vshape))
    kn = nField(d, 1 + rng.random(d.nnode))
    ke_ = eField(d, 1 + rng.random(d.nelem))
    kg = gField(d, 1 + rng.random((d.nelem, d.ngauss)))
    c = jnp.asarray(rng.random(vshape))

    def psi(u, gu, x, a, b, g, c):  # nonlinear in u and gu, uses x
        return (a * jnp.sum(gu ** 2) * (1 + jnp.sum(u ** 2)) + b * jnp.sum(
            u * c) * x[0] + g * jnp.sum(gu) ** 2)

    def f(v, gv, u, gu, x, a, b, g, c):  # nonsymmetric
        return (a * jnp.sum(gu * gv) * (1 + jnp.sum(u ** 2))
                + b * jnp.sum(gu[..., 0] * v) + g * jnp.sum(c * u * v) * x[1])

    params = (kn, ke_, kg, c)
    for make in (energy, weak):
        fn = psi if make is energy else f
        ke, kp = make(fn, "element"), make(fn, "point")
        assert ke.method == "element" and kp.method == "point"
        assert allc(residual(d, kp, u, *params).data,
                    residual(d, ke, u, *params).data)
        Ke, Kp = tangent(d, ke, u, *params), tangent(d, kp, u, *params)
        assert allc(Kp.data, Ke.data)
        assert allc(tangent(d, kp, u, *params, batch_size=3).data, Ke.data)
    # boundary (tangential gradients) and 3D
    b = d.boundary
    for dd in (b, hexgrid(2)):
        w = nField(dd, rng.random((dd.nnode, dd.ndime)))
        k1, k2 = energy(psi, "element"), energy(psi, "point")
        p = (1.0, 0.5, 0.3, jnp.ones(dd.ndime))
        assert allc(residual(dd, k2, w, *p).data, residual(dd, k1, w, *p).data)
        assert allc(tangent(dd, k2, w, *p).data, tangent(dd, k1, w, *p).data)


def test_default_method():
    assert _DEFAULT_METHOD == "point"


def test_set_method():
    k = energy(lambda u, gu, x: gu @ gu)
    old = set_method("point")
    assert k.method == "point"
    assert energy(lambda u, gu, x: 0.0, "element").method == "element"
    assert set_method("element") == "point" and k.method == "element"
    set_method(old)
    with pytest.raises(ValueError):
        set_method("fast")
    with pytest.raises(ValueError):
        weak(lambda v, gv, u, gu, x: 0.0, method="fast")


def test_matrix_ell_transpose_diagonal():
    """K @ x (ELL), K.T, diagonal blocks and symmetry vs scipy, also with
    unused nodes (subdomain) and a non-symmetric kernel."""
    d = grid(4, "quad8")
    s = d.subdomain(np.arange(6))
    u = nField(d, [0.0, 0.0])
    adv = weak(lambda v, gv, u, gu, x: T.ddot(gu, gv) + gu[:, 0] @ v)
    for dom in (d, s):
        for kern, sym in ((energy(lambda u, gu, x: T.ddot(gu, gu)), True),
                          (adv, False)):
            K = tangent(dom, kern, u)
            A = K.to_scipy()
            x = np.random.default_rng(1).random(K.shape[0])
            assert allc(K @ x, A @ x)
            assert allc(K.T @ x, A.T @ x)
            X = np.random.default_rng(2).random((K.shape[0], 5))
            assert allc(K @ X, A @ X)               # several columns
            assert allc(K @ X[:, :1], A @ X[:, :1])
            assert allc(K.T.to_scipy().toarray(), A.T.toarray())
            Ad = A.toarray().reshape(d.nnode, 2, d.nnode, 2)
            i = np.arange(d.nnode)
            assert allc(K.diagonal(), Ad[i, :, i, :])
            assert bool(K.is_symmetric()) == sym


def test_matrix_symmetric_mixed_units():
    """is_symmetric compares the matrix scaled to a unit diagonal: an
    unsymmetric coupling in the rows of small units (entries ~1e-16 and ~1
    next to ~1e16) is found, which a test relative to max|K| misses; rows
    without a diagonal are scaled by their largest entry; also under
    jax.jit."""
    d = shapes.rectangle(1, 1, 4, 4, "quad4")
    u = nField(d, [0.0, 0.0])
    psi = energy(lambda u, gu, x: 0.5 * T.ddot(gu, gu) + 0.3 * gu[0] @ gu[1])
    K = tangent(d, psi, u)
    D = jnp.array([1e8, 1e-8])          # (rows of very different units)
    S = K.data * D[:, None] * D[None, :]
    U = S.at[:, 1, 0].multiply(2.0)     # (K_pu = 2 K_up^T)
    for data, sym in ((S, True), (U, False),
                      (S.at[:, 1, 1].set(0.0), True),
                      (U.at[:, 1, 1].set(0.0), False)):
        M = Matrix(data, K.pattern)
        assert bool(M.is_symmetric()) == sym
        assert bool(jax.jit(lambda M: M.is_symmetric())(M)) == sym
    unscaled = jnp.abs(U - Matrix(U, K.pattern).T.data).max() <= \
        1e-12 * jnp.abs(U).max()
    assert bool(unscaled)               # (the old test: symmetric)


def test_matrix_slot_product():
    """The slot-major product of the Krylov loops (Matrix._slots,
    _slot_product) equals K @ x: a vector, one and several columns, unused
    nodes, batched by jax.vmap; its derivatives in the blocks those of
    K @ x."""
    from fempy.assembly import _slot_product
    d = grid(4, "quad8")
    u = nField(d, [0.0, 0.0])
    adv = weak(lambda v, gv, u, gu, x: T.ddot(gu, gv) + gu[:, 0] @ v)
    rng = np.random.default_rng(4)
    for dom in (d, d.subdomain(np.arange(6))):
        K = tangent(dom, adv, u)
        B, C = K._slots()
        n = K.shape[0]
        for x in (rng.random(n), rng.random((n, 1)), rng.random((n, 3))):
            assert allc(_slot_product(B, C, x), K @ x)
        for X in (rng.random((4, n)), rng.random((4, n, 1))):
            Y = jax.vmap(lambda x: _slot_product(B, C, x))(X)
            assert allc(Y, jax.vmap(lambda x: K @ x)(X))
    x = rng.random(n)

    def f(a):
        return _slot_product(*Matrix(a, K.pattern)._slots(), x)

    def g(a):
        return Matrix(a, K.pattern) @ x
    da = rng.random(K.data.shape)
    assert allc(jax.jvp(f, (K.data,), (da,))[1],
                jax.jvp(g, (K.data,), (da,))[1])
    ct = rng.random(n)
    assert allc(jax.vjp(f, K.data)[1](ct)[0], jax.vjp(g, K.data)[1](ct)[0])


def test_matrix_product_pullback_keeps_x():
    """The reverse pass of K @ x keeps x, not the gathered x[col] (row
    width times larger, per step of a run); its cotangents those of the
    dense product."""
    d = grid(4, "quad8")
    K = tangent(d, energy(lambda u, gu, x: T.ddot(gu, gu)),
                nField(d, [0.0, 0.0]))
    x = jnp.asarray(np.random.default_rng(1).random(K.shape[0]))
    ct = jnp.asarray(np.random.default_rng(2).random(K.shape[0]))
    _, vjp = jax.vjp(lambda a, y: Matrix(a, K.pattern) @ y, K.data, x)
    rows = K.pattern.ell[0].shape                  # (nnode, row width)
    big = [r.shape for r in jax.tree_util.tree_leaves(vjp)
           if r.shape[:2] == rows and r.dtype.kind == "f"]
    assert big == []
    _, dvjp = jax.vjp(lambda a, y: Matrix(a, K.pattern).todense() @ y,
                      K.data, x)
    for g, e in zip(vjp(ct), dvjp(ct)):
        assert allc(g, e)


def test_matrix_sum_of_patterns_and_functional():
    """K (domain) + K_b (boundary): union of the patterns; functional."""
    from fempy.assembly import functional
    d = shapes.rectangle(2, 1, 3, 2, "quad8")
    u = nField(d, np.random.default_rng(3).random((d.nnode, 2)))
    K = tangent(d, energy(lambda u, gu, x: T.ddot(gu, gu)), u)
    b = d.boundary["right"]
    Kb = tangent(b, energy(lambda u, gu, x: (u @ u) ** 2), u)
    ref = K.to_scipy() + Kb.to_scipy()
    assert allc((K + Kb).to_scipy().toarray(), ref.toarray())
    assert allc((Kb - K).to_scipy().toarray(),
                (Kb.to_scipy() - K.to_scipy()).toarray())
    S = jax.jit(lambda u: K + tangent(b, energy(
        lambda u, gu, x: (u @ u) ** 2), u))(u)
    assert allc(S.to_scipy().toarray(), ref.toarray())
    assert allc(functional(d, lambda u, gu, x: jnp.array([1.0, x[0]]), u),
                [2.0, 2.0])
    assert allc(functional(b, lambda u, gu, x: 1.0, u), 1.0)
