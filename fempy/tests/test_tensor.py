import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import tensor as T
from fempy.fields import eField, gField, nField, grad
from fempy.domain import Domain
from fempy.tests.test_domain import COORS, CONEC, EGROUPS, NGROUPS
from fempy.tests.test_fields import grid

allc = np.allclose
rng = np.random.default_rng(0)


@pytest.fixture
def d2():
    return Domain(COORS, CONEC, "tria3", ngroups=NGROUPS, egroups=EGROUPS)


@pytest.mark.parametrize("d", [1, 2, 3])
def test_det_inv(d):
    A = rng.normal(size=(d, d)) + 3 * np.eye(d)
    assert allc(T.det(A), np.linalg.det(A))
    assert allc(T.inv(A), np.linalg.inv(A))
    # d det / dA = det A^-T
    assert allc(jax.grad(T.det)(jnp.asarray(A)),
                np.linalg.det(A) * np.linalg.inv(A).T)


def test_det_inv_large():
    A = rng.normal(size=(4, 4)) + 4 * np.eye(4)
    assert allc(T.det(A), np.linalg.det(A))
    assert allc(T.inv(A), np.linalg.inv(A))


def test_products():
    a, b = rng.normal(size=3), rng.normal(size=3)
    A, B = rng.normal(size=(3, 3)), rng.normal(size=(3, 3))
    assert allc(T.dot(a, b), a @ b)
    assert allc(T.dot(A, b), A @ b)
    assert allc(T.dot(A, B), A @ B)
    assert allc(T.ddot(A, B), np.sum(A * B))
    assert allc(T.outer(a, b), np.outer(a, b))
    assert allc(T.cross(a, b), np.cross(a, b))
    assert allc(T.cross(a[:2], b[:2]), a[0] * b[1] - a[1] * b[0])
    assert allc(T.norm(A), np.linalg.norm(A))
    with pytest.raises(ValueError):
        T.cross(a, b[:2])
    with pytest.raises(ValueError):
        T.cross(A, B)


@pytest.mark.parametrize("d", [2, 3])
def test_parts(d):
    A = rng.normal(size=(d, d))
    assert allc(T.transpose(A), A.T)
    assert allc(T.sym(A) + T.skw(A), A)
    assert allc(T.sym(A), T.sym(A).T)
    assert allc(T.tr(A), np.trace(A))
    assert allc(T.vol(A) + T.dev(A), A)
    assert allc(T.tr(T.dev(A)), 0)
    with pytest.raises(ValueError):
        T.tr(np.ones(d))
    with pytest.raises(ValueError):
        T.det(np.ones((d, d + 1)))


@pytest.mark.parametrize("d", [2, 3])
def test_fourth_order(d):
    A = rng.normal(size=(d, d))
    assert allc(T.ddot(T.I4(d), A), A)
    assert allc(T.ddot(T.I4sym(d), A), T.sym(A))
    assert allc(T.ddot(T.P_vol(d), A), T.vol(A))
    assert allc(T.ddot(T.P_dev(d), A), T.dev(T.sym(A)))
    assert allc(T.ddot(A, T.I4(d)), A)
    lam, mu = 2.0, 3.0
    S = T.sym(A)
    assert allc(T.ddot(T.isotropic(lam, mu, d), S),
                lam * np.trace(S) * np.eye(d) + 2 * mu * S)
    assert allc(T.eye(d), np.eye(d))


def test_invariants_mises_eigh():
    S = T.sym(rng.normal(size=(3, 3)))
    w = np.linalg.eigvalsh(S)
    I1, I2, I3 = T.invariants(S)
    assert allc([I1, I2, I3],
                [w.sum(), w[0] * w[1] + w[1] * w[2] + w[0] * w[2], w.prod()])
    s = np.zeros((3, 3))
    s[0, 0] = -7.0  # uniaxial
    assert allc(T.mises(s), 7.0)
    s = np.zeros((3, 3))
    s[0, 1] = s[1, 0] = 2.0  # pure shear
    assert allc(T.mises(s), np.sqrt(3) * 2.0)
    assert allc(T.J2(np.eye(3)), 0)
    val, vec = T.eigh(S)
    assert allc(val, w) and allc(vec @ np.diag(val) @ vec.T, S)


def test_2d_3d():
    a = np.array([1.0, 2.0])
    assert allc(T.to3d(a), [1, 2, 0])
    assert allc(T.to3d(a, 5.0), [1, 2, 5])
    A = np.array([[1.0, 2.0], [3.0, 4.0]])
    B = T.to3d(A, 9.0)
    assert B.shape == (3, 3) and allc(B[:2, :2], A) and B[2, 2] == 9
    assert allc(B[2, :2], 0) and allc(B[:2, 2], 0)
    assert allc(T.to2d(B), A)
    assert allc(T.to2d(np.arange(3.0)), [0, 1])
    with pytest.raises(ValueError):
        T.to3d(np.ones(3))
    with pytest.raises(ValueError):
        T.to2d(np.ones(2))
    # plane strain mises: needs sigma_zz = nu (sxx + syy)
    s2, nu = np.diag([1.0, 0.0]), 0.3
    s3 = T.to3d(s2, nu * 1.0)
    assert allc(T.mises(s3), np.sqrt(0.5 * (1 + 0.3**2 + 0.7**2)))
    assert allc(T.mises(s2), np.sqrt(0.75))  # 2D-only: a different value


def test_rank_dim(d2):
    assert nField(d2).rank == 0 and nField(d2).dim is None
    v = nField(d2, [1.0, 2.0])
    assert v.rank == 1 and v.dim == 2
    g = gField(d2, np.eye(3))
    assert g.rank == 2 and g.dim == 3
    assert gField(d2, np.zeros((2, 2, 2, 2))).rank == 4


def test_fields(d2):
    A = rng.normal(size=(d2.nelem, 2, 2))
    e = eField(d2, A)
    t = T.tr(e)
    assert isinstance(t, eField) and t.vshape == ()
    assert allc(t.data, np.trace(A, axis1=1, axis2=2))
    assert allc(T.det(e).data, np.linalg.det(A))
    # constant first, field second
    C = T.isotropic(1.0, 2.0, 2)
    s = T.ddot(C, e)
    assert isinstance(s, eField)
    assert allc(s.data, [np.tensordot(C, a, 2) for a in A])
    # field with field
    assert allc(T.ddot(e, e).data, np.sum(A * A, axis=(1, 2)))
    # field material parameters
    mu = eField(d2, np.arange(d2.nelem, dtype=float))
    Cf = T.isotropic(0.0, mu, 2)
    assert Cf.vshape == (2, 2, 2, 2)
    assert allc(T.ddot(Cf, e).data[3], 2 * 3.0 * T.sym(A[3]))
    # pytree output
    I1, I2, I3 = T.invariants(e)
    assert isinstance(I3, eField) and allc(I3.data, np.linalg.det(A))
    # vector fields
    v = nField(d2, rng.normal(size=(d2.nnode, 2)))
    assert allc(T.norm(v).data, np.linalg.norm(v.data, axis=1))
    assert T.to3d(v).vshape == (3,)



def test_sym_function():
    """f of a symmetric tensor; the derivative by divided differences,
    finite for equal eigenvalues (zero, a double one) where eigh's is
    not; any dimension, fields pointwise."""
    f = lambda lam: (1.0 - lam) ** 0.25          # noqa: E731
    dA = jnp.array([[0.1, 0.2, 0.0], [0.2, -0.1, 0.05], [0.0, 0.05, 0.3]])
    for A in (jnp.zeros((3, 3)), jnp.diag(jnp.array([0.3, 0.3, 0.1])),
              jnp.array([[0.2, 0.05, 0.0], [0.05, 0.1, 0.02],
                         [0.0, 0.02, 0.3]])):
        J = jax.jvp(lambda X: T.sym_function(X, f), (A,), (dA,))[1]
        h = 1e-6
        fd = (T.sym_function(A + h * dA, f)
              - T.sym_function(A - h * dA, f)) / (2 * h)
        np.testing.assert_allclose(J, fd, atol=1e-8)
    e = jnp.diag(jnp.array([2.0, -1.0, 0.5]))
    np.testing.assert_allclose(T.positive_part(e),
                               jnp.diag(jnp.array([2.0, 0.0, 0.5])))
    d = grid(2)                                 # (2D, 4 elements)
    S = rng.normal(size=(d.nelem, 2, 2))
    S = S + S.transpose(0, 2, 1)
    lam, Q = np.linalg.eigh(S)
    plus = np.einsum("eij,ej,ekj->eik", Q, np.maximum(lam, 0.0), Q)
    P = T.positive_part(eField(d, S))
    assert isinstance(P, eField) and P.vshape == (2, 2)
    assert allc(P.data, plus)


def test_sym_function_coupled():
    """A coupled f (each principal value a function of all, symmetric
    under permutations) with a parameter and an aux output: the
    eigenvalues descending; its derivative (in A and the parameter) =
    finite differences at distinct, double, triple and nearly equal
    eigenvalues, the reverse = the forward one; the aux's gradient."""
    f = lambda lam, p: (lam * jnp.sum(lam ** 2) + p * jnp.exp(lam),  # noqa
                        jnp.sum(lam ** 3) + p)
    B, aux = T.sym_function(jnp.diag(jnp.array([1.0, 3.0, 2.0])),
                            lambda lam: (2 * lam, lam[0] - lam[2]),
                            has_aux=True)
    assert allc(B, jnp.diag(jnp.array([2.0, 6.0, 4.0]))) and allc(aux, 2.0)
    F = lambda A, p: T.sym_function(A, f, p, has_aux=True)        # noqa
    R = np.linalg.qr(rng.normal(size=(3, 3)))[0]
    dA = jnp.array([[0.1, 0.2, 0.0], [0.2, -0.1, 0.05], [0.0, 0.05, 0.3]])
    for lam in ([0.3, 0.1, -0.2], [0.3, 0.3, 0.1], [0.1, 0.1, 0.1],
                [0.0, 0.0, 0.0], [0.3, 0.3 + 1e-9, -0.1]):
        A = jnp.array(R @ np.diag(lam) @ R.T)
        out, tan = jax.jvp(F, (A, 0.7), (dA, 0.3))
        h = 1e-6
        p, m = F(A + h * dA, 0.7 + 0.3 * h), F(A - h * dA, 0.7 - 0.3 * h)
        for t, a, b in zip(tan, p, m):
            assert allc(t, (a - b) / (2 * h), atol=1e-8)
        Jf = jax.jacfwd(lambda X: F(X, 0.7)[0])(A)
        Jr = jax.jacrev(lambda X: F(X, 0.7)[0])(A)
        assert allc(Jr, Jf, atol=1e-12)
        assert allc(jax.grad(lambda X: F(X, 0.7)[1])(A), 3 * A @ A)

def test_small_strain_energy():
    """Linear displacement on a mesh: strain, stress and energy."""
    d = grid(3, "quad4")
    H = np.array([[0.1, 0.02], [-0.03, 0.05]])
    u = nField(d, np.asarray(d.coors) @ H.T)
    eps = T.sym(grad(u))
    assert allc(eps.data, T.sym(H))
    C = T.isotropic(1.0, 0.5, 2)

    def energy(u):
        eps = T.sym(grad(u))
        return (0.5 * T.ddot(eps, T.ddot(C, eps))).integrate()

    Wf = jax.jit(energy)(u)
    S = T.sym(H)
    assert allc(Wf, 0.5 * np.sum(S * np.tensordot(C, S, 2)))
    assert jax.grad(energy)(u).data.shape == u.data.shape
