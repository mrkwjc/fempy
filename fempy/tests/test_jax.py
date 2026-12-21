import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy._jax import einsum


EINSUM_CASES = [
    ("nij,njm->nim", (5, 3, 3), (5, 3, 4)),       # node blocks, columns
    ("nij,nj->ni", (5, 3, 3), (5, 3)),            # matvec: jnp.einsum
    ("nij,nj...->ni...", (5, 2, 2), (5, 2, 7)),
    ("nji,nj...->ni...", (5, 3, 3), (5, 3)),
    ("nwij,nwjm->nim", (6, 4, 3, 3), (6, 4, 3, 2)),   # ELL, w summed
    ("gij,gjk->gik", (7, 3, 3), (7, 3, 3)),
    ("ij,jk->ki", (3, 3), (3, 4)),                # transposed output
    ("ik,jl->ijkl", (3, 3), (3, 3)),              # outer, no contraction
    ("ij,ij->", (3, 3), (3, 3)),                  # full contraction
    ("...ij,...jk->...ik", (2, 5, 3, 3), (5, 3, 2)),  # broadcast ellipsis
    ("aij,bjk->abik", (1, 3, 3), (4, 3, 2)),
    ("nij,njk->nik", (4, 6, 6), (4, 6, 5)),       # 6 <= 9 unrolled
    ("nij,njk->nik", (4, 12, 12), (4, 12, 2)),    # too large: jnp.einsum
    ("ni,gnj->gij", (8, 2), (3, 8, 2)),           # large contraction
    ("nij,nkj->nik", (4, 3, 5), (4, 2, 5)),       # lone sum? no: j shared
    ("nijx,njm->nim", (4, 3, 3, 2), (4, 3, 2)),   # lone index x summed
]


@pytest.mark.parametrize("spec,sa,sb", EINSUM_CASES)
@pytest.mark.parametrize("barrier", [False, True])
def test_einsum(spec, sa, sb, barrier):
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal(sa), rng.standard_normal(sb)
    ref = jnp.einsum(spec, a, b)
    got = jax.jit(lambda a, b: einsum(spec, a, b, barrier=barrier))(a, b)
    assert got.shape == ref.shape and got.dtype == ref.dtype
    np.testing.assert_allclose(got, ref, rtol=1e-12, atol=1e-12)
    w = jnp.asarray(rng.standard_normal(ref.shape))
    g1 = jax.grad(lambda a, b: (jnp.einsum(spec, a, b) * w).sum(),
                  (0, 1))(a, b)
    g2 = jax.grad(lambda a, b: (einsum(spec, a, b, barrier=barrier)
                                * w).sum(), (0, 1))(a, b)
    for x, y in zip(g1, g2):
        np.testing.assert_allclose(x, y, rtol=1e-12, atol=1e-12)


def test_einsum_three_vmap_float32():
    rng = np.random.default_rng(1)
    A, D = rng.standard_normal((5, 3, 3)), rng.standard_normal((5, 3, 3))
    np.testing.assert_allclose(einsum("nki,nkl,nlj->nij", A, D, A),
                               jnp.einsum("nki,nkl,nlj->nij", A, D, A),
                               rtol=1e-12, atol=1e-12)
    f = jax.vmap(lambda x, y: einsum("ij,jk->ik", x, y))
    np.testing.assert_allclose(f(A, D), A @ D, rtol=1e-12)
    a32 = A.astype(np.float32)
    assert einsum("nij,njk->nik", a32, a32).dtype == np.float32
    assert einsum("ij->ji", A[0]).shape == (3, 3)      # one operand
    with pytest.raises(ValueError):
        einsum("ij,jk->ik", A[0])
