import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fempy import _linalg

allc = np.allclose
rng = np.random.default_rng(0)


@pytest.mark.parametrize("d", [1, 2, 3, 4])
@pytest.mark.parametrize("batch", [(), (5,), (2, 3)])
def test_det_inv(d, batch):
    A = jnp.asarray(rng.normal(size=batch + (d, d)) + 3 * np.eye(d))
    assert _linalg.det(A).shape == batch
    assert allc(_linalg.det(A), np.linalg.det(A))
    assert _linalg.inv(A).shape == A.shape
    assert allc(_linalg.inv(A), np.linalg.inv(A))
    if d <= 3:
        assert allc(_linalg.adj(A),
                    np.linalg.det(A)[..., None, None] * np.linalg.inv(A))


@pytest.mark.parametrize("d", [1, 2, 3])
def test_derivatives(d):
    A = jnp.asarray(rng.normal(size=(d, d)) + 3 * np.eye(d))
    # d det / dA = det A^-T
    assert allc(jax.grad(_linalg.det)(A),
                np.linalg.det(A) * np.linalg.inv(A).T)
    # d inv(A) / dA, against jnp.linalg
    assert allc(jax.jacfwd(_linalg.inv)(A), jax.jacfwd(jnp.linalg.inv)(A))


def test_adj_large():
    with pytest.raises(ValueError):
        _linalg.adj(jnp.eye(4))
