"""
Closed-form algebra of small matrices, batched over leading axes.

The functions take arrays of shape (..., d, d): one matrix (d, d) or a
batch of them (e.g. all Gauss points (ngauss, d, d) at once). For d <= 3
they use explicit formulas instead of jnp.linalg (LU factorisations):
a few fused multiply-adds, much faster on GPUs and simpler to
differentiate. There is no pivoting, which is fine for the well
conditioned matrices of FEM (Jacobians of valid elements, tensors);
larger d falls back to jnp.linalg.
"""

import jax.numpy as jnp


def _columns(A):
    return A[..., :, 0], A[..., :, 1], A[..., :, 2]


def det(A):
    """Determinant of (..., d, d), shape (...)."""
    d = A.shape[-1]
    if d == 1:
        return A[..., 0, 0]
    if d == 2:
        return A[..., 0, 0] * A[..., 1, 1] - A[..., 0, 1] * A[..., 1, 0]
    if d == 3:  # triple product of the columns
        c0, c1, c2 = _columns(A)
        return jnp.sum(c0 * jnp.cross(c1, c2), axis=-1)
    return jnp.linalg.det(A)


def adj(A):
    """Adjugate det(A) inv(A) of (..., d, d), d <= 3."""
    d = A.shape[-1]
    if d == 1:
        return jnp.ones_like(A)
    if d == 2:
        return jnp.stack([jnp.stack([A[..., 1, 1], -A[..., 0, 1]], -1),
                          jnp.stack([-A[..., 1, 0], A[..., 0, 0]], -1)], -2)
    if d == 3:  # rows: cross products of the columns
        c0, c1, c2 = _columns(A)
        return jnp.stack([jnp.cross(c1, c2), jnp.cross(c2, c0),
                          jnp.cross(c0, c1)], -2)
    raise ValueError(f"adj: closed form for d <= 3, got d = {d}")


def inv(A):
    """Inverse of (..., d, d)."""
    if A.shape[-1] > 3:
        return jnp.linalg.inv(A)
    return adj(A) / det(A)[..., None, None]
