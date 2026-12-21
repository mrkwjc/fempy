"""
jnp.einsum versus unrolled broadcast products for contractions over
small dimensions (k = 2, 3, 6: node blocks, 3x3 tensors), as used in
the solvers (block Jacobi, ties, ELL products) and in kernels.

Columns (milliseconds per call, inside a jitted loop):

    einsum      jnp.einsum
    unrolled    a sum of broadcast products, one per value of the
                contracted indices (a prototype of tensor.einsum)
    diff        max |einsum - unrolled| / max |unrolled|; in float32
                jnp.einsum can run as TF32 on Ampere and newer (~1e-4,
                some shapes only)
    barrier     the same behind jax.lax.optimization_barrier (only in
                the 'fused' cases: the operand is produced by an
                expensive gather-reduction, as b - A x in AMG smoothing)

Run (the data decides when unrolling pays off; GPUs differ):

    python benchmarks/einsum_small.py
    python benchmarks/einsum_small.py --quick       # fewer sizes
"""

import itertools
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


def unrolled(spec, a, b):
    """Two-operand einsum (explicit labels, no '...') by broadcasting."""
    ins, out = spec.split("->")
    la, lb = ins.split(",")
    size = dict(zip(la, a.shape)) | dict(zip(lb, b.shape))

    def reduce(lbl, x, other):          # sum indices of one operand only
        keep = [c for c in lbl if c in other + out]
        axes = tuple(i for i, c in enumerate(lbl) if c not in keep)
        return "".join(keep), (x.sum(axes) if axes else x)
    la, a = reduce(la, a, lb)
    lb, b = reduce(lb, b, la)
    con = [c for c in la if c in lb and c not in out]

    def to_out(lbl, x, fixed):
        idx = tuple(fixed.get(c, slice(None)) for c in lbl)
        x = x[idx]
        rest = [c for c in lbl if c not in fixed]
        perm = [rest.index(c) for c in out if c in rest]
        x = jnp.transpose(x, perm)
        shape = [size[c] if c in rest else 1 for c in out]
        return x.reshape(shape)

    total = None
    for vals in itertools.product(*[range(size[c]) for c in con]):
        fixed = dict(zip(con, vals))
        t = to_out(la, a, fixed) * to_out(lb, b, fixed)
        total = t if total is None else total + t
    return jnp.broadcast_to(total, [size[c] for c in out])


def timed(f, x, reps):
    g = jax.jit(lambda x: jax.lax.fori_loop(
        0, reps, lambda i, y: f(y) * 1e-3 + x, x))
    g(x).block_until_ready()
    t = time.perf_counter()
    g(x).block_until_ready()
    return (time.perf_counter() - t) / reps * 1e3


def case(spec, shape_a, shape_b, dtype, reps=100):
    """Time spec with operand a fixed and b looped (same shape as out)."""
    rng = np.random.default_rng(0)
    a = jnp.asarray(rng.random(shape_a), dtype)
    b = jnp.asarray(rng.random(shape_b), dtype)
    ref = jnp.einsum(spec, a, b)
    got = unrolled(spec, a, b)
    assert ref.shape == b.shape, (spec, ref.shape, b.shape)
    err = float(jnp.abs(ref - got).max() / jnp.abs(got).max())
    assert err < (1e-2 if dtype == "float32" else 1e-12), (spec, err)
    return (timed(lambda y: jnp.einsum(spec, a, y), b, reps),
            timed(lambda y: unrolled(spec, a, y), b, reps), err)


def fused(n, w, k, m, dtype, reps=100):
    """Block Jacobi of an ELL product: Di (n,k,k) @ (b - V X[col])."""
    rng = np.random.default_rng(0)
    V = jnp.asarray(rng.random((n, w, k, k)), dtype)
    col = jnp.asarray(rng.integers(0, n, (n, w)))
    Di = jnp.asarray(rng.random((n, k, k)), dtype)
    X = jnp.asarray(rng.random((n, k, m)), dtype)

    def ell(X):
        return unrolled("nwij,nwjm->nim", V, X[col])

    def f(op, barrier):
        def g(X):
            R = X - ell(X)
            if barrier:
                R = jax.lax.optimization_barrier(R)
            return op("nij,njm->nim", Di, R)
        return g
    return (timed(f(jnp.einsum, False), X, reps),
            timed(f(unrolled, False), X, reps),
            timed(f(unrolled, True), X, reps))


def main(quick):
    dev = jax.devices()[0]
    print(f"# JAX {jax.__version__}, device: {dev.platform} "
          f"{getattr(dev, 'device_kind', '')}")
    nodes = (30_000, 130_000) if quick else (30_000, 130_000, 500_000)
    ms = (1, 4, 8) if quick else (1, 3, 4, 8, 16)
    print("\n## node blocks: nij,njm->nim (block Jacobi, ties)")
    print(f"{'dtype':>8} {'k':>2} {'nodes':>8} {'m':>3} "
          f"{'einsum':>8} {'unrolled':>8} {'ratio':>6} {'diff':>9}")
    for dt, k, n, m in itertools.product(("float64", "float32"), (2, 3, 6),
                                         nodes, ms):
        nn = n if k < 6 else n // 8
        e, u, err = case("nij,njm->nim", (nn, k, k), (nn, k, m), dt)
        print(f"{dt:>8} {k:>2} {nn:>8} {m:>3} {e:8.3f} {u:8.3f} "
              f"{e / u:6.2f} {err:9.1e}", flush=True)

    print("\n## point tensors: gij,gjk->gik (kernels, 3x3 per point)")
    print(f"{'dtype':>8} {'points':>9} {'einsum':>8} {'unrolled':>8} "
          f"{'ratio':>6} {'diff':>9}")
    for dt, g in itertools.product(("float64", "float32"),
                                   (100_000, 1_000_000)):
        e, u, err = case("gij,gjk->gik", (g, 3, 3), (g, 3, 3), dt)
        print(f"{dt:>8} {g:>9} {e:8.3f} {u:8.3f} {e / u:6.2f} {err:9.1e}",
              flush=True)

    print("\n## fused: Di @ (X - ELL(X)), ELL width 27 (3D hex8)")
    print(f"{'dtype':>8} {'k':>2} {'nodes':>8} {'m':>3} {'einsum':>8} "
          f"{'unrolled':>8} {'barrier':>8}")
    for dt, n, m in itertools.product(("float64", "float32"),
                                      nodes[:2], (1, 8)):
        e, u, b = fused(n, 27, 3, m, dt)
        print(f"{dt:>8} {3:>2} {n:>8} {m:>3} {e:8.3f} {u:8.3f} {b:8.3f}",
              flush=True)


if __name__ == "__main__":
    main("--quick" in sys.argv)
