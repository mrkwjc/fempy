"""
Benchmark of the two differentiation methods of energy/weak kernels
('element' and 'point', see fempy.assembly.set_method): assembly time of
residual and tangent, linear elasticity on structured hexa8 meshes.

Run from the repository root (or after 'pip install -e .'):

    python benchmarks/assembly_methods.py            # meshes 10^3 20^3 30^3
    python benchmarks/assembly_methods.py 20 40      # other sizes
    JAX_PLATFORMS=cpu python benchmarks/assembly_methods.py

Times are per call, after compilation (shown separately, first call).
"""

import sys
import time

import jax
import numpy as np

from fempy import energy, nField, residual, shapes, tangent, tensor as T


def psi(u, gu, x):
    eps = T.sym(gu)
    return 0.5 * T.tr(eps) ** 2 + 0.7 * T.ddot(eps, eps)


def timed(f, u, repeat=10):
    t0 = time.perf_counter()
    jax.block_until_ready(f(u))
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(repeat):
        jax.block_until_ready(f(u))
    return first, (time.perf_counter() - t0) / repeat


def main(sizes):
    dev = jax.devices()[0]
    print(f"device: {dev.platform} {getattr(dev, 'device_kind', '')}, "
          f"jax {jax.__version__}")
    print(f"{'mesh':>8} {'ndof':>8} {'':10} {'element':>18} {'point':>18}"
          f" {'speedup':>8}")
    for n in sizes:
        d = shapes.box(nx=n)
        u = nField(d, np.random.default_rng(0).random((d.nnode, 3)) * 1e-3)
        for name, assemble in (("residual", residual), ("tangent", tangent)):
            res = {}
            for method in ("element", "point"):
                kern = energy(psi, method)
                f = jax.jit(lambda u, k=kern: assemble(u.domain, k, u))
                res[method] = timed(f, u)
            (fe, te), (fp, tp) = res["element"], res["point"]
            print(f"{n:>6}^3 {3 * d.nnode:>8} {name:10} "
                  f"{te * 1e3:8.1f} ms ({fe:4.1f}s) {tp * 1e3:8.1f} ms "
                  f"({fp:4.1f}s) {te / tp:7.2f}x")


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [10, 20, 30])
