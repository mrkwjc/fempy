"""
Benchmark of the sparse linear solvers of fempy.solvers: linear elasticity
on structured hexa8 meshes, clamped on one side, loaded on the other.
Compared with the assembly of the tangent (jitted, after compilation, on
the default JAX device):

    scipy       scipy.sparse.linalg.spsolve (SuperLU), skipped above 100k dofs
    general     PARDISO, general matrix (LU)
    symmetric   PARDISO, symmetric indefinite (LDL^T), the default
    reuse       PARDISO symmetric, again on the same pattern (a Newton
                step: the symbolic analysis is kept)
    amg         pyamg smoothed aggregation + CG with the rigid body modes
                (setup included; CG iterations in brackets), if installed
    cg          JAX block-Jacobi CG on the default JAX device (GPU if
                present; iterations in brackets), after compilation
    cg-amg      JAX CG preconditioned by an AMG V-cycle on the device
                (setup on the device included; iterations in brackets)
    amg-reuse   the same, again with the hierarchy kept (a Newton step)

Run from the repository root (or after 'pip install -e .'):

    python benchmarks/solvers.py               # meshes 10^3 20^3 30^3
    python benchmarks/solvers.py 20 40         # other sizes
    python benchmarks/solvers.py --skip scipy 40   # without SuperLU
    python benchmarks/solvers.py --loads 8 30  # 8 load cases at once
    python benchmarks/solvers.py --loads 8 --skip scipy 30   # without SuperLU
    JAX_PLATFORMS=cpu python benchmarks/solvers.py   # assembly, cg on CPU

All solvers agree to 1e-8 (relative); AMG iterates to a relative residual
of 1e-10.

With --loads M: M load cases (random end tractions) solved one by one
and at once, solve(K, [r1, ..., rM]) (one factorization, AMG setup or
block CG), per solver (cg-amg: hierarchy set up in both).
"""

import sys
import time

import jax
import numpy as np

from fempy import (dofs, energy, load, nField, residual, shapes, tangent,
                   tensor as T)
from fempy.solvers import AMG, CG, Pardiso, _have_pardiso, _scipy, solve


def psi(u, gu, x):
    eps = T.sym(gu)
    return 0.5 * T.tr(eps) ** 2 + 0.7 * T.ddot(eps, eps)


def timed(f, *args):
    t0 = time.perf_counter()
    out = jax.block_until_ready(f(*args))
    return out, time.perf_counter() - t0


def main(sizes, skip=()):
    import scipy.sparse as sp
    if not _have_pardiso():
        sys.exit("pypardiso (MKL) is not available")
    try:
        AMG()
        amg = True
    except ImportError:
        amg = False
    kern = energy(psi)
    dev = jax.devices()[0]
    print(f"JAX device: {dev.platform} {getattr(dev, 'device_kind', '')}")
    print(f"{'mesh':>8} {'free dofs':>10} {'assembly':>9} {'scipy':>8} "
          f"{'general':>8} {'symmetric':>10} {'reuse':>8} {'amg':>12}"
          f" {'cg':>12} {'cg-amg':>12} {'amg-reuse':>9}   (seconds)")
    for n in sizes:
        d = shapes.box(nx=n)
        u = nField(d, [0.0, 0.0, 0.0])
        f = jax.jit(lambda u: (residual(d, kern, u)
                               - load(d.boundary["right"], [0, 0, -1.0]),
                               tangent(d, kern, u, batch_size=16384)))
        timed(f, u)                                     # compile
        (r, K), ta = timed(f, u)
        fixed = dofs(u, "left")
        free = np.ones(K.shape[0], bool)
        free[fixed] = False
        A = K.to_scipy()[free][:, free].tocsr()
        b = -np.asarray(r.data).reshape(-1)[free]
        res = {}
        if "scipy" not in skip and A.shape[0] <= 100_000:
            res["scipy"] = timed(_scipy, A, b)
        p = Pardiso(symmetric=False)
        res["general"] = timed(p, A, b)
        p.free()
        p = Pardiso()
        res["symmetric"] = timed(p, A, b)
        res["reuse"] = timed(p, sp.csr_matrix(A * 1.01), b)
        assert p.analyses == 1
        p.free()
        if amg:
            a = AMG()
            du, t = timed(lambda: solve(K, r, fixed, solver=a))
            res["amg"] = (np.asarray(du.data).reshape(-1)[free], t)
        c = CG(symmetric=True, precond="jacobi")
        timed(lambda: solve(K, r, fixed, solver=c))      # compile
        du, t = timed(lambda: solve(K, r, fixed, solver=c))
        res["cg"] = (np.asarray(du.data).reshape(-1)[free], t)
        if amg:
            g = CG(symmetric=True, precond="amg")
            timed(lambda: solve(K, r, fixed, solver=g))  # compile
            g.free()
            du, t = timed(lambda: solve(K, r, fixed, solver=g))
            res["cg-amg"] = (np.asarray(du.data).reshape(-1)[free], t)
            du, t = timed(lambda: solve(K, r, fixed, solver=g))
            res["amg-reuse"] = (np.asarray(du.data).reshape(-1)[free], t)
            assert g.setups == 2
        x0 = res["symmetric"][0]
        for key, (x, _) in res.items():
            err = np.linalg.norm(x * (1.01 if key == "reuse" else 1) - x0)
            assert err <= 1e-8 * np.linalg.norm(x0), (key, err)
        t = {k: f"{v[1]:8.2f}" for k, v in res.items()}
        print(f"{n:>6}^3 {A.shape[0]:>10} {ta:9.2f} "
              f"{t.get('scipy', '       -')} {t['general']} "
              f"{t['symmetric']:>10} {t['reuse']}"
              + (f" {t['amg']} ({a.iterations:2d})" if amg else "")
              + f" {t['cg']} ({c.iterations:3d})"
              + (f" {t['cg-amg']} ({g.iterations:2d}) {t['amg-reuse']:>9}"
                 if amg else ""),
              flush=True)


def main_loads(sizes, m, skip=()):
    have_amg = _have_amg()
    names = (["pardiso"] if _have_pardiso() else []) + ["scipy"] + \
        (["amg"] if have_amg else []) + ["cg"] + \
        (["cg-amg"] if have_amg else [])
    names = [n for n in names if n not in skip]
    kern = energy(psi)
    dev = jax.devices()[0]
    print(f"JAX device: {dev.platform} {getattr(dev, 'device_kind', '')}")
    print(f"{m} load cases, seconds: one by one / at once (speedup)")
    print(f"{'mesh':>8} {'free dofs':>10} " + " ".join(
        f"{n:>21}" for n in names))
    for n in sizes:
        d = shapes.box(nx=n)
        u = nField(d, [0.0, 0.0, 0.0])
        K = jax.jit(lambda u: tangent(d, kern, u, batch_size=16384))(u)
        right = d.boundary["right"]
        rng = np.random.default_rng(0)
        loads = [-load(right, rng.standard_normal(3)) for _ in range(m)]
        fixed = dofs(u, "left")
        nfree = K.shape[0] - len(fixed)
        row = []
        for name in names:
            if name == "scipy" and nfree > 100_000:
                row.append(f"{'-':>21}")
                continue

            def make():
                return {"pardiso": Pardiso, "amg": AMG,
                        "cg": lambda: CG(symmetric=True),
                        "cg-amg": lambda: CG(symmetric=True, precond="amg"),
                        }.get(name, lambda: _scipy)()

            def each():
                # one solver, a solve per load: a numerical factorization
                # (PARDISO keeps its analysis) or AMG setup each time;
                # cg-amg keeps its hierarchy
                f = make()
                out = [solve(K, q, fixed, solver=f) for q in loads]
                if hasattr(f, "free"):
                    f.free()
                return [x.data for x in out]

            def once():
                f = make()
                out = solve(K, loads, fixed, solver=f)
                if hasattr(f, "free"):
                    f.free()
                return [x.data for x in out]
            if name.startswith("cg"):
                timed(each)                             # compile
                timed(once)
            x1, t1 = timed(each)
            x2, t2 = timed(once)
            for a, b in zip(x1, x2):
                a, b = np.asarray(a), np.asarray(b)
                assert np.linalg.norm(a - b) <= 1e-8 * np.linalg.norm(a)
            row.append(f"{t1:8.2f} /{t2:6.2f} ({t1 / t2:3.1f}x)")
        print(f"{n:>6}^3 {nfree:>10} " + " ".join(row), flush=True)


def _have_amg():
    try:
        AMG()
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    args = sys.argv[1:]
    skip = ()
    if "--skip" in args:
        i = args.index("--skip")
        skip = args[i + 1].split(",")
        del args[i:i + 2]
    if args and args[0] == "--loads":
        main_loads([int(a) for a in args[2:]] or [10, 20, 30], int(args[1]),
                   skip)
    else:
        main([int(a) for a in args] or [10, 20, 30], skip)
