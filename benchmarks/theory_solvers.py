"""
Timings of the theory page on the linear solvers
(docs/theory/methods/linear-solvers.md): the elastic cube of n^3 hexa8
elements, clamped on one side and loaded on the other, solved by
fempy.solvers.solve (the preparation of the matrix by fempy included);
warm (the JAX functions compiled first), the best of REPS (default 3).

- phases: the first matrix, new values of the same pattern, the same
  matrix again, and the refinement of a matrix changed by 1e-15 relative
  (32^3 and 40^3); eight right-hand sides with one factorization against
  eight matrices, each by a fresh solver (rhs8: the analysis included);
- rhs8kept: the same, with the analysis done first, as on the page;
- whole N ...: whole solves with a new solver of each kind.

Run from the repository root, CPU work on one NUMA node, GPU work on the
node of the GPU:

    PYTHONPATH=.:$PYTHONPATH JAX_PLATFORMS=cpu numactl --cpunodebind=1 \
        --membind=1 python benchmarks/theory_solvers.py cpu OUT.json
    ... python benchmarks/theory_solvers.py gpu OUT.json      # cuDSS
    ... theory_solvers.py cpu OUT.json rhs8kept
    ... theory_solvers.py cpu OUT.json whole 24 32 40 48 56 64
    ... theory_solvers.py gpu OUT.json whole 24 32 40

(whole: PARDISO, AMG and CG with multigrid on the CPU; cuDSS and CG with
multigrid on the GPU; WHOLE=cg-mg, a comma-separated list, for some of
them only.)
"""

import json
import os
import sys
import time

import jax
import numpy as np

from fempy import dofs, energy, load, nField, residual, shapes, tangent
from fempy import tensor as T
from fempy.solvers import AMG, CG, CuDSS, Pardiso, solve

REPS = int(os.environ.get("REPS", "3"))


def psi(u, gu, x):
    eps = T.sym(gu)
    return 0.5 * T.tr(eps) ** 2 + 0.7 * T.ddot(eps, eps)


KERN = energy(psi)


def cube(n, m=1):
    d = shapes.box(nx=n)
    u = nField(d, [0.0, 0.0, 0.0])
    K = jax.jit(lambda u: tangent(d, KERN, u, batch_size=16384))(u)
    right = d.boundary["right"]
    rng = np.random.default_rng(0)
    if m == 1:
        r = residual(d, KERN, u) - load(right, [0, 0, -1.0])
    else:
        r = [-load(right, rng.standard_normal(3)) for _ in range(m)]
    jax.block_until_ready(K)
    return K, r, dofs(u, "left")


def best(f, reps=REPS):
    ts = []
    for _ in range(reps):
        t = time.perf_counter()
        jax.block_until_ready(f())
        ts.append(time.perf_counter() - t)
    return min(ts)


def phases(make, K, r, fixed):
    """First matrix, new values, same matrix, and the refinement of a
    matrix changed by 1e-15 relative, each with a fresh solver."""
    out = {}

    def first():
        f = make()
        x = solve(K, r, fixed, solver=f)
        return f, x

    jax.block_until_ready(first()[1])                   # warm
    out["first"] = best(lambda: first()[1])
    K2 = K * 1.01
    ts, tq, tr, info = [], [], [], {}
    for _ in range(REPS):
        f, x = first()
        jax.block_until_ready(x)
        t = time.perf_counter()
        jax.block_until_ready(solve(K2, r, fixed, solver=f))
        ts.append(time.perf_counter() - t)
        t = time.perf_counter()
        jax.block_until_ready(solve(K2, r, fixed, solver=f))
        tq.append(time.perf_counter() - t)
        nf = f.factorizations
        K3 = K2 * (1 + 1e-15)
        t = time.perf_counter()
        x3 = jax.block_until_ready(solve(K3, r, fixed, solver=f))
        tr.append(time.perf_counter() - t)
        info = {"refine_factorized": f.factorizations - nf,
                "analyses": f.analyses}
        x3 = np.asarray(x3.data).reshape(-1)
    out["new_values"] = min(ts)
    out["same"] = min(tq)
    out["refine"] = min(tr)
    out.update(info)
    return out


def rhs8(make, n):
    """Eight right-hand sides with one factorization, against eight
    factorizations (one solver, eight matrices of new values)."""
    K, loads, fixed = cube(n, 8)

    def once():
        return solve(K, loads, fixed, solver=make())

    def each():
        f = make()
        return [solve(K * (1 + 0.01 * i), q, fixed, solver=f)
                for i, q in enumerate(loads)]

    once()
    return {"once": best(once), "each": best(each)}


def whole(name, n):
    K, r, fixed = cube(n)
    make = SOLVERS[name]
    solve(K, r, fixed, solver=make())                   # warm (compile)
    reps = REPS if n <= 40 else 1
    last = []

    def run():
        last[:] = [make()]
        return solve(K, r, fixed, solver=last[0])

    t = best(run, reps)
    return {"t": t, "ndof": int(K.shape[0]),
            "iterations": getattr(last[0], "iterations", None)}


def meta():
    """The versions and the commit the timings were measured with."""
    import subprocess

    import fempy
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    dev = jax.devices()[0]
    return {"fempy": fempy.__version__, "jax": jax.__version__,
            "commit": commit, "device": str(dev),
            "kind": getattr(dev, "device_kind", "")}


SOLVERS = {"pardiso": Pardiso, "cudss": CuDSS, "amg": AMG,
           "cg-mg": lambda: CG(symmetric=True, precond="amg")}


def main():
    dev, out = sys.argv[1], sys.argv[2]
    direct = "pardiso" if dev == "cpu" else "cudss"
    res = meta()

    def save():
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)

    if "rhs8kept" in sys.argv:
        res["rhs8kept"] = rhs8_kept(direct)
        print(f"rhs8kept {direct} {res['rhs8kept']}", flush=True)
        save()
        return
    if "whole" in sys.argv:
        sizes = [int(a) for a in sys.argv[sys.argv.index("whole") + 1:]]
        names = ["pardiso", "amg", "cg-mg"] if dev == "cpu" else \
            ["cudss", "cg-mg"]
        if os.environ.get("WHOLE"):
            names = [s for s in names if s in os.environ["WHOLE"].split(",")]
        for n in sizes:
            for name in names:
                if name == "pardiso" and n > 64:
                    continue
                w = whole(name, n)
                res.setdefault("whole", {}).setdefault(name, {})[n] = w
                print(f"whole {name} {n}^3 {w}", flush=True)
                save()
        return
    for n in (32, 40):
        K, r, fixed = cube(n)
        p = phases(SOLVERS[direct], K, r, fixed)
        p["ndof"] = int(K.shape[0])
        res.setdefault("phases", {})[n] = p
        print(f"phases {direct} {n}^3 {p}", flush=True)
        save()
    res["rhs8"] = rhs8(SOLVERS[direct], 32)
    print(f"rhs8 {direct} 32^3 {res['rhs8']}", flush=True)
    save()


def rhs8_kept(name, n=32):
    """As rhs8, with the analysis done first (a solver that has solved a
    matrix of the pattern): one factorization for eight right-hand sides
    against eight factorizations."""
    K, loads, fixed = cube(n, 8)
    make = SOLVERS[name]

    def fresh():
        f = make()
        jax.block_until_ready(solve(K * 1.02, loads[0], fixed, solver=f))
        return f

    def run(kind):
        ts = []
        for _ in range(REPS + 1):
            f = fresh()
            t = time.perf_counter()
            if kind == "once":
                jax.block_until_ready(solve(K, loads, fixed, solver=f))
            else:
                for i, q in enumerate(loads):
                    jax.block_until_ready(
                        solve(K * (1 + 0.01 * i), q, fixed, solver=f))
            ts.append(time.perf_counter() - t)
        return min(ts[1:])

    return {"once": run("once"), "each": run("each")}


if __name__ == "__main__":
    main()
