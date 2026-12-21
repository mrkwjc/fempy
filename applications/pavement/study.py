"""
The sensitivity of the pavement's night tension (the largest sigma_xx at
the asphalt surface on the last day) to its 12 parameters, in their
bounds (applications.pavement.model): local, by AD at the defaults (one
run and its adjoint: the gradient with respect to all), and global,
Sobol' indices over the bounds (scipy.stats.sobol_indices: n (d + 2)
runs, stored in a fempy Study: a killed study resumes).

Printed per parameter: its default and bounds; the elasticity p / Q
dQ/dp at the defaults; the variance share of the linearized model
(dQ/dz_i)^2 / sum_j (dQ/dz_j)^2, z the unit coordinates of the bounds
(log scale: of the logarithm), the first-order index of a linear model;
the first-order and total Sobol' indices with 95% bootstrap intervals.
Where the linear shares and the first-order indices agree, the tension
is about linear in that parameter over its range; the total minus the
first-order index is the parameter's share in interactions.

Run from the repository root:
    python -m applications.pavement.study               # n = 64: 896 runs
    python -m applications.pavement.study --n 16        # a quick look
    python -m applications.pavement.study --path DIR    # the store
    numactl --cpunodebind=1 python -m applications.pavement.study \
        --workers 24                    # processes (the cores of node 1)
"""

import argparse
import contextlib
import time

import jax
import numpy as np
from scipy import stats

from applications.pavement.model import Pavement
from fempy.application import Study


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--n", type=int, default=64,
                    help="Sobol' base sample, a power of 2 (n (d + 2) runs)")
    ap.add_argument("--days", type=int, default=2,
                    help="days computed (the output: the last one; from "
                    "a uniform 15 C: day 2 0.94 MPa, day 3 0.98 MPa)")
    ap.add_argument("--path", default="studies/pavement",
                    help="the store of the runs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=1,
                    help="processes running the study (0: one per core)")
    ap.add_argument("--threads", type=int, default=1,
                    help="cores per worker")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args(argv)

    app = Pavement(days=a.days)
    pars = list(app.parameters)
    free = [q.name for q in pars]
    d = len(free)
    p0 = app.values()

    # local: the gradient by AD at the defaults (reverse mode)
    t0 = time.perf_counter()
    f = app.objective("max_tension", free, mode="reverse")
    z0 = f.to_unit(p0)
    Q, g = f(z0)                        # dQ/dz in the unit cube
    dpdz = np.array([float(jax.grad(q.from_unit)(float(z)))
                     for q, z in zip(pars, z0)])
    elasticity = g / dpdz * np.array([p0[n] for n in free]) / Q
    linear = g ** 2 / np.sum(g ** 2)
    print(f"night tension on day {a.days} at the defaults: {Q / 1e6:.3f} "
          f"MPa; its gradient by AD: {time.perf_counter() - t0:.1f} s")

    # global: Sobol' indices, the runs stored in a Study
    st = Study(app, a.path, free=free)
    runs = a.n * (d + 2)
    print(f"Sobol' indices: n = {a.n}, {runs} runs (stored in {a.path}; "
          f"{len(st.index())} there)")
    t0 = time.perf_counter()

    def func(x):                        # x (d, m) in the unit cube
        Y = st.evaluate(x.T, "max_tension", verbose=a.verbose)
        if not np.all(np.isfinite(Y)):
            raise RuntimeError("runs that did not end ok (see the study)")
        return Y[None, :]
    pool = contextlib.nullcontext() if a.workers == 1 else \
        st.workers(a.workers or None, threads=a.threads)
    with pool:                          # (kept over sobol_indices' calls)
        res = stats.sobol_indices(func=func, n=a.n,
                                  dists=[stats.uniform()] * d, rng=a.seed)
    boot = res.bootstrap(confidence_level=0.95, n_resamples=999)
    print(f"{time.perf_counter() - t0:.0f} s")
    def row(a):                         # (one output: (d,) or (1, d))
        return np.asarray(a).reshape(-1, d)[0]
    S1, ST = row(res.first_order), row(res.total_order)
    c1, cT = boot.first_order.confidence_interval, \
        boot.total_order.confidence_interval
    l1, h1, lT, hT = map(row, (c1.low, c1.high, cT.low, cT.high))

    print(f"\n{'parameter':>13} {'default':>9} {'bounds':>19} "
          f"{'elasticity':>10} {'linear':>7} {'S1':>6} {'[95%]':>13} "
          f"{'ST':>6} {'[95%]':>13}")
    for i in np.argsort(-ST):
        q = pars[i]
        lo, hi = q.bounds
        print(f"{q.name:>13} {q.default:9.3g} {f'{lo:.3g} .. {hi:.3g}':>19} "
              f"{elasticity[i]:10.3f} {linear[i]:7.3f} {S1[i]:6.3f} "
              f"[{l1[i]:5.2f},{h1[i]:5.2f}] {ST[i]:6.3f} "
              f"[{lT[i]:5.2f},{hT[i]:5.2f}]")
    print(f"\nsum S1 = {S1.sum():.3f} (1: additive), sum of the linear "
          f"shares = 1")


if __name__ == "__main__":
    main()
