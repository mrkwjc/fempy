"""
Timings of the theory page on the derivatives
(docs/theory/methods/derivatives.md), "Many points at once": per point,
in batches of B points of the FWD test (applications/fwd), a plain run,
the Jacobian of the deflection histories in the forward mode and that of
their peaks (the basin) in the reverse mode, with respect to the four
parameters of the back-calculation; warm, the best of REPS (default 2).

Run from the repository root, on the NUMA node of the GPU:

    PYTHONPATH=.:$PYTHONPATH SOLVER=cudss numactl --cpunodebind=0 \
        --membind=0 python benchmarks/theory_batches.py OUT.json [B ...]
    ... SOLVER=pardiso ...
"""

import json
import os
import sys
import time

import jax
import numpy as np

from applications.fwd.backcalc import TRUTH, starts
from applications.fwd.model import FWD

SOLVER = os.environ.get("SOLVER")
REPS = int(os.environ.get("REPS", "2"))


class App(FWD):
    def build(self, p):
        an = super().build(p)
        if SOLVER:
            an.options["solver"] = SOLVER
        return an


def timed(f):
    f()
    best = np.inf
    for _ in range(REPS):
        t = time.perf_counter()
        f()
        best = min(best, time.perf_counter() - t)
    return best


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


def main():
    out = sys.argv[1]
    Bs = [int(b) for b in sys.argv[2:]] or [1, 4, 16]
    app = App()
    free = list(TRUTH)
    pts = starts(app, TRUTH, max(Bs), seed=0)
    res = dict(meta(), solver=SOLVER, rows=[])
    for B in Bs:
        ps = pts[:B]
        row = {"B": B}
        row["run"] = timed(lambda: app.run_batch(ps)) / B
        row["forward"] = timed(lambda: app.jacobian_batch(
            "deflection", ps, free, at=app.in_window, mode="forward")) / B
        row["basin_reverse"] = timed(lambda: app.jacobian_batch(
            "basin", ps, free, mode="reverse")) / B
        res["rows"].append(row)
        print({k: round(v, 3) for k, v in row.items()}, flush=True)
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
