"""
Timings of the theory page on the derivatives
(docs/theory/methods/derivatives.md), "Cost of the derivatives": a plain
run of the necked bar (40 x 4 quad8, ten load-unload steps) and of the
FWD test (applications/fwd), and the costs of their derivatives as
multiples of it; warm (each timed after a first call), the best of REPS
(default 3).

Run from the repository root, on one NUMA node of the CPU:

    PYTHONPATH=.:$PYTHONPATH JAX_PLATFORMS=cpu numactl --cpunodebind=1 \
        --membind=1 python benchmarks/theory_derivatives.py OUT.json \
        [bar] [fwd]
"""

import json
import os
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np

from fempy import Analysis, Dirichlet, shapes
from fempy import materials as M

REPS = int(os.environ.get("REPS", "3"))
TIMES = [0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0]


def best(f):
    jax.block_until_ready(f())
    ts = []
    for _ in range(REPS):
        t = time.perf_counter()
        jax.block_until_ready(f())
        ts.append(time.perf_counter() - t)
    return min(ts)


def neck(x):
    return x * np.c_[np.ones(len(x)), 1 - 0.2 * np.exp(-(x[:, 0] - 5) ** 2)]


D = shapes.rectangle(10, 1, nx=40, ny=4, etype="quad8", map=neck)


def amp(t):
    return jnp.interp(t, jnp.array([0.0, 1.0, 2.0, 3.0]),
                      jnp.array([0.0, 1.0, 0.0, 1.5]))


def force(E, sy, H):
    law = M.Plastic(M.isotropic(E, 0.3), M.Mises(sy), H=H)
    an = Analysis(D, law, constraints=[
        Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        Dirichlet("right", 0.02, comps=0, amplitude=amp)])
    res = an.run(TIMES, record={
        "R": lambda an: an.reaction["right"][:, 0].sum()})
    return jnp.stack(res["R"])


def bar(res):
    p = (200e3, 250.0, 2e3)
    R = np.asarray(force(*p))
    print("R", R.round(1), flush=True)
    plain = best(lambda: force(*p))
    for name, args in (("bar (sy, H)", (1, 2)), ("bar (E, sy, H)", (0, 1, 2))):
        def fwd1():
            tang = [0.0, 0.0, 0.0]
            tang[args[0]] = 1.0
            return jax.jvp(force, p, tuple(tang))

        row = {"plain": plain,
               "fwd1": best(fwd1) / plain,
               "fwdk": best(lambda: jax.jacfwd(force, argnums=args)(*p))
               / plain,
               "rev1": best(lambda: jax.grad(lambda *q: force(*q)[-1],
                                             argnums=args)(*p)) / plain,
               "revm": best(lambda: jax.jacrev(force, argnums=args)(*p))
               / plain,
               "k": len(args), "m": len(TIMES)}
        res[name] = row
        print(name, {k: round(v, 3) for k, v in row.items()}, flush=True)


def fwd(res):
    from applications.fwd.backcalc import TRUTH
    from applications.fwd.model import FWD
    from fempy.application import Output

    class App(FWD):
        outputs = list(FWD.outputs) + [Output("peak0", unit="um")]

        def final(self, an, result):
            out = super().final(an, result)
            out["peak0"] = out["basin"][0]
            return out

    app = App()
    w = app.in_window
    four = list(TRUTH)
    eight = [q.name for q in app.parameters][:8]
    plain = best(lambda: app.run().outputs["deflection"])
    row = {"plain": plain, "steps": len(app.times), "domain": str(app.domain)}

    def jac(out, wrt, mode, at=-1):
        return lambda: app.jacobian(out, wrt, at=at, mode=mode)[1]

    row["fwd1"] = best(jac("deflection", ["stiffness"], "forward", w)) / plain
    row["fwd4"] = best(jac("deflection", four, "forward", w)) / plain
    row["fwd8"] = best(jac("deflection", eight, "forward", w)) / plain
    row["rev1"] = best(jac("peak0", four, "reverse")) / plain
    row["rev9"] = best(jac("basin", four, "reverse")) / plain
    res["fwd"] = row
    print("fwd", row, flush=True)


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
    which = sys.argv[2:] or ["bar", "fwd"]
    res = meta()
    for w in which:
        {"bar": bar, "fwd": fwd}[w](res)
        with open(out, "w") as fh:
            json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
