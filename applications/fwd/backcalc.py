"""
Synthetic FWD back-calculation (docs/design/fwd-backcalculation.md, step 5):
data from known parameters plus noise, fitted by least squares
(Application.fit) from starts off by x0.5 - x2: the full deflection
histories against the basin only (the peaks: classic static
back-calculation), the recovery, the cost, and the identifiability (the
standard deviations, the correlations, the singular values of the
Jacobian).

Run from the repository root:
    python -m applications.fwd.backcalc             # the example's mesh
    python -m applications.fwd.backcalc --quick     # coarse, 30 ms
    options: --noise UM (1.0), --starts N (3), --seed S (0),
             --free NAME ... (stiffness E_base E_subgrade zeta),
             --data-refine R (data from a mesh refined R times: the
             model error, not only the noise), --no-basin

The data and the fit on one mesh are the "inverse crime" (the model is
exact): the recovery then shows the noise and the identifiability only;
--data-refine adds the discretization error a real fit also has.
"""

import argparse
import time

import numpy as np

from applications.fwd.model import FWD

TRUTH = {"stiffness": 1.3, "E_base": 250e6, "E_subgrade": 100e6,
         "zeta": 0.04}


def synthetic(app, truth, noise, seed=0, data_app=None):
    """(histories in the fitting window, basin) of a run at 'truth' (on
    data_app: another mesh, the same times) plus Gaussian noise (um)."""
    r = (data_app or app).run(truth)
    if r.status != "ok":
        raise RuntimeError(f"the synthetic run: {r.status} {r.message}")
    rng = np.random.default_rng(seed)
    h = r.outputs["deflection"][app.in_window]
    b = r.outputs["basin"]
    return (h + noise * rng.standard_normal(h.shape),
            b + noise * rng.standard_normal(b.shape))


def starts(app, truth, n, seed=0):
    """n starting points: each parameter times a factor log-uniform in
    [0.5, 2], kept in its bounds."""
    pars = {q.name: q for q in app.parameters}
    rng = np.random.default_rng(seed + 1)
    out = []
    for _ in range(n):
        x0 = {}
        for k, v in truth.items():
            lo, hi = pars[k].bounds
            x0[k] = float(np.clip(v * np.exp(rng.uniform(np.log(0.5),
                                                         np.log(2.0))),
                                  lo, hi))
        out.append(x0)
    return out


def study(app, truth=TRUTH, noise=1.0, n_starts=3, seed=0, data_app=None,
          basin=True, log=print):
    """Fits of the histories (and of the basin) from n_starts starts:
    {"x0": [...], "histories": [Fit], "basin": [Fit]}."""
    free = list(truth)
    hist, peaks = synthetic(app, truth, noise, seed, data_app)
    x0s = starts(app, truth, n_starts, seed)
    out = {"x0": x0s, "histories": [], "basin": []}
    for i, x0 in enumerate(x0s):
        f = app.fit("deflection", hist, free, sigma=noise, x0=x0,
                    at=app.in_window)
        out["histories"].append(f)
        log(f"  start {i}: histories {f.evaluations} evaluations, "
            f"{f.wall:.0f} s")
        if basin:
            f = app.fit("basin", peaks, free, sigma=noise, x0=x0)
            out["basin"].append(f)
            log(f"  start {i}: basin {f.evaluations} evaluations, "
                f"{f.wall:.0f} s")
    return out


def report(app, truth, res):
    """The tables of a study (text)."""
    free = list(truth)
    w = max(len(n) for n in free) + 2
    lines = []

    def fits(title, fs):
        lines.append(f"\n{title}: fitted / true - 1 [%] (std [%])")
        lines.append("start  " + "".join(f"{n:>{w + 12}s}" for n in free) +
                     f"{'chi2/dof':>10s} {'evals':>6s} {'time':>6s}")
        for i, f in enumerate(fs):
            cells = ""
            for n in free:
                err = 100 * (f.x[n] / truth[n] - 1)
                std = 100 * f.std[n] / abs(f.x[n])
                flag = "*" if n in f.at_bound else " "
                cells += f"{err:>{w + 2}.2f}{flag}({std:7.2f})"
            lines.append(f"{i:5d}  {cells}{f.chi2_dof:10.3g} "
                         f"{f.evaluations:6d} {f.wall:5.0f}s")
        if any(f.at_bound for f in fs):
            lines.append("(* at a bound)")

    def ident(title, f):
        lines.append(f"\n{title}: correlations; singular values of J in "
                     "relative changes")
        lines.append(" " * w + "".join(f"{n:>{w}s}" for n in free))
        for n, row in zip(free, f.corr):
            lines.append(f"{n:{w}s}" + "".join(f"{c:{w}.3f}" for c in row))
        sv = f.sv
        lines.append("singular values: " + ", ".join(f"{s:.3g}" for s in sv)
                     + f"; condition {sv[0] / sv[-1]:.3g}")

    x0 = res["x0"]
    lines.append("starts (x / true): " + "; ".join(
        ", ".join(f"{x[n] / truth[n]:.2f}" for n in free) for x in x0))
    fits("histories", res["histories"])
    if res["basin"]:
        fits("basin only", res["basin"])
    ident("histories", res["histories"][0])
    if res["basin"]:
        ident("basin only", res["basin"][0])
    return "\n".join(lines)


def main(argv=None):
    a = argparse.ArgumentParser(prog="python -m applications.fwd.backcalc")
    a.add_argument("--quick", action="store_true")
    a.add_argument("--noise", type=float, default=1.0)
    a.add_argument("--starts", type=int, default=3)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--free", nargs="+", default=list(TRUTH))
    a.add_argument("--data-refine", type=float, default=None)
    a.add_argument("--no-basin", action="store_true")
    o = a.parse_args(argv)
    bad = set(o.free) - set(TRUTH)
    if bad:
        a.error(f"--free: of {list(TRUTH)}")
    truth = {n: TRUTH[n] for n in o.free}
    opts = {"refine": 0.5, "duration": 0.03} if o.quick else {}
    app = FWD(**opts)
    data_app = None
    if o.data_refine:
        data_app = FWD(**{**opts, "refine": o.data_refine *
                          opts.get("refine", 1.0)})
    print(f"{app.domain}, {len(app.times)} steps of "
          f"{app.times[0] * 1e3:g} ms, window {app.window * 1e3:g} ms, "
          f"{len(app.geophones)} geophones; noise {o.noise:g} um"
          + (f"; data on {data_app.domain}" if data_app else
             " (data on the same mesh)"))
    print("true: " + ", ".join(f"{n}={v:g}" for n, v in truth.items()))
    t0 = time.perf_counter()
    res = study(app, truth, o.noise, o.starts, o.seed, data_app,
                basin=not o.no_basin)
    print(report(app, truth, res))
    print(f"\ntotal {time.perf_counter() - t0:.0f} s")


if __name__ == "__main__":
    main()
