# Application: design note

Plan (2026-11-22; decisions in section 9). An `Application` is a fixed fempy model
that exposes only chosen parameters and outputs, for optimization,
sensitivity analysis and databases of results. fempy stays a general
differentiable FEM framework: the class is generic; the models built on
it live outside the `fempy` package.

## 1. What it is

Two things, kept apart:

- **Application**: a parametrized model. Static: the domain(s), the
  physics, the effects, the time steps, the solver settings, what counts
  as a failure, the outputs. Traced: the declared parameters. One
  `run(params)` gives one `Result`.
- **Study**: a set of runs of one application: a sampling plan or a
  list of points, parallel workers, a store of the results (resumable),
  exports for the analysis tools.

Optimizers, surrogates and sensitivity indices are not in fempy: it
hands them functions with gradients (`objective`) and arrays (`X, Y`).

## 2. API sketch

```python
from fempy.application import Application, Parameter, Output, Study

class Pavement(Application):
    name, version = "pavement", "1"
    parameters = [
        Parameter("E_inf", 100e6, (50e6, 300e6), "Pa", scale="log",
                  doc="the asphalt's long-term modulus"),
        Parameter("alpha", 2.5e-5, (1.5e-5, 3.5e-5), "1/K"),
        Parameter("h", 15.0, (5.0, 30.0), "W/m^2/K", doc="convection"),
        ...]
    outputs = [
        Output("stress", per="step", unit="Pa"),    # a time series
        Output("T_surface", per="step", unit="C"),
        Output("max_tension", unit="Pa")]           # a scalar of the run

    def setup(self, days=3, steps=48, sun=800.0):
        ...                     # static: mesh, times (options of the app)

    def build(self, p):         # p: name -> value (traced)
        return Analysis(...)    # the parameters only in materials, loads,
                                # `of` args: never closures or globals

    def record(self, an):       # after each step
        return {"stress": ..., "T_surface": ...}

    def failed(self, an):       # optional: a failure criterion besides
        return ...              # divergence

app = Pavement(days=3, sun=600.0)               # options: static
r = app.run(E_inf=150e6)            # Result: status, outputs, t_end, ...
g = app.grad("stress", ["E_inf", "alpha"], at=-1)       # by AD
st = Study(app, free=["E_inf", "alpha", "h"], store="pv/")
st.sample(256, plan="sobol", seed=0)            # points in the bounds
st.run()                            # resumes the missing ones
X, Y = st.arrays("max_tension")     # for SALib, sklearn, ...
```

## 3. Parameters

`Parameter(name, default, bounds=None, unit="", scale="linear" | "log",
doc="")`. A study frees some of them (`free=`), the others stay at
their defaults or fixed values (`fixed={...}`); bounds are needed for
the free ones. Sampling and optimization work in the unit cube (log
scale: of the logarithm), `build` gets physical values.

**A parameter must reach the model as a traced leaf.** If `build` reads
it into a closure or a global, the compiled functions keep the first
value (jit caches by the static structure) and later samples are
silently wrong. `app.check()` (also run once per worker) traces `build`
with forward-mode tangents of the parameters and requires a nonzero
tangent in the model's leaves for each one ("parameter 'h' does not
reach the model: pass it through the material, a load or an `of` arg");
it also checks that a second build has the same pytree structure (no
recompilation).

## 4. Running: Result and status

`run(**params)` builds, steps through the application's times, calls
`record` after each step and returns a `Result`: the parameter values,
the outputs (time series with NaN after an early end), `status`, the end
time, the wall time, a message. Status:

- `ok`: all steps;
- `failed`: `failed(an)` true, or no convergence after the step cuts
  (a limit point: a result, not an error);
- `error`: any other exception (kept with its traceback in the result,
  so a study goes on).

Without steps (D10 step 3b, 2026-12-07): `setup` sets no `self.times`
(then `None`, `app.stepless`), `build` returns a Model or a list of
Models (cells, any steady problem), the outputs are per run only (an
output per step: an error in `__init__`), `record` and `failed` are not
called, `final(models, result)` solves and computes the outputs (e.g.
`apparent(cells)` and statistics over the cells). A `ConvergenceError`
in `final`: `failed` (no derivative, also from a Study); the wrong kind
of build (an Analysis without times, Models with times): `error`.
`check()` reads the Models directly; it inspects also the data that
newton reads, traced, from the constraints (Dirichlet values, the
Macros' controls, the params of MacroEnergy terms: Generalized's D from
C and ell), for stepped applications too.

## 5. Gradients

`app.grad(output, wrt, at=...)` and `app.jacobian(...)`: d output /
d parameters through the run (jax.grad / jax.jacfwd through Analysis,
newton's adjoint rule: as `test_derivative_through_run`). Only for
smooth outputs of `ok` runs (a failure time is not differentiable:
`smooth=False` forbids it). Reverse mode keeps every step's linearization
(memory grows with the steps: long histories are the open checkpointing
item of the ROADMAP); forward mode carries the tangents of all
parameters through one run (batched; FWD, 4 parameters: ~3 run costs),
memory growing with their number only: the default for long runs with
few parameters. `at` selects the steps of an output per step: one, all
(None), or an index array / a boolean mask (the run up to the last
selected step: a fitting window). `app.objective(output, free, ...)`
returns f(x) and its gradient in the unit cube, for scipy.optimize.

Calibration: `app.fit(output, data, free, sigma=, x0=, at=, params=,
prior=, tie=, derivatives=, bounds=)`, least squares sum(((output - data) / sigma)^2) by
`scipy.optimize.least_squares` (trust region reflective) in the unit cube
of the free parameters' bounds (log scale: of the logarithm); each point
evaluated once with its Jacobian (forward mode: the value and all
derivatives in one run); NaN data left out. It returns a `Fit`: the
parameters, the weighted residuals, the cost, chi2/dof, and for
identifiability J (d r / d x), the covariance (J^T J)^-1 (of the
parameters if sigma is the data's noise), the standard deviations, the
correlations, the singular values of J in relative changes, the parameters
at a bound; `summary()` as text. `bounds={name: (lo, hi)}` replaces the
bounds of free parameters for one fit (`fit_batch`: common or of a
problem, also by workers; `objective` and `Study` too: the application
declares the defaults, also wider ones may be given, all finite): the unit coordinates, and a
prior in them, are then those of these bounds. A Gaussian prior of the unit coordinates
z, `prior=(mean, cov)` (cov: a matrix or variances), adds (z - mean)^T
cov^-1 (z - mean) to the sum (MAP: the residuals extended by L (z - mean),
L^T L = cov^-1); `prior={"mean": ..., "L": ...}` gives L directly, of any
number of rows (a singular precision L^T L: e.g. differences of z, the
parameters kept close to each other without a prior of their common
value); the mean may be a function of the output value,
`mean(value) -> (m, dm / dvalue)`: an adaptive prior, e.g. an inverse
model applied to the model's own output, its derivative in z through the
output's Jacobian. The `Fit` then has the prior's mean at the fit, its
residuals and Jacobian, the prior's part of the cost, and the covariance
(J^T J + J_prior^T J_prior)^-1 (Gauss-Newton: of the posterior).
`tie={name: free name}` sets a parameter equal to a free one (e.g. one
damping of all layers), the output's derivatives in both summed into the
free one's column. `derivatives=f`, `f(params, value) -> {name: d value /
d name}`, replaces the Jacobian by AD with a model of it (e.g. a
surrogate): each point a plain run for the value, the derivatives from the
model (Gauss-Newton with an approximate Jacobian, defect correction; a
fixed point where the approximate gradient J^T r vanishes: the least
squares where the residuals vanish, near them otherwise). Not handled: a run that does not converge at a trial point (raises), several
outputs or data sets in one fit (one output: an application can record
them as one).

Many fits (2026-12-10): `app.fit_batch(output, problems, free,
batch=16, pad=True, **common)`, each problem a dict of its own
arguments of fit (data; sigma, x0, params, prior): up to `batch` fits
in threads, an evaluation waiting until every running fit asks for
one, then all as one jacobian_batch (a jit(vmap) of their runs: for
the GPU), the batches padded at the end (powers of 2, or "full").
`gpus=` (2026-12-12, as Study's): worker processes on GPUs, problem i
to worker i mod k (the same batches run to run), each fitting its
share as above; the problems and the common arguments pickled to them;
a fit's exception back with the worker's traceback as a note, a worker
that dies an exception for each of its fits not done
(fempy/_workers.py: FitPool). `with app.workers(gpus=...)`: the
workers kept for the fit_batch calls inside (started at the first:
~9 s a call saved on the V100S, 32 FWD fits by three workers).

Not tested yet, to be tested first: AD through a monolithic coupled run
(cross blocks, state blocks) and through BDF with storage laws.

## 6. Study: sampling, parallel runs, store

- Plans: `"sobol"` and `"lhs"` (scipy.stats.qmc), `"grid"`, or given
  points; a point is keyed by a hash of (application name and version,
  options, all parameter values).
- Runs in one process, on the CPU (the application is built once: one
  compilation for all points). The time loop and the direct solves are
  on the host; a GPU gains little here (a 2D freeze-thaw model: GPU
  launches dominate; its 3D variant: at most ~2x, see the ROADMAP's
  assembly of coupled blocks). Process workers (`spawn`, each pinned:
  CPU threads, NUMA node; planned: section 8, step 6), later a GPU each
  and a cluster, by the same store and keys.
- Store (no new dependency): a directory, one `runs/<key>.npz` per run
  (outputs, parameters) and an append-only `index.jsonl` (key, status,
  parameters, scalars, provenance). Written as runs finish: a killed
  study resumes with the missing keys. Exports: `arrays(output)` ->
  (X, Y), `table()` -> a pandas DataFrame if pandas is installed.
- Provenance per run: fempy version and git commit, the application's
  name and version and options, the host, the time, the wall time.
- Jacobians (`Study.jacobians(output, wrt, at)`, 2026-11-29):
  `Application.jacobian` at the points (wrt: default the free
  parameters; `points=`: some of them, e.g. the first 2^m of a Sobol
  sample, balanced themselves), by the same workers, stored beside the
  runs:
  `jac/<key>.<spec>.npz` (the value, `d_<name>`) and `jacobians.jsonl`
  (an entry per point: the spec (output, wrt as a set, the steps
  canonical: -1 and the last step one spec), status, wall, provenance),
  resumable; a run that does not converge: 'failed', another exception
  or a lost worker: 'error'. Export: `jacobian_arrays(output, wrt, at,
  unit)` -> (X, Y, J), J's last axis over wrt; `unit`: with respect to
  the unit coordinates (the chain rule of the scale), for surrogates
  trained on derivatives and local sensitivities. Separate from the
  runs (one more run per point than a joint pass; the outputs per run
  and the status come from `run`).
  The failure criterion (2026-11-29): `failed(an)` cannot be evaluated
  under differentiation (the assembled values are not concrete under
  `jvp`/`vjp`), so `jacobian` of an application with a criterion first
  runs the steps needed plainly, checking it (one more run, ~+33%);
  met: a ValueError, no derivative. `Study.jacobians` takes it from the
  point's stored run instead where there is one (failed up to the last
  step needed: 'failed', nothing computed; passed them: no check run).
  A Jacobian at a step before the failure stays valid: 'ok'.
  `timeout=` also in an open `workers` block, for that call (a Jacobian
  takes ~3 runs).

## 7. Where

- `fempy/application.py`: Application, Parameter, Output, Result,
  Study, Store (generic; tests on small applications in fempy/tests).
- `applications/` in this repository, outside the `fempy` package:
  the models (pavement, fwd), their scripts and tests, run in CI.

## 8. Steps (each a commit, approved one by one)

1. `Parameter`, `Output`, `Result`, `Application.run` with the status,
   `check()` (leaves reached, one structure); tests: a plastic bar
   (yield stress -> reaction), a softening bar that fails (status
   `failed`, NaN after it), a closure parameter caught by `check`.
   Done: `fempy/application.py`; `fempy.solvers.ConvergenceError` (a
   RuntimeError: newton, the staggered iterations, the step cuts of
   Analysis and CoupledAnalysis) tells a limit point (`failed`) from a
   bug (`error`); `check()` by `jax.linearize` of the built models'
   float leaves (one trace, a tangent per parameter) and two builds'
   tree structures; tests (test_application): a plastic bar (outputs =
   the analysis by hand), a failure criterion, a force beyond the
   capacity (no convergence: `failed`), a bad record (`error`), a
   closure parameter and a function made in build caught. Found by it:
   `Analysis.field` evaluated the laws eagerly ('reaction' assembled the
   tangent too; a Plastic return mapping compiled its while loop at
   every call: ~1 s per recorded result); now compiled per model
   structure and result (`_result`): a run of the bar 3.2 -> 0.11 s
   after the first.
2. Gradients: `grad`, `jacobian`, `objective`; tests against finite
   differences: the bar, a staggered and a monolithic coupled run, BDF
   with a storage law; forward vs reverse.
   Done: a traced run (`_traced`: jax values, up to the step asked;
   the failure criterion by a plain run first, see section 6), forward
   mode by a `jax.jvp` per parameter (not jacfwd: its vmap would go
   through newton's host solves),
   reverse by `jax.vjp` and a cotangent per component;
   `Parameter.to_unit` / `from_unit` (log scale: of the logarithm);
   `objective` -> f(z) = (value, gradient) for scipy.optimize. Tests:
   nonlinear steady heat, k(T) (forward = reverse = central
   differences: an output at a step, the whole series, an output per
   run; the objective in z; ~4x cheaper to trace than a plastic law,
   whose derivatives through a history are tested in test_analysis and
   test_history), a
   monolithic coupled run (heat with ice: a storage law under BDF; the
   liquid pressure with FreezingStorage; mechanics; derivatives with
   respect to E, biot, the effect's K_water and the freezing range:
   forward = reverse, finite differences to 1e-4). Found by it: (i)
   `Monolithic` kept its constraints as a static attribute compared by
   identity: every block built again was a new structure (now
   `_Untraced`, equal for the caches, as Model's constraints); (ii) the
   staggered iterations of a cycle cannot be differentiated (their
   convergence test and Aitken factor need values): refused with a
   message (NotImplementedError, passed through the step cuts), the
   monolithic scheme gives the exact derivatives; implicit
   differentiation of the staggered fixed point is a ROADMAP item.
   Later (a report): models with element groups recompiled at every
   build: `_Topology.subset` (subdomains, static data compared by
   identity) made a new topology at each call; now cached per parent
   topology and ids (as faces() and linear()): a two-group run 0.75 ->
   0.03 s after the first; check()'s message names domains made in build
   too.
   An audit of the compilation caches (21 cases built and run again
   with another parameter value, counting traces, lowerings and
   compiles: static, CG, CG-AMG, axisymmetric, element groups, BDF with
   time-dependent convection, k(T), a storage law, Newmark with
   Rayleigh, Kelvin-Voigt, periodic ties, Lagrange, coupled one-way,
   staggered, monolithic, Taylor-Hood, gradient damage; forward and
   reverse jacobians): two more caches keyed by identity, now by value:
   newton's derivative rule and the host solves keyed `id(solver)`, a
   new object in every Analysis (`_solver_key`: the name, or the type
   and settings of fempy's solvers; each jacobian compiled the rule 4-8
   times), and a Lagrange constraint compiled its function per object
   (now per g). Left (by choice): a jax.eval_shape per build (~12 ms),
   the abstract evaluation of an `of` law's state per build (~2.5 ms: a
   cache by argument shapes could return a wrong state layout for a law
   chosen by an argument's value), Macro objects in the rule's key (by
   identity). test_recompile: no program lowered in a second build and
   run (element groups, Lagrange, monolithic, the jacobians). A third
   report: the rule's key hashed the node coordinates for every solver
   (a geometry parameter, e.g. a radius, compiled the rule anew for each
   value: 4 compilations, ~21% of a gradient); they matter only for the
   near-nullspace of AMG (AMG, CG(precond="amg")), now keyed for those
   only (test: a rod's length as a parameter, the derivative as finite
   differences). A fourth (2026-12-07, branch `constraint-cache`): a
   cell built again (D10, an Application without steps rebuilds its
   cells in every run) compiled newton's parts anew (2-8 programs, a
   warm run of three small cells 7.4 s instead of 0.15 s): the rule's
   key held the Macro, the Lagrange g and the MacroEnergy terms by
   identity, the energy parts took the MacroEnergy terms as static
   arguments, and Generalized's average is a closure made per object.
   Now `fempy.pytree.value_key` (arrays by bytes, pytrees by structure
   and leaves, closures by code and the keys of their cells, the rest
   and traced values by identity) keys Lagrange (g, hessian, macro_map)
   and MacroEnergy (psi, domain), the Macro by its structure (shape,
   sym, controls) and in the rule by its place among the Macros; the
   functions of a Lagrange per value_key(g) (test_recompile: a periodic
   and a generalized cell built again, their tensors and derivatives).
3. `Study`: plans, the store, resume; tests: a study of the bar, a
   killed study resumed, the arrays.
   Done: `Study(app, path, free, fixed)`: `sample(n, plan, seed)`
   (scipy.stats.qmc: scrambled Sobol, its first n points: a larger n
   extends the sample; Latin hypercube; a grid of n values per
   parameter), `add(points)`, `run(retry_errors=)` (one process; each
   run stored as it finishes: runs/<key>.npz written to a temporary
   file and renamed, then its index.jsonl line), `pending()`, `load`,
   `arrays(output, at, status, unit)` -> (X, Y), `table()` (pandas);
   study.json guards a directory against another study; the key: a
   hash of the application, its options and all parameter values; the
   provenance per run (fempy's version and git commit, '+dirty', jax,
   host, time). Tests (test_study, ~3 s: the nonlinear heat rod): a
   Sobol study against the runs, resume (a damaged index line, a lost
   outputs file), the plans (the Sobol sequence extends), failed runs
   stored and left out of the arrays, errors, the table.
4. A first application: a freeze-thaw model of concrete. Done as a
   package outside fempy's
   distribution (setuptools includes fempy* only; pytest's testpaths
   and CI's lint include `applications/`), all its parameters reaching
   the model through materials, laws and `of` args (globals read by
   `of` functions would have been compiled in: check() catches them).
5. A first study as a demonstration (not committed results): a Sobol
   sample, its sensitivity indices. Done on the pavement (2.2 s a run
   against ~7 s a cycle of the freeze-thaw model; smooth outputs: local
   derivatives next to global indices):
   applications/pavement (`Pavement(Application)`: 12 parameters, the
   asphalt's Prony moduli scale, E_inf, nu, WLF C1, C2, alpha, k, the
   base and subgrade moduli, absorptivity, emissivity, h; the climate,
   the days, wlf as options; outputs stress, T_surface, T_bottom per
   step, max_tension, min_T_surface on the last day; __main__ the
   example's table, identical; examples/pavement_thermal.py removed);
   `Study.evaluate(Z, output)` (unit points -> the outputs in order,
   run through the store: for external samplers); study.py (python -m
   applications.pavement.study): the gradient by AD at the defaults
   (reverse: one run and its adjoint, ~41 s with the compilation),
   elasticities and the linear variance shares (dQ/dz)^2 / sum, and
   scipy.stats.sobol_indices (n (d + 2) runs) with bootstrap intervals.
   n = 64 (896 runs, 23 min, one process; day 2): the asphalt's
   stiffness ST 0.56 and thermal expansion 0.25 govern the night
   tension, the WLF constants ~0.06 each, nu 0.05, k 0.02, the surface
   parameters ~0, the base and subgrade exactly 0 (a sanity check);
   the AD linear shares rank as the Sobol' indices (0.63, 0.22, 0.05,
   0.05, ...); emissivity: elasticity 0.29, no global importance (its
   narrow range); sum S1 0.85 (stiffness x expansion: interactions);
   the intervals at n = 64 wide (n = 256: ~1.5 h on one process: the
   case for process workers). Tests: check() of the 12, the example's
   numbers, the elasticity of alpha = 1 exactly (reverse mode through
   the viscoelastic history and the WLF shift).
6. Process workers (plan, 2026-11-22): `Study.run(workers=n,
   threads=1, cpus=None, timeout=None, retry_errors, verbose)`;
   `evaluate(..., workers=...)` passes them on. `workers=1` (default):
   the present in-process loop, unchanged (tests, debugging, gradients).
   - Processes: `multiprocessing` `spawn` context (no fork: JAX is
     threaded, a forked runtime can deadlock). A worker gets
     `(type(app), app.options)` and builds the application once
     (`setup`, then one compilation reused by all its runs): the class
     must be importable (module level; a script's class under `if
     __name__ == "__main__"` works, spawn imports the script as
     `__mp_main__`); an error otherwise, before any worker starts.
   - Work: the parent hands one point at a time to each idle worker
     (dynamic: runs differ in length, failures end early) and keeps the
     point each one holds. The worker runs it, writes `runs/<key>.npz`
     (as now: temporary file, `os.replace`), sends back the index entry
     (and the Result). The parent alone appends to `index.jsonl`: one
     writer, no locks, the store format unchanged. A crash between the
     two leaves an npz without an entry: not stored (index() needs
     both), run again on resume, as now.
   - Pinning: the cores are those of the parent's affinity mask
     (`os.sched_getaffinity`; `numactl --cpunodebind=1 python ...`
     chooses the NUMA node) or `cpus=[...]`; one worker per physical
     core by default (hyperthread siblings from
     /sys/devices/system/cpu/cpu*/topology: FEM assembly and PARDISO
     are memory-bound, siblings add little; measure), `threads` cores
     per worker. Each worker: `os.sched_setaffinity` to its cores first
     thing (memory follows by first touch: no libnuma), and an
     environment set by the parent around `Process.start()` (read
     before jax / MKL load in the child): `JAX_PLATFORMS=cpu`,
     `OMP_NUM_THREADS = MKL_NUM_THREADS = threads` (PARDISO),
     `XLA_FLAGS` with the intra-op threads = threads (the parent's own
     XLA_FLAGS kept). workers x threads > cores: an error.
   - Compilation: each worker compiles on its own, at the same time:
     the wall cost is one compilation, as in one process (no warm-up
     stage). The workers use the parent's persistent cache: Study
     enables fempy's by default (`cache=`), shared by the workers (fempy
     writes its entries atomically; a directory per worker slot if that
     patch of JAX is unavailable).
   - Memory (2026-11-29): after each task, the reply sent, a worker
     gives the free memory of malloc back to the system (glibc's
     malloc_trim when more than 64 MB of its arenas is free; nothing
     elsewhere): what a task freed stays in the arenas otherwise,
     fragmented below blocks in use, the worker at its peak between the
     tasks and the next peak higher. Measured (one worker, the
     Jacobian of a dynamic axisymmetric model by 12 parameters): the
     peak 1.81 -> 1.58 GB, between the tasks 1.15 -> 0.83 GB, the same
     time (a trim < 0.1 s); glibc's tunables instead (arena_max=2, a
     fixed mmap threshold of 1 MB): the same peak, 30% slower.
   - Failures: Application.run already turns exceptions into `error`.
     A worker that dies (segfault, OOM kill: exit code seen by the
     parent) or passes `timeout` seconds on one run (killed): its point
     gets an `error` entry ("worker died (exit -9)", "timeout after
     ... s"; `retry_errors` runs them again), a new worker takes its
     place. KeyboardInterrupt: the workers terminated, the stored runs
     kept (resume).
   - Results: `run` returns the Results in the order of the pending
     points (as now), verbose prints as each finishes (worker, wall).
   - GPU workers (done 2026-12-12, branch gpu-workers): `gpus=k` (the
     first k GPUs, a worker each), a list of indices (a worker per
     entry: `[0, 0, 1, 1]` two on each) or `workers=n` in turn over
     them, with `batch=B` (B points a task: Application.run_batch /
     _jacobian_batch in the worker, timeout per task, a lost worker an
     `error` for each point of its task). A worker's environment: its
     GPU alone visible (`CUDA_VISIBLE_DEVICES`, mapped through the
     parent's), `JAX_PLATFORMS` not passed on, JAX's memory fraction
     (the parent's, default 0.75) divided among the workers of a GPU
     (the rest for cuDSS); an even share of the cores, those near its
     GPU first (its PCI device's local_cpulist, the GPU found by
     nvidia-smi through CUDA_VISIBLE_DEVICES; in order where not
     known); it checks that JAX runs on the GPU. The parent runs no points and should not hold
     the GPUs (fempy's import starts JAX, which preallocates 75% of
     each GPU): `JAX_PLATFORMS=cpu` for it (a warning otherwise).
     Not jax.sharding over the GPUs of one process: measured on FWD
     (V100S, cuDSS, B = 64) the host's Python work per point (build,
     planning, arguments, the callbacks' loops) is ~50% of a batched
     run (~28% of batched Jacobians), serial in one process (and the
     callbacks under one lock): 4 GPUs would give ~1.4x (~2x). One
     process per GPU splits that work too, and several per GPU overlap
     one's Python with another's GPU work. FWD, warm, 512 points, B =
     64 (pt/s): in one process 12.4, one GPU worker 12.3, two on the
     one GPU 20.7, three 28.4.
   - Later (after the release, ROADMAP: several nodes on one study):
     processes without a common parent on the cluster's file system,
     an index file per process (`index/<host>-<pid>.jsonl`, read
     together by index()), points claimed by O_EXCL files, a heartbeat
     per process for the claims of one that died.
   Tests (fempy/tests/test_study.py, the Rod application, 2 workers:
   spawn costs a jax import + compilation per worker, keep them few):
   the same index and outputs as `workers=1`; resume of a partial
   study; a worker that dies (`os._exit` at one parameter value) and a
   timeout (a `time.sleep`) -> `error` entries, the other points done,
   `retry_errors` reruns them; the affinity and threads a worker sees
   (an output reporting them); a non-importable class refused. Then a
   measurement: pavement n = 64 Sobol (896 runs, 23 min in one process)
   on NUMA node 1 with 24, 12, 6 workers x 1 thread and 12 x 2 (the
   throughput and memory per worker), noted here; then step 7: a study
   with workers.
7. Process workers (started 2026-11-22 for a Sobol study of the
   freeze-thaw model).
   Done: `fempy/_workers.py` (core_sets, the spawn workers, the
   dispatch loop), `Study.run(workers=, threads=, cpus=, timeout=)`,
   `Study._save` / `_append` / `_lost` (the store split: workers write
   the npz, the parent the index), `evaluate(..., **run)`; the pavement
   study `--workers`, `--threads`. XLA sizes its CPU thread pool from
   the affinity mask (pinned to 1 CPU: 5 threads, unpinned: 226), so the
   affinity set by the parent around `start()` (inherited before any
   import) is enough; MKL / OpenMP threads by the environment. Tests
   (test_study): 2 workers = one process (outputs to 1e-12, Results in
   the order of the points, one core and one thread each), resume; a
   worker that dies (exit code 3) and a hung run (timeout 15 s) ->
   `error` entries, the rest done by new workers; a local class
   refused; core_sets. Measured (pavement days=2, NUMA node 1: 24 cores,
   48 logical; 192 runs per layout; runs/min in the steady state =
   workers / median run wall): one process 1.52 s a run, 39/min; 6x1
   218 (5.5x); 12x1 375 (9.5x); 12x2 348 (threads do not help the 2D
   model); 24x1 580 (14.7x; a run 2.48 s: memory bandwidth, clocks);
   48x1 on the hyperthreads 705 (17.9x, +21%, but the first runs, the
   compilation, 39 s against 23 s): the default stays one worker per
   physical core, `cpus=` all logical CPUs for long studies. ~1 GB per
   worker. The n = 64 Sobol study (896 runs: 23 min in one process):
   24 workers 167 s (8.3x; the same indices); scipy's sobol_indices
   evaluates in three batches (64, 64, 768 points), each a new pool
   compiling (~25 s); with fempy.compilation_cache() in the parent (a
   directory per worker slot) the later pools start in ~9 s: 125 s
   (11x). Then the pool kept between runs: `with st.workers(n, threads,
   cpus, timeout):` (a context manager of Study yielding
   fempy._workers.Pool; workers started as points need them, idle ones
   wait compiled; run and evaluate inside use them; `run(workers=n)`
   alone is such a block for one run; a second block or run options
   inside: an error; its end, an exception or Ctrl-C stop the workers).
   The pavement study wraps sobol_indices in one block: 125 s without
   a compilation cache (no gaps between the batches, 24 compiling first
   runs). Test: the same processes over runs and evaluations, stopped
   at the end. Later: GPU workers, a cluster.
7. Batched runs (2026-12-09, branch batched-points): `app.run_batch(
   points)` -> Results as run() of each, their steps together
   (fempy._scan.batch: the compiled runs of the points of one
   structure as one jit(vmap), the kept factorizations together:
   cuDSS uniform batches, PARDISO on threads; a build error or a run
   not converging: that point's Result; a failure criterion: run() of
   each; wall: the batch's time per point). `Study.run(batch=B)`: B
   pending points at a time in this process, each stored as its batch
   finishes (keys, storage, resume as before; with workers since
   2026-12-12: a batch a task, see step 6, GPU workers). FWD,
   GPU node, warm, per point at B = 4 / 16 / 64: cuDSS 0.13 / 0.09 /
   0.08 s (run() 0.35 s), PARDISO 0.19 / 0.14 / 0.13 s (run() 0.43
   s); the CPU: no gain (the workers stay its parallelism); the first
   call of a batch size 3.5-13 s (ROADMAP: batched runs).
   Jacobians (2026-12-10, branch batched-jacobians):
   `app.jacobian_batch(output, points, wrt, at, mode)` -> per point
   (value, {name: derivative}, Result): one jvp (or vjp) of the runs
   of all points, batched as above; a point whose build raises or
   whose run fails: no Jacobian, its status in the Result, the others
   on; the Result of the whole run from the same pass where the output
   needs all steps. `Study.jacobians(..., batch=B)`: B points at a
   time, each Jacobian stored as before, the whole run of a point
   without a stored one stored too (Study.run skips it). FWD (basin, 5
   parameters), GPU node, cuDSS, per point: forward 0.41-0.48 s at B =
   4-64 (alone 1.13 s), reverse 1.0-1.4 s (alone 3.65 s); the CPU no
   gain. With the traced setup by twins (2026-12-10, branch
   traced-setup: each point also built at its plain values, which
   plans; the run's arguments from the traced model in one compiled
   call; reverse mode's pullbacks batched): forward 0.31-0.39 s
   (alone 0.96 s), reverse 0.62-0.74 s (alone 1.60 s). A build runs
   twice per Jacobian now (the twin, the traced).

## 9. Decisions (2026-11-22)

- A subclass per model, e.g. `class Pavement(Application)` (setup,
  build, record, failed together; options as constructor arguments).
- Store: npz + jsonl (no dependency); HDF5 / parquet later if sizes ask
  for it.
- One process, CPU (section 6); workers and clusters later.
- All of a model's parameters exposed (the uncalibrated ones
  flagged).
