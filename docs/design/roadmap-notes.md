# Roadmap: working notes

The detailed notes behind [ROADMAP.md](../../ROADMAP.md): what was done
in each item, the measurements, and what is left, grouped by topic. They
are kept as they were written and may lag behind the code. Items move
out of this file when they land (see [CHANGELOG.md](../../CHANGELOG.md)).

## Differentiable solutions

- **Adjoint through `newton` / `solve`.** Make `jax.grad` work through the
  solution of a (nonlinear) system, so objectives that depend on the
  solution can be differentiated with respect to material parameters,
  loads and node coordinates. This enables inverse problems, parameter
  identification, and shape and topology optimization. Done: `solve`
  with every solver (also under `jax.jit`) and `newton(system, u,
  fixed, args=θ, return_macro=True)` (outside `jax.jit`; Macro values
  traced through their attributes, M.strain = eps), reverse and forward
  mode and higher orders, with ties,
  Lagrange and Macro constraints (bordered tangent by its Schur
  complement): effective stiffness C = `jax.jacfwd` of the macro stress
  and dC/dθ by second order; derivatives with respect to the node
  coordinates (a mesh moved by design parameters, captured by `system`
  or passed in `args`), e.g. dC/ds of an inclusion shape; Dirichlet
  values traced (a value as a parameter, f(x) of traced coordinates:
  read by newton from the constraints, their tangent prescribed at
  their dofs; before: a TracerArrayConversionError, and f(x) of a moved
  mesh silently without its derivative); fixed values on tied nodes
  (e.g. the corners of a periodic side, setting their representative's
  value) with their derivative (was dropped). Next:
  - coordinates: the tie geometry (pairing, macro offsets) and the
    default Macro cell volume are taken without derivatives (a moving
    cell boundary);
  - `newton` under `jax.jit`: see the item below;
  - speed of the derivative path: done: one compilation per system
    (args passed to a cached jit), newton's derivative rule and the
    macro outputs compiled once per problem structure (_Spec), cached
    host callbacks; PARDISO reuses its factorization (same matrix, also
    transposed) and the tangent solves refine with the last one
    (Pardiso._near), one solver kept per name (free_shared); the CG/AMG
    hierarchy of the rule set up eagerly. Periodic cell, 2k / 80k dofs,
    PARDISO, warm: primal 0.03 / 0.45 s, C 0.06 / 0.65 s, dC/dθ 0.08 /
    1.12 s (were 0.35 / 0.83, 1.20 / 2.17, 2.20 / 4.19); first call in a
    process, small cell: C 2.6 s, dC 2.9 s (were ~10-15 s), C 1.2 s with
    fempy.compilation_cache() after the first process. Left: an AMG
    hierarchy of K^T for a non-symmetric adjoint; "cg-amg" by name is
    made anew per tangent (plan not kept); cg-amg's first call compiles
    the CG + V-cycle (_krylov, ~2 s at 80k dofs) in each program that
    contains it (newton, the rule: a cold C ~12 s): keep the CG solves
    outside the compiled rule, or a smaller V-cycle program (lax.scan
    over the levels instead of unrolling them);
  - transient runs differentiated in many parameters (FWD
    back-calculation, docs/design/fwd-backcalculation.md): done: newton's rule
    takes only the nonzero tangents (a static mask; the zeros made inside
    the compiled rule), its primal newton in JAX's eval context (not the
    batching trace), `Application.jacobian` forward mode: all directions
    in one jax.vmap of jax.jvp, `near` refines at most 3 steps, then
    factorizes (a kept factorization of the previous parameters
    refined ~10 steps at every time step): the FWD Jacobian of 4-5
    parameters ~3 run costs (was ~18). Left: a direct solve when the
    factorized matrix is exactly K (~7 %); fewer leaves into the
    compiled calls under AD (JAX's Python dispatch walks every leaf of
    the model: ~4 ms a call); the `Model.linear` path; `near`'s limit
    by cost (a factorization against m-column refinement steps: for a
    large 3D model 3 steps may give up too early);
  - a singular K on the free dofs (e.g. a mean-value Lagrange constraint
    removing a constant): the Schur complement needs K nonsingular; a
    bordered host solve would not.

- **`Analysis` class** (done, first step of the higher-level interface):
  how a problem is driven. `fempy.Analysis(d, material or kernel,
  constraints, loads)` builds the system once, steps a time t (`step`,
  `run` with recorded fields, automatic step cutting), keeps the
  material state (viscoelastic dt per step), `Dirichlet(...,
  amplitude=)` and `Load(where, f, F, amplitude=)`, results by name,
  `write` / `preview` (gmsh). Done also: materials of element groups
  (`{group: material}`, a state per group, fields cut to the groups,
  results gathered), axisymmetric bodies (`axisymmetric=True`, u_r = 0
  on the axis added and checked), dynamics (see Dynamics). Mutable,
  Python control flow; `jax.grad` through an `Analysis` built and run
  inside the function works (the materials go to newton as args),
  `jit` / `vmap` do not.
  Decided, with `Model`: (a) `Analysis(model, integrator=...)` is the
  primary form; the physics arguments (materials, axisymmetric,
  constraints, loads, density, rayleigh, dampers, u0, params, fixed)
  move to `Model`; `Analysis(d, materials, ...)` stays as a shortcut
  passing them to `Model(...)` (one implementation); `start=` takes u
  and the state of a previous analysis (a static preload, then a
  dynamic pulse on the same model). (b) Time integrators as objects
  (done: `integrator=`, `dynamic=` kept as its former name): Static(),
  BDF(1, 2) (variable step) for first-order problems, Newmark /
  GeneralizedAlpha; None: Static, or BDF(1) for a damped model; each
  solves a step and returns what it carries to the next (committed
  when the step converges); next: CentralDifference; no
  StaticAnalysis / DynamicAnalysis classes. (c) `field(name)` is the
  only results accessor (the stress, strain, mises, reaction properties
  become private; `field` delegates to the model's pure functions).
  Next: multi-field, follower loads / contact as weak terms, Gauss
  point output without element means.

- **`newton` under `jax.jit` / `jax.vmap`** (a traced path next to the
  eager one, which stays the default). Needed by: `Model` (a pure,
  jittable core), batched solves with `vmap` (FE² RVEs, parameter
  sweeps and Monte Carlo, the samples of an FGM table C(φ), several
  specimens of an inverse problem), compiled derivatives
  (`jax.jit(jax.grad(objective))`: optimization loops, FWD layer
  back-calculation), time stepping in one compiled program (`lax.scan`
  over the steps: at 6k dofs ~15 of the ~25 ms of an FWD step is Python
  and host overhead around newton) and the adjoint through whole
  histories (scan with checkpointing), nested solves (staggered
  thermo-mechanics, newton in newton). Plan:
  - the loop as `lax.while_loop` over (u, z, lam, res, it): fixed
    shapes, convergence and maxiter in the carry; step halving on a
    non-finite residual as a traced inner loop; cutback, verbose
    printing and data-dependent constraint logic stay in the Python
    driver (Analysis);
  - the static structure (dof sets, tie, macros, Lagrange sizes) set up
    eagerly once (as _Spec now) and closed over; only values traced;
    lifting of Dirichlet / Macro value changes as now (first step);
  - linear solves: the device-side CG / cg-amg (batches under vmap;
    the hierarchy from the traced K, or kept and reused); host solvers
    (PARDISO, SuperLU) as callbacks under jit (no batching: vmap runs
    them in sequence, no GPU);
  - derivatives: the implicit rule of the eager path (custom_jvp at the
    solution) reused, so jit(grad) and vmap(grad) work;
  - first scope: Dirichlet, ties, Macro, a device solver; Lagrange and
    inexact (Eisenstat-Walker) after; tests: the same solutions and
    derivatives as the eager newton, vmap over parameters.
  Cost: compile time, no Python control flow inside; little gain for a
  single large solve (100k+ dofs: solve and assembly dominate).

- **`Model` class** (step 1 done, design: docs/design/model-design.md:
  `fempy.Model(d, physics, constraints, loads, ...)`, an immutable
  pytree of pure functions (system, mass, damping, external, solve,
  update, field); `Analysis(model, ...)` drives it, `Analysis(d,
  physics, ...)` builds it; `jax.grad` with respect to a model;
  integrator objects (step 2) and only arrays into compiled code
  (step 3) done. Next: jittable newton;
  earlier notes:) (what is solved: the pure core under `Analysis`;
  needed by the first of: FE² with RVE solves vmapped under jit (needs
  newton under jit), several terms / materials in one analysis, an
  optimization example with named parameters):
  an immutable, jittable pytree holding the domain(s), the unknown
  field(s), named parameters θ (material fields and constants, load
  values, Dirichlet values, `Macro` gradients / fluxes, `Domain.coors`),
  the terms (bulk and boundary kernels, loads) and the constraints.
  Static: kernels, term / constraint topology, solver options; traced:
  θ. It assembles r, K and the total energy from the terms, solves with
  newton, and `jax.grad` of any objective of the solution w.r.t. θ goes
  through the adjoint (constraints: the transposed reduced / bordered
  system). Side effects: effective stiffness C = dσ̄/dε̄ as
  `jax.jacfwd` of an RVE solve w.r.t. `Macro.grad`; load, material and
  shape sensitivities. `newton(system, u, args=θ)` is done (usable
  without `Model`); `Model` builds on it.
  It holds the physics now given to `Analysis` (materials per group,
  axisymmetric, constraints, loads, density, damping: Rayleigh,
  Kelvin-Voigt, dashpots) and offers the pure functions residual,
  tangent, mass, damping, stress(u, state), strain, ... (what
  `Analysis.field` returns).
  Open: terms as a list of (domain, kernel, parameter names) vs one
  total-energy function; multi-field: one model per field joined by
  `Coupled` (done, staggered; see Material models), monolithic later;
  history / time stepping `Model.step(state, load)` and
  the adjoint through path-dependent histories (checkpointing);
  `m.replace(params=...)` for new parameters.

- **`Application` class** (started: `fempy.application`, design:
  docs/design/application-design.md; steps 1-5 done: runs with a status,
  check() of the parameters, derivatives of the outputs: forward and
  reverse, an objective in the unit cube, studies: Sobol / Latin
  hypercube / grid samples stored and resumable, arrays for the
  analysis tools, the Jacobians of an output at the points stored the
  same way (`Study.jacobians`, `jacobian_arrays`, by the workers too);
  calibration: `Application.fit` (least squares in the
  unit cube, the Jacobian by forward AD, a `Fit` with the covariance,
  correlations, singular values; MAP with a Gaussian prior of the unit
  coordinates, its mean fixed or a function of the output: adaptive, by
  cov or by L of any rows: a singular precision, e.g. differences;
  parameters tied to free ones; the Jacobian from a model of the
  derivatives, e.g. a surrogate: defect correction);
  applications: pavement (a
  study: local sensitivities by AD and Sobol' indices by
  scipy.stats.sobol_indices through Study.evaluate), fwd (FWD
  back-calculation, docs/design/fwd-backcalculation.md); open: a fit with a
  run that does not converge at a trial point (raises now), several
  outputs or data sets in one fit (several drops), derivatives through
  the staggered iterations of a cycle, by implicit differentiation of
  the converged fixed point, now refused: monolithic gives them): a
  fixed model (domain(s), physics, effects,
  solver settings, the failure criterion: static) exposing only chosen
  parameters and outputs, for optimization, sensitivity analysis and
  databases of results. Declared parameters (name, default, bounds,
  units, scale: log for a permeability or a fatigue rate) mapped into
  the materials and loads by a builder written once (traced: one
  compilation for all samples, gradients by AD); declared outputs
  (time series and scalars of a run); a run status instead of
  exceptions (ok, failed: a limit point, diverged); dQ/dθ by AD where
  the outputs are smooth (not a failure time); batch runs over
  sampling plans (Latin hypercube, Sobol) in processes (the time loop
  and the direct solves are on the host), results keyed by a hash of
  the parameters with provenance (fempy commit, application version),
  stored as arrays (npz / HDF5 / parquet); hooks for optimizers and
  global sensitivity (external libraries: fempy hands them arrays).
  First instance: a freeze-thaw model of concrete, which decided what
  the base class needs.

- **Batched runs (noted 2026-12-08, branch batched-study):** members
  of one structure (the same mesh, dofs, ties, constraints; values
  differ) solved B at a time in one process instead of one by one: for
  small and medium models, where a member's time is per-call overhead
  and the GPU sits idle. A batch compiles once and pays the Python
  overhead once; on the CPU it combines with the Study's workers (W
  processes of B members each), on the GPU it fills the device.
  Members of one structure: built on one domain object (voxel cells,
  random material fields on one mesh, meshes moved by their
  coordinates); separately meshed ones (conforming meshes per
  realization) do not batch (padding to one shape: one compilation, but
  a structure per member), the workers stay their parallelism.
  - SVE ensembles (done): `apparent(cells)` and `self_consistent` batch
    the cells of a run (fempy._stack; jit(vmap) of newton's tangent
    rule, one factorization per cell; docs/design/model-design.md D10,
    "Batched cells"); 20 cells, CPU: 8x8 7-14x, 64x64 2.3-4.3x, the
    Jacobians 2.2-4.5x; 8 cells 256x256 (132k dofs) 1.9-2.7x CPU,
    2.2-2.9x GPU: at this size not overhead but the primal newton the
    batch skips (state-free: two r + K assemblies and their host work a
    cell; one factorization a cell either way), so ~2x remains in 2D;
    large 3D cells, factorization-bound: less (not measured). Open: cells of nonlinear laws (needs the
    jittable newton), equal meshes built apart (topology by value), the
    setup of Minimal cells (`_pins`, ~50 ms a cell: cache it).
    cuDSS uniform batches (done 2026-12-08): `CuDSS.batch`
    (fempy._cudss_batch on nvmath's raw bindings: the high-level
    DirectSolver batches only non-uniformly, an analysis per matrix);
    the factorizations ~10x faster than one by one for 2D cells (64x64:
    0.65 ms a cell, PARDISO 10.8), periodic 3D 32^3 ~1.4x PARDISO; in
    the batched apparent (GPU) 64x64 0.25 s / 20 cells (PARDISO 0.30),
    there the symmetry test and equilibration on the host (~0.1 s a
    256x256 cell) and the assembly dominate now. cuDSS 0.8: at most 15
    a batch (16 and more: a slow kernel and wrong columns beyond the
    fourth right-hand side, NVIDIA's workaround); cuDSS 1.0.0 fixes both
    (tested: any size, linear in it, ~20x PARDISO in 2D). Since
    2026-12-10 the extra requires nvmath-python >= 1.1 with cuDSS 1.x
    (nvmath 1.0.1 refused 1.0); 0.8 and its limit dropped. Next there:
    the symmetry test and equilibration per structure or on the device.
  - FWD-like time stepping: the steps compiled (done 2026-12-08,
    branch batched-steps; fempy._scan, docs/design/model-design.md D10,
    "Compiled steps"): a run of equal steps of a constant stiffness as
    one lax.scan, the step matrix factorized once (a kept factorization:
    each step a callback with the right-hand side only), automatic in
    Analysis.run, Application.run and the derivatives (jacobian, fit),
    eager wherever it does not apply. One FWD point (5916 dofs, 120
    steps), warm: 1.55 -> 0.70 s CPU, 1.85 -> 0.54 s GPU (PARDISO's
    solves); its Jacobian in 4 parameters 7.3 -> 2.95 s; the first run
    in a process ~1 s more (the compilation). Before: ~11 of 13-15 ms
    a step Python and dispatch overhead; now ~5 ms a step, of it one
    residual assembly (the viscoelastic state) ~1.9 ms and the
    backsolve ~1-1.5 ms. Tried and rejected: the eager run under
    jax.vmap (newton's primal as a primitive with a batching rule):
    correct, but every jitted call under vmap leaves JAX's fast dispatch
    (~3 ms each with ~500 leaves): slower than in turn.
    jit(vmap) over the points (done 2026-12-09, branch batched-points;
    docs/design/model-design.md D10, "Batched runs"): `_scan.batch` runs the
    compiled steps of the members of one structure as one jit(vmap)
    (the leaves the same for all not stacked), their kept
    factorizations together (cuDSS uniform batches, PARDISO on worker
    threads); `Application.run_batch(points)`. The setup of a member
    made cheaper first (loads and Dirichlet values of all steps at
    once, isotropic on the host, the first step compiled too: 0.14 ->
    0.03 s a point); one point alone now 0.43 s GPU, 0.60 s CPU. FWD
    per point, warm (first call of a batch size: 3.5 s at B = 4, 13 s
    at 64):

        B        4      16     64
        GPU cuDSS 0.129  0.089  0.080 s  (alone 0.35: 4.4x at 64)
        GPU PARDISO 0.186 0.141 0.127 s  (alone 0.43: 3.4x at 64)
        CPU PARDISO 0.60  0.56  0.59 s   (alone 0.60: none)

    On the CPU the batch adds nothing (the overhead is gone, each
    member's work remains: the workers stay the parallelism). Left on
    the GPU: the setup (~0.03 s a point: build, plan, arguments) and
    PARDISO's solves on the host (cuDSS 0.8's 15 a uniform batch, B =
    64: 5 calls a step, is gone with cuDSS 1.0: one). Later: ties and Lagrange
    constraints, storage laws, steps of different length in one scan
    (a factorization per dt), nonlinear models after the jittable
    newton.
  - Batched Jacobians (done 2026-12-10, branch batched-jacobians;
    docs/design/model-design.md D10): `Application.jacobian_batch(output,
    points, ...)`, `Study.jacobians(batch=B)`: one jvp (directions
    batched) or vjp of the runs of B points, `_scan.batch` running the
    traced members as one jit(vmap); the Result of the whole run from
    the same pass (stored by the Study where it has none). FWD (basin,
    5 parameters), GPU node, cuDSS, warm, per point:

        B           4      16     64
        forward     0.475  0.432  0.411 s  (alone 1.13: 2.75x at 64)
        reverse     1.39   1.02          s  (alone 3.65: 3.6x at 16)
        CPU forward 3.07   3.01          s  (alone 3.10: none)

  - Traced setup by twins (done 2026-12-10, branch traced-setup;
    docs/design/model-design.md D10): the derivatives plan on a twin built at
    the plain values, the run's arguments from the member's own leaves
    by one jit(vmap) of the preparation for the group; reverse mode's
    pullbacks batched (one backward pass for all components); the
    kept factorizations freed after each derivative. FWD, GPU node,
    cuDSS, warm, per point (single jacobian() too):

        B           4      16     64     alone
        forward     0.393  0.311  0.316  0.955 s  (was 0.411 at 64, 1.13)
        reverse     0.741  0.624         1.60  s  (was 1.02 at 16, 3.65)
        CPU forward 2.95   2.82          2.88  s  (alone was 3.10)

    Reverse at B = 64 (done 2026-12-10): did not fit the 32 GB GPU,
    the sparse product kept the gathered x[col] per step (0.6 GB a
    point); `_ell_product` checkpointed, and `_PULLS` 256 -> 1024
    (all 9 pullbacks in one pass): peak 11.4 GiB at B = 64, 0.625 s
    a point (0.765 in 3 chunks at 7.55 GiB). Left: the
    traced build of a member (~0.035 s), once for all under jax.vmap
    where the build vmaps.
  - Study (done 2026-12-09): `run(batch=B)` hands B pending points at
    a time to Application.run_batch, in the process (with workers too
    since 2026-12-12: a batch a task); keys, storage and resume
    unchanged (one npz and index line per point); a failure kept to
    its member. The last chunk of another size compiles again (~5-10
    s).
  - GPU workers (step 1 done 2026-12-12, branch gpu-workers;
    docs/design/application-design.md section 8, step 6): `Study.run(batch=B,
    gpus=4)`, `Study.workers(gpus=[0, 0, 1, 1])`, `jacobians` alike: a
    process per GPU (or several), its GPU alone visible, a share of
    JAX's memory and of the cores; the parent on the CPU. Chosen over
    jax.sharding in one process: the per-point Python work (~50% of a
    batched FWD run) stays serial there. FWD, V100S, cuDSS, warm, B =
    64: 12.4 pt/s in one process, 20.7 with two workers on the one
    GPU, 28.4 with three. A cluster node, 4x H100 (B = 64): 21.4 pt/s
    in one process, 73.6 by 4 workers, 103 by 8, 124 by 12 (before
    the mkl_rt fix, 2026-12-12: 2.09 / 6.77 / 11.3 / 12.4: pypardiso
    searched the venv for mkl_rt, 0.44 s at each build, where the
    linker does not know it, the mkl wheel; now once, solvers
    _mkl_rt_found). Step 2 (done 2026-12-12, branch gpu-fits):
    `fit_batch(..., gpus=)`, problem i to worker i mod k, each fitting
    its share as fit_batch (the same batches run to run). FWD history
    fits (3 parameters, cuDSS), warm, worker start included: V100S, 96
    problems, B = 16: 192 s in one process, 113 s by three workers on
    it; the 4x H100 node, 64 problems, B = 16: 80.9 s in one process, 36.2
    s by 4 workers, 30.0 s by 8. Follow-ups (done 2026-12-12, branch
    gpu-followups): a plain run_batch planned by twins (each member
    its own: no eager Newmark start per member; FWD B = 64 planning
    1.26 -> 0.16 s, the batch 4.8 -> 4.3 s on the V100S); GPU
    workers' cores near their GPU (sysfs local_cpulist); fit workers
    kept between calls (`Application.workers(gpus=)`: 32 FWD fits by
    three workers 50.6 -> 42.0 s a call). The 4x H100 node after them:
    25.3 pt/s in one process (was 21.4), 120.8 by 12 workers; 64 fits
    by 8 workers 36.2 s a call, 17.3 s in a kept pool (a worker start
    ~19 s there: Python, JAX and the cache over network file
    systems). The
    cores of 12 workers (2 each of 32) chosen among all the cores
    given (gpu_core_sets: the near ones of a GPU were left out
    before).
  - Several nodes on one study (later, after the release; decided
    2026-12-12): independent processes (Slurm tasks or arrays, each
    with its node's GPU workers) sharing the study directory on the
    cluster's file system, no coordinator: an index file per process
    (`index/<host>-<pid>.jsonl`, index() reading them all and the old
    index.jsonl; jacobians alike), points claimed before a batch is
    handed out (`claims/<key>` made with O_CREAT|O_EXCL; claimed ones
    skipped: the load balanced, late jobs joining in), a heartbeat
    file per process (a silent owner's claims taken again), the
    points file and study.json under an O_EXCL lock. Fits over nodes:
    stored fits, or the problems split by the Slurm task. Rejected for
    now: a TCP coordinator (network setup, all nodes at once, a single
    point of failure), driving the cluster from a local machine
    (SSH, environments), jax.distributed / MPI. Until then: a study per
    node (other points: e.g. another seed or range), the arrays joined.
  Later, only if the host copies show in a profile: device operands for
  cuDSS (no GPU-CPU-GPU copies) through nvmath's raw cuDSS bindings
  and JAX buffer pointers (`jax.experimental.buffer_callback` under
  jit: GPU buffers and XLA's stream), without CuPy.

## Constraints

`newton(system, u, fixed, constraints=[...])` with ties (`Tie`,
`Periodic`, `Affine`, `Rotation`, eliminated), `Lagrange(g)` multipliers
(with the λ·∇²g tangent term for `Lagrange.integral`) and `Macro`
unknowns (strain, stress or mixed control of an RVE) is in place. A
change of Dirichlet values or of a Macro's controlled gradient is
brought in by a linear first step from the given u (lifting: K du =
-(r + K lift)), so large prescribed steps converge (plastic bars and
cells).

- **Homogenization module:** fempy/homogenization.py (D10 in
  docs/design/model-design.md, done 2026-12-07): `apparent(cells)`, the
  apparent tensor C_app of a cell (a Model with its conditions) under
  any conditions driving a Macro (`Affine`, `Periodic`, `Minimal`,
  `Generalized`, `Lagrange`), a list of cells stacked; differentiable
  in the material parameters. `Generalized` conditions: springs D =
  acoustic(C, n) / ell to the macro field plus the average, between
  affine and minimal kinematic, no periodic mesh needed (SVEs, random
  cells); `self_consistent(cells)`, D of the ensemble's mean tensor
  (Newton, derivatives by the implicit function theorem). Ensembles
  are Applications without steps (+ a Study over the materials).
  Examples: rve_homogenization.py, sve_ensemble.py, sve_size.py.
  Later: jit and second derivatives (newton), a vmap over the cells of
  one mesh.
- **FE² (concurrent multiscale):** an RVE solve at every macro Gauss
  point gives the macro stress σ̄(ε̄) and the consistent tangent
  C = dσ̄/dε̄ (both available now: newton with Periodic / Affine / Macro,
  `return_macro=True`, `jax.jacfwd` through newton). Only for nonlinear,
  history-dependent cells (plasticity, damage); a linear cell gives C
  once (offline), a slowly graded one (FGM) a table C(φ) interpolated
  as a material field (dC/dφ by jacfwd: gradation optimization). RVE
  boundary conditions: any satisfying Hill-Mandel: affine (stiff),
  periodic (default: the fastest convergence with the cell size, a
  periodic mesh), minimal kinematic (soft, no matching mesh); one type
  per batch. Steps:
  - host loop (first): a "tabulated" macro material, σ̄_k + C_k (ε -
    ε̄_k) from given fields per Gauss point (stress and C computed
    before the assembly, not inside the jitted material kernel), and a
    driver keeping an RVE state (u, material state) per macro point,
    committed when the macro step converges; cells with the same
    structure reuse the compiled rule (_Spec); points in parallel
    (processes); cost ~0.1 s per point and macro iteration (2k-dof
    cell): a few hundred points; example: a plastic composite;
  - batched (after jittable newton): RVEs of one structure (same mesh,
    ties, BC type; varying data: ε̄, state, material fields, moved
    coordinates, e.g. a varying volume fraction) vmapped with the device
    CG; chunks (`lax.map(..., batch_size=)`) bound the working memory
    (~3-5 x K per RVE with C: 2D ~2-5 MB, 3D ~200 MB per cell), the
    histories kept on the host and moved per chunk; cells of different
    structure grouped into classes;
  - limits: the stored histories (2D ~0.4 MB per point: fine; 3D 25-80
    MB per point: 100+ GB for thousands of points, then reduced-order /
    data-driven RVE surrogates); softening / localization breaks scale
    separation (periodic BCs also align the bands with the cell); steep
    gradation (gradient length ~ cell size): a resolved model or
    higher-order homogenization instead.
- **Combined macro control:** relations between strain and stress
  components (proportional loading σ̄_yy = α σ̄_xx with unknown
  magnitude, arc-length-like paths) as Lagrange rows on the macro
  unknowns.
- **Bloch / Floquet conditions** u_s = e^{ik·a} R u_m: complex-valued (or
  a coupled real cos/sin pair), for dispersion relations of periodic
  media (band gaps of metamaterials) and nodal-diameter modes of
  cyclic structures. Builds on the tie pairing and T.
- **Ties of some components only** (`comps`), if a use appears; with
  rotations they cannot be split, so diagonal R only.

## Weak forms and kernels

Point-level integrands (`psi(u, gu, x, *p)`, `f(v, gv, u, gu, x, *p)`)
stay the interface; these extend what they can see.

- **Named common terms** (kernel builders returning energies / weak
  forms, used in `system` like any kernel, hiding the lambdas):
  `spring(k, u0=0)` = ½ (u − u0)·K (u − u0) with k a scalar, per
  component or a matrix (also Robin / convection: `spring(h, T_inf)`,
  maybe a `robin` alias); a normal spring ½ k (u·n)² with n passed as a
  parameter (elastic foundation on curved boundaries); follower pressure.
  Nonlinear ones with standard forms too: a spring with a force law
  `spring(k, u0, force=F)` (weak form F(u − u0)·v: hardening, bilinear,
  tension-only), radiation εσ(T⁴ − T∞⁴), penalty contact with a rigid
  plane or circle ½ k max(0, −gap)², temperature-dependent convection
  h(T)(T − T∞). Rule: named when the formula is standard, hand-written
  energies when model-specific. Done as Model boundary terms:
  `Convection`, `Radiation`, `Springs`, `Dashpot` (their coefficients
  may be `of` other fields, x or t).
- **Multi-field unknowns** with different interpolations, e.g. mixed u–p
  formulations (quadratic displacement, linear pressure). Ties and fixed
  dofs then belong to a field (`Tie(..., field="u")`): R and b differ per
  field (Q for vectors, 1 for scalars; ε̄ vs a temperature gradient), and
  the node pairs differ with the interpolation.
- **Interface and jump terms** that see both sides of a face (u⁺, u⁻), for
  cohesive zones, contact-like terms and discontinuous Galerkin.
- **Second derivatives** (∇²u) for plates and strain-gradient models.
- **Axisymmetry** (done: the domain's measure,
  `d.with_measure(axisymmetric=True)`, or `Analysis(...,
  axisymmetric=True)`; the axis x = 0; general kernels get dV = 2πr dA
  from the domain, the hoop strain is theirs). The axis nodes (u_r = 0)
  found from the coordinates, or given (`Model(axis=)`: a group such as
  'left', ids, a Domain; False: none added). The coordinates may be
  traced (a geometry parameter of an axisymmetric solid, e.g. a layer
  thickness by moving the nodes): the axis found from their value
  under `jax.grad`, `jax.jvp`, `jax.jacfwd`; under `jax.jit` /
  `jax.vmap` (no value) it is given.
- **Plane stress (done):** `Mechanics(d, law, plane="stress")`, any
  solid law: at each Gauss point the out-of-plane strains from
  sigma_zz = sigma_yz = sigma_xz = 0 (one exact step for affine laws,
  else a local newton; eigenstrains and the pore stress included), a
  state entry (the warm start, the thickness change as a result), the
  tangent by implicit differentiation
  (quadratic newton, AD to the parameters); the thickness from the
  domain (`Domain.with_measure`). Not yet (errors): Kelvin-Voigt
  dashpots in plane stress (their stress has a zz part), the strain of
  a plane stress body as a coupling input (so no Biot consolidation in
  plane stress: `BiotStorage` reads the volumetric strain, eps_zz in
  it). Not yet (a warning): Collapse's IMPL-EX gap and release in plane
  stress. Not yet (silently): the result 'strain_rate' is in-plane only
  (no eps_zz rate; so in generalized plane strain); a law outside a model (the materials functions, a
  user kernel) has no plane stress (if needed, a `plane=` of those
  functions as their `axisym=`) (D9). On the tier "constant" r(0) is
  kept with K for affine laws (done; 17-21 % per step on CPU), and
  their state has no 'out_of_plane_strain' (done: the result computed
  from u; kept where another physics reads it): per step within 4 % of
  plane strain on CPU.
- **Generalized plane strain (done):** `Mechanics(d, law,
  plane=OutOfPlane(strain=, force=, curvature=(kx, ky), moment=(Mx, My),
  origin=, amplitude=))`, `plane="generalized"` = `OutOfPlane()` (N = 0,
  no bending): eps_zz = e0 + kx (x - x0) + ky (y - y0), each of (e0, N),
  (kx, Mx), (ky, My) given by one side, the others newton's global
  unknowns (`Global`: unknowns of the system in its args with equations
  of their own, blocks by AD, the bordered solve of Macro); the origin
  the geometric centroid by default (`Domain.centroid`); results
  `Analysis.out_of_plane` (strain, curvature, force, moment), carried
  across steps; derivatives with respect to the given values and the
  parameters. The section's response to N and bending: EA, EI, a
  composite's neutral axis, moment-curvature, thermal and residual
  stresses (D9). Not yet (errors): kernels (no law), axisymmetric,
  with plane stress, Kelvin-Voigt dashpots, the strain of the body as a
  coupling input (Biot), a monolithic Coupled block, a varying
  thickness (node values, per element). Later: shear and torsion of a
  section (the warping w(x, y) as a field and a twist rate: the
  Saint-Venant section problem); a beam's section law from it (FE2 of
  1D beam elements); K_uz and K_zu from the element kernels instead of
  AD passes (speed); other Global unknowns (the pressure of an
  enclosed cavity, a rigid reference point).

## Material models

- **Material library (`fempy.materials`, started):** point laws
  stress(eps, state) -> (sigma, new_state) in 3D (plane strain for 2D
  fields), parameters as numbers, arrays or fields (phases, fibre
  orientations, FE2 stiffnesses per Gauss point), one compiled kernel per
  material structure, initial_state / update / stress helpers.
  Done: anisotropic elasticity (`isotropic`, `transversely_isotropic`,
  `orthotropic`, `rotate`, Voigt), small strain plasticity with a
  generic backward-Euler return map (local Newton, consistent tangent by
  implicit differentiation, `custom_root`): `Plastic(C, f, g, H, Hk)`
  of a yield surface f with its strength (`Mises(sy)`, `Hill48(sy,
  ...)` with material axes, `DruckerPrager(c, phi, fit=)`,
  `MohrCoulomb(c, phi)`; their parameters leaves of the law, AD in c
  and phi), a plastic potential g (its shape only: non-associated
  flow, e.g. `DruckerPrager(phi=psi)`), linear isotropic and
  kinematic hardening; pressure-dependent soils: the Drucker-Prager
  apex return, the DP fits to Mohr-Coulomb (plane strain included:
  the Lode angle from g's dilatancy), the smooth `MohrCoulomb`, with
  a Drucker-Prager potential (psi < phi), and the exact one
  (`corners="exact"`: its own closed-form return in principal
  stresses through the `return_map` hook, isotropic C, a Mohr-Coulomb
  potential; `T.sym_function` for coupled isotropic tensor functions,
  its derivative finite at equal eigenvalues); closed-form returns of
  `DruckerPrager` (the cone and its apex) and `Mises` for a C known
  isotropic (the local Newton otherwise); `MohrCoulomb`'s default
  `corners="auto"`: exact where possible (a potential None or
  MohrCoulomb, C not known anisotropic), else smooth; regularizations as
  wrappers over any law with internal variables (the laws give
  `internal`, `stress_at` and `linearity`; no per-law code in the
  wrappers or the core): `Delayed(law, tau)`
  (Duvaut-Lions viscoplasticity, delay damage), `Implex(law)` (IMPL-EX:
  one linear solve a step, robust for non-associated flow and
  softening, where newton fails; lean steps: newton(linear=True) for
  affine systems, detected by Analysis); `Collapse` (a general failure
  stop: eta_W, the elastic share of the deformation change, under any
  control; it also steps IMPL-EX; law free: the reference stiffness by
  AD, the gap and the released stress from stress_at); strength
  reduction by laws of the time (`of("t", ...)`); body forces
  (`Gravity`, `Acceleration`; Material(rho=)). Examples: strip footing
  bearing capacity (verification/footing.py: Prandtl's c N_c, newton or
  IMPL-EX, the weight), slope factor of safety (verification/slope.py,
  Griffiths & Lane: 1.41); docs/design/plasticity-apex-mc.md. Plasticity
  on the effective stress in Biot's consolidation (Coupled u-p):
  triaxial CU and CD tests (axisymmetric, isotropically consolidated;
  the undrained and drained strengths in closed form, staggered and
  monolithic). Initial stresses: `InitialStress` (the eigenstrain
  -C^-1 : sigma0: the yield check on the full stress), the ground at
  rest by fempy.geomechanics (`geostatic`: sigma'_v, K0 sigma'_v, layers;
  `hydrostatic`); tests: a geostatic column under gravity at rest
  (with excess or total pore pressure), CU from the initial stress, the
  initial stress on the yield surface. The load rate and the bearing
  capacity of clay (verification/footing_clay.py: a strip footing settled
  fast to slow, V = v B / c_v from 1e3 to 1e-3, undrained to drained,
  against Tresca with s_u of the clay at rest and the drained run;
  IMPL-EX, Taylor-Hood u-p). Linear
  viscoelasticity (generalized Maxwell / Prony series,
  any branch stiffnesses: `bulk`, `shear`, exact exponential
  integration); `KelvinVoigt(material or C, D)` dashpots (assembled by
  Analysis with the velocity), `Burgers` and `Maxwell` (tensors,
  backward Euler); axisymmetric assembly (`axisym=True`); plane stress
  of any solid law (`Mechanics(plane="stress")`, D9); generalized plane
  strain (`Mechanics(plane=OutOfPlane(...))`, D9). Example:
  elastic-plastic thick cylinder (examples/plasticity.py). Next:
  nonlinear hardening laws (Voce, saturation), a length scale
  (gradient / nonlocal plasticity: mesh objectivity of softening and
  psi < phi), Hardening Soil with small-strain stiffness (IMPL-EX),
  staged construction (element activation, excavation), damage, finite
  strain (hyperelasticity: Neo-Hooke, anisotropic St. Venant-Kirchhoff;
  multiplicative plasticity F = Fe Fp; finite strain viscoelasticity,
  e.g. Reese-Govindjee), creep and relaxation examples of a composite
  cell with its parameter derivatives, cyclic loading (plate with a
  hole). Finite strain, a first step reusing the Solid laws through
  a logarithmic (Hencky) strain given to the small-strain law as its
  eps, F = I + grad u, the weak form P : grad v over the reference body
  (the measure unchanged); a model option (`kinematics="finite"`, next
  to `plane=`, `axisymmetric=`), not a law wrapper. Two forms, to
  choose (or both):
  - Lagrangian, the additive log strain framework (Miehe, Apel,
    Lambrecht 2002): E = 1/2 ln C (C = F^T F), the law's stress T
    mapped back (S = T : 2 dE/dC, by AD; P = F S); the plastic strain
    additive in the log space, so the return mappings of Plastic
    (Mises, Mohr-Coulomb, Drucker-Prager), Damage and the
    regularizations run unchanged, the state as now; anisotropic laws
    a modelling choice (their axes in the log space).
  - Eulerian, multiplicative plasticity by the exponential map (Simo
    1992, Eterovic and Bathe 1990): the elastic left stretch b_e = F
    Cp^-1 F^T (trial: Cp^-1 of the last step), eps_e = 1/2 ln b_e to
    the law, its sigma the Kirchhoff stress tau (P = tau F^-T); the
    small-strain return mapping in the principal axes of b_e, exact
    for isotropic laws (Hencky elasticity, F = Fe Fp, plastic
    incompressibility kept); the state Cp^-1 (6) instead of the
    plastic strain; Cauchy and spatial results natural (sigma = tau
    / J). Without a plastic state (elastic laws): eps = ln V, the
    simplest case.
  Both: large rotations, moderate elastic strains; thermal
  eigenstrains stay additive (ln(1 + alpha dT)). True hyperelasticity
  (Neo-Hooke, large elastic strains) needs an F-based law. Out of
  plane: F_zz = 1 (plane strain), 1 + u_r / r (axisymmetric), solved
  by `_condense` (plane stress), 1 + e0 + kx x + ky y (generalized plane
  strain).
- **Multi-field physics and coupling** (stage 1 done, design:
  docs/design/model-design.md D4): laws by kind (`Solid`: stress(eps, state);
  `Diffusive`: flux(grad, value, state): `Fourier`, `Darcy`, `Fick`; the
  solid-only wrappers check their law); `Material` (the laws of a
  substance per physics and its shared parameters: rho, c, alpha, ...);
  the physics `Mechanics`, `Heat`, `Flow`, `Diffusion` (one field each,
  capacity matrices for BDF); boundary terms `Convection`, `Radiation`,
  `Springs`; `of(sources, f)` for values that depend on other fields,
  their gradients, strains, state entries, position "x" and time "t"
  (in laws, parameters, densities, capacities, loads, boundary terms);
  the effects `ThermalExpansion`, `HygroExpansion` (eigenstrains);
  `Coupled({"T": heat, "u": mech}, effects)` with field names chosen by
  the user, prescribed fields, the solution order from the dependencies
  (one-way: once per step; cycles: staggered iterations) and
  `Analysis(coupled, integrator={...})`. Application: thermal stresses
  in an asphalt pavement over daily cycles, the asphalt law with a WLF
  shift of T (applications/pavement, with a study of its
  sensitivities). Storage laws (a content m(phi, state) with internal
  variables, conserved by BDF): `Freezing`
  (latent heat, ice saturation with hysteresis), `VanGenuchten`
  (Richards equation); newton's `linesearch=`; content terms of other
  fields (`BiotStorage`, `Content`: rates of other fields' quantities
  through the content); `EffectiveStress` with several pressures
  (Bishop, Coussy) and Biot's consolidation by the fixed-stress split
  (Terzaghi); `Damage` (softening, fatigue laws `SemiLog`: Tepfers'
  S-N line as a residual strength, `Power`) and gradient damage (the
  nonlocal strain by Diffusion + `Reaction`; `Coupled(relax="aitken")`);
  `AnisotropicDamage` (a damage tensor along the tensile strains); the
  ice pressure (Clapeyron) in the effective stress: Powers' expulsion
  and cryo-suction. Monolithic coupling
  (`Coupled(scheme="monolithic")`: cycles as one system, coupling
  blocks by AD, equilibrated solves).
  Fields of different interpolations on one mesh: `d.linear()`
  (Taylor-Hood u-p: quad8 / quad4, tria6 / tria3).
  Coussy's poromechanics of freezing (`fempy.freezing`, with the
  `Freezing` heat law, the ice pressure and the water and ice
  constants): `FreezingStorage` (the water
  content of freezing pores: the compressibilities of the pores, the
  liquid and the ice, the thermal expansions of the water, anomalous
  below 4 C and supercooled: `water_density`, of the ice and of the
  pores); the crack strain of the damage laws ("u.crack": the volume
  the damage opens, read by other physics, e.g. as crack porosity).
  Next: wetting / drying hysteresis of retention curves; later: fields
  on part of the domain, element activation, two-way effects
  (thermoelastic heating, dissipation).
- **Initial state of the materials, e.g. a frozen body (noted
  2026-12-17; done 2026-12-20: `Model.initial_state(values)`,
  `Analysis(..., state=)`, `CoupledAnalysis(..., state={"T.ice": ...})`,
  the readers bound to it, monolithic blocks; tests in
  fempy/tests/test_initial_state.py. Found then: without undercooling
  the ice follows T alone, so a body below Tf starts with the ice of
  T0 by default and no first-step warming occurs; the given ice matters
  within the hysteresis band):** an analysis started every law from its
  zero state
  (`Model.initial_state`, taken by `Analysis` and `CoupledAnalysis`),
  and another cannot be given. A body that starts below the melting
  point is therefore liquid at the start, i.e. supercooled: in its
  first step its water freezes and the latent heat warms it (as
  documented in docs/theory/laws/freezing.md). Planned: an initial
  state by name, e.g. `Analysis(coupled, u={"T": T0},
  state={"T.ice": 1.0})` (`state={"ice": ...}` for one model), a
  number or a field per entry, the rest at zero, traced like any
  input so that derivatives with respect to it follow. The content of
  the start, H(T0, S0), then holds the latent heat of the initial ice.
  An ice saturation outside the hysteresis band of T0, S_f(T0 +
  supercool) <= S0 <= S_f(T0), is moved onto it by the first step
  (warn?). The same covers other state entries, e.g. an initial damage
  or plastic strain.
- **Damage and fatigue: to be revisited (parked 2026-11-22).** Done:
  fatigue laws (`Fatigue`, `SemiLog(beta)`: Aas-Jakobsen / Tepfers S =
  1 - beta (1 - R) log10 N read as a linear residual strength, (1 - S) /
  N(S, R) a cycle: load control fails at N (tests: N to 1.2 N), strain
  control later; `Power(c, m)`), driven by the nominal stress ratio S =
  (1 - d) e / kappa0 (<= 1 also past the peak) and R = e_rev / e of the
  current reloading, counted on reloading below the envelope (e <=
  kappa: first loading and new maxima are the softening's). Open: R >=
  0 only (the equivalent-strain driver: a compressive minimum counts as
  R = 0); the damage couples the stiffness and the strength (failure at
  d = 1 - S: little stiffness loss at failure, unlike the cyclic creep
  of tests); the first cycle is not counted. Planned (user,
  2026-12-17): an example of `AnisotropicDamage` in the gallery (no
  example uses a damage law yet), e.g. a specimen in compression that
  cracks parallel to the load, against the scalar `Damage`, with the
  principal planes of D as crack maps; linked from the theory page
  (docs/theory/laws/damage.md, Verification).
- **Cosserat (micropolar) media:** displacements plus independent
  rotations (1 in 2D, 3 in 3D) with curvature and a characteristic
  length. With equal interpolation this is one vector field with extra
  components, which already works. Unequal interpolation needs multi-field
  unknowns. Check: size effect in torsion or bending of thin specimens,
  and the classical limit as the length goes to zero.
- **Micromorphic media:** displacements plus a full micro-deformation
  tensor χ (ndime² extra components), with energy in ∇u − χ and ∇χ.
  Covers the full micromorphic model and its micro-strain and
  strain-gradient limits. The relaxed micromorphic model uses Curl χ and
  needs H(curl) (Nédélec) elements, which come later. Example: band gaps
  of a metamaterial from a dispersion analysis.

## Dynamics

- **Transient problems (started, in `Analysis`):** done: consistent
  mass (the materials' rho, `Material(rho=...)`, per element group;
  axisymmetric 2πr; the former `density=` keyword is removed, as is
  `capacity=` of Heat / Flow / Diffusion), Newmark and
  generalized-α (Chung–Hulbert; forces at the intermediate time as means
  of the step's ends, history materials keep their end state), initial
  acceleration, damping linear in the velocity: Rayleigh αM + βK₀,
  `KelvinVoigt` dashpots (nested ones add; also quasi-static: creep),
  boundary `Dashpot` and Lysmer `absorbing` boundaries (exact at normal
  incidence); Maxwell (`Viscoelastic`, `Maxwell`) and `Burgers` materials
  with the step's dt; results v, a, strain_rate, viscous_stress; body
  forces of the density (the same rho as the mass): `Gravity()` (9.81
  down the last axis, or g), `Acceleration(a)` of the frame
  (pseudo-static seismic, base motion relative to a rigid base,
  centrifugal; a vector, field or `of` of x and t, with an amplitude).
  Not yet: base input through a compliant (absorbing) base (an
  equivalent boundary traction). Example: falling weight deflectometer
  on a layered pavement (examples/fwd.py). Next:
  - validation against a layered dynamic reference: the transform-domain
    solutions of the layered half-space (Burmister's static layered
    elastic solution extended by a Fourier / Laplace transform in time:
    complex moduli E*(w) by the correspondence principle, inertia: wave
    propagation; Kausel-Roesset layer stiffness matrices, thin-layer or
    Thomson-Haskell transfer matrices, spectral elements as in LAMDA,
    tools such as SAPSI, ViscoWave). For a horizontally layered linear
    viscoelastic pavement they must agree with fempy's axisymmetric FWD
    model up to discretization and truncation: a test of fwd.py, the
    absorbing boundaries and a future frequency-domain solver (the same
    complex master-curve moduli: comparable back-calculated
    parameters). Note: the static Burmister programs (BISAR, ELSYM5,
    WESLEA, JULEA, ...) have no inertia and no viscosity; the
    transform-domain ones are fast (ms - s per forward solve) but
    limited to infinite homogeneous layers, linear materials, bonded
    (or spring) interfaces, axisymmetric loads: fempy's place is beyond
    those limits (nonlinear granular layers, edges, joints, cracks,
    debonding, non-uniform contact, 3D);
  - dynamics of coupled problems (u-p: an FWD pulse of ~30 ms on a
    saturated subgrade, undrained to partly drained; Zienkiewicz's u-p
    formulation): (a) staggered (each field its own Analysis: Newmark
    for u with BDF for p is accepted, untested): a test of two-way
    Biot dynamics against a reference (a column under a step load:
    the undrained wave, then consolidation), the step-start snapshot
    that each sweep restores checked to restore Newmark's v and a;
    (b) monolithic (one integrator per block: Newmark refused, "not
    yet"; Monolithic.mass is None, a block quasi-static): a mixed
    block integrator, Newmark for the fields with a mass and BDF (or
    the theta method) for the first-order ones, the content rates of
    the coupling (biot tr(d eps/dt)) from u's Newmark velocity, the
    cross blocks consistent with it;
  - speed: done: Analysis keeps one linear solver over the steps
    (PARDISO and SuperLU: one factorization for a linear problem, a
    matrix equal up to rounding, e.g. dt off by an ulp, solved with the
    kept factorization and refined; PARDISO: one symbolic analysis;
    cg-amg: the hierarchy kept), the end-of-step rates and forces
    compiled; the free part of K built from its blocks with an index map
    kept per pattern (Pattern.reduced), PARDISO's upper triangle and
    symmetry check by index maps kept per structure; with Model:
    (model, state) flattened once per step (only arrays into the
    compiled system, forces and one compiled state update of all
    groups), load vectors kept and combined on the host. FWD 6k dofs,
    ms per step, SuperLU / PARDISO (performance governor; CPU:
    JAX_PLATFORMS=cpu on NUMA node 1, GPU: V100S from node 0):

        before (2026-11-20)  CPU 76.5 / 52.4    GPU 82.3 / 53.1
        solver work          CPU 22.6 / 24.3    GPU 22.0 / 21.0
        with Model           CPU 22.3 / 23.9    GPU 18.9 / 18.6

    Measured (GPU) and not done: a residual-only convergence check for
    linear problems (the tangent skipped at the solution) saves ~0.45
    ms per step at 6k dofs, ~3 ms at 377k (r + K 7.1 ms, r 4.0 ms): not
    worth a second path in newton. Left: Python around newton and the solve
    (a jittable newton);
  - BDF(1, 2) as integrator objects for first-order problems (heat,
    consolidation, creep): done (variable step, second order checked
    on Kelvin-Voigt creep); next: a capacity matrix of conduction
    models in place of the damping. Our own, on newton: scipy's
    solve_ivp (also its BDF) is NumPy only (no jit / grad: a
    TracerArrayConversionError), has no mass / capacity matrix (u' =
    f(t, u)), no constraints and no place for history materials (old
    fempy needed a lumped "jact" and its own BDF subclass); scipy's
    bdf.py is a reference for the variable order and step logic;
    diffrax (JAX) uses dense Jacobians by default;
  - adaptive time integration with results at the requested times
    (important: old fempy's scipy BDF, default up to order 5 with
    automatic steps, did very well on FWD, even with u, v as unknowns -
    twice the dofs). Plan:
    - integrate adaptively, report at given times: `run(times)` (or a
      `solve(t_span, t_eval=...)`) integrates to the end with its own
      steps and returns the fields at 'times' from the integrator's
      interpolant (the BDF polynomial: dense output), like scipy's
      OdeResult (t, y, sol(t), nfev, njev, nlu, status, message): a
      result object with the times, the recorded fields at them, a
      dense-output callable for any t in the span, the counts of steps
      (accepted, rejected), newton iterations, residual / tangent
      evaluations, factorizations, and why it stopped; the steps taken
      kept too (for plots of h(t) and the order);
    - variable-order, variable-step BDF (orders 1-5, as scipy's
      bdf.py: backward differences of the history, predictor, local
      error from predictor - corrector with rtol / atol, step size and
      order selection, the factorization reused while h changes little:
      with the kept-factorization solvers a linear problem refactors
      only when h changes);
    - first order (C du/dt + r(u) = f: heat, creep) and second order
      (M d2u/dt2 + C du/dt + r(u) = f: dynamics) in one integrator: the
      (u, v) form for the error estimate and the history, but v
      eliminated in the solve (v = (alpha0 u + sum alpha_j u_j) / h is
      linear): a system in u alone, the original size, effective matrix
      (alpha0 / h)^2 M + (alpha0 / h) C + K - no doubled dofs;
    - rejected steps restart from the last accepted state (the material
      history committed on acceptance only, as for step cutting); history
      materials take each step's dt (Prony exact, Burgers / Maxwell
      backward Euler: their own first order caps the accuracy at higher
      BDF orders, error control stays correct);
    - caveat: BDF3-5 are not A-stable (a strip near the imaginary axis
      is unstable: weakly damped oscillating modes); FWD's damping
      (Kelvin-Voigt, absorbing boundaries, viscoelastic asphalt) moves
      the eigenvalues off the axis and the order selection drops the
      order on growth; for nearly undamped structures generalized-alpha
      stays the choice; BDF damps physical oscillations more at equal h;
    - check: FWD geophone peaks and delays against a fine-step
      generalized-alpha reference, steps and time for each;
  - adaptive Newmark / generalized-alpha (one-step: h changes freely,
    no history to rescale), the alternative to adaptive BDF with the
    same result object and dense output:
    - local error estimate without extra solves (Zienkiewicz-Xie for
      Newmark: e ~ (beta - 1/6) h^2 (a_n+1 - a_n); variants for
      generalized-alpha in the step-control literature), the next
      step h (tol / |e|)^(1/3) with a safety factor;
    - dense output by cubic Hermite interpolation of u, v at the step
      ends (quintic with a);
    - factorization reuse: the effective matrix depends on h, so h
      changes only when the controller asks for > ~20 % (or in factors
      of 2) and is kept otherwise;
    - check second order with uneven steps numerically (generalized-
      alpha's acceleration lags the true one; its second order is
      proven for constant steps);
    - fixed order 2 (more steps than variable-order BDF where smooth),
      but A-stable with controlled dissipation (rho_inf);
  - frequency-domain solution of linear (viscoelastic) dynamics: the
    load's Fourier transform, (K*(w) - w^2 M + i w C) u = f per
    frequency, the inverse transform; complex moduli E*(w) straight
    from a master curve (no Prony fit, no time-step error); frequencies
    independent (complex PARDISO / JAX solves, vmap); the common route
    for FWD dynamic back-calculation; linear problems only (no
    plasticity, no stress-dependent layers);
  - composite one-step schemes: Bathe (a trapezoidal and a 3-point
    backward Euler sub-step; second order, unconditionally stable,
    strong high-frequency dissipation with little low-frequency
    damping, robust for nonlinear / large deformation dynamics where
    the trapezoidal rule gains energy; the rho_inf-Bathe variant tunes
    the dissipation) and for first-order problems TR-BDF2 (L-stable,
    second order); one-step: easy with history materials and step
    cutting; a robust default candidate;
  - ESDIRK (embedded singly diagonally implicit Runge-Kutta, orders 3-4,
    L-stable): adaptive one-step steps of higher order from the embedded
    error estimate; several solves (stages) per step with one matrix
    structure; the alternative to variable-order BDF where one-step
    behaviour matters (restarts, history materials); common in stiff
    heat transfer;
  - explicit wave propagation beyond central differences: subcycling /
    multi-time-stepping (small elements take smaller steps: graded
    meshes as FWD's, fine under the plate), implicit-explicit
    partitions (implicit where fine, explicit where coarse);
  - energy-momentum conserving schemes (Simo-Tarnow and successors) and
    variational integrators for nonlinear elastodynamics: exact
    discrete energy / momentum, long-term stability; with finite strain;
  - coupled problems: isothermal vs adiabatic operator splits for
    staggered thermo-mechanics (Armero-Simo: the adiabatic split is
    unconditionally stable), multirate integration (slow heat, fast
    mechanics);
  - further out: Rosenbrock (linearly implicit, one Jacobian per step,
    no Newton), exponential integrators (linear parabolic), parallel in
    time (Parareal, MGRIT);
  - priorities among these: the frequency-domain solver (FWD
    back-calculation), Bathe / TR-BDF2 as a robust default, then the
    adaptive ones (variable-order BDF, or ESDIRK), explicit with
    subcycling and energy-momentum schemes when their uses arrive;
  - lumped mass (HRZ: row sums give zero / negative corner masses for
    quad8, tria6, tetr10) with explicit central differences (no solve,
    the time loop one lax.scan, stable for dt < h / c_p); no gain for
    implicit schemes (the effective matrix keeps K's pattern);
  - dynamic back-calculation of layer moduli: done
    (docs/design/fwd-backcalculation.md): applications/fwd (the FWD test as an
    Application, absorbing or fixed boundaries, a stiff layer, a measured
    load, a fitting window), `Application.fit`, a synthetic study
    (applications/fwd/backcalc.py: the full histories recover the
    asphalt, base, subgrade and damping within ~1 std at 1 um noise; the
    basin alone leaves the damping unidentifiable). Next: layer
    thicknesses as parameters (derivatives in the node coordinates: the
    nodes moved, the axis found or given; done in a separate
    four-layer FWD application, not yet in applications/fwd),
    real FWD files (with the measured load history), several drops /
    load levels in one fit, a stress-dependent (nonlinear) granular
    base, Bayesian uncertainty (a Laplace approximation from J, then
    sampling), the transform-domain reference above;
  - stress-dependent (nonlinear) granular layers, Burgers with
    exponential integration, Perzyna viscoplasticity (the viscosity
    in the plastic flow, as Duvaut-Lions `Delayed(Plastic)` does,
    unlike KelvinVoigt(Plastic)),
    wave propagation checks against Lamb's problem.

## Domains and meshes

- **Interface sides:** split interior face groups into `name+` / `name-`
  with a pairing map between the two sides (needed for jump terms).
- **Edges in 3D, each once:** the faces of the boundary,
  `d.boundary.faces`, hold an edge twice, once for each of its two
  faces, so that an integral over a group of curves of gmsh (e.g. a
  line load along an edge) is doubled. A domain of the edges, each
  once, for loads and integrals along them (documented in
  `fempy.mesh` until then).
- **Group expressions** such as `'left & ~top'`.
- **Automatic node groups:** bounding-box sides, nodes fixing rigid-body
  motion.
- **Outer / inner boundary** detection.
- **Thickness and cross-section (done, D9):** the domain's measure,
  `Domain(..., thickness=, area=, axisymmetric=)` and `with_measure`: a
  number or node values (a tapered plate), inherited by subdomains,
  faces and boundaries, taken by every integral (kernels, loads,
  masses, reactions), traced (derivatives with respect to t);
  `Domain.centroid`; a thickness per element (an eField or a dict
  element group -> number: parts of different thickness, sliced by
  the derived domains; a point load at a step an error). Next: 1D
  solids and conduction for `area=` (today user kernels only).
- `fempy.shapes`: a conforming tetrahedral cylinder, a ball O-grid, and
  an option to name the element blocks (e.g. `core`).

## Input and output

- Write groups back to gmsh as physical groups.
- Save and load domains and fields (`.npz`).
- Export to VTU / XDMF for ParaView.

## Solvers and performance

- **Convergence test relative to the force scale (done):** a Model's
  system gives the scale of its residual (sums of the absolute term
  contributions per dof, `Model.scaled_system`); newton converges when
  |r| <= tol |a| (independent of the units and of the step), at round-off
  when all terms vanish, per dof with `local=True` (Analysis too).
  `linesearch=True` (Armijo backtracking; Analysis: on for storage
  laws). Next: one test per field block for monolithic coupling.
- **Fewer tangent assemblies in `newton` (noted 2026-11-22, measured
  2026-11-23):** every iteration evaluates the system (r and K
  together), so K is assembled also where only r is used: at the line
  search and step halving trials and at the converged iteration (no
  solve follows; K only for the round-off test). ~40% of the K's of a
  run go unused (pavement 96 of 249, freeze-thaw 166 of 398), but newton
  only knows after the evaluation. Freeze-thaw's (p, u, e) block (900
  dofs): r + K 11.9 ms, r 5.8 ms, a solve 0.6 ms; per cycle 48 calls,
  183 main evaluations, 68 line-search trials in 16 line searches. (a)
  The residual alone for the trials (as `_residual_of` in analysis.py),
  K only at the accepted point: ~0.22 s of a 5.3 s warm cycle (4%). (b)
  The residual first at the converged iteration: +5.8 ms at every
  unconverged one (135), so only with a convergence predictor, at most
  0.29 s (5%). The pavement: nothing (r + K < 0.6 ms). Left for now:
  the block's element cost (the laws at the Gauss points) dominates.
- **Step growth in `Analysis.advance` after a cut (noted 2026-12-19,
  measured):** a step grows only after an easy one (at most `easy` =
  maxiter // 2 iterations, no cuts), and a cut step's length is kept.
  A model whose steps are never easy then keeps the cut length to the
  end. verification/footing.py, smooth Mohr-Coulomb yield with a
  Drucker-Prager potential (`mcs`), phi = 30 deg, level 1: one cut near
  s = 0.049 drops the step to ~2e-4, every step after it takes 11-21
  iterations (line searches down to 1/256 even at |r| ~ 1e-4: the flow
  non-associated in the deviatoric plane, the rounded edges; the
  associated smooth surface 7-10, the exact pyramid `mc` 15 steps in
  all), so the run takes 141 steps (485 s) and its derivative retraces
  them (454 s); level 2 did not finish in an hour. With `easy=16`: 57
  steps, 371 s + 286 s, the same results (1.0155 q_u, d q / d phi
  within 0.03 % of Prandtl's), each step dearer (larger steps, more
  iterations and cuts). The point tangent is exact (finite differences
  ~1e-11) and the tolerance is not the cause. Options: grow again after
  a few steps without cuts whatever their iterations; an `easy` relative
  to the iterations of the steps before the cut; the length back to the
  pre-cut one once a step passes. To be measured on the plastic and
  damage runs of the tests and examples (more cuts elsewhere?).
- **Linear problems (noted 2026-11-22):** a linear step (e.g. transient
  heat by BDF) now costs two r+K assemblies (the solve, then an
  iteration that only finds |r| converged), a host copy of K and a
  comparison of its values with the factorized ones (PARDISO reuses the
  factorization at a constant dt). Plan: `Model.linear` from its parts,
  set by fempy, not the user: laws declare it (class attribute; Elastic,
  linear Heat / Flow / Diffusion, Kelvin-Voigt, Maxwell within a step:
  yes; Plastic, damage, storage laws: no), per instance where
  coefficients decide (k(T) of the unknown: nonlinear); loads and
  constraints too (Convection, Springs, Dashpot, Dirichlet: yes;
  Radiation: no; Lagrange: if g is); kernels unknown (False unless
  `Model(..., linear=True)`); Coupled combines its fields. It depends
  on the structure only, not on values (traced parameters keep it).
  `newton(..., linear=True)`: one solve, no check iteration; Analysis
  keeps K while dt and the matrices do not change (then a residual
  only, or the right-hand side f - K u - C h, per step). Safety net: the
  first step per model structure still evaluates r after the solve and
  raises (naming the part) or falls back to full Newton if it is not
  converged. User override only: `Analysis(..., linear=False)`.
- **GPU AMG (`solver="cg-amg"`, `CG(precond="amg")`, done, opt-in):**
  smoothed-aggregation setup in two phases (`fempy/_amg.py`): a plan on
  the host (pyamg aggregation, tentative prolongators, the symbolic
  block SpGEMMs with numba) and one compiled function on the device for
  the numerics of all levels (P smoothing, Galerkin products, spectral
  radii); V-cycle in JAX (single precision, Chebyshev smoothing), kept
  between Newton steps, a rebuild reuses the plan (numerics only).
  V100S, 400k dofs: setup 4.5 -> 0.85 s, rebuild 0.07 s; RTX A2000
  (8 GB), 1.06M dofs: 2.8 s with the setup, 1.0 s with the hierarchy
  kept. Memory at 1.06M dofs: host +1.9 GB over the assembly (the plan),
  GPU peak no higher than the assembly's (PARDISO LDL^T: +23 GB host,
  LU: +45 GB, most likely why the laptop swapped in that benchmark). The symbolic
  SpGEMM in parallel (numba prange, rows in chunks of equal work, the
  same result): V100S host (48 threads), 1.06M dofs, 1.15 -> 0.11 s,
  cg-amg solve 2.48 -> 1.43 s (50^3: 0.88 -> 0.52 s). The rest of the
  plan is now NumPy (padding the product maps, index arrays: 0.37 s)
  and _mask_blocks (0.29 s). Next: an AMG preconditioner for the
  adjoint (K^T) solve, a test on nearly incompressible bodies.
  The direct GPU solver beside it: cuDSS (`solver="cudss"`, done); next
  there: symmetry and equilibration cached per structure, `spd=True` by
  default where safe (Cholesky ~20% faster, LDL^T fallback kept).
  Considered, not worth
  it: a mixed-precision CG (float32 SpMV, float64 refinement); the
  float64 SpMV is ~16% of a cg-amg iteration (A2000, 1.06M dofs), so
  at most <10% gain, for ~50% more matrix memory.
- **Several load cases (`solve(K, [r1, ...])`, done):** one
  factorization, one AMG setup or a block CG; also newton's bordered
  systems (multipliers, Macro unknowns). On the GPU the block product is
  capped at ~2x (XLA materializes the gathered vectors X[col]; BCOO
  SpMM is slower). Next: a Pallas block-ELL SpMM kernel (gather in
  registers), possibly 10x+ for many columns.
- **Small contractions (`fempy._jax.einsum`, done):** contractions over
  small labels (product ≤ 9: node blocks, 3x3 tensors) as broadcast
  products instead of `jnp.einsum`, which in float64 on GPUs lowers to
  batched GEMM, 3-9x slower (`benchmarks/einsum_small.py`); opt-in
  `barrier=True` stops XLA from fusing (recomputing) the producer into
  each product. Used in the solver block products, tie maps and the
  point tangent
  (~1.3-1.5x faster). Left on `jnp.einsum`/`@` where measured with no
  gain (`tensor` algebra, other `elements.py` sites). Possible further
  sites, measure first: `assembly.py` residual/tangent products,
  `fields.py`, `constraints.py`.
- **AMG (`solver="amg"`):** reuse the hierarchy between Newton
  iterations, as `CG` does; build the block matrix directly from the
  assembled tangent.
- **Assembly of coupled blocks (measured 2026-11-22):** the 3D
  freeze-thaw model (hexa20, 384 elements; p, u, e monolithic: 9525
  dofs, 100 per element; T separately) spends 52% of a step in the
  assembly of the coupled block (237 ms per call, ~23 us per Gauss
  point: the tangent by AD through the damage law, the ice pressure, the
  water content and the cross blocks), 30% in PARDISO (182 ms, a
  factorization per newton iteration), ~16% elsewhere (state updates,
  recorded fields, the BDF history; not split). Next: check the CPU
  threads XLA uses for the assembly (one core: headroom before a GPU);
  the cost of the tangent (forward-mode Jacobian of the element
  function, 100 JVPs per element: a vectorized jacfwd, per-field blocks,
  or reverse mode where cheaper); then the GPU (assembly ~10x: ~1.9x
  overall at this size, at most ~2.1x while PARDISO stays on the host).
  2D freeze-thaw profiled (2026-11-23, one core: the study's workers):
  a warm cycle 7.2 s, the first run 42 s (compilation); the (p, u, e)
  block (900 dofs) r + K 15.7 ms, 6.2 ms with scalar Damage: the
  AnisotropicDamage law ~60% (its tangent 5x the scalar one; the
  storage 10 ms against 3 ms through the crack porosity); PARDISO and
  newton's host work minor. Ruled out: duplicated law evaluations
  across the block's blocks (XLA shares them: 13 eigh in the program);
  a 3x3 Jacobi eigh in jnp (8x faster than LAPACK alone, 1e-15, also
  degenerate; in the block -9%, the cycle unchanged, compilation 3x:
  rejected). Profile on one core: on several XLA runs independent
  operations in parallel and hides each one's cost. Left: one
  eigendecomposition for the cap of D and (I - D)^(1/4), the crack
  strain path.
- **First-run (compile) time (measured 2026-11-23, one core):** done:
  each program compiles once per analysis (fields from Python numbers
  were weakly typed; the initial content was computed without dt), the
  2D freeze-thaw first run 42 -> 32.5 s (warm 7.2 s); Study uses the
  persistent cache by default, a later process 17.2 s. Of the 25 s
  overhead: XLA 16.8 s (block system 7.9, block storage 4.3), tracing
  8.7 s (block system 5.3, block storage 2.0), lowering 0.9 s. Ruled
  out: XLA_FLAGS --xla_backend_optimization_level=1 or
  --xla_llvm_disable_expensive_passes (compile time unchanged, the run
  5% slower; level 0: the run 2.5x slower). Parked: one trace of the
  law per field and block instead of 2 + the coupled fields (a point
  jacfwd with has_aux over [u, grad u] and the coupled fields' values:
  residual, tangent and cross blocks together; the same for the
  storage's content, its tangent and cross content; materials.system,
  Model._assemble and Monolithic.scaled_system/storage using it, the
  separate residual/tangent/cross_tangent kept). Prototyped for the
  residual and tangent: tracing of the system halves (pavement 0.96 ->
  0.44 s, freeze-thaw 5.7 -> 4.7 s), XLA unchanged (it shares the
  duplicated evaluations already), results identical; with the cross
  blocks est. -3 s on a coupled first run, -0.5 s uncoupled. Worth it
  only if coupled first runs matter.
- **Compiled programs keyed on the domain's content (noted
  2026-12-20):** the connectivity and the groups of a domain
  (`_Topology` in domain.py) are static pytree data hashed by identity,
  so a domain built again from the same mesh gives a new treedef, and
  `_flat_system` (analysis.py, `_FLAT`) compiles `system`, `update` and
  `_abs_product` again. Measured (24 cores of a Xeon Gold 5220R, jax
  0.12.1): 8 x 8 quad8 with von Mises plasticity, 5 steps, the first
  run 1.17 s (XLA 0.54 s, 16 programs); a new analysis of the same
  model 0.03 s, of 8 steps 0.05 s; a new model with another yield
  stress on the same domain compiles nothing; a new domain of the same
  mesh: 3 programs, 0.61 s. A user who rebuilds the domain in a loop
  (or a gallery script run twice in one process) loses the reuse
  without noticing. Plan: hash `_Topology` by content (the bytes of
  conec and of the groups, computed once at construction; equality by
  content too, identity as the fast path), so that equal meshes share
  the compiled programs; check the subsets (`subset` caches by ids per
  topology) and faces/boundary (built lazily on the object). Cheaper
  alternative first: a warning when a second domain of equal content
  is made. Related: compile time independent of the mesh size (below)
  would make the key independent of the content too.
- **Timings of single runs (2026-12-20, not published):** the 12
  gallery examples as fresh scripts (jax 0.12.1, CPU, medians of 3):
  the compilation is a third to three quarters of a run without the
  persistent cache; with the cache the runs are 0.5 to 7 s shorter,
  and the rest is tracing and lowering (4 to 10 x the loading). jax
  0.11.2 -> 0.12.1, sums over the 12: no-cache runs 130.8 -> 121.4 s,
  compilation 73.0 -> 62.8 s (XLA ~ -20%); footing's running 7.1 ->
  8.0 s (rechecked on a quiet machine). A docs page of these numbers
  was dropped: single small runs show only the cost of compilation,
  not the gains of repeated and batched runs. A page on amortization
  (the first run, the next one in the process, the cost per point of
  a batch, a run with its Jacobian) would show them.
- **Iterative solves of coupled blocks:** CG(precond="amg") on the whole
  interleaved u-p-e block converges (BiCGSTAB, the same newton
  iterations) but is ~14x slower than PARDISO at 9.5k dofs (2.5 s
  against 0.18 s per solve). For large 3D coupled problems: block
  preconditioners (the fixed-stress preconditioner of Biot: block
  triangular with AMG on the u block, a separate one on the p block,
  GMRES / BiCGSTAB outside), the near-nullspace per field (rigid modes
  for u only); on the device, so the whole step stays on the GPU.
- **Multi-device assembly** (`shard_map`).
- **Lower memory in the tangent:** loop over Gauss points in the
  contraction.
- **Compile time** independent of the mesh size (topology as traced data).

## Post-processing

- Mandel notation for stored fourth-order tensors.
- Superconvergent patch recovery (SPR) of stresses.
