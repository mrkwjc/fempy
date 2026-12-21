# FWD back-calculation: design and plan

Status: planned 2026-11-23; steps 1-6 done (2026-11-23).

## 1. What it is

Back-calculation of the layer parameters of a pavement from a falling
weight deflectometer (FWD) test: the parameters of the axisymmetric
dynamic model (examples/fwd.py: a layered cylinder, a half-sine load on
a plate, Lysmer absorbing boundaries, generalized-alpha) fitted so that
its geophone deflection histories match the measured ones, by least
squares with the Jacobian from forward-mode AD through the run.

What fempy adds to the static back-calculation programs (Burmister-type
layered elastic solutions fitted to the peak basin) and to the
transform-domain dynamic ones: the full time histories (inertia,
viscoelastic asphalt, damping), exact derivatives instead of finite
differences, and later the cases those methods cannot handle
(nonlinear granular layers, edges, joints, debonding, 3D).

## 2. Measured before planning (2026-11-23)

examples/fwd.py (quad8, 120 steps of 0.5 ms, 9 geophones), CPU, NUMA
node 1:

- a run: 3.3 s warm (12.2 s first);
- `jax.jvp` of all histories with respect to E_subgrade: 14.8 s warm
  (4.5 runs), equal to central finite differences to 6e-7;
- `fempy.absorbing` computes its dashpots with `np.sqrt`: not
  differentiable in the subgrade modulus (TracerArrayConversionError).

With 4-5 free parameters a Jacobian by separate jvps costs ~70 s, a fit
of 10-20 Gauss-Newton iterations 15-25 min: the derivative's cost is a
step of its own (step 3).

Boundaries (2026-11-23): the example's 6 m cylinder with absorbing
(Lysmer) boundaries and with fixed ones (the bottom, u_r = 0 on the
outer side), against fixed boundaries of a 24 m domain (no reflection
back within 120 ms; 12k dofs); 240 steps (120 ms); the largest error
over the 9 geophones, the signal at the centre:

    window            signal      absorbing 6 m    fixed 6 m
    0-30 ms (peaks)   398 um      0.05 um          0.1 um
    30-60 ms (tail)   178 um      <= 1.2 um        24-29 um
    60-120 ms         17 um       8-11 um          50-79 um

The fixed boundaries change nothing until the P wave reflected at the
bottom returns: 38.5 ms (v_p ~ 300 m/s in the subgrade, 2 x 6 m; the
S and Rayleigh waves from the outer side ~85 ms); before it ~0.1 um
(the implicit integration's spread). So the peaks (the basin) are the
same to 0.2 %, but the unloading tail, which carries the damping and
the asphalt's viscoelastic recovery, is off by ~25 um: >10x the noise
of a geophone (1-2 um), absorbed by a fit into the parameters.
Lysmer dashpots are exact at normal incidence only and give no static
support: neither is reliable past ~60 ms (a larger domain). Fits of the
histories: absorbing boundaries (no extra cost: the model has a damping
matrix anyway; differentiable since step 1), or fixed ones at depth
>= v_p x window / 2 (~10 m for 60 ms), or a window ending before the
reflection (~35 ms: no tail). A real stiff layer (bedrock, a water
table) at a known depth is the case for a fixed bottom.

## 3. Decisions

- Free parameters: the asphalt (a scale of its Prony series), E_base,
  E_subgrade (log scale), the damping ratio zeta; layer thicknesses,
  Poisson ratios and densities fixed (thicknesses as parameters need
  derivatives with respect to node coordinates: later).
- Data: full deflection histories; the basin-only fit (classic static
  back-calculation) as a comparison.
- Synthetic data first (known parameters plus noise); real FWD files
  later.
- Where: the fit is generic model calibration, `fempy.application`
  (`Application.fit`); the FWD application and the back-calculation
  study in `applications/fwd`.

## 4. Steps (each a commit, approved one by one)

1. Differentiable boundaries: `absorbing` (and `Dashpot`
   coefficients) with JAX operations; other NumPy shortcuts of the
   dynamic path checked (dampers, Rayleigh damping). Test: `jax.jvp` of
   an axisymmetric dynamic run with absorbing boundaries in the modulus
   (material and boundary) = finite differences.
   Done: `absorbing` by `** 0.5` (numbers stay numbers); the Rayleigh
   coefficients are model data (`Model.rayleigh_coefs`; the structure
   keeps which terms there are: another value does not recompile, a
   traced one is a term). Test: jvp in E (material and Lysmer
   boundaries) and in alpha, beta of a generalized-alpha run = central
   differences. On examples/fwd.py (40 steps): the derivatives in
   E_subgrade (with the boundaries), the asphalt's Prony scale and zeta
   agree with central differences to 3e-7; the example's table
   unchanged.
2. The FWD application (`applications/fwd/model.py`, `class
   FWD(Application)`): options: layer thicknesses, plate radius,
   geophone offsets, mesh fineness, dt and duration, the load history
   (half-sine or a measured table), the boundaries (`boundary=
   "absorbing"` (default) or `"fixed"`; optionally the depth to a stiff
   layer: fixed there), the fitting window (separate from the run's
   duration); parameters: the asphalt Prony scale
   (E_inf optional), E_base, E_subgrade (log), zeta, nu and densities
   fixed by default; outputs: the geophone deflections per step, the
   basin (peaks) and the peak times per run. Tests: the example's
   numbers, the Jacobian against finite differences on a coarse mesh.
   Done: applications/fwd (model.py: `FWD`; `python -m
   applications.fwd`: the table, --plot). 11 parameters: stiffness (the
   Prony moduli times it), E_inf, E_base, E_subgrade, zeta (log scales),
   nu_* and rho_* of the three layers (fixed unless freed); outputs:
   `deflection` per step (um at the geophones, down positive), `basin`
   (the peaks: smooth, its derivative that of the peak step),
   `peak_time` (not smooth); options as above (`refine` scales the
   element counts: 1 = the example's mesh; `load=(t, F)` a measured force
   history; `window` gives `app.in_window`, the steps of the fit). The
   defaults reproduce examples/fwd.py exactly (943 elements, the basin
   and the delays). Tests (applications/fwd/tests): check() of the
   parameters; the example's basin; the Jacobian of all histories (20
   ms, refine 0.5) in stiffness, E_subgrade, zeta, rho_subgrade (the
   last two also through the absorbing boundaries) = central
   differences; fixed boundaries equal to absorbing ones to 0.3 um up to
   30 ms, > 5 um after 45 ms (a stiff layer at 3 m: from ~20 ms); a
   sampled force history = the half-sine.
3. A cheaper derivative: profile the jvp (4.5 runs now; a linear step
   should cost one more solve with the kept factorization); then all
   parameter tangents in one run (the same step matrix: one
   factorization, n right-hand sides, `solve(K, [r1, ...])`). Target:
   the Jacobian of 4-5 parameters in ~1-2 run costs. The `Model.linear`
   fast path (ROADMAP) may belong here: the FWD model is linear in u.
   Done: (a) newton's derivative rule made a zeros array for the
   tangent of every leaf of the model without one (~530 per step, one
   eager JAX operation each): 4.7 s of a 9.5 s profiled jvp; now only
   the nonzero tangents go into the compiled rule (their positions a
   static mask), the zeros made inside it. (b) Under jax.vmap the
   rule's primal newton (concrete values) went through the batching
   rule's Python path at every compiled call (2.5 s against 0.9 s); now
   evaluated in JAX's eval context (jax._src.core.eval_context; none if
   that private function changes). (c) `Application.jacobian`, forward
   mode: all directions in one run (jax.vmap of jax.jvp) instead of a
   jvp per parameter. The rule's solve already reused the run's
   factorization (Pardiso._near). examples/fwd.py mesh, 120 steps, CPU:
   a run 3.28 s; the Jacobian of the histories: 1 parameter 8.6 s (was
   14.8), 4 parameters 10.0 s (was ~59), 5 parameters 10.1 s: ~3 run
   costs, mostly fixed (each further parameter ~0.4 s); a fit of 10-20
   Gauss-Newton iterations 2-4 min. Where the rest goes (40 steps, 4
   parameters, 3.5 s against a run of 1.2 s): the primal newton 0.9 s,
   the compiled rule 1.15 s (its 4-column solve by refinement with the
   kept factorization 0.54 s), Python around it 0.5 s, the
   integrator's other compiled calls under the transformations 0.8 s
   (JAX's Python dispatch path walks every leaf of the model: ~4 ms a
   call). Not done (small): a direct solve when the factorized matrix
   is exactly K (~0.25 s of 3.5); fewer leaves into the compiled calls
   under AD; the `Model.linear` path (one evaluation per step).
   Later (a patch, picked from jacobian_speedup): the tangent solves'
   shared PARDISO kept the factorization of the previous parameters (the
   primal newton has its own solver); at a nearby point (a late fit
   iteration) refinement with it converged in ~10 steps at every time
   step and never factorized again. `Pardiso._near` / `SuperLU._near` now
   refine at most 3 steps, then factorize: the Jacobian at a point
   2-5 % off the previous one 19.0 -> 10.1 s (as at a far one).
4. `Application.fit(output, data, free, sigma=..., x0=..., ...)`:
   `scipy.optimize.least_squares` (trust region, bounds: the unit cube
   of the parameters, log scale where declared), the Jacobian by
   forward AD; returns the parameters, residuals, cost, and for
   identifiability the Jacobian, the covariance sigma^2 (J^T J)^-1, the
   correlations and the singular values. Tested on a cheap application
   with known parameters.
   Done: `Application.fit(output, data, free, sigma, x0, at, params,
   mode, **least_squares options)` -> `Fit` (params, x, z, at_bound,
   success, message, evaluations, cost, m, dof, chi2_dof, value,
   residuals, J, cov, std, corr, sv, wall; `summary()`). Each point
   evaluated once (the value and the Jacobian of one batched run; a few
   kept for least_squares' separate fun and jac calls); NaN data left
   out; `at` (also in jacobian) takes an index array or a boolean mask of
   the steps: `at=app.in_window` runs up to the window's end only. Tests
   (test_application, the heat rod): noise-free k0, k1 (log) recovered
   from a start off by x2 to 1e-7; J = the jacobian / sigma, cov =
   (J^T J)^-1; NaN data = the steps left out; an output per run; errors.
   On FWD (refine 0.5, 25 ms window of a 30 ms run, 450 data, 1 um
   noise; stiffness, E_base, E_subgrade from the defaults): recovered
   within ~1 std (0.6, 0.6, 0.2 %), chi2/dof 0.85, 7 evaluations, 39 s
   with compilation; the asphalt-base correlation -0.90.
5. The synthetic back-calculation study
   (`applications/fwd/backcalc.py`): data from known parameters plus
   noise (1-2 um), starts off by x0.5 - x2; recovery, iterations, time;
   identifiability: histories against the basin only, the
   asphalt-base and damping-modulus trade-offs.
   Done: `python -m applications.fwd.backcalc` (`synthetic`, `starts`,
   `study`, `report`; --quick, --noise, --starts, --free,
   --data-refine: the data from a finer mesh, --no-basin). True:
   stiffness 1.3, E_base 250 MPa, E_subgrade 100 MPa, zeta 0.04 (the
   defaults 1, 300, 80, 0.05); 1 um noise; the example's mesh, 120
   steps, the 60 ms window (1080 data; the basin: 9). Three starts
   (x0.52 - x1.87): every fit from each start ends at the same point.

       fitted / true - 1 [%] (std [%])
                    stiffness     E_base        E_subgrade    zeta
       histories    -0.28 (0.44)  -0.06 (0.33)  0.05 (0.09)   1.6 (1.2)
       basin only   -2.6  (3.8)    2.6  (2.9)   -0.04 (2.3)  -20 (115)

   Histories: chi2/dof 0.97, 7-8 evaluations, 115-135 s a fit (~15 s
   an evaluation with its Jacobian; the first with compilation; with
   `near`'s 3-step limit (step 3) 99 s, ~10 s an evaluation after the
   first, the basin 188 -> 137 s); the errors within 1.3 std. Basin only: chi2/dof 0.55, 8-19 evaluations:
   zeta not identifiable (std 115 %: the peaks hardly depend on it),
   the moduli to ~3-4 % (8-10x the histories' std). Correlations: the
   asphalt-base trade-off -0.76 (histories) / -0.89 (basin);
   damping-subgrade 0.39 / -0.95. Singular values of J in relative
   changes: condition 30 (histories) against 450 (basin; the smallest
   0.87 against 80). On the coarse mesh (--quick, 30 ms) the basin fit
   drove zeta to its bound. Model error (--data-refine 1.5: the data
   from 1904 elements, the fit on 943): chi2/dof 0.98, the biases
   within ~2 std (E_subgrade 0.11 %, zeta 2.4 %): the example's mesh is
   fine at 1 um noise. Test: the asphalt and the subgrade on a coarse
   mesh, 20 ms (within 4 std, ~30 s).
6. Docs and ROADMAP: the done notes; later items: layer thicknesses
   (coordinate derivatives), real FWD file import (with the measured
   load history), several drops / load levels in one fit, a nonlinear
   granular base, Bayesian uncertainty (a Laplace approximation from J).
   Done: ROADMAP: the derivative path's speed-ups and what is left
   (Solvers: differentiable solutions), `Application.fit` and the fwd
   application (Application class; open: a non-converging trial point,
   several data sets in one fit), the dynamic back-calculation done
   with the later items above (Dynamics).
