# Pressure-dependent plasticity: the Drucker-Prager apex and Mohr-Coulomb

Status: planned 2026-11-23; steps 1-5 done (2026-11-24; step 5 with
open items); steps 4-6 revised (the smooth Mohr-Coulomb first); step
5a (Duvaut-Lions viscoplastic regularization) done 2026-11-25; step
5b (measurements: relaxation per load step; the apex for psi = 0;
IMPL-EX and a general collapse test) done 2026-11-26; step 5c
(IMPL-EX and the collapse stop in the library) done 2026-11-27; step
5d (the regularizations as wrappers over any law) done 2026-11-28:
step 5 done; step 6 (the exact Mohr-Coulomb return) done 2026-11-29.

## 1. What it is

fempy's `Plastic` is a generic small-strain elastoplastic law: any
elastic C (anisotropic too), an equivalent stress `criterion` (`Mises`,
`Hill48`, `DruckerPrager`), a plastic `potential` (non-associated flow),
linear isotropic and kinematic hardening; backward-Euler return mapping
by a local Newton iteration on (plastic strain, delta lambda), the
consistent tangent by implicit differentiation (`jax.lax.custom_root`).
It assumes a smooth yield surface. Pressure-dependent criteria are not
smooth: the Drucker-Prager cone has an apex, Mohr-Coulomb a hexagonal
pyramid (edges and an apex). This plan: an exact return to the apex of
Drucker-Prager, Mohr-Coulomb with its edges and apex, the fits between
the two, and a structural check against a closed-form limit load.

## 2. Measured before planning (2026-11-23)

`Plastic(isotropic(200e3, 0.3), sy=250, criterion=DruckerPrager(0.3))`,
f = sqrt(3 J2) + alpha tr(sigma) - sy, associated, no hardening; the
apex at p = sy / (3 alpha) = 277.8:

    strain                          p       q      f (should be 0)
    hydrostatic, 2x the apex        453     158    +315
    the same and a little shear     454     159    +317
    triaxial tension                975     628    +1260

Beyond the apex the cone has no return point and its normal is not
defined there: the local Newton does not converge, and `_newton_solve`
returns its last iterate after 50 iterations without a flag. The stress
is outside the yield surface, the tangent finite, no error: a structural
run goes on with wrong stresses. The same holds for any criterion whose
local Newton fails. ("Smoothed at the apex" in DruckerPrager's docstring
is only the 1e-30 under the square root.)

The global newton already halves its step on a non-finite residual (up
to 10 times), then raises; the Analysis cuts the load step.

## 3. Decisions

- Drucker-Prager stays in the generic `Plastic` (any C, kinematic
  hardening, a potential): an exact apex branch is added to the return.
- Mohr-Coulomb (revised 2026-11-24): `mohr_coulomb(C, c, phi, psi,
  H, Hk, corners="smooth", theta_t)`. "smooth" (default): a criterion
  of the generic `Plastic`, the Lode-dependent Drucker-Prager cone of
  step 3 with theta0 = theta (exactly MC) for |theta| <= theta_t,
  rounded beyond (Abbo-Sloan: a function of sin(3 theta), zero slope at
  the corners); the same apex for every theta0 (p = c cot(phi)), so
  step 2's exact apex return. "exact": its own law, the return in
  principal stresses (de Souza Neto, Peric & Owen, Computational
  Methods for Plasticity, ch. 8), isotropic C only (the eigenvectors of
  the stress are those of the trial stress only for isotropic
  elasticity and criterion), no kinematic hardening.
- The consistent tangents by AD of the selected branch (implicit
  differentiation of the local solve, or AD through a closed form).
- Notation: f = sqrt(3 J2) + alpha tr(sigma) - (sy + H kappa) for
  Drucker-Prager (as now); Mohr-Coulomb with cohesion c, friction angle
  phi, dilatancy angle psi, principal stresses s1 >= s2 >= s3:
  f = (s1 - s3) + (s1 + s3) sin(phi) - 2 c cos(phi). Angles in radians.

## 4. Steps (each a commit, approved one by one)

1. Local non-convergence visible: `_newton_solve` reports whether it
   converged; `Plastic.stress` returns NaN where the return did not (the
   global newton halves the step, then the load step is cut: a failure,
   not wrong stresses). Test: a return that cannot converge gives NaN;
   a plate run with a too large load step is cut and recovers.
   Done: `_newton_solve` returns (x, converged), custom_root with
   has_aux; the stress and the state NaN where a plastic point did not
   converge (its derivatives zero there, finite). The tests use a
   test-only criterion q^20 / sy^19 (the Mises surface, a local Newton
   that fails from far trials): newton's halvings do not help (the
   trial is from the step's start), the Analysis cuts the step, the
   result = 32 steps' within 1e-6. An exactly hydrostatic trial
   beyond the apex converges to it already (zero deviator, the flow
   volumetric); a little shear (round-off too) makes it fail.

2. The Drucker-Prager apex return in `Plastic`:
   - the cone return first; valid if it converges and the shifted
     deviatoric stress keeps its direction (isotropic C: q_trial -
     3 G dlambda >= 0);
   - else the apex: sigma - beta = p_a I, p_a = (sy + H kappa) /
     (3 alpha); the plastic strain from the compliance, eps_p = eps -
     S : sigma (with kinematic hardening beta depends on it: solved
     with the rest); dlambda = tr(d eps_p) / (3 alpha_g) (alpha_g: the
     potential's; the flow in the normal cone of the apex: valid if the
     deviatoric part of d eps_p is within it); kappa = kappa0 +
     dlambda;
   - the criterion and the potential tell the return their cone form
     (alpha, alpha_g); no apex return for a potential without
     dilatancy (alpha_g = 0): no admissible stress, NaN and a message
     in the docs;
   - the consistent tangent of each branch by implicit
     differentiation (perfect plasticity at the apex: zero).
   Tests: hydrostatic and near-hydrostatic tension beyond the apex
   return to it (q = 0, f = 0); the tangent = finite differences in
   both branches and across their boundary; hardening, kinematic
   hardening, non-associated flow (alpha_g < alpha); the table of
   section 2 fixed; the existing Drucker-Prager tests unchanged.
   Done: `Plastic._apex`, for a DruckerPrager criterion and potential:
   linear in d eps_p (linear hardening), one 9 x 9 solve (the
   symmetric part's equations + its skew part zero), AD through it;
   selected where valid (alpha, alpha_g > 0, dlambda >= 0, the
   deviatoric equivalent of d eps_p <= dlambda: the potential's normal
   cone at its apex; for isotropic C exactly the trial's apex region),
   else the cone. Section 2's cases: f = 0 (1e-13), q = 0; the switch
   of a hydrostatic strain + shear t at t* = G / (6 sqrt(3) K alpha^2)
   (associated, perfect), the stress continuous, the tangents = finite
   differences on both sides (zero at the apex, perfect). Two fixes on
   the way: an exactly hydrostatic trial lets the cone's Newton
   converge to s = 0 (the 1e-30 smoothing), where its Jacobian is
   singular: the last step was NaN while the flag said converged (now:
   the last finite iterate kept), and the implicit derivative of the
   unselected cone was NaN (0 * NaN in reverse mode; now: a singular
   Jacobian replaced by the identity in `_tangent_solve`: zero for the
   zero cotangents). Only a DruckerPrager criterion with a
   DruckerPrager potential gets the apex (a Mises potential: NaN).

3. Fits to Mohr-Coulomb, after M. Wojciechowski, A note on the
   differences between Drucker-Prager and Mohr-Coulomb shear strength
   criteria, Studia Geotechnica et Mechanica 40(3), 163-169, 2018
   (doi 10.2478/sgem-2018-0016). The cone through the MC pyramid at a
   Lode angle theta0 (the paper's: -30 deg triaxial extension, +30 deg
   triaxial compression), here with tension positive
   (f = sqrt(3 J2) + alpha tr(sigma) - sy):
       alpha = sin(phi) / (sqrt(3) cos(theta0) - sin(phi) sin(theta0))
       sy = 3 c cos(phi) / (sqrt(3) cos(theta0) - sin(phi) sin(theta0))
   (the paper's alpha_p, k: alpha = -sqrt(3) alpha_p, sy = -sqrt(3) k);
   the potential's alpha_g the same with psi. At any other Lode angle
   theta the DP strength is A times MC's (the paper's eq. 23,
   0.6 <= A <= 3). Named fits:
       "compression"  theta0 = 30 deg (outer: the compression corners,
                      A >= 1; alpha = 2 sin(phi) / (3 - sin(phi)))
       "extension"    theta0 = -30 deg (the extension corners; not
                      inside MC: A up to 1.15)
       "inscribed"    theta0 = -arctan(sin(phi) / sqrt(3)) (A <= 1)
       "average"      theta0 = 4.22 deg (A = 1 on average over theta
                      and phi in [0, 90] deg: the paper's general one)
       "plane_strain" theta0 = -arctan(sin(psi) / sqrt(3)) (below)
   or theta0 itself (radians: other averages of the paper, e.g. 15.5
   deg for sands in compression, 7.92 deg for phi <= 45 deg).
   Plane strain: in steady plastic flow the out-of-plane flow vanishes,
   n_zz = 0, which puts the stress at the Lode angle sin(theta) =
   -alpha_g; the fit at theta0 = -arctan(sin(psi) / sqrt(3)) (for both
   phi and psi) makes the in-plane strength and the in-plane
   dilatancy (sin(psi)) those of MC: equal limit loads. psi = phi:
   the classical alpha = sqrt(3) tan(phi) / sqrt(9 + 12 tan(phi)^2)
   (= the inscribed cone); psi = 0: theta0 = 0 (the paper's
   plane-strain equivalence with nu = 0.5 in the plastic zone).
   API: `drucker_prager(C, c, phi, psi=None, fit="plane_strain",
   H=0, Hk=0)` -> Plastic (angles in radians; psi default phi; fit a
   name or theta0; H the hardening of c, scaled as sy; differentiable
   in c, phi, psi), and `DruckerPrager.mohr_coulomb(phi, theta0)` ->
   (criterion, sy / c).
   Tests: theta0 = +-30 deg give MC's uniaxial compression and tension
   yield stresses; on the DP surface q = A q_MC (eq. 23) for several
   theta0, theta, phi; Table 1 (A ranges) and the averages (A = 1 at
   4.22 deg, the minimum 0.909 at -19.35 deg) reproduced; plane
   strain: a point driven to steady flow (eps_zz = 0) ends on MC in
   its plane with the dilatancy sin(psi), for psi = phi, 0, between;
   phi -> 0 limits (Tresca); derivatives in c, phi, psi = finite
   differences.
   Done: `DruckerPrager.mohr_coulomb`, `drucker_prager` (fit default
   "plane_strain"). The plane-strain match checked before coding for
   (phi, psi) = (30, 30), (30, 0), (35, 10) deg (on MC, n_zz = 0, the
   dilatancy sin(psi)); in the test a point driven along MC's
   plane-strain flow (psi = 30, 0, 12 deg) converges geometrically to
   MC's in-plane surface (f -> 1e-15 c; per step ~75 x for psi = phi,
   ~5 x for psi = 0). Table 1's A ranges and the 4.22 deg average
   reproduced from the material's criterion (and before coding: the
   -19.35, 15.5, 7.93 deg optima of the paper).

4. Smooth Mohr-Coulomb: a `MohrCoulomb(phi, theta_t)` criterion (the
   cone of step 3 with theta0 following the stress's Lode angle,
   rounded beyond theta_t as a polynomial in sin(3 theta) =
   (3 sqrt(3) / 2) J3 / J2^(3/2): smooth except on the hydrostatic
   axis, no arcsin, AD finite at the corners), `mohr_coulomb(...)`
   returning Plastic; the apex return of step 2 for MohrCoulomb
   criteria and potentials (the apex check against the potential's
   deviatoric section: its dual norm instead of the circle's).
   Tests: exactly MC for |theta| <= theta_t (principal-stress f = 0),
   the corners within the rounding's bound; uniaxial tension and
   compression; the apex; tangents = finite differences including at
   the corners (triaxial states); non-associated (psi < phi).
   Done: `Cone` (phi = g(dev) + a tr, 'pressure' a, 'dual' of g),
   DruckerPrager a Cone; `MohrCoulomb(phi, theta_t=25 deg)` in units
   of c (Plastic's sy = c; phi = 0: Tresca); `mohr_coulomb(C, c, phi,
   psi, H, Hk, corners="smooth", theta_t)` ("exact":
   NotImplementedError until step 6). The apex return for any cone
   criterion and potential (MC + MC, MC + DP, ...), the check by the
   potential's dual norm (MC: the maximum over the Lode angle, sampled
   twice and a parabola). Measured: exactly MC within theta_t (1e-15);
   the strength at the edges below MC's, at fixed mean stress (phi =
   30 deg: theta_t 25 deg -3.3 % TXC, -0.8 % TXE; 29 deg -0.7 %,
   -0.2 %), uniaxial (the mean stress moves) -5.3 % in compression,
   -0.6 % in tension; convex for theta_t = 25 deg up to phi = 89 deg
   (20 deg: not near 89). Fixes on the way: no clip of sin(3 theta)
   (a clip at its bound halves the derivatives: the tangent wrong at
   exactly triaxial states); the local Newton cycled near the apex
   (pure shear just past the apex switch): a line search (the step of
   the smallest residual among 1 ... 1/32; the existing plasticity
   tests 10-20 % slower); `Plastic` scales its yield residual by the
   trial stress when sy = 0 (cohesionless). Pure shear past the apex
   returns near the compression edge (sin(3 theta) ~ 0.99), as the
   exact pyramid does near its apex.

5. A structural check and example: a strip footing (plane strain, a
   rigid smooth footing by prescribed displacement, weightless soil)
   against Prandtl's bearing capacity q_u = c N_c,
   N_c = (N_q - 1) cot(phi), N_q = exp(pi tan(phi)) tan(45 + phi/2)^2
   (phi = 0: 2 + pi), for Drucker-Prager with the plane-strain fit and
   the smooth Mohr-Coulomb; `verification/footing.py` and a coarse test (the
   limit load within a few % of q_u). The mesh refinement and the step
   cuts at the limit load reported.
   In progress (2026-11-24): the local return near the apex is not
   robust. Random plane-strain strains (4000, scales 1e-3, 1e-2, 1e-1;
   c = 1, E = 1000, phi = 20 and 35 deg), failed returns:
       DP + DP potential        isotropic C: 0      orthotropic: 0/3-18/4-26
       MC + DP potential        isotropic C: 0      orthotropic: 0/9-16/15-24
       MC + MC potential        isotropic C: 1-9/31-48/6-16   orthotropic: 0/19-33/17-33
   Robust exactly when the return is radial in the deviatoric plane
   (isotropic C and a circular potential: a scalar problem); otherwise,
   near the apex (the section shrinking to zero) the local Newton fails
   for large increments, the line search cycling. Tried, not enough:
   equal local substepping (no step is small against the apex's zero
   radius), a hyperbolic apex alone (no apex branch: worse, the cap's
   curvature 1/r from far trials), a warm start off the apex (48 -> 19),
   a tolerance fallback to the apex (its validity ratio up to ~2 at the
   failures: a real error). In the rigid footing all failures are in the
   element beside the footing edge (tension, p_trial 6-12 against the
   apex 2.75); the pressure-loaded footing runs to 0.7 c N_c without
   failures, then cuts. With isotropic C both DP (plane-strain fit) and
   MC yield + DP potential run the rigid footing to the limit (phi = 20
   deg, 270 quad8, tol 1e-6, 30 steps, no cuts): 1.0452 and 1.0454 c N_c
   (the coarse mesh), the Prandtl mechanism (the side wedge ~1.8 x the
   footing's velocity), ~100 s each: too slow, to profile. Open: a robust
   local solver for anisotropic C (the closest-point return as a convex
   minimization; explicit viscoplastic stepping as the fallback).
   Profiled: ~85 s were the local Newton at elastic and apex points
   (no cone solution: 50 iterations with line search, and vmapped every
   point waits for the slowest): fixed (a trivial residual there), the
   run 15 s. Left: compilation ~3.4 s, then ~0.38 s a step (~6 global
   iterations x 34 ms for residual and tangent, 20 ms the state update,
   ~0.13 s Python); the local return ~9 us a point (elastic 0.4 us),
   not its iterations (<= 3) but the generic 10-unknown Newton (AD
   Jacobians, the apex solve, the line search 15 %). Target ~5 s: adaptive
   steps (30 -> ~10), a closed-form radial return for DP/Mises with
   isotropic C, 6 symmetric unknowns, compilation_cache in the example.
   Smooth (u_y prescribed, u_x free: no shear on the base) and rough (u_x
   = 0 too) rigid footings: the same theoretical limit c N_c for
   weightless soil, different mechanisms: rough Prandtl's rigid wedge
   (seen: uniform downward velocity in the 45 + phi/2 triangle, apex at
   b tan(45 + phi/2)), smooth Hill's split flow (outward under the base);
   FE on the coarse mesh 1.097 (rough) and 1.045 (smooth) c N_c. The
   rough footing the main case, the smooth one a comparison.
   Speed (2026-11-24): `Analysis.advance(t_end, dt, grow, easy, stop,
   on_failure, dt_min)` (adaptive steps: grow after easy steps, go on
   with the cut length, stop() at a plateau, on_failure="stop" at a
   limit under load control), `newton(info=)` (its iterations),
   `Analysis(linesearch=)` (the global line search: the rough footing's
   cuts were global Newton cycling, |r| ~1 <-> 0.96, not local
   failures); the local Newton starts from the radial return of the
   isotropic part of C (exact for a cone or Mises criterion with a
   circular potential and isotropic C: the Lode angle stays on the
   radial path, the criterion linear in dlambda) and tests convergence
   before iterating (residual 21 -> 10 ms, tangent 34 -> 23 ms). Reduced
   integration (quad8 2 x 2) against locking: full 3 x 3 kept hardening
   (1.107 rough, still rising), reduced a plateau. The rough footing (270
   quad8, reduced, tol 1e-6, plateau at 1e-3 of the initial slope): 8
   steps, 1.0545 c N_c, 6.3 s (4.7 s with compilation_cache); smooth: 7
   steps, 1.021, 5.5 s. Next: the example, the mesh study, phi = 0/30.
   Done: `verification/footing.py` (rough or smooth, dp or mc = MC yield +
   the DP plane-strain potential; the domain 1.5 x Prandtl's mechanism;
   the plateau stop at slope 1e-2 of the elastic one, a failed step after
   a nearly flat one = collapse, else reported as an early failure; the
   derivative dq/dphi by forward AD through the run: 56.3 vs Prandtl's
   53.8 per radian on the coarse mesh, the ratio 1.046 = the load's own
   error), 5.6 s; `test_footing_bearing_capacity` (coarse, 16 s). The
   mesh study, rough footing, q_lim / (c N_c) (* a failed step):
       phi   model   level 0   level 1   level 2 (5412-5865 quad8)
       0     dp      1.0512    1.0175    1.0072 (474 s)
       0     mc      1.0512    1.0175    -
       20    dp      1.0547    1.0185    1.0074 (188 s)
       20    mc      1.0550    1.0182    -
       30    dp      1.0576    1.0183*   1.0064 (1.0004* before the fixes)
       30    mc      1.0575    0.618*    -
   The error ~3 x smaller a level (Richardson: ~1.002): Prandtl; dp = mc
   within 0.03 %; doubling the domain (phi = 30, level 1) 0.15 %. The
   early failures on fine meshes (dp, phi = 30, level 2: 1.0004 at a
   slope of 0.13) had two causes, both fixed: newton's line search
   accepted a non-finite residual (comparisons with NaN false), and the
   cone return just past the apex switch was ill-conditioned (the
   deviator < ~1e-6 of the trial's: cancellation, 1 / q terms; NaN in a
   band of ~1e-8..1e-6 of t*): the apex accepted within 1e-6. Then the
   case reaches the plateau, 1.0064. The stop: the load-settlement slope
   below 1e-2 of the elastic one (the load then within ~0.1-0.2 % of the
   plateau; past it only unbounded flow at the footing's edge). Open:
   continued flow on the plateau still gives non-finite residuals (dp,
   isotropic C, the local return exact; 952 halvings and 28 cuts over 16
   steps on the plateau, 1.7 h with a 1e-3 stop): suspected a nearly
   singular global tangent at collapse (perfect plasticity, reduced
   integration); to diagnose, not to bound by time. Mohr-Coulomb yield
   (with the DP potential) after the fixes, the 1e-2 stop: still no
   limit on finer meshes (phi = 30 level 1: 0.618 at 60 steps, 307 s;
   phi = 20 level 2: 0.527, 918 s), but no non-finite residuals: newton
   converges slowly (8-20 iterations, 4740 line-search evaluations, 32
   cuts), the steps cut to 1e-4-1e-3 and never easy enough to regrow.
   Suspected: the strongly curved rounded edges (theta_t = 25 deg) make
   the global residual sharply nonlinear (DP, no Lode dependence: 6-13
   iterations on the same meshes); test: gentler rounding (theta_t = 15,
   20 deg).
   Diagnosed (2026-11-25): not the edges, not the tangent; the
   non-associated flow. (1) The local consistent tangent = central
   finite differences within ~1e-9 (relative) for mc + DP potential, mc
   + mc and dp, at all trial Lode angles, the rounded edges included
   (apex points excluded: zero tangent, FD noise). (2) The global
   tangent = FD of the global residual along the Newton direction
   within 1e-8-1e-10 in the iterations (phi = 30, level 1, mc, the third
   step); at the step's start a constant 2e-3 (5e-3 dp), independent
   of h: a kink, the points on the yield surface take the elastic
   tangent. Both models' residuals strongly nonlinear (4 % off the
   linear model at 1e-2 of a Newton step). (3) Plain Newton (no line
   search) from the step's start: dp settles (|r| 563 -> 0.23 at 14
   iterations: 990 -> 150 -> 20 -> 5-10 elastic / plastic flips at the
   Gauss points; 1390 plastic points), mc cycles (|r| ~30-60 from
   iteration 2 on, |du| ~1-3e-2 not decreasing; 450 -> 270 -> 200 ->
   ~200-560 flips each iteration, 700-880 plastic points). The flipping
   points: the plastic zone's front deep under the footing (y = -2 to
   -4.5), trial Lode angles 7-19 deg (the exact MC part, theta_t
   irrelevant), p ~ -0.5 to -1.6 p_apex; the largest corrections on the
   surface just outside the footing's edge (x = 1.04-1.2). (4) The
   symmetric part of the consistent tangent (Mandel 6 x 6, per E, at
   plastic cone points, phi = 30): mc + DP potential indefinite at every
   point, its least eigenvalue -0.003 (theta -30..-15), -0.011 (-15..0),
   -0.051 (0..15), -0.099 (15..30): growing away from the potential's
   fit angle (-16.1 deg), the MC normal having a Lode component the
   circular potential lacks; dp with psi = 0: -0.100 everywhere; mc + mc
   and dp (associated): >= 0. Non-associated flow breaks Drucker's
   stability postulate: perfect plasticity behaves locally like
   softening (incremental non-uniqueness, localization; finer meshes
   resolve the bands: coarse works, fine crawls). (5) Confirmed: dp
   with psi = 0 (the common soil case) fails earlier: level 0 at 0.256
   q_u (3 steps, 33 s), level 1 at 0.161 (2 steps, 265 s); the local
   returns converge throughout (no NaN). So the remedy is in the global
   problem, not the surface: non-associated flow (psi < phi) must work.
   Next: viscoplastic regularization (Duvaut-Lions: the overstress
   relaxed with time tau, the rate-independent law as tau -> 0) as an
   option of Plastic; the psi = 0 and mc footings on levels 0-2 with
   small tau (the plateau reached? the limit loads converging with
   the mesh?); if needed arc-length / dissipation control (snap-back)
   and a length scale (gradient or nonlocal: localization). The open
   (a) (dp, non-finite residuals on the plateau) to recheck with it.
   The robust local return (anisotropic C, MC potential) stays needed,
   but is not this failure.

5a. Viscoplastic regularization (planned 2026-11-25): Duvaut-Lions as
   an option of `Plastic`: `Plastic(..., tau=0.0, dt=None)`, the
   relaxation time tau, the step dt set by the Analysis (`Model.at_dt`
   replaces `dt` on every law that has it, as for `Viscoelastic`: no
   new wiring). The law: d sigma/dt = C : d eps/dt - (sigma - P(sigma))
   / tau, the internal variables likewise, P the rate-independent
   return (along the potential: non-associated too). Backward Euler
   (Simo & Hughes, Computational Inelasticity, 2.7): with r = dt / tau
   and the inviscid return (ep_bar, kappa_bar, beta_bar) of the trial
   state, sigma = (sigma_trial + r sigma_bar) / (1 + r); in the strain
   state, with w = dt / (tau + dt):
       ep = (1 - w) ep0 + w ep_bar,  kappa = (1 - w) k0 + w kappa_bar,
       beta = (1 - w) b0 + w beta_bar,  sigma = C : (eps - ep)
   (the backstress blend = b0 + 2/3 Hk (ep - ep0): consistent with
   Prager's rule). The tangent (1 - w) C + w C_ep, by AD through the
   blend (the return and its custom_root unchanged). tau = 0 (default):
   w = 1, the current law exactly; elastic points: ep_bar = ep0,
   unchanged. tau may be traced (AD); w = 1 where tau = 0 (no 0/0).
   What it does: for dt small enough against tau the step's tangent is
   dominated by C (its symmetric part positive definite: the measured
   least eigenvalue -0.1 E of C_ep needs w <~ 0.9), the
   elastic/plastic flips of a Newton iterate act only through w, and
   the incremental problem has a unique solution. What it does not do:
   in quasi-statics viscosity adds no length scale (that needs inertia,
   l ~ c tau, or a gradient / nonlocal term), so the mesh objectivity of
   the limit loads is to be measured, not assumed. Rate dependence: the
   footing's pseudo-time is the settlement (rate 1), the overstress
   ~ tau times the plastic strain rate, so the plateau sits above
   q_lim by O(tau): limit loads at several tau, extrapolated to tau ->
   0; and as the adaptive steps grow (dt >> tau: w -> 1) the
   regularization fades: dt_max tied to tau (a few tau) in the runs.
   Tests: tau = 0 identical to the current law; one point, a strain
   step then held (relaxation): the stress decays to the inviscid
   return as exp(-t / tau) in the limit of small steps, any dt reaches
   it at t >> tau; the tangent = finite differences for tau > 0 (dp,
   dp with psi = 0, mc + DP potential); the least eigenvalue of the
   tangent's symmetric part >= 0 for w small enough (dp psi = 0).
   Then (step 5b, measurements): the rough footing, dp psi = 0 and mc +
   DP potential, levels 0-2, a few tau (in units of the yield
   settlement q_u / E): the plateau reached? the limit loads and their
   tau -> 0 extrapolation against the mesh; the associated dp plateau's
   non-finite residuals (open (a)) rechecked; `verification/footing.py`
   gets a `tau` option if it helps.
   Done (2026-11-25): `Plastic(tau=, dt=)` (dt None: infinite, the
   rate-independent law; tau = 0 skips the blend: bit-identical),
   `drucker_prager(tau=)`, `mohr_coulomb(tau=)`. Tests: at a point (dp,
   dp psi = 0, mc + DP potential, dp psi = 0.1 with H and Hk): the
   tangent = FD and = (1 - w) C + w C_ep to 1e-10 E; held strain: the
   overstress (1 + dt / tau)^-n exactly (perfect plasticity: the return
   point fixed), monotone with hardening, any dt ends at the inviscid
   return; the symmetric tangent's least eigenvalue < -1e-3 E for C_ep
   (perfect, non-associated) and > 0 at dt / tau = 0.01 (< 0 at 100).
   In an Analysis (the necked bar, H = E / 100, tau = 0.1, pulled at
   rate 1): the force 5 % above the rate-independent one, relaxing
   monotonically when held, to a rate-independent equilibrium (no
   overstress) 1 % below the rate-independent run's force. Measured
   (the bar, the relaxed force against the rate-independent 263.90):
       tau     dt/tau              relaxed           plastic points
       0.1     2.5, 0.25, 0.025    -1.50 % (all)     180 (82 r.-i.)
       0.01    25, 2.5, 0.25       -0.59, -0.56, -0.55 %   98-104
       0.001   250, 25, 2.5        -0.17, -0.07, -0.06 %   84
   not a time-discretization error (independent of dt at fixed tau),
   but the model's: the overstress yields the bar beyond the neck
   (permanent plastic strain there), so the neck strains and hardens
   less (kappa 3.3e-3 against 5.1e-3) and holds a lower force; it
   vanishes as tau x the loading rate -> 0. And the structure
   relaxes slower than a point: tau_eff ~ tau E / (k_s + H) (~6 tau
   here, k_s the stiffness of the elastic rest seen by the neck): for
   the footing's plateau expect the overstress to decay with tau_eff,
   not tau.

5b. Measurements (2026-11-25): the rough footing, phi = 30 deg, level 0
   (285 quad8). Rate-independent: dp 1.0525 q_u (9 steps, 6.5 s);
   Davis' reduced strength for psi = 0 (c* = c cos(phi), tan(phi*) =
   sin(phi), associated dp) 0.7016 q_u (Prandtl with c*, phi*: 0.6663,
   the same +5.3 % as dp); dp psi = 0: newton cycling from settlement
   ~0.06 (0.37 q_u), no convergence or a false plateau there.
   - Constant-rate viscoplasticity (the pseudo-time the settlement,
     tau = 0.1 q_u / E, dt_max = tau): newton 1-2 iterations, but the
     overstress ~ tau E v / h (v the settlement rate, h the band's
     element size): ~100 c here, mesh dependent; dp 2.59 q_u at
     settlement 1, still rising (332 steps, 31 s); dp psi = 0 1.147
     q_u, then no convergence at 0.35. A small overstress needs tau
     ~1e-4 times smaller, with dt <~ 7 tau: 1e4-1e5 steps. A dead end.
   - Viscoplastic relaxation per load step (Zienkiewicz & Cormeau 1974;
     Griffiths & Lane 1999), a scratch driver: the pseudo-time with
     tau = 1; the settlement ramped by ds in 0.01 tau (nearly
     elastic), then held while dt grows from 0.1 tau by 1.5 a step to
     5 tau (w <= 0.83: the symmetric tangent positive definite), until
     the pressure changes by < 1e-4 q_u in a step; ds from 0.2 q_u / E,
     growing by 1.5 while a hold takes <= 30 steps; the plateau test as
     before. Newton 3-4 iterations every step, no cycling:
         dp            1.0489 q_u   14 load steps    878 steps    72 s
         dp psi = 0    0.9006 q_u   23 load steps   1369 steps   109 s
     (psi = 0: the plateau at settlement 0.42, 0.86 of associated,
     inside Radenkovic's bounds: Davis' 0.70 is the lower one, not a
     target.) A long hold (400 steps of 5 tau at settlement 0.21, psi
     = 0) drives the overstress to 1e-14: a rate-independent
     equilibrium, its pressure 0.24 % below the hold's stop (the 1e-4
     test leaves ~2 % overstress). The path: at settlement 0.2 the
     relaxed pressure 0.6855 / 0.6829 / 0.6806 q_u (the ramp in 0.01
     tau / in 5 tau / ds 0.015 constant), 0.7 %. The cost grows
     towards the limit: 27 -> 135 hold steps a load step (dp), the
     structure relaxing slower as the plastic zone spreads.
   - The hold uncapped (dt growing to 1000 tau: the last steps nearly
     rate-independent newton from a relaxed state, which converges, 4-6
     iterations, up to 13): ~22 hold steps a load step, overstress
     1e-4 -> 1e-5 (fully relaxed), but then ds grows to 0.23 and the
     overshoot (ramps to 2.5-3.5 q_u) raises the relaxed load (+6 % at
     settlement 0.3, the plateau 0.92 q_u): non-associated flow is
     path dependent, so ds capped (0.0203 = 0.675 q_u / E):
         dp            1.0455 q_u   14 load steps    282 steps    30 s
         dp psi = 0    0.9019 q_u   22 load steps    486 steps    52 s
   - Pseudo-transient instead of viscoplastic (`Analysis(...,
     rayleigh=(0, beta))`: BDF(1) with the damping beta K0 du/dt, the
     material rate-independent; no library change): the step's tangent
     K_t + beta / dt K0 is the Duvaut-Lions blend scaled (w = dt /
     (beta + dt)), but the overstress sits in the global dashpot, the
     material always on its yield surface. The same driver, beta = 1:
     the same limits (dp psi = 0 0.9006 capped, 0.9032 uncapped; dp
     1.0455 uncapped), the same steps, ~1.5 x the time (newton 5-7
     iterations: the material's elastic / plastic flips not smoothed
     by w). For any material (no tau needed); BDF(2) brings nothing
     for a steady state.
   - Fixed on the way: with psi = 0 the relaxation stopped at
     settlement 0.415: a Gauss point at the apex (p = p_a), no return
     for a trial beyond it (NaN, even for 1/64 of a nearly elastic
     step). `Plastic._apex` now takes a potential without dilatancy as
     the limit alpha_g -> 0: (d eps_p, dlambda) by one 10 x 10 solve
     with tr(d eps_p) = 3 alpha_g dlambda (alpha_g > 0: the same
     return); alpha_g = 0 and H = 0: free volumetric flow at the apex,
     valid where tr(d eps_p) >= 0 (the apex exactly where the trial
     pressure is beyond it, the isochoric cone return elsewhere;
     dlambda the deviatoric part's dual norm, kappa does not act);
     alpha_g = 0 and H != 0: tr(d eps_p) = 0, the apex hardened to the
     trial pressure (the same limit; free volumetric flow there would
     need a nonlinear solve). Tests: `test_apex_without_dilatancy`
     (dp, mc, mc + dp potential: the limit = alpha_g 1e-9, continuous
     at p_t = p_a, the tangents = finite differences, random strains
     without NaN).
   Open: levels 1-2 (the psi = 0 plateau against the mesh); mc + DP
   potential with psi = 0; the cost (a rate-independent step first,
   relaxing only where newton fails); then an Analysis helper (load
   step + relaxation by either regularization) and the option in
   `verification/footing.py`; the rounded apex check below.
   Then (2026-11-26, scratch studies; non-associated flow on the
   footing and on a slope, Griffiths & Lane 1999 ex. 1: 2:1, phi 20,
   c / gamma H = 0.05, gravity then strength reduction c / F, tan(phi)
   / F, FS ~ 1.4):
   - Exact incremental solvers fail for psi < phi: loss of ellipticity
     makes the backward-Euler step ill-posed for finite steps (the
     footing: newton cycles at ~0.37 q_u, Anderson-accelerated K0
     stalls at 0.32; the slope milder, F ~1.37). Duvaut-Lions
     relaxation per load step is the exact-state reference but slow
     (footing level 2: 30 min).
   - IMPL-EX (Oliver, Huespe & Cante 2008) never fails: the stress for
     equilibrium with the plastic strain extrapolated by the last step's
     rate, the tangent C (one factorization a run), the state from the
     implicit return. With an adaptive step (dt *= max(0.5, min(1.2,
     0.03 / |dlog eta_W|, 10 / dp_max)), dp_max the largest plastic
     strain increment in yield strains) it lies within ~2 % of
     Duvaut-Lions at ~5x less time (footing psi = 0, gravity), and
     on the associated slope stops at F 1.412 / 1.415 (levels 0 / 1;
     newton 1.41).
   - A general global failure test: eta_W^2 = int dsig : C^-1 : dsig /
     int deps : C : deps (the elastic share of the deformation change;
     sig = C : (eps - eps_p) the state's stress, never IMPL-EX's
     extrapolated one), over a window back to the state m with |eps -
     eps_m|_C >= 0.2 |eps - eps_0|_C, eps_0 the stage's start
     (re-based: gravity strains would dilute the window). 1 for
     elastic increments, -> 0 for a mechanism (the stress rates vanish
     at collapse). Only sig, eps and C: any control (prescribed
     displacement, load, gravity, strength reduction; the second-order
     work is identically 0 under strength reduction). The stop:
     eta_W < 0.05 held while the strain grew by one window (psi = 0
     hovers at 0.03-0.06 near the peak; a single crossing stopped the
     footing while its load was still rising). Results (all adaptive
     IMPL-EX, levels 0 / 1): slope psi = 0 F 1.358 / 1.366 (at the
     displacement knee); slope associated 1.412 / 1.415; footing
     associated weightless 1.047 / 1.014 q_u (plateaus 1.0525 /
     1.0174); footing psi = 0 weightless, the maximum 0.924 / 0.835
     (Duvaut-Lions' first peaks 0.902 / 0.842); with gravity (gamma B /
     c = 1, q_ref = c N_c + 1/2 gamma B N_gamma, Martin's N_gamma 14.75
     for phi 30, rough): psi = 0 1.030 / 0.963 q_ref, associated (l0)
     1.197 (plateau ~1.226).
   - Gravity on the footing: applied as the exact 1D geostatic field
     (rollers, a fixed base: oedometric), the footing prescribed u0 + s
     with u0 = gamma D^2 / 2M (a zero footing reaction from gravity;
     holding the footing at 0 instead pulls the soil under it into
     tension). With gravity psi = 0 has no peak and no sawtooth.
   - Mesh dependence: without a length scale the weightless psi = 0
     footing's peak falls towards Davis' lower bound as the bands thin
     (0.902 / 0.842 / 0.747 on levels 0-2); the slope's FS is
     insensitive (1.373 / 1.375 / 1.376). Stopping at the onset of the
     mechanism is the meaningful output.
   - Open: NaN in the return during prolonged associated flow (footing
     level 1 with gravity at s 0.2695 before the stop; slope runs
     continued past failure); Mohr-Coulomb yield not run with IMPL-EX.

5c. IMPL-EX and a general collapse stop (planned 2026-11-26), from
   the measurements in 5b. Commits:
   (1) `Plastic(..., implex=False)`: the state adds the last step's
       plastic strain increment (3 x 3) and its step length (scalar;
       `state_shapes`/`state_names` per instance). The stress for
       equilibrium C : (eps - ep0 - r d_ep_last), r = clip(dt /
       dt_last, 0, 2) (0 on the first step: the elastic predictor);
       the tangent C by AD (the extrapolated stress is linear in eps);
       the new state from the implicit return of the trial state, as
       now. dt from the Analysis by `Model.at_dt` (as for tau).
       implex with tau > 0 raises. `drucker_prager(implex=)`,
       `mohr_coulomb(implex=)`. Tests: at a point, the state = the
       rate-independent law's; the stress = C : (eps - ep0 - r d_ep)
       and the tangent = C; r clipped; implex=False bit-identical.
       Done (2026-11-26): as planned (dt None: equal steps; a failed
       return: a NaN stress, so the step is cut, not only a NaN
       state). test_implex (dp, dp psi = 0, mc + DP potential, dp
       with H and Hk: the state = the rate-independent return's to
       1e-14, the stress, r = 0.5 / 1 / clipped 2, the tangent C,
       NaN, tau > 0 refused); test_implex_steps (the necked bar: one
       linear solve a step, newton's lift exact (the residual linear
       in u), no iteration; the force 7e-4 from the rate-independent
       one in 40 steps, 2.5e-4 in 80; the state on the yield surface
       where the last step was plastic).
   (2) `Collapse(eta=0.05, window=0.2)` (fempy/analysis.py), a
       `stop` for `Analysis.advance`: per material and Gauss point
       sig = C : (eps - eps_p) where the law has a plastic strain,
       else its stress; eta_W over the window as above; re-based at
       the state where advance starts (advance calls `stop.start(an)`
       when the stop has it); fires when eta_W < eta has held while
       the strain grew by one window, or on a non-finite strain or
       state (NaN no longer resets the crossing). Records `etas`
       (t, eta_W), `first` (the first crossing's t), `reason`
       ("collapse" / "non-finite"). And `advance(rule=)`: rule(an,
       dt) -> the next dt, replacing the growth by iterations (cuts
       still followed); `Collapse.rule(dlog_eta=0.03, dp=10,
       grow=1.2, shrink=0.5)` the adaptive IMPL-EX step (dp: the
       largest equivalent plastic increment in yield strains sy / E,
       from the `Plastic` laws with implex). Tests: an elastic bar
       never stops (eta_W = 1); a perfectly plastic homogeneous bar
       stops once its strain grew one window past yield, not earlier;
       a single dip below eta does not stop; re-basing (a prior
       elastic stage does not delay the stop); a NaN state stops with
       "non-finite"; the rule's bounds.
       Done (2026-11-26): `fempy.Collapse(eta, window, C=None)` (C per
       group from the laws, an `of` with scalar inputs evaluated at the
       current time: strength reduction needs no C=; a law varying over
       the points needs C=; axisymmetric: the 2 pi r weights);
       `advance(rule=)` (rule(an, dt) with dt the last step's length,
       dt_max still applies), `stop.start(an)` called by advance;
       `Collapse.rule()`, `Collapse.plastic_increment(an)`. The slope
       (level 0) from library pieces only (of("t"), implex, Collapse
       and its rule): F 1.4130 associated, 1.3582 psi = 0 (the lab
       1.4115 / 1.3581), ~12 s. The steps matter at the onset: under
       strength reduction nothing limits them while all is elastic, and
       IMPL-EX lags by ~ a step (a homogeneous bar, F_c 2.309: dF 0.05
       growing freely stopped at 2.91; dF 0.01 with dt_max 0.02 at
       2.308): start small (the lab: dF 0.002) or bound dt_max.
       test_collapse_stop (elastic: eta_W = 1; the plane strain bar's
       contained flow with eta 0.2: the stop one window past the first
       crossing, a dip then unloading resets it, re-basing stops a
       later stage earlier; NaN; C= needed for of("x")),
       test_collapse_strength_reduction (IMPL-EX + rule on the bar:
       within 1 % of F_c; the step ratios in [0.5, 1.2]).
       Then (2026-11-26) the rule moved into the stop: `Collapse.rule()`
       removed; `Collapse(..., dlog_eta=0.03, dp=10)` (grow 1.2, shrink
       0.5 class attributes) has `next_dt(an, dt)`, the same step with
       IMPL-EX laws (a plastic_increment state), None otherwise
       (newton's growth); advance uses the stop's next_dt when no rule=
       is given (rule() -> None: newton's growth), so `stop=col` alone
       stops and steps (a wrapped stop would have lost the rule); the
       callback now runs after the stop's test (it sees that step's
       eta_W). The footing unchanged (1.0484, 214 steps).
   (3) `verification/footing.py`: `method="implex"` (Collapse and its rule)
       next to newton, `psi=`, and `gamma=` (gravity by the geostatic
       u0 above); test_footing_bearing_capacity gains the associated
       IMPL-EX stop (level 0 within 1 % of the newton plateau) and
       psi = 0 (stops, no failure).
       Done (2026-11-26): `python verification/footing.py [phi] [level]
       [dp|mc] [rough|smooth] [newton|implex] [psi] [gamma B / c]`;
       the weight by Material(rho=gamma) and Gravity(1.0), one
       geostatic step first (the exact 1D field, the footing at u0),
       then s on top; IMPL-EX: Collapse() (the stop and the steps) from ds
       = 0.2 q_u / E (dt_max 0.05 b). Level 0, phi 20, weightless:
       newton 1.0521 q_u (plateau), IMPL-EX associated 1.0484
       (collapse, 214 steps, 20 s), psi = 0 peak 1.0002 (189 steps).
       The rule's dlog_eta 0.1 halves the steps but overshoots (1.066):
       the default kept. Phi 30, gamma B / c = 1, level 0: IMPL-EX
       1.4900 / 1.2815 q_u (associated / psi = 0, the lab's exactly),
       newton's plateau 1.5235 (the load still creeps after eta_W's
       stop); level 1 associated: 1.4278 q_u at s 0.2723, 970 steps,
       277 s, past the lab's NaN at s 0.2694 (open (a) above: not
       reproduced here). The superposed c N_c + gamma b N_gamma
       (Martin's 14.75) is 15-20 % below: superposition is
       conservative. Tests: test_footing_bearing_capacity (newton, the
       mesh now `_footing()`), test_footing_implex_collapse
       (associated 1.0484 against newton's 1.0522; psi = 0 1.0004,
       "collapse"; ~36 s).
   (4) The slope (Griffiths & Lane ex. 1), example and test: FS by
       strength reduction, associated ~1.41, psi = 0 ~1.36 (level 0).
       Needs materials that change with the time through the steps,
       cut ones too: decided (2026-11-26) a small general hook first
       (item 3 of the staged construction plan pulled forward; the
       scratch study did it by an Analysis subclass). Done: it exists,
       a law of the time `of("t", lambda t, c, phi: drucker_prager(C,
       c / F(t), ...), c, phi)` (evaluated by Model.at_time in every
       step, cut ones too; the state kept); the slope (level 0, gravity
       then F) the same as the subclass's to 1e-10. Only the shortcut
       `Analysis(d, of(...))` refused it (fixed). test_strength_reduction:
       a plane strain bar under a fixed traction, Mises strength sy / F:
       the collapse within 1.4e-5 of the exact F_c = 2 sy / (sqrt(3) p).
       Done (2026-11-26): `python verification/slope.py [level] [psi|phi]
       [D]`: the upper level 2 H, the slope, the lower level 1.5 H on a
       foundation down to D H below the crest (default 1.5; D = 1:
       Griffiths & Lane's, no lower level), three blocks joined
       (shapes.join: the mapped slope, the foundation, the lower level);
       Material(rho=2, solid=of("t", law, c, phi)) with Gravity(10,
       amplitude=min(t, 1)) in 10 steps, then advance(3.0, 0.0025,
       stop=Collapse()). D = 1, level 0, before the error control:
       1.4130 / 1.3582 (associated / psi = 0), the lab's exactly (the
       Gravity route = the body Load). But on finer meshes IMPL-EX
       collapsed late, against newton's strength reduction (associated,
       its last converged F, G&L's criterion; F(D = 1.5) <= F(D = 1)
       must hold): level 1, D = 1.5: 1.4117 vs 1.3720; level 2: 1.4366
       vs 1.3641 (D = 1: 1.3603 vs 1.3825). Past its stop IMPL-EX does
       run away (the stop right): its solution is wrong. eta_W hovers
       at 0.07-0.15 for a while before the stop, the dlog_eta limit then
       idle, the steps grow (to dF 0.03), IMPL-EX lags the accelerating
       flow: too stiff. dt_max 0.002: 1.3747 (the fix is the step).
       Tried, rejected: dp = 2 / 1 (scatter both ways); the largest
       pointwise extrapolation error in yield strains (the slope right,
       but the footing's singular edge dominates it: 15x the steps, one
       case not done in 5000); the gap over the step's own plastic
       increment (noisy: tiny steps). Kept: `Collapse(err=1e-3)`, e =
       |sig - sig_s|_C^-1 / |eps - eps_0|_C (the gap between the
       equilibrium stress and the state's over the deformation since
       the start, energy norms), the factor sqrt(err / e); and a hold:
       a gap that did not fall with a shrunk step (at least in its
       ratio) is the drift of earlier steps (the homogeneous bar yielding
       at once: the steps halved to 4e-13 without it), not shrunk
       again. dlog_eta and dp still needed (without them the footing
       1.0854). Associated, against newton: slope level 0 D 1 1.4177 vs
       1.4062, D 1.5 1.3849 vs 1.3852, level 1 D 1.5 1.3786 vs 1.3720,
       level 2 D 1 1.3789 vs 1.3825, D 1.5 1.3719 vs 1.3641 (within
       0.8 %, 245-300 steps); footing 1.0486 vs 1.0522 (222 steps, was
       214), phi 30 gamma B / c = 1 1.4900; the bar 2.30989 (F_c
       2.30940). psi = 0 does not converge with the steps (slope level
       1: 1.3704 / 1.3626 / 1.3395 at err 3e-3 / 1e-3 / 3e-4 of an
       earlier variant; the footing's peak at phi 30 rising 1.29 ->
       1.33): no length scale, IMPL-EX's lag the regularization; now
       slope level 0 1.3777 (D 1) / 1.3621 (D 1.5), level 1 D 1.5
       1.3366; the footing 1.0003, phi 30 1.2860. Also: advance(stop=)
       uses the stop's next_dt (Collapse.rule() removed), the callback
       after the stop's test. test_slope_strength_reduction (D 1 / 1.5,
       associated / psi = 0, level 0: newton's within 1 %; ~20 s).
   (5) Lean IMPL-EX steps and the runs on mc (2026-11-27). Profiled
       (the footing level 2, phi 0, dp: 274 s, 0.8 s a step, of which
       the solve with PARDISO 0.02 s): the IMPL-EX stress ran the
       implicit return at every evaluation (residual, stress field,
       reaction: ~70 ms each) only to copy a failed return's NaN into
       it. Now the stress C : (eps - ep0 - r d0) does not depend on the
       return (compiled, the residual skips it: 7 ms), a failed return a
       NaN state and Analysis cuts the step (_finite). Further:
       newton(linear=True) for affine systems (one evaluation and one
       solve, the residual after it r + K du; Analysis turns it on for
       Static steps of Elastic / IMPL-EX laws, Load and body forces, no
       Lagrange or Macro: _affine); Collapse's energy norms as sums of
       squares of whitened fields (C = L L^T per element, one compiled
       map a step; the four-operand einsums were 6 ms each, 21 a step);
       the reaction of Static steps newton's residual at the solution
       (kept while u stays); PARDISO's symmetry test kept while A does;
       Matrix @ compiled. The footing level 2 274 s -> 51 s (identical:
       1.0072, 342 steps), level 0 mc 49.9 -> 19.1 s, phi 30 with the
       weight level 1 mc 634 -> 128 s (1.4483 -> 1.4491: from s 0.2627
       the return fails, the steps now cut there, 21 cuts, not newton's
       halving inside the step first); newton mc level 0 20.6 -> 12.8 s.
       A step now ~0.15 s: the state update's return ~57 ms (also with
       all points elastic: XLA's batched 10 x 10 LAPACK solves on CPUs,
       ~2 us each; an unrolled elimination halves the return but
       doubles return + tangent, newton's: rejected), newton ~50 ms,
       Collapse ~25 ms.
       Runs (rough footing, phi 30, gamma B / c = 1; q / q_u, q_u =
       c N_c = 30.14):
           level   newton mc   newton dp   IMPL-EX mc       IMPL-EX dp
           0       1.5210      1.5235      1.5055           1.4900
           1       1.4520+     1.4529      1.4491           1.4278
           2       -           -           1.2000* (s 0.18) -
       (+ corrected in (7): logged as 1.1634, no convergence, it was
       advance's cap of 60 steps (all converged), as was the weightless
       0.618 at level 1 (now 1.0154); newton mc takes 10-20 iterations
       a step and line searches from 0.3 q_u, stuck in cuts at level 2
       phi 0. * IMPL-EX mc level 2: the failed returns exhaust the 6
       cuts after 1631 steps, to the collapse after (6).) psi = 0
       level 0 mc: the peak 1.3478, 976 steps. Weightless phi = 0 (N_c
       = pi + 2, exact): IMPL-EX level 0 dp / mc 1.0502 / 1.0503, level
       2 1.0072 / 1.0074 against newton dp 1.0072 (the peak overshoots
       to 1.0152 before the plateau: IMPL-EX's lag; the load at the stop
       the estimate). Weightless frictional runs: not benchmarks.
   (6) The NaN in the return (open (a), 2026-11-27): spurious. At the
       footing's edge (plastic strains ~4, the trial far in tension)
       the return lands just above the apex (q / q_trial ~ 4e-5, not
       an apex point): the radial start exact (f ~ 1e-14), but the flow
       residual's round-off (s / q: stresses ~1e3 over q ~ 1e-2) ~6e-12
       above the local tol 1e-12: 50 local iterations, NaN, the step
       cut. Vmapped, all points waited: one such point made an
       evaluation ~1 s (25x; 5411 of 5412 points needed no iteration).
       Now _newton_solve accepts a residual below floor = 1e-8 that no
       longer falls (by 10 % in a step); a residual above it still
       fails (NaN). test_return_at_round_off (that point). Runs (rough,
       phi 30, gamma B / c = 1): newton dp level 1 74.7 -> 47.2 s
       (1.4530; AD 83 -> 59 s), IMPL-EX mc level 1 139 -> 110 s
       (1.4483, no cuts from failed returns), level 2 now to the
       collapse: 1.4322 (3388 steps, 935 s; was failed at 1.2000).
       IMPL-EX mc by level: 1.5055 / 1.4483 / 1.4322. Newton mc level
       1 still fails at 1.1634 (its tangent and corners, not this; it
       was the step cap: see (7)).
   (7) Newton on mc and the time regularization (2026-11-28). The
       newton mc failures of (5) at level 1 were advance's cap of 60
       steps, all converged, reported as a failure: now max_steps ends
       the stepping without raising (an.ended "max_steps", 'failed'
       None) and the examples cap newton at 5000 steps.
       Rerun, rough footing, phi 30, level 1: with the weight 1.4520
       (355 steps, 13-20 newton iterations a step, 1073 s; IMPL-EX mc
       1.4482), weightless 1.0154 (119 steps, 457 s; Prandtl's 1, d
       q_lim / d phi within 0.3 % of c dN_c/dphi). Newton mc is slow,
       not failing: its DP potential makes it non-associated, 8-20
       iterations a step against easy = 10, dt never grows. The
       associated smooth MC (MC potential, level 1 with the weight)
       likewise ran into the cap of 60 at 1.1560 (s 0.1611), its steps
       shrunk to dt ~5e-5 from 1.15 at 5-12 iterations (near-apex
       returns, not diagnosed: step 6 replaces that return for
       isotropic C).
       The time regularization (rough, phi 30, the weight, newton):
       each load step raises the settlement quickly, then holds it
       while dt grows to 1000 tau until the pressure settles within
       1e-4 q_u, so each load step ends relaxed and the limit does not
       depend on tau (TAU = 1; constant-rate loading was 5b's dead end).
       The relaxed limits:
           run                            limit     steps   time
           Duvaut-Lions mc level 0        1.5183    472     58 s
           KelvinVoigt(mc) level 0        1.5183    483     124 s
           Duvaut-Lions mc level 1        1.4505    375     165 s
           Duvaut-Lions mc level 2        1.4321    354     694 s
           Duvaut-Lions mc psi 0 level 0  1.2373    604     83 s
           Duvaut-Lions mc psi 0 level 1  1.1445*   615     657 s
       (* still falling.) Against IMPL-EX mc (release 3, 5d.2) 1.5075
       / 1.4482 / 1.4322 by level, newton 1.5210 (level 0, 16 steps, 17
       s) / 1.4520 (level 1, 355 steps, 1073 s): the three agree to
       0.3 % from level 1 (level 0: IMPL-EX 0.9 % below newton);
       Duvaut-Lions needs at most 5 newton iterations a step (1247 at
       level 0), 6.5x faster than newton at level 1, IMPL-EX (596 /
       1563 steps, 116 s at level 1) faster still. KelvinVoigt(Plastic)
       (a dashpot in parallel with the whole element, first used here)
       gives the same limit but up to 9 iterations a step (2037): the
       law's own return stays rate independent, the elastic / plastic
       flips are not damped; it is damping, not Duvaut-Lions (the
       dashpot with the slider), so the two stay separate (5d). psi =
       0: IMPL-EX mc level 0 peaks at 1.3036 (5d.2); neither converges
       with the steps or the mesh (no length scale); no IMPL-EX level 1
       psi 0 number.
   Then: step 6 (the exact MC return, also for newton on mc). Parked:
   'where' (the
   law evaluated on an active set: ~5 % near the collapse, where the
   mechanism takes the domain; for HS's modes and plastic-point
   output later). Later: a
   length scale (gradient / nonlocal plasticity: mesh objectivity, and
   a well-posed step newton can take large).

5d. Regularization as wrappers (decided 2026-11-28): Plastic's tau=
   and implex= become general wrappers over any law with state,
   `Delayed(law, tau)` (Duvaut-Lions; for damage the delay damage model)
   and `Implex(law)`, next to `KelvinVoigt(law, D)`; the core's
   plasticity-specific checks (`_affine`, `Collapse`'s
   'plastic_increment', sy and C) made generic (Collapse law free:
   from stress_at and the wrappers only). Design and plan:
   docs/design/model-design.md D8.
   Done (2026-11-28):
   5d.1 (7466824): laws give `internal` (the state entries that are
       internal variables; the rest records the law recomputes) and
       `stress_at(eps, state)` (the stress at given internal variables):
       Plastic, Damage, AnisotropicDamage (a record 'applied', so a
       delayed step's held-back damage is added later, not lost).
       `Delayed(law, tau)`: q = q0 + w (q_bar - q0), w = dt / (tau +
       dt), the stress stress_at(eps, q); Duvaut-Lions for Plastic, the
       delay damage model for Damage. `Plastic(tau=)` removed (the
       tests moved, identical).
   5d.2: `Implex(law, dt)`: the equilibrium stress
       stress_at(eps, q0 + r dq_last), r = dt / dt_last in [0, 2]; the
       state the law's + '<name>_increment' + last_dt; `Plastic(implex=)`
       removed (identical). The per-law slot of 5d.1 (Solid.delayed)
       dropped: a wrapper uses `internal`, `stress_at` and the flag
       `affine` only; a law whose state does not fit the generic rule
       fixes its own state (as 'applied'), a rule of another kind (a
       nonlinear rate, a finite-strain Fp) is a subclass of the wrapper
       (Delayed.blend). `_affine` and `Collapse` read no law attribute:
       the reference stiffness by AD of stress_at at the zero state,
       the gap and the released stress from Implex._state_stress. The
       step bound became local: the stress the step's change of the
       internal variables releases relative to the state's stress at
       the point, at most `release` (was dp = 10 plastic strain
       increments in yield strains sy / E). Calibrated on the footing,
       phi 30, the weight, level 0:
           release   mc                     dp
           1         1.5029, 1467 steps     1.4854, 1319 steps
           3         1.5075, 596 steps      1.4869, 510 steps
           10        1.6125, 290 steps      1.5359, 284 steps
           old dp    1.5055, 639 steps      1.4900, 433 steps
       10 is ~30x looser than the old bound (the local stress there
       ~45 c): 7 % too stiff; release = 3 the default. Unchanged
       otherwise: weightless phi 0 dp 1.0502 (233 steps), the slope L1
       D 1.5 1.3786 (psi 0: 1.3366), footing L1 mc 1.4482 (1563 steps,
       116 s; was 1.4483); psi 0 level 0 mc peaks at 1.3036 (was
       1.3478, 976 steps: no length scale, the peak depends on the
       steps). Parked: a fixed scale (the old e_y = sy / E) as an
       optional law attribute `stress_scale` (Plastic sy, Damage E
       kappa0) or `Collapse(scale=)`, if the local scale ever stalls
       (near-zero stresses).
   5d.3: docs (ROADMAP, this log).

5e. The surfaces self-contained (2026-11-28): `Plastic(C, f, g=None,
   H=0, Hk=0)`, f the yield surface with its strength (`Mises(sy)`,
   `Hill48(sy, ...)`, `DruckerPrager(c, phi, fit=)` or `(c,
   alpha=)`, `MohrCoulomb(c, phi, theta_t=, corners=)`), g the
   potential (its shape: `DruckerPrager(phi=psi)`, `MohrCoulomb(phi=
   psi)`; None: f); a surface's equivalent stress is in units of its
   strength (`equivalent(sig)`, was `phi(sig)`: phi is now the angle).
   Removed: Plastic's sy, criterion= and potential=, the factories
   `drucker_prager` / `mohr_coulomb`, `DruckerPrager.mohr_coulomb`. A
   DruckerPrager f of fit "plane_strain" takes its Lode angle from g's
   dilatancy angle (Plastic.surfaces(); a raw-alpha g: an error, give
   f a fit angle). Why: one name per model (the factories duplicated
   the surfaces), the soil parameters c, phi, psi leaves of the law
   (AD in them directly; the factories stored k c and alpha), and the
   exact corners an attribute of the surface. Results identical
   (stress, plastic strain and tangent to round-off at random points;
   the examples unchanged); kappa is now the plastic multiplier of the
   potential in units of its strength for every surface: for a DP
   potential k_g times the former (Mises units), so H of a DP law with
   isotropic hardening means k_g times more than before (the factory
   scaled H by k_f; MC already so).

6. `MohrCoulomb(c, phi, corners="exact")`: the Mohr-Coulomb return in
   principal stresses of the trial stress: to the main plane, to the edge s1 = s2 (triaxial
   compression, tension positive), to the edge s2 = s3 (triaxial
   extension), to the apex; the branch by the standard checks; closed
   forms for linear hardening; the stress rebuilt with the trial
   eigenvectors. Its derivative: a helper for isotropic tensor
   functions (principal values -> tensor) with its own derivative rule
   including the limit for repeated eigenvalues (JAX's eigenvector
   derivatives are NaN there); reusable for Tresca, a Rankine cut-off,
   Ogden hyperelasticity. Tests: each region ends on the surface, the
   tangent = finite differences (repeated eigenvalues included), phi =
   0 against Tresca, the helper against finite differences; on the
   footing: the smooth one's error against theta_t (picks its default).
   Then docs (materials docstrings, ROADMAP).

   Done (2026-11-29):
   - `T.sym_function(A, f, *params, has_aux=)` generalized: f maps the
     eigenvalues (descending now) to new principal values, elementwise
     or coupled (each a function of all of them, symmetric under
     permutations), params differentiable, aux an invariant output
     (d kappa). Its JVP: J of f on diag(Q^T dA Q) and the params'
     tangents, the divided differences off the diagonal, their limit
     J_ii - J_ij (the mean over i, j) at equal eigenvalues. Second
     derivatives at equal eigenvalues stay open (the rule goes
     through eigh). AnisotropicDamage's direction N, a coupled case
     with its own hand-written JVP, now uses it: the same to 5e-16
     (value, forward, reverse).
   - The hook: `f.return_map(law, eps, state, g)` returns (plastic
     strain, d kappa) or None; `Plastic._return` uses it in place of
     the local Newton (now `_local`), and an own return never fails
     (no NaN). Only `MohrCoulomb(corners="exact")` has one. Its
     `equivalent` is the pyramid at every Lode angle (theta_t
     unused).
   - The return (`_mc_principal`), on the principal values of xi =
     sigma - beta of the trial: K and G are C's isotropic
     projections (K + 2 Hk / 9, G + Hk / 3 with the backstress); the
     candidates in closed form (linear hardening: the main plane a
     1-unknown solve, each edge 2 x 2, the apex p = (c + H kappa)
     cot(phi)); chosen as in de Souza Neto, Peric & Owen (Box 8.5):
     the plane if it keeps s1 >= s2 >= s3, else the edge whose order
     it breaks first (by the trial and psi), if that keeps the
     remaining order, else the apex. psi = 0 at the apex: the same
     limits as the generic return (H = 0: free volumetric flow, d
     kappa = the deviator's dual norm 2 max |e_i|; H != 0: tr(d
     eps_p) = 0). phi = 0 (Tresca): no apex. The plastic strain is
     rebuilt on the trial's eigenvectors by sym_function, and the
     tangent comes from AD through it, finite at triaxial and
     hydrostatic trials.
   - Restrictions, raised in Plastic.__init__: g None or
     MohrCoulomb(phi=psi) (its planes taken exact); a concrete C must
     be isotropic (a traced C is taken as it is); an exact MohrCoulomb
     as g needs an exact f.
   - Tests: random strains and states (a quarter triaxial) for
     associated, psi = 10 deg, psi = 0 with H = 0 and H != 0, H with
     Hk, cohesionless, Tresca. Each checks the KKT conditions: xi
     within the six planes and on the active ones; the plastic strain
     coaxial with the trial and in the potential's normal cone, d
     kappa the sum of the multipliers (NNLS); the apex limits for psi
     = 0. Every region is reached, and the tangent = finite
     differences (TXC, TXE, beyond the apex), reverse = forward. Also:
     uniaxial yield at 2 c cos(phi) / (1 -+ sin(phi)) and Tresca's 2
     c; the same return as the smooth surface where it ends within
     theta_t (to 1e-11); AD in c, phi, psi and E = finite
     differences; the restrictions raise.
   - verification/footing.py: model `mcx` (exact, the MC potential).
     phi = 30 deg, rough (smooth `mc` with its DP potential beside):
     newton associated, level 0: 1.0527 q_u, 9 steps, 5.4 s
     (d q/dphi 9.9 s); `mc` 1.0530, 10 steps, 15.0 s (36.3 s).
     Level 1: 1.0162 q_u, 13 steps, 17 s, d q/dphi 137.81 (Prandtl
     137.50) in 18 s; `mc` 1.0155, 324 steps, 1145 s (its d q/dphi
     1122 s): the slow newton mc runs of 5c (7) are gone. IMPL-EX psi
     = 0, gamma B / c = 1: level 0 the load at collapse 1.2549 q_u
     both (`mcx` 1144 steps, 20 s; `mc` 1419 steps, 52 s); level 1
     1.1473 vs 1.1849 (3402 steps, 195 s; 3532, 323 s); the potentials
     differ (MC vs DP), and the IMPL-EX numbers vary with its own
     error (the peaks 1.397 / 1.304 at level 0).
   - theta_t of the smooth surface: the smooth MC with the MC
     potential (the same flow as `mcx`, only the corners differ),
     level 0, newton associated: theta_t = 10 / 20 / 25 / 28 / 29.5
     deg give 1.0514 / 1.0502 / 1.0514 / 1.0498 / 1.0498 q_u against
     the exact 1.0527: within 0.3 %, no trend (the plane-strain limit
     state stays within the exact part). It is slow, though: 75 / 79 /
     399 / 286 / 1004 s against 5.4 s (the local Newton on the curved
     potential; 29.5 deg timed out in the d q/dphi run). IMPL-EX psi
     = 0 with the weight: the load at collapse 1.306 / 1.283 / 1.293 /
     1.261 / 1.317 q_u, no trend (IMPL-EX's own error). The default
     25 deg stays. For Mohr-Coulomb flow, use the exact surface; the
     smooth one is for a smooth f with the DP potential (`mc`).

To check (recorded 2026-11-24): the hyperbolic apex rounding (Abbo-
Sloan: q D(theta) -> sqrt(q^2 D(theta)^2 + (a sin(phi))^2), a small)
as an option of MohrCoulomb (and DruckerPrager): smooth everywhere,
no apex branch and no dual-norm check. Its efficiency against the
exact apex: the local Newton stays (a smooth surface, not a circle),
but the hyperbola bounds the curvature near the apex (the section
nowhere smaller than ~ a), so plain Newton may converge without the
line search; measure iterations, time and the line search's need
(pure shear past the apex, the footing), and the strength change in
tension within ~ a of the apex.

Done (2026-11-29): the closed-form return of DruckerPrager (potential
None or DruckerPrager) and Mises (None or Mises) for a C known
isotropic at construction (`Plastic.isotropic`, static: True, False,
or None for a traced C, which takes the local Newton), through the
`return_map` hook: `_radial` (exact for these) and `_apex_closed`
(the apex in closed form: the deviator returned entirely, K tr d =
p - p_a). Equal to the local Newton's at random states (stress, state
to 1e-10, the tangent to 1e-7). The yield check has a tolerance
(`_YIELD_TOL` = 1e-12 relative): the closed form lands outside the
surface by round-off for ~99 % of the points (the local Newton's
~50 %), so the next step treated the converged points as plastic and
newton took another path (a test of groups = fields diverged and cut
its steps differently). Footing, phi = 30 deg, rough, dp: newton
level 0 6.9 -> 2.5 s (d q/dphi 18.3 -> 6.0 s), level 1 23.1 -> 6.2 s
(30.9 -> 10.1 s); IMPL-EX psi = 0, gamma B / c = 1, level 0 28.9 ->
12.8 s (the same 798 steps); faster than mcx (4.7, 20.8, 19.3 s).

Done (2026-11-29): `MohrCoulomb(corners="auto")`, the default:
Plastic resolves it at construction (`_corners`) to "exact" for a
potential None or MohrCoulomb and a C not known anisotropic (a traced
C taken as isotropic, as "exact" already did: the AD run on the same
surface as the plain one), else "smooth" (a DruckerPrager or other
potential, an anisotropic C: no error); a MohrCoulomb potential's
"auto" follows f. Alone (outside Plastic) "auto" is the pyramid. A
traced anisotropic C needs corners="smooth". Tests of the smooth
surface now give corners="smooth". verification/footing.py: its models
renamed, mc the default MohrCoulomb (exact, an MC potential; the
former mcx), mcs the smooth one with the DP potential (the former mc,
as "mc" in the entries above).

Parked (2026-11-27): a closed-form return (Brannon's oblique return,
R. M. Brannon, "Geometric insight into return mapping plasticity
algorithms", 2002): sigma = sigma_trial + beta C : M, beta from f = 0.
For isotropic C, a circular potential (DruckerPrager, Mises) and a
cone or Mises criterion (dp, mc) with linear hardening the Lode angle
stays and f is linear in beta: one step, exact; it is _radial (now
only the local Newton's start). Measured on 21648 points: dp / mc
return 1.3 / 1.9 ms vs ~63 ms, with the tangent by AD 9-14 ms vs
~240 ms, agreeing to 5e-15 on the cone. Needs: a closed-form apex
(with H or Hk != 0 ~15 % of random points disagreed: apex-type
points the radial formula overshoots, undiagnosed), C isotropic known
at trace time (a concrete array; traced C, e.g. AD in E: the Newton
return), the Newton return kept for anisotropic C, other potentials,
nonlinear hardening. Old fempy (models/plastic/rmap.py) used the
general iterative variant with the continuum (non-consistent) tangent,
at the plastic points only.

Tried and rejected (2026-11-27), the general return's speed:
- the points split over CPU devices (xla_force_host_platform_device_
  count, the element axis sharded in _scatter and _at_points): the
  return alone 3-10x on physical cores (hyperthread siblings: 2-3x),
  but in the assembly the cross-device copies (the all-reduced
  scatter, resharding) cost 15-40 ms a call: newton's system at
  level 2 230 -> 73 ms, IMPL-EX no gain (its cheap calls slower).
- the small solves (10 x 10, batched): XLA's triangular solves on
  CPUs ~4 us a system (two with 9 right-hand sides: 170 of 350 ms of
  return + tangent at level 2); LAPACK's LU with the substitutions
  unrolled in array operations and a derivative rule reusing the
  factors: return + tangent 345 -> 104 ms, the system 15-30 % faster
  per call, but tracing 25-50 % costlier: the cylinder (fixed steps)
  19 -> 25 s, AD passes 30-40 % slower, newton runs +-40 % by their
  path (round-off flips the line search). An unrolled LU as well:
  compile 8-17 s.
- the cost of newton runs is elsewhere: away from the solution one
  evaluation ~1 s (at it ~40 ms): vmapped, every point iterates as
  long as the slowest (up to 50 local Newton steps with line
  searches). Next: the law evaluated only where it must iterate (an
  active set, 'where').
- the exit code 139 of some runs: a teardown race of the system MKL
  (TBB layer, loaded with numpy) with pypardiso's MKL (libtcm, hwloc)
  at exit, also at HEAD; the output complete.

Not in this plan: tension cut-off (Rankine) and caps (Cam-clay, cap
models), nonlinear hardening and softening, finite strain.
