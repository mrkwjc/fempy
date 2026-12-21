# Model: design note

Status: decided (2026-11-20): D1 (a), the model as the parameter
pytree; D2 ... D7 as recommended. D4 revised (2026-11-20, under
review): materials with properties, a physics model per field, effects,
`Coupled` (staggered now, monolithic later). D8 (2026-11-28):
regularization as wrappers over laws with state (`Delayed`, `Implex`,
`KelvinVoigt`), done 2026-11-28 (plasticity step 5d).

## 1. Purpose

`Model` is *what is solved*, `Analysis` is *how it is driven*
(decided, see ROADMAP).

- **Model**: an immutable pytree holding the physics: domain(s),
  materials per group, axisymmetry, constraints, loads, density,
  damping. It offers pure functions of explicit inputs (u, state, t):
  residual and tangent, mass and damping matrices, external load,
  one solve, the state update, and results such as stress. No mutable
  state, no time stepping, no files.
- **Analysis**: the driver. It holds the mutable things (t, u, v, a,
  state, recorded results), the integrator, step cutting, amplitudes in
  time, `write` / `preview`.

What it enables:

- `jax.grad` of an objective with respect to anything in the model
  (material constants and fields, load and Dirichlet values,
  coordinates), through `Model.solve`;
- one owner of the static structure (patterns, groups, kernels,
  constraint topology), so only arrays cross into compiled code (the
  argument overhead seen in the FWD profile, ~3-4 ms of ~19 ms per step);
- later, with a jittable newton: `jax.jit` / `jax.vmap` of
  `Model.solve` (FE² batches, parameter sweeps);
- reuse outside `Analysis`: an RVE as a `Model` called at every macro
  Gauss point, thermo-mechanics as physics models per field joined by
  `Coupled` (D4).

## 2. What moves from Analysis

| now in `Analysis` | goes to |
|---|---|
| `physics` (material, `{group: material}`, kernel + `params`) | Model |
| `axisymmetric`, automatic axis Dirichlet and its checks | Model |
| `constraints`, `fixed` | Model |
| `loads` (`Load`, `Dashpot`, `absorbing`) | Model |
| density (the materials' rho), `rayleigh`, `dampers`, Kelvin-Voigt dashpots | Model |
| `matrices()` (mass, damping), `external(t)` | Model (pure); Analysis caches the matrices |
| `stress`, `strain`, `mises`, `viscous_stress`, `strain_rate`, `reaction` | `Model.field(name, u, state, ...)`; `Analysis.field(name)` calls it with its current u, state |
| `dynamic=`, Newmark / GeneralizedAlpha | stays (becomes `integrator=`, step 2) |
| t, u, v, a, state, `step`, `run`, `cutback`, records, `write`, `preview` | stays |
| `solver`, `tol`, `maxiter`, `verbose` | stays (see D6) |

## 3. API sketch

```python
from fempy import Model, Analysis, Load, Dirichlet, GeneralizedAlpha, Material
from fempy import materials as M

m = Model(d, {"asphalt": Material(rho=2400.0, solid=M.Viscoelastic(...)),
              "base": Material(rho=2200.0, solid=M.KelvinVoigt(...)),
              "subgrade": Material(rho=1900.0, solid=M.KelvinVoigt(...))},
          axisymmetric=True,
          loads=[Load(plate, [0.0, -p], amplitude=pulse)],
          dampers=[absorbing("right", ...), absorbing("bottom", ...)])

fwd = Analysis(m, integrator=GeneralizedAlpha(0.8))     # primary form
fwd.run(times, record=["u", "v"])

Analysis(d, materials, constraints=..., loads=...)       # shortcut, kept:
                                                         # builds Model(...)
```

Pure functions of a model (u an nField, state the per-group material
state, a pytree):

```python
m.initial_state()                 # zeros of the materials' state shapes
m.residual(u, state, t)           # internal - external forces, nField
m.system(u, state, t)             # (r, K), what newton calls
m.mass(), m.damping()             # constant Matrices (or None)
m.external(t)                     # load vector at t (amplitudes a(t))
m.solve(u, state, t, **newton)    # one static solve from u -> u
                                  # (default: zero, the initial state)
m.update(u, state)                # the materials' state after a step
m.field(name, u, state)           # "stress", "strain", "mises", ...,
                                  # and the state entries by name
m.replace(...)                    # a copy with some parts changed
```

Integrators (step 2) work on these: an integrator builds the effective
system of a step from `m.system`, `m.mass()`, `m.damping()` and its own
carried quantities (v, a, the previous forces) and calls newton; the
Model does not know about time integration.

Example of a derivative (outside jit, as now through newton):

```python
def objective(m):
    u = m.solve(t=1.0)
    return deflection(u)
g = jax.grad(objective)(m)        # a Model-shaped gradient
g.materials["base"].material.C    # d objective / d C of the base
```

## 4. Decisions

### D1. How parameters are named and traced

- (a) **The model is the parameter pytree.** Its float leaves
  (material constants and fields, load and Dirichlet values,
  coordinates) are the parameters; static parts (topology, groups,
  kernels, amplitude functions, solver choice) are pytree aux data.
  `jax.grad(f)(m)` returns a Model-shaped gradient; a subset is chosen
  by the objective (close over the rest) or by a small filter helper.
  This is how materials and domains already behave (fempy `Pytree`:
  instance attributes are children unless listed in `_static`).
- (b) A named dict `params={"E_base": ...}` with materials referring to
  names. Explicit, but a second naming layer over objects that are
  already pytrees, and every new parameter needs wiring.

**Recommendation: (a).** Notes: `Domain` leaves are all floating point
(coordinates plus element shape-function tables; the topology is
static), so `jax.grad` over a whole model works; the element tables get
(unused) cotangents and could be made static later. `Dirichlet` and
`Load` are not pytrees yet: they become `Pytree` subclasses with values
as children and node sets, components and amplitude as static. Until
then (done 2026-11-29) Dirichlet values may be traced without being
leaves: newton reads them from the constraints on u's domain (a value
as a parameter, f(x) of traced coordinates) and its derivative rule
prescribes their tangent at their dofs; they are outside the model's
static key (no recompilation for a new value); `Application.check`
counts them with the leaves.

### D2. How terms are represented

- (a) **A list of terms** inside the model: material terms (group
  domain, material), kernel terms (domain, energy / weak kernel,
  parameters), load terms, dashpot terms. Each contributes to r and K,
  and optionally to the mass or damping matrix. `Model(d, physics, ...)`
  builds the list from today's arguments; an extra `terms=[...]`
  argument takes user terms (an elastic foundation, a contact penalty,
  a convection boundary).
- (b) One total-energy function. Simple and symmetric, but it cannot
  hold dashpots, history materials (the state is not an energy
  argument), non-symmetric terms or follower loads.

**Recommendation: (a)**, with the energy form allowed as one kind of
term (an energy kernel is already a term today).

### D3. History and the state

- The model is stateless: `m.solve(u, state, t) -> u`, `m.update(u,
  state) -> state` are pure; the state is a pytree (a tuple per group).
- The mutable sequence (accept a converged step, keep the state of the
  last converged one, cut steps) stays in `Analysis`.
- A pure `Model.step(carry, t) -> carry` for `lax.scan` comes with the
  jittable newton (step 4); not now.

**Recommendation: as above.** It keeps the current behaviour and leaves
the scan form for when it can actually be compiled.

### D4. Multi-field: materials, physics per field, effects, `Coupled`

Thermo-mechanics is required (ROADMAP); hygro-thermo-mechanics
(moisture) and consolidation (pore pressure) should fit the same
design. Revised 2026-11-20 (the first draft had coupling terms inside
single-field models, then a coupling matrix); under review.

**Design: laws are the constitutive relations; a material is a
substance: its laws (one per physics) and the parameters shared between
physics; a physics model per field takes from the materials what it
needs; couplings are dependencies of parameters on other fields
(`of`) or named effects; `Coupled` joins the physics models by field
name and chooses the solution strategy.**

```python
from fempy import (Material, Mechanics, Heat, Coupled, ThermalExpansion,
                   Convection, Fourier, of)

visco = Viscoelastic(C_inf, [(C1, tau1), (C2, tau2)], dt)    # at 20 °C

def asphalt_at(T):                  # the law at temperature T (WLF shift)
    a = 10 ** (-8.9 * (T - 20.0) / (110.0 + T - 20.0))
    return Viscoelastic(visco.C_inf,
                        [(C, tau * a) for C, tau in visco.branches], dt)

asphalt = Material(rho=2400.0, c=900.0, alpha=2e-5, T0=20.0,
                   solid=of("T", asphalt_at), heat=Fourier(1.2))
base    = Material(rho=2100.0, c=850.0, alpha=1e-5, T0=20.0,
                   solid=Elastic(isotropic(300.0, 0.35)), heat=Fourier(1.8))
layers = {"asphalt": asphalt, "base": base}

mech = Mechanics(d, layers, constraints=[...], loads=[...])  # solid, rho
heat = Heat(d, layers, constraints=[Dirichlet("bottom", 15.0)],
            loads=[Convection("top", h=20.0, T_inf=daily)])  # heat, rho c
pav = Coupled({"u": mech, "T": heat}, effects=[ThermalExpansion()])

an = Analysis(pav, integrator={"T": BDF(2), "u": Static()})
an.run(hours, record=["u", "T", "stress", "flux"])
```

#### Laws: constitutive relations

A law is a point function from the kinematic input to the stress or
flux, with its own parameters (numbers, tensors, fields: traced) and
internal variables (state):

- **solid laws**, base `Solid`: sigma, new_state = stress(eps, state),
  eps and sigma 3 x 3: `Elastic`, `Plastic`, `Viscoelastic`,
  `KelvinVoigt`, `Burgers`, `Maxwell` (today's `Material` subclasses);
  regularizations wrap them (`Delayed`, `Implex`, `KelvinVoigt`: D8);
- **diffusion laws**, base `Diffusive`: q, new_state = flux(g, phi,
  state), g the gradient as a 3-vector: `Fourier(k)` (heat), `Darcy(K,
  mu=1)` (porous flow), `Fick(D)` (species, moisture): named subclasses
  of one linear law q = -k g (k a number, a 3 x 3 tensor or a field),
  differing in parameter names and docs only; nonlinear laws (an
  unsaturated permeability, hysteresis) subclass `Diffusive`. Later,
  several species with cross-diffusion: a vector phi and a matrix D
  (a small extension of the same kernel).

**A law's dependence on its own quantities belongs inside the law**:
its strain (nonlinear elasticity), its internal variables (hardening,
damage: sigma = (1 - d(kappa)) C : eps with kappa = max equivalent
strain as a state entry, history and irreversibility included). `of`
reading the law's own state would be circular (or explicit from the
last step: step size dependent). Local softening damage is mesh
dependent; its regularization, gradient-enhanced damage (a second field
e_bar - l^2 lap e_bar = e: the diffusion kernel plus a volume reaction
term, coupled both ways), and phase-field fracture fit `Coupled`
(monolithic preferred).

#### Materials: substances

- `Material(**properties)`: one object per substance (per element
  group): its laws, one per physics (`solid=`, `heat=`, `flow=`,
  `diffusion=`), and the parameters used across physics or by effects
  (`rho`, `c`, `alpha`, `T0`, `beta`, `w0`, storage coefficients), as in
  Abaqus (*MATERIAL with *DENSITY, *ELASTIC, *CONDUCTIVITY, ...) or
  COMSOL (Materials node).
- Where a parameter goes: one that enters only one law's relation stays
  in the law (C, the relaxation branches, k); one used by storage,
  inertia or effects goes to the material, so it is written once (rho:
  the mass and the heat capacity rho c).
- The law slots are type checked: `solid=` takes a `Solid`, `heat=` a
  `Diffusive` (TypeError otherwise: `KelvinVoigt(Fourier(...))`,
  `heat=Elastic(...)`; a dashpot on a strain rate means nothing for
  heat).
- A material is a pytree (its values are traced, D1).
- `Model(d, law)` with a solid law directly (today's form) stays the
  single-field shorthand: `Material(solid=law)`.

#### `of`: parameters that depend on fields, position, time

`of(source, f)` (or `of((s1, s2), f)`) stands for a value computed at
each Gauss point by f from the sources' values there; it may stand for
any material parameter or law (f returns the law built at the point:
`asphalt_at` above, `heat=of("T", lambda T: Fourier(k(T)))`,
`rho=of("w", lambda w: 2100 + 300 * w)`), and for the values of loads
and boundary terms (h(T), T_inf(t)). Traced and differentiable; f is
static (another function compiles again). Sources:

- a field by its name: `"T"`;
- a derived quantity of a field: `"T.grad"`; for a mechanics field
  `"u.strain"`; a state entry of another physics' law: `"u.kappa"`
  (conductivity or permeability of cracked material; staggered: after
  that physics' step, in the order of the dependency graph); validity
  checked by the field's physics kind;
- reserved: `"x"` the position (a vector: (x, y[, z]), axisymmetric
  (r, z); graded materials, FGM: `of("x", lambda x: E0 * (1 + x[1] /
  h))`) and `"t"` the time.

Without `of` a value is fixed (in time: a number, a tensor, or a field
varying in space, as today).

#### Field names

- The names are the keys of `Coupled`, chosen by the user; they carry no
  meaning (the physics model behind a name gives it). `Coupled({"disp":
  mech, "theta": heat})` is the same problem as with "u", "T";
  `of("theta", ...)`, `"disp.strain"`.
- Free names are needed: two fields of one kind (fluid and solid
  temperatures of a porous medium, several species, double porosity).
- Strings, not model objects: the materials are defined before the
  models that are built from them (`Heat(d, layers)`), so `layers`
  cannot hold `of(heat, ...)`; `Coupled` resolves the names (an unknown
  name or a derived quantity the kind does not have: an error there).
- Conventions as defaults only: each physics has a default name
  (`Mechanics` "u", `Heat` "T", `Flow` "p", `Diffusion` "c"), effects
  default to them (`ThermalExpansion(u="u", T="T")`, renamed by
  arguments), `Coupled([mech, heat])` (a list) names the fields by
  them (an error if two coincide).
- Reserved: `"t"`, `"x"`; no dots in field names (the dot separates the
  derived quantities). Results of a coupled analysis go by the same
  names: `an.field("theta")`, `an.field("disp.strain")`.

#### Physics: one model per field

- `Model` subclasses, one per kind of field, each with its own
  constraints, loads and boundary terms, taking from the materials what
  it needs (missing: an error naming the group):

  | physics | default name | value | kernel | takes |
  |---|---|---|---|---|
  | `Mechanics` | u | vector | sigma : grad v, sigma of the solid law | `solid`, `rho` (inertia) |
  | `Heat` | T | scalar | -q . grad v, q of the diffusion law | `heat`, `rho`, `c` |
  | `Flow` | p | scalar | the same | `flow`, storage |
  | `Diffusion` | c | scalar | the same | `diffusion`, capacity |

- **One diffusion kernel** serves `Heat`, `Flow` and `Diffusion` (also
  electrostatics, steady current): the gradient a 3-vector (as the
  strain is 3 x 3), plane in 2D, axisymmetric times 2 pi r (no hoop
  term).
- Terms by the time derivative they act on (internal; the integrators
  only need this): u (stiffness), du/dt (damping, capacity), d2u/dt2
  (mass). Two linear kernels cover most of them:
  - volume coefficient times u . v: density (d2u/dt2), heat capacity
    rho c, storage, capacity (du/dt), reaction or an elastic foundation
    (u);
  - boundary coefficient times u . v (Robin), with normal / tangential
    parts for vectors: `Convection(where, h, T_inf)` (u, plus the load
    h T_inf), `Springs(where, k_n, k_t)` (u), `Dashpot(where, c_n, c_t)`
    (du/dt, as today).

  The materials' rho (the mass) and `dampers=` of today's `Model`
  become these terms. (The keywords `density=` of `Model` and
  `capacity=` of `Heat` / `Flow` / `Diffusion` are removed: the mass,
  the weight and the capacity come only from the materials -
  `Material(rho=...)`, rho c, storage, capacity, storage laws.)
- **Nonlinear boundary terms** (stage 1: a pavement surface needs
  them): a boundary flux as a function of the field (and of `of`
  sources), its tangent by AD as for the volume kernels: long-wave
  radiation eps sigma (T^4 - T_sky^4), with convection h (T - T_air)
  and absorbed solar radiation a q_sun(t): the surface energy balance.

#### Couplings

Two kinds:

1. **Dependencies through `of`**: a parameter or law of a physics
   depends on another field or its derived quantities (E(T), WLF, k(T),
   rho(w), the permeability of the volumetric strain, the conductivity
   of damage).
2. **Effects**: terms that need parameters of the materials and act
   between fields, listed explicitly in `Coupled(..., effects=[...])`
   (switchable, visible in the script):
   - `ThermalExpansion()`: eigenstrain alpha (T - T0) (alpha, T0 of the
     materials) in the solid;
   - `HygroExpansion()`: beta (w - w0);
   - `BiotStorage()`: the fluid content b tr eps (b: the materials'
     biot); `Content(on, of(...))`: any content term (done, 6.5b);
     `FreezingStorage()`: Coussy's water content of freezing pores
     (done, 7);
   - `EffectiveStress(p=...)`: the total stress - biot sum w_k p_k I
     (Terzaghi, Bishop chi(S), Coussy's liquid and ice pressures; done,
     6.5c);
   - later: thermoelastic and dissipative heating, Soret flux.

A physics combines its terms by a rule of its kind, and an effect
declares what it contributes, so misplaced effects are type errors:

| physics kind | combination | contributions |
|---|---|---|
| mechanics | sigma = solid(fields).stress(eps - sum eps*_j, state) + sum sigma_j | eigenstrain (thermal, hygro), added stress (Biot) |
| diffusion | q = law(fields).flux(g, phi, state) + sum q_j; source sum s_j | source (heating, Biot storage), flux (Soret) |

The eigenstrain enters the law's input (not the residual): correct for
viscoelastic and plastic laws (their state stores the mechanical
strain). Results of a physics (stress) include its couplings, so they
are taken from the coupled solution.

#### `Coupled`

- `Coupled({"u": mech, "T": heat, "w": moist}, effects=[...])`: field
  name -> physics model, or a **prescribed field** (an nField, or a
  function of t returning one: a measured temperature history, no heat
  model).
- The **dependency graph** comes from the `of` sources and the effects
  (T -> u, w -> u, w -> T). One-way (acyclic): the fields are solved in
  order within a step, exact. Cycles (two-way: thermoelastic heating,
  Biot): staggered fixed-point iterations within the step (tolerance,
  maximum iterations), or monolithic (stage 2).
- `Analysis(coupled, integrator={"T": BDF(2), "u": Static()})`: one
  sub-analysis per field with its own integrator, stepped in the order
  of the graph; step cutting cuts the whole coupled step. Results by
  name from the physics that has it ("stress" from u, "flux" from T);
  a name in several: "T.reaction".
- Low-level, for custom loops: `model.with_fields(T=T)` (a model with
  the coupling fields set), `model.solve(..., fields=)`.
- Same mesh first: all fields on one domain, the coupling fields
  evaluated at the Gauss points of the other physics.

#### Coupling matrices

**Staggered: none.**

- Each physics is solved with its own tangent K_ii at the other fields'
  current values; dependencies through `of` are in it (K_uu of the
  asphalt with E(T) at the given T).
- The coupling enters the residual only (the thermal eigenstrain changes
  r_u at fixed T); d r_u / d T is never assembled.
- Iterated staggered steps converge with the coupling strength: the
  error falls per pass by about ||K_uu^-1 K_uT K_TT^-1 K_Tu||; one-way
  coupling: one pass, exact.
- Derivatives see the coupling anyway: in `jax.grad` through ordered
  solves, the u solve's VJP returns a cotangent on T (a matrix-free
  product with K_uT^T by AD of r_u), which flows on into the heat solve;
  exact, nothing assembled.

**Monolithic: the block Jacobian**, one newton for all fields:

```
[ K_uu  K_uT ] [du]     [r_u]
[ K_Tu  K_TT ] [dT] = - [r_T]        K_ij = d r_i / d u_j
```

- Off-diagonal blocks by AD: the `of` sources and the effects read the
  other field at the Gauss points by its shape functions (T, grad T,
  eps), so AD of row i's element kernel with respect to field j's
  element values gives an element block (dofs of i x dofs of j),
  assembled like today's tangent, rectangular. A state entry read
  across physics ("u.kappa") is differentiated through that law's state
  update (the same point function).
- Rate and inertia couplings are blocks too: the Biot storage b tr(d
  eps/dt) in the p row, thermoelastic heating T0 alpha tr(d eps/dt) in
  the T row, the dynamic u-p mass. K, C and M may each have
  off-diagonal blocks (the classification by time derivative holds per
  block).
- Per-field integrators in one step: block (i, j) of the effective
  matrix is K_ij + c_j C_ij + m_j M_ij with c_j = d(du_j/dt) / du_j and
  m_j = d(d2u_j/dt2) / du_j of field j's integrator (the column's): BDF
  for p and generalized-alpha for u in one coupled step.
- Sparsity: one mesh, one element type: every block has the element
  connectivity mapped to dofs of i x dofs of j; one stacked pattern with
  field offsets, cached as `Pattern`. Different interpolations (quad8 u,
  quad4 p) change only the element dof lists: the same rectangular
  assembly.
- Symmetry: generally non-symmetric even with symmetric diagonal blocks
  (thermoelastic K_uT != K_Tu^T): PARDISO non-symmetric, SuperLU; not
  CG. Biot u-p can be made symmetric indefinite by a sign convention.
- Scaling: rows in different units (N and W, Pa and K): newton needs a
  tolerance per field (one residual norm means nothing), and the matrix
  may need diagonal block scaling for its conditioning.
- Newton on stacked unknowns: a dict of nFields, the constraints per
  field mapped to the stacked dofs: the main change to newton (fits the
  jittable newton work).

**Stage 1 requirement, so that stage 2 needs no redesign:** the kernels
read the coupling fields as nodal values interpolated at the Gauss
points inside the kernel (not values computed outside it, e.g. a gField
of T prepared beforehand). Then stage 2's K_ij is one more argument of
the element jacobian, and the kernels, laws, `of` and effects stay as
they are; what stage 2 adds is the rectangular assembly, the stacked
newton with per-field tolerances, and the per-field integrator
coefficients.

#### Target couplings (a check of the design)

The design is meant for coupled problems in general, not for heat
alone. Each row: the fields, what goes through `of`, the effects, the
coupling blocks (strength), the strategy and stage.

| coupling | fields | `of` | effects | blocks, strength | strategy, stage |
|---|---|---|---|---|---|
| thermo-mechanics (pavement) | u, T | E(T), WLF shift | `ThermalExpansion` | K_uT; one-way | ordered, 1 |
| thermoelastic / dissipative heating | u, T | as above | + heating sources in T (tr(d eps/dt), sigma : d eps_p/dt) | K_uT, C_Tu; two-way, weak | iterated (adiabatic split stable, isothermal not) 1; monolithic 2 |
| hygro-mechanics (drying shrinkage, swelling) | u, w | E(w), D(w) | `HygroExpansion`; later drying creep (Pickett: u reads dw/dt) | K_uw; one-way | ordered, 1 |
| hygro-thermal (building materials, pavements) | T, w | D(T, w), k(w), c(w) | latent heat of evaporation (source in T), Soret flux | two-way, weak | iterated, 1 |
| poro-mechanics (Biot consolidation) | u, p | K(tr eps) | `EffectiveStress` (-b p I in u), `BiotStorage` (b tr(d eps/dt) in p) | K_up, C_pu; two-way, strong | iterated by the fixed-stress split (unconditionally stable; the drained split is not) 1; monolithic u-p 2 |
| unsaturated soils (subgrade) | u, p | K(S), Bishop chi(S) | `EffectiveStress` with chi(S) p | two-way | as Biot; needs storage laws (retention S(p), hysteresis) |
| thermo-hydro-mechanics (frost heave, asphalt moisture damage) | u, T, p | K(T), ice content | expansion, effective stress, ice formation source | T -> p, p <-> u | T ordered, p-u iterated 1 / monolithic 2 |
| chemo-mechanics (swelling, carbonation, ASR, chlorides) | u, c | D(c), E(c) | chemical expansion beta(c); reaction as a volume (reaction) term | one-way mostly | ordered, 1 |
| electro-thermal (Joule heating) | phi, T | sigma_el(T) | Joule source sigma_el abs(grad phi)^2 in T (reads "phi.grad") | two-way, weak | iterated, 1 |
| electro-mechanics (piezoelectricity) | u, phi | - | `Piezoelectric`: e^T grad phi in sigma, e : eps in the electric displacement | K_u-phi, K_phi-u; linear, strong, indefinite | monolithic, 2 |
| gradient-enhanced damage | u, e_bar | - | e(eps) as the source of e_bar (reads "u.strain"); d(kappa(e_bar)) in the solid | two-way, strong, softening | iterated 1 (slow near the peak); monolithic 2 |
| phase-field fracture | u, phi | - | degradation g(phi) of the solid; driving force: history max psi+ (reads u) | two-way, strong | alternate minimization (iterated) 1, the standard robust scheme; monolithic 2 |

Electrostatics (phi) is a `Diffusion`-type physics (permittivity as
k); e_bar and the phase field are diffusion kernels with a volume
reaction term (e_bar - l^2 lap e_bar = e).

#### Freeze-thaw of concrete under load (target)

Cyclic freezing and thawing of water-saturated concrete under a
mechanical load: ice forms in the pores, the pressures crack the
matrix, damage accumulates over the cycles. Fields: T (heat with the
latent heat of ice), p (liquid pore pressure, Darcy), u (mechanics
with damage), e_bar (nonlocal equivalent strain, gradient damage). The
physics it needed is general (`fempy.freezing`, the coupling effects,
the damage laws).

What it requires beyond the stage 1 list (found by this check):

- **storage laws with state**: the stored quantity of a diffusion physics
  as a law, m(phi, state), with internal variables and hysteresis:
  the enthalpy with ice content (freezing), moisture retention curves of
  unsaturated soils (S(p) with wetting / drying hysteresis), adsorption
  isotherms. The diffusion law gets a storage part (flux and content);
  the default content is the material's capacity times phi (today's
  constant matrix). BDF uses (m(phi) - m(phi_n)) / dt (generalizes the
  H(T) item of "Changing properties");
- **rates of another physics' state as sources** ("T.ice" and its
  change over the step: the expelled water in p): staggered: from the
  heat step; monolithic: through the state update (AD). Done (6.5b) as
  content terms: the quantity enters the content, its rate comes from
  BDF on the content;
- **effective stress with several pressures** and saturations
  (`EffectiveStress` taking a list of (b, saturation, pressure)). Done
  (6.5c): `EffectiveStress(p={"pl": w_l, "pi": w_i})`, the weights `of`
  the saturations;
- **anisotropic, damage- and strain-dependent permeability** (`of`
  returning a tensor from "u.strain", "u.damage");
- **fatigue damage** law (accumulation per cycle) with the gradient
  regularization (e_bar field: two-way, strong). Done (6.5d): `Damage`
  (fatigue=), the e field by Diffusion + `Reaction`, Aitken relaxation;
  staggered sweeps grow fast in deep softening (see the notes);
- **strategy**: T first (the mechanical feedback on T is small: the
  pressure dependence of the melting point, damage in k), then p, u,
  e_bar together: strongly two-way: iterated (fixed-stress for p-u;
  slow near damage localization) in stage 1, monolithic in stage 2;
- **cost of many cycles** (hundreds, each with many steps): the heat
  solution of a cycle is reusable while damage barely changes k (a
  prescribed T); cycle jumping (extrapolating damage over cycles) is
  out of scope for now.

Salt scaling (deicers: salt changes the freezing point and adds a
concentration field c) would be one more diffusion physics (c) with
`of` dependencies; out of scope unless needed.

#### Implementation notes (stage 1, 2026-11-20)

- `of` and the effects need no change of the kernels: a law that reads
  coupling inputs is wrapped in a bound law (`BoundSolid`,
  `BoundDiffusive`) carrying the inputs as field attributes, so the
  assembly passes their values at the Gauss points as for any field
  parameter; the bound law builds the law of `of` at the point, applies
  the eigenstrains and the step's dt. Sources naming the own field are
  read from the kernel's arguments (implicit: in the tangent).
- Values of other fields enter as nFields (interpolated by the
  assembly), derived quantities (T.grad, u.strain) and state entries as
  gFields computed from the other physics' solution. For stage 2 the
  assembly moves this into the element function (to get K_ij); laws,
  `of` and effects stay as they are.
- A law built by `of` is evaluated abstractly (`jax.eval_shape`) when
  bound: its kind is checked and its state shapes read.
- `Coupled` binds the physics by name (`Model.named`, `with_effects`,
  `with_fields`); `Analysis(coupled)` is a `CoupledAnalysis`: one
  Analysis per field (own integrator, no own step cutting), stepped in
  the order of the dependencies; a cycle iterates all fields (block
  Gauss-Seidel, from the step's start each pass) to `tol`; the coupled
  step is cut as a whole.
- `of` in densities, capacities, loads and boundary-term coefficients
  (6.3c) is evaluated at the Gauss points of its domain when used (from
  the coupling inputs, "x", "t"; a product of factors such as rho c);
  Analysis reassembles the mass / capacity and rebuilds the load vectors
  each step only when they depend on fields or the time (compiled, one
  function per model structure). Derived
  quantities and state entries (given at the volume's Gauss points) are
  not available on boundaries. The own field there is an error for now:
  c(T) is a storage law (6.5a), h(T) needs a nonlinear boundary term.
- Storage laws (6.5a): `Diffusive.content(phi, state)` -> (m,
  new_state), optional; the flux sees the state content returns. The
  model assembles int m v dV and its tangent over the groups of storage
  laws (`Model.storage`; their content replaces the capacity there, a
  group of neither in a model with capacities is an error, checked when
  an `of` is bound); BDF carries the content vectors of the last two
  steps (dm/dt = c0 m(u) + b1 m_n + b2 m_nn: the content is conserved to
  the newton tolerance), and Analysis turns on newton's line search
  (Armijo backtracking on the residual norm) for such models: Newton
  cycles on sharp capacities (a narrow freezing range) without it.
  Laws: `Freezing` (enthalpy C (T - Tf) - L S, the ice saturation S a
  state with a freezing range and a supercooling hysteresis band, C
  and k between unfrozen and frozen values), `VanGenuchten` (Richards
  equation, Mualem's kr, the saturation a state). Result 'content'
  (also capacity * u in other groups).
- Anisotropic damage and the ice pressure (6.5e):
  `AnisotropicDamage` (same parameters as Damage) keeps a damage tensor
  D: sigma = Phi (C : (Phi eps Phi)) Phi, Phi = (I - D)^(1/4) (energy
  equivalence: symmetric secant stiffness; D = d I gives (1 - d) C).
  Each increment of Damage's scalar damage (softening, fatigue) goes
  along N = sum (<eps_i> / eps_max)^2 n_i n_i, the tensile principal
  strains: tension damages its axis, compression the lateral ones
  (cracks parallel to the load), an isotropic C becomes anisotropic;
  "u.damage" is the tensor (an anisotropic permeability along the
  cracks: K0 (I + a (tr D I - D)), as the cubic law of crack planes).
  Tensor functions `T.sym_function(A, f)` and `T.positive_part` (in
  fempy.tensor, pointwise): eigh with a custom derivative by divided
  differences (Daleckii-Krein), finite where
  eigenvalues repeat (D = 0 at the start), where eigh's derivative is
  NaN; N's derivative includes the moving lam_max (a kink where the
  largest tensile strains are equal). Not yet: crack closure under
  compression (unilateral effect), a tensorial nonlocal field.
  `EffectiveStress(p=[(pressure, weight), ...])` takes pressures as
  `of` expressions: Coussy's liquid and ice pressures with p_i = p_l +
  ds <Tf - T> (`ice_pressure`: Clapeyron, the ice-liquid capillary
  pressure of curved interfaces, ds = rho_i L / Tf = 1.12 MPa/K; the
  Freezing curve S_i(T) is the ice-liquid retention curve under it).
  With the liquid content (Content: Powers' expulsion) and BiotStorage,
  an undrained frozen specimen gives p_l > 0 for a stiff skeleton
  (expulsion wins) and p_l < 0 for a soft one (the ice pressure opens
  the pores: cryo-suction), both exactly the closed form. Coupled now
  solves the fields ahead of a cycle once per step (T before the p-u
  iterations) and iterates (and relaxes) only the rest.
- Damage (6.5d): `Damage(C, kappa0, alpha, beta, e=None, k, nu,
  fatigue=(c, m, lam))`: sigma = (1 - d) C : eps, history kappa = max
  e, exponential softening (Peerlings), fatigue dd_f = c exp(lam d_f)
  e^m <de> on the increases of e (each cycle adds, below the static
  threshold too), d = 1 - (1 - d_s)(1 - d_f); state kappa, e_old,
  fatigue, damage ("u.damage" for other physics). e: the local
  `equivalent_strain` (de Vree's modified von Mises, finite derivative
  at zero) or the nonlocal field given by `of("e", ...)`. The nonlocal
  field e - l^2 lap e = eps_eq needs no new kernel: Diffusion with
  Fick(l^2) and `Reaction(1.0, of("u.strain", equivalent_strain))` (a
  volume Robin term: int coef (u - value) v dV; the source through `of`
  in a load, 6.3c). Checked: one weak element, the local law's force
  past the peak changes by a third between 10 and 20 elements (40:
  snap-back, newton fails), the gradient law's by 0.3 % (20, 40). The
  staggered u-e sweeps: 2 before the peak, 50-100 just past it, and in
  deep softening thousands (11 000 in one step): the monolithic Coupled
  of stage 2 is needed there. `Coupled(relax="aitken")` relaxes all
  fields of a sweep by one dynamic Aitken factor (each field scaled by
  its size; relaxing only the last field fails when the iteration
  carries another field's previous iterate, as the fixed-stress
  'p.previous'): half the sweeps for gradient damage, 9 against 15 for
  consolidation.
- Poromechanics (6.5c): `EffectiveStress(u, p, biot)` adds the pore
  stress -biot sum_k w_k p_k I to the solid law's stress (a `PoreStress`
  in the bound law, after the law: the law sees the effective strain;
  'stress' is the total stress); p a field or a dict field -> weight
  (numbers, `of` of saturations: "p.saturation", "T.ice"). With
  `BiotStorage` the u-p coupling is two-way: Coupled iterates. The
  plain (drained) split does not contract for stiff fluids
  (incompressible: factor 1); `BiotStorage(fixed_stress=beta)` adds
  beta (p - p_prev) to the content, p_prev the previous iterate (a new
  source suffix ".previous": the value of the field at the last
  iteration, or at the start of the step; no ordering dependency), and
  the cyclic order puts such a field first (the fixed-stress split: p
  with the mean stress frozen, then u). beta=True: biot^2 / K_d, K_d =
  lambda + 2 mu / d of the elastic law in the domain's dimension (or
  the material's K): stable; measured on the Terzaghi column, 14-24
  iterations per step against 4 with biot^2 / (lambda + 2 mu) (the 1D
  optimum), so the best beta depends on the problem. Terzaghi matches
  the series solution (p and the settlement, 3e-3 with 48 BDF2 steps).
- Content terms (6.5b): rates of other fields' quantities enter a
  diffusion physics through its content, not as rate sources: the
  fluid content S p + b tr eps (`BiotStorage`, b the material's biot),
  the water expelled by ice (`Content("p", of("T.ice", f))`). BDF on
  the content differentiates them with the field's own rate (the same
  order, exact for linear histories, conserved); a rate source
  (x_n+1 - x_n) / dt would be first order and not conserved. They add
  to any law (the bound law: 'stores' = has a content, 'replaces' =
  its law's content replaces the capacity; plain laws keep the
  capacity). The initial content is taken when the Analysis is made,
  from the inputs at the start (Coupled rebinds the model to those of
  the step's end before each step). Rate sources of quantities not
  conserved (dissipation, the heat of hydration rate) remain for the
  two-way effects.
- Convergence (6.5a'): newton's former test, |r| <= tol max(1, |r0|),
  is absolute for residuals below 1 (K = 1e-5 m/s: the content kept
  only to a relative 2e-5). A Model's system now also gives the force
  scale a of its residual (`Model._scaled_system`: per dof the sums of
  the absolute element contributions of the laws, boundary terms and
  loads; the integrators add |C v|, the storage rate, the inertia), and
  newton converges when |r| <= tol |a| (a: the maximum over the
  iterations), or at round-off, 100 eps | |K| |u| | (all terms vanish:
  a steady state without flow), at most that of the start (a singular K
  at a limit load: |u| ~ 1e12, the round-off would swamp the loads);
  `local`: or tol times the largest force (a start u = 0 has none: a
  closed, undrained body, monolithic, never passed). The terms of a field do not vanish one
  by one (only their sum), so one test per field with a scale from all
  its terms; `local=True` tests each dof (dry soil, soft layers: small
  residuals next to large ones elsewhere). Systems returning (r, K)
  keep the former test. A monolithic Coupled (stage 2) gives one scale
  per block (field): each block its own test.
- Sweeps of a staggered cycle: each solve goes from the start of the
  step. Where that passes newton's test (a pressure that has decayed:
  its change is below the accuracy of the displacement), the solve went
  back to it, from a better value of the sweep before, and the sweeps
  cycled. Now: from the second sweep at least one solve (newton's
  `least`); the change of such a field is not counted; nor is round-off
  of a field's largest value over the steps (from their starts: the
  sweeps of a step that diverged are no measure; saved with the
  analysis).

#### Stage 2 plan: monolithic `Coupled` (6.6, 2026-11-21, for review)

Why now: the staggered splits stop at the onset of softening (the
drained tangent stiffness falls to zero, no fixed-stress beta helps;
gradient damage needs thousands of sweeps), which limits the
freeze-thaw target to damage below the static threshold; a step makes
~40 newton iterations (7 sweeps x 3 fields x 2), each paying the fixed
cost of a call; derivatives of coupled results need the coupled
tangent. Expected: 3-6 newton iterations per step instead of ~40
(~3-6x faster on small and medium meshes), convergence through
softening, derivatives through one newton (the existing AD of newton).

**User API** (no change of the physics, laws, `of`, effects):

```python
cpl = Coupled({"T": heat, "p": flow, "u": mech, "e": nonlocal_},
              effects=[...], scheme="monolithic")
Analysis(cpl, integrator={"T": BDF(2), "p": BDF(2), "u": Static(),
                          "e": Static()})
```

- `scheme="staggered"` (default, today) or `"monolithic"`: each cycle of
  the dependency graph (a strongly connected component: p, u, e) is
  solved as one system; the fields ahead of it (T) stay ordered,
  solved once per step (one-way: exact).
- Integrators: one per monolithic block. Fields without rate terms (u,
  e: Static) take the block's transient integrator (no rows of theirs
  have capacity or content: the same equations); two different
  transient ones in a block (BDF(1) and BDF(2), Newmark and BDF) are an
  error for now (per-column coefficients later, see Coupling matrices).
- `BiotStorage(fixed_stress=...)` is ignored in a monolithic block (its
  term vanishes at convergence; no previous iterate). `relax` and
  `maxiter` of the sweeps do not apply.
- Cross-physics state entries ("u.damage" read by p) are lagged inside
  the block's newton: their value from the current iterate, no
  derivative block (the law's state update would have to run in the
  other kernel); newton then converges linearly in that coupling only
  (weak in the targets: K(D)). Values and derived quantities of fields
  (p, "u.strain", "e") get exact blocks. Exact state blocks later
  (6.6f) without redesign: the input is then computed in the reading
  kernel by the other law's state update at the point (its law and old
  state passed as parameters, its strain from its nodal values), AD
  gives the block; worth it for strong state couplings (T in the block:
  "T.ice" drives p and u; phase-field history), about even for weak ones
  (one more evaluation of the other law per iteration against 1-2
  newton iterations saved).

**Equal interpolation first: the block as one vector field.** All
fields on one mesh with the same elements: the stacked unknowns are one
nField with k = sum k_i components per node (u: 2, p: 1, e: 1 -> 4).
Then the existing parts serve as they are: block-CSR `Matrix` with k
dofs per node, newton, Dirichlet by `comps` (each field's constraints
mapped to its component offsets), the force scale per dof (`local=True`
by default: rows in different units), BDF on the stacked content.
Different interpolations (Taylor-Hood) need dofs on a subset of nodes:
6.6e.

Steps (each its own commit, approved one by one):

- **6.6a Coupling inputs inside the element function, cross blocks by
  AD.** Today "u.strain", "T.grad" are gFields computed outside the
  kernels (`with_fields`), contrary to the stage 1 requirement. New:
  the weak kernel of a bound law gets the coupling fields' nodal values
  interpolated at the point (value, gradient; strain by `_strain3`,
  axisymmetric hoop strain included) and builds the inputs from them;
  the staggered path passes the other fields' nodal values (results
  unchanged). Each input is a recipe evaluated in the element function
  (value, gradient, strain; later: the state of another law, 6.6f), so
  new kinds of inputs stay in one place. A rectangular tangent `cross_tangent(d, material, u, w)`:
  the element matrix d r_i / d w_j by AD of the point function (test
  functions of field i, trial of field j; one mesh: the same
  connectivity). Content terms (BiotStorage, Content) the same on the
  content kernel (their block enters as c0 dm_i/dw_j). Boundary terms
  and loads with `of` of other fields: their blocks too. Tests: each
  block against finite differences of r_i (EffectiveStress with the ice
  pressure, BiotStorage, Reaction of "u.strain", a solid `of("e")`,
  ThermalExpansion with T in a block, axisymmetric). Done: `assembly.PointInput`
  (a parameter computed at the point from a field's value and gradient
  by at(w, gw, x); the integrand calls it, so AD sees through it),
  `assembly.cross_tangent` (rectangular blocks, `Matrix` with (ki, kj)
  blocks), `materials.Input` (value / grad / strain; `ongauss` for the
  results), `Model._input` builds them in `_bind` (state entries of
  other physics and numbers stay given), `Model._cross_tangent(u, state,
  name, t)` (laws and loads whose `of` read the field: -a(t) d f /
  d field) and `Model._cross_content` (content terms). Each kernel
  differentiates only the inputs it reads (a flux law of T has no
  content block of T). Staggered results, timings and FWD unchanged.
  Not differentiated yet: boundary-term coefficients of fields
  (Convection h of T, Radiation), state entries of other physics
  (lagged; 6.6f).
- **6.6b Solver scaling for mixed units.** A block matrix has rows of
  ~1e10 (u, Pa) next to ~1e-16 (p, Darcy in m^2 / (Pa s)): the global
  scaling (to max 1) cannot fix that. Symmetric diagonal (Jacobi)
  equilibration D^-1/2 K D^-1/2 before PARDISO / SuperLU (the solution
  scaled back), for any matrix: single-field problems gain too.
  Non-symmetric PARDISO for the blocks (K_up != K_pu^T in general).
  Tests: a two-block system of mixed units; the existing solver tests. Done:
  `_equilibrated` (s_i = 1 / sqrt|a_ii|, rows without a diagonal by
  their largest entry) in Pardiso (replaces the global scaling to
  max 1; the scaled matrix kept with the factorization: no cost on
  solve-only calls, FWD unchanged) and SuperLU; a saddle point with
  rows of 1e10 and 1e-16 solved to rounding (symmetric PARDISO failed
  without it).
- **6.6c The monolithic block as a model.** A composite model
  (`Monolithic`, internal) presents the Model interface that Analysis
  and newton use: `zero()` (the stacked nField), `system` /
  `_scaled_system` (the diagonal blocks from each physics as today, the
  cross blocks of 6.6a, assembled into one k-block Matrix), `update`,
  the state (a tuple per physics), `storage` / `damping` / `mass`
  (stacked; zero rows for fields without), loads and constraints
  (stacked by component), `field(name)` (results by name from the
  physics that has it). So `Analysis` and newton (and its AD) work on it
  unchanged; `CoupledAnalysis` steps a block like one field (one
  sub-analysis, step cutting of the whole coupled step as now). Tests:
  Terzaghi monolithic = staggered (to the tolerance) in few iterations;
  undrained Biot (content) exact; the gradient damage bar deep past the
  peak (staggered fails there), mesh objective; jax.grad of a coupled
  result through the step against finite differences. Done: fempy/_monolithic.py
  (`Monolithic`: the Model interface of Analysis over the stacked
  unknown; the fields' inputs from the iterate rebound inside the
  compiled system; loads reading the block's fields recomputed there
  too (an external vector of the step's start froze them); the
  Dirichlet constraints stacked by component (cached: static data);
  `FieldView` per field, the models bound at the solution once per
  step), `Coupled(..., scheme="monolithic")` (`units`: the strongly
  connected fields one block, the others alone, in dependency order),
  `CoupledAnalysis` steps the units once each (blocks: local=True,
  linesearch). Results: Terzaghi as staggered in 95 newton evaluations
  instead of 886; the gradient damage bar past the peak 66x faster (40
  elements: 5.6 s, staggered 369 s), mesh objective; the freeze-thaw
  model identical, 2.5x faster (45 s against 111 s); jax.grad through
  monolithic steps = finite differences. Found and fixed on the way:
  PARDISO's symmetry test was relative to max|A| (a block with u rows
  ~1e11 counted as symmetric, its p-u coupling dropped: O(100) wrong
  steps), now on the equilibrated matrix; the kept-factorization test
  (`_close`) entrywise; refinement residuals in the equilibrated rows;
  newton's line search in local mode measures each dof by its
  tolerance, the trial and the start on the larger of their scales,
  and takes the full step where no decrease exists along du (a kink at
  the start: the equivalent strain at zero strain); `_cut` / `_input`
  compare domains structurally (models rebuilt apart in compiled
  code); `_scaled` with traced load constants. Softening blocks need
  more newton iterations than the default 20 (the history max(kappa, e)
  switches branches): maxiter=60 in the tests.
- **6.6d The payoff.** The freeze-thaw model with static softening
  (the threshold restriction lifted), timings against staggered. Done:
  monolithic by default (maxiter=60), the same results as staggered, 95 s against 345 s.
- **6.6e Different interpolations (Taylor-Hood).** Plan (2026-11-21,
  for review):
  - *A lower-order domain on the same nodes:* `d.linear()` of a
    quadratic domain (quad8, quad9, tria6, hex20, tet10): the same
    coordinates and node numbering, each element's corner nodes, the
    linear element (quad4, tria3, ...) with d's quadrature degree (the
    same Gauss points) and the same groups (element, node and face
    groups; a face group keeps its faces, their corner nodes). The
    midside nodes are not used by its elements: no matrix entries
    there (the existing rule: unused nodes are fixed), nothing
    changes in newton or the solvers.
  - *Physics on it:* `Flow(d.linear(), mat, ...)`: p linear, u
    quadratic on d (Taylor-Hood quad8 / quad4: Q2s-Q1, the pair of the
    usual Biot codes; tria6 / tria3: P2-P1). Coupled accepts physics on
    d and on d.linear() (one node set: "compatible" domains, same
    elements in the same order); the prescribed fields and results by
    name as now.
  - *Inputs across interpolations:* an Input keeps its field's own
    domain and is evaluated with that domain's element functions at the
    receiving kernel's Gauss points (the same natural points: the same
    quadrature, the elements aligned); groups: the source cut to the
    same elements. The cross block d r_i / d u_j: test functions of i
    (n_i nodes), trial functions of j (n_j nodes), element blocks n_i x
    n_j, scattered into the pattern of the higher-order domain (its
    element node sets contain the lower ones). The geometry: each
    domain maps with its own nodes (straight-sided quadratic elements:
    the same; curved: the linear one is the chord: documented).
  - *Monolithic block:* the stacked unknown on all nodes (k = 4 per
    node), the p dofs of the midside nodes fixed (unused by p's
    domain), the stacked pattern that of d.
  - *Results:* a field on d.linear() returned (field, run's records,
    write) with its midside values interpolated from the corners (the
    unknown itself keeps zeros there).
  - *Tests:* d.linear() (nodes, groups, faces, quadrature); a Flow on
    d.linear() = a Flow on the quad4 mesh of the same corner nodes;
    cross blocks against finite differences (mixed n_i x n_j); Terzaghi
    with quad8 / quad4 against the series at early times (dt << h^2 /
    c_v), where equal order oscillates (an oscillation measure);
    monolithic = staggered.
  - *Not covered:* quad9 / quad4 with a bubble, discontinuous pressures
    (P2-P0), hex27; fields on a subset of the elements (a later step).
  Done: `Domain.linear()` (cached on the topology, `complete(u)`,
  `compatible`), `assembly._source` (an input on its field's own
  domain), mixed `cross_tangent` (n_i x n_j blocks, `Pattern.lookup`
  into the higher-order pattern), `Model._input` / `_cut` across
  compatible domains, `Coupled` on compatible domains (its domain the
  quadratic one), `Monolithic` (the stacked pattern of the quadratic
  domain, the unused p dofs fixed), results completed at the midsides.
  Found: 1D Terzaghi does not show what Taylor-Hood is for. Its
  early-time overshoot near the drained boundary is the time-step limit
  of transient consolidation (Vermeer and Verruijt: dt above about h^2 /
  (6 c_v) of the pressure mesh), stricter for linear p (twice the node
  spacing of quadratic). The inf-sup instability shows in 2D near the
  undrained limit: a strip footing on a drained block, the first step
  dt = 1e-6: Taylor-Hood at 12 x 12 within 3 % of 24 x 24 at interior
  points, equal order at 12 x 12 off by more than half (0.12 against
  0.44 under the load), and the equal-order staggered split fails
  there; monolithic = staggered for Taylor-Hood.
- **6.6f (optional, when a strong state coupling needs it) Exact
  cross-physics state blocks:** the "state of another law" recipe (see
  above); measured against the lagged form first.

Risks: compile time (bigger kernels; AD over the other field's element
values); the conditioning of indefinite blocks (6.6b; an iterative
solver would need block preconditioners: fixed stress is the standard
one, later); lagged cross-physics states slowing newton where they are
strong; memory of the k-block matrix on fine meshes (k^2 per block).

#### Changing properties, density and volume

- A matrix whose coefficient depends on a field (rho(w), c(T)) is
  reassembled when the field changes (staggered: once per step);
  constant ones are assembled once, as now.
- Heat capacity as the stored quantity: d H(T)/dt with H = int rho c dT
  (enthalpy) instead of rho c dT/dt. It conserves energy when c depends
  on T and takes latent heat; BDF uses (H(T) - H(T_n)) / dt (order 2:
  the same weights on H), tangent H'(T) / dt. Constant c is the
  matrix case of today. Done as storage laws (6.5a).
- Small strain: all quantities refer to the initial configuration, so
  rho0 dV0 is constant (mass conservation) and deformation changes
  neither the mass matrix nor the capacity. Changes come from other
  fields (rho(w), the porosity of tr eps), i.e. couplings. Volume and
  density changes of the deformation itself belong to finite strain
  (Lagrangian forms: rho0, k pulled back), later.

#### Porous materials (planned, 2026-12-15)

A `Material` is a flat container. The porosity, the storage coefficient
and the Biot coefficient of a porous substance are given separately, and
nothing ties them together:
- a misspelt name (`porosty=`) passes silently;
- `replace(porosity=...)`, or a derivative with respect to the porosity,
  leaves a storage computed by hand unchanged.

`Darcy(K, mu, weight)` stays as it is: the porosity does not enter the
Darcy flux.

`PorousMaterial(Material)`:
- the primary parameters are named in its signature: the porosity n, the
  permeability k with the viscosity mu_f, the bulk moduli K_f (fluid)
  and K_s (grains), the densities rho_s and rho_f. The laws (`solid=`,
  `flow=`, `heat=`) are given as in `Material`;
- the derived parameters are computed on access, not stored, so that
  `replace()` and `jax.grad` with respect to n stay consistent; a value
  given explicitly overrides the derived one:
  - the storage 1/M = n / K_f + (b - n) / K_s;
  - the Biot coefficient b = 1 - K_d / K_s (K_d from the solid law);
  - the saturated density rho = (1 - n) rho_s + n rho_f;
  - the Darcy weight rho_f g;
  - later, the mixture rules of heat (conductivity, rho c);
- `Material.get` finds them (it reads `__dict__` today);
- `BiotStorage`, `EffectiveStress` and `FreezingStorage` read the same
  names; today each has its own defaults.

The porosity of the solution: n changes with the volume of the skeleton
and with the pore pressure. In small strain, linearized (Coussy):

- the Lagrangian porosity phi = phi0 + b tr(eps) + (p - p0) / N, with
  1/N = (b - phi0) / K_s;
- with incompressible grains (b = 1, 1/N = 0), phi = phi0 + tr(eps);
  the Eulerian porosity is then n ~ n0 + (1 - n0) tr(eps).

Plastic dilatancy enters through the total strain tr(eps), so it is
covered. The porosity is given as a number (constant), as `"biot"` (the
linear law above) or as an `of` of the solution. The derived parameters
then become `of`s of the same sources. They are built on mechanisms
that already exist:

- a permeability of the porosity, e.g. Kozeny-Carman k = k0 (n / n0)^3
  ((1 - n0) / (1 - n))^2, as `flow=of(("u.strain", "p"), lambda e, p:
  Darcy(k(n(e, p))))`. Laws reading "u.strain" or a state entry of
  another field ("u.damage") work today and are tested;
- the fluid content of a varying porosity: the content
  p / M + b tr(eps) of `BiotStorage` is its linearization. A nonlinear
  content n(eps, p) rho_f(p) / rho_f0 is a content term reading
  "u.strain" (`Content("p", of("u.strain", ...))`, tested in
  monolithic `Coupled`).

Limits:
- small strain only. In finite strain n = 1 - (1 - n0) / J, later
  together with finite strain;
- the density of the mass matrix stays rho0 dV0 (see above);
- a density or capacity reading its own field is an error (a storage
  law instead).

Open: the parametrization, i.e. (k, mu_f) or the hydraulic conductivity
K = k rho_f g / mu_f, and the Biot 1/M or the specific storage
S_s = rho_f g (alpha + n beta) of hydrogeology. To be done after the
documentation phase.

#### Derivatives with respect to shared values

Build the materials and models inside a function of a parameter dict;
`jax.grad` sums over every use of a value (rho in the mass and in the
capacity):

```python
def pavement(p):
    asphalt = Material(rho=p["rho_a"], ...)
    ...
    return Coupled(...)
g = jax.grad(lambda p: objective(pavement(p)))(p0)
```

(`jax.grad` with respect to a `Coupled` itself gives one cotangent per
use: pytrees do not keep the sharing.)

#### Stages

1. **Now (staggered):** the `Solid` / `Diffusive` laws, materials, the
   physics on one diffusion kernel, the volume and Robin terms,
   nonlinear boundary terms, `of` (fields, derived quantities, "x",
   "t"; in materials, loads and boundary terms), the effects
   `ThermalExpansion` / `HygroExpansion`, `Coupled` with ordered and
   iterated staggered steps, prescribed fields; same mesh. The
   kernels read coupling fields as nodal values (see Coupling
   matrices).
2. **Later (monolithic, when mixed u-p, consolidation or strong
   coupling need it):** `Coupled(..., scheme="monolithic")` from the
   same definitions: R = [r_1; r_2], K_ij = d r_i / d u_j by automatic
   differentiation of the coupling terms (never by hand), one newton:
   - different interpolations per field on the same mesh (quad8
     displacement with quad4 pressure, Taylor-Hood): rectangular block
     matrices, the main new assembly work;
   - saddle-point problems (incompressible u-p, Biot u-p with stable
     pairs, Lagrange multiplier fields): newton on stacked unknowns (a
     dict of nFields, constraints per field, a tolerance per field),
     easy with PARDISO / SuperLU (indefinite); CG / AMG need block
     preconditioners;
   - time integration per block (BDF for p or heat, generalized-alpha
     for mechanics, in one coupled step, also with rate couplings such
     as the Biot storage).

When monolithic is needed: strong coupling (staggered splits converge
slowly or are only conditionally stable, e.g. the isothermal split of
thermoelasticity; the adiabatic split is stable), formulations
multi-field by nature (mixed u-p, Biot u-p, Cosserat / micromorphic
media, gradient damage, phase field), consistent adjoints through the
coupled solution, one integrator for all fields. Pavement
thermo-mechanics (temperature -> modulus and thermal strain, negligible
dissipative heating) is weak and one-way: staggered is exact per step.

#### Extensions and limits

Near-term extensions (sketched, after stage 1):

- **Fields on part of the domain**: moisture only in the unbound
  layers, pore pressure only in the subgrade: a physics on a set of
  element groups (`Heat(d, layers, groups=[...])`), its dofs only on
  their nodes, interface conditions where it ends (natural: no flux;
  or a Robin term).
- **Element activation** (birth and death): laying hot asphalt in
  lifts and its cooling, staged construction: element groups switched
  on at given times (a mask on the groups over t; an activated group
  starts stress-free at the current displacement, with its own initial
  temperature).

Later (on the list, not sketched yet; 2026-12-15):

- **Finite strain**: laws of the deformation gradient (hyperelastic
  P(F) or W(F)) and multiplicative plasticity (F = Fe Fp); with it the
  other physics on the deformed configuration (geometric coupling) and
  moving boundaries;
- **Contact interfaces**: contact between bodies or across joints,
  with friction;
- **Cracks**: cohesive interfaces, traction-separation laws of the
  displacement jump (interface elements).

Not covered (out of scope unless needed):

- different or non-matching meshes per field (projection, mortar);
- advection and fluids: heat carried by moving water or air (v . grad
  T), Navier-Stokes, fluid-structure interaction, moving (ALE) meshes:
  stabilization (SUPG) and non-symmetric solvers;
- non-nodal elements: H(curl) (electromagnetics, Nedelec), H(div)
  (mixed Darcy, Raviart-Thomas);
- global or lumped unknowns: circuit equations, rigid bodies, lumped
  thermal masses (`Macro` covers homogenization only);
- constraints across fields (u of one physics tied to T of another;
  constraints stay per physics);
- staggered acceleration (Aitken) and stable splits (adiabatic);
  derivatives through iterated staggered steps by implicit
  differentiation at the fixed point (unrolled iterations work but cost
  memory; monolithic gives it directly);
- coupled modal and frequency-domain analyses (thermoelastic damping);
  multirate stepping (heat over hours, an FWD pulse over milliseconds:
  the prescribed-field form covers the pavement case, T from a heat run
  then the FWD analysis at that T);
- nonlocal terms: radiation exchange between surfaces (view factors),
  integral nonlocal damage (gradient damage is covered).

#### Open points

- Names (decided 2026-11-20): `Material` is the substance, the law
  bases are `Solid` and `Diffusive`, the physics `Mechanics`, `Heat`,
  `Flow`, `Diffusion` (the slot names of the material match: `solid`,
  `heat`, `flow`, `diffusion`). Open: parameter names beyond `rho`, `c`,
  `storage`, `capacity` (`alpha`, `T0`, `beta`, `w0`).
- `of("T", f)` (explicit) or the sources read from the argument names
  of f (`lambda T: ...`, by introspection: shorter, but implicit, and
  no dots or tuples). Recommendation: `of`.
- T0 (stress-free temperature) as a material parameter (it may differ
  per layer: the construction temperature), with a default in
  `ThermalExpansion`. Recommendation: material parameter.
- Storage laws: a storage part of the diffusion law (flux and content
  in one law, its state shared) or a separate slot (`heat_storage=`).
  Recommendation: one law (the ice content is used by both the content
  and, through `of`, the flux of other physics). Decided (6.5a): one
  law, `content` next to `flux`.
- Kelvin-Voigt dashpots act on the total strain rate (the damping
  matrix); on the mechanical one they would need the rate of T (a
  coupling); total for now, documented.

### D5. Time-dependent values inside the model

Load and Dirichlet amplitudes a(t) belong to the model (they say what
is loaded), t is an input. For `jit` later, the amplitudes must be
traceable: the table form via `jnp.interp`, callables written with jnp
(`pulse` in fwd.py uses a Python `if`: it would need `jnp.where`).

**Recommendation:** keep a(t) in the model, evaluate amplitudes outside
jit for now (as today), require traceable amplitudes only on the jit
path, with a clear error.

### D6. Solver options

- (a) **Passed per call** (`m.solve(..., solver=, tol=)`), defaults
  from `Analysis`. The model stays pure physics; the same model can be
  solved with PARDISO on the host and with CG under vmap.
- (b) Stored in the model (the ROADMAP draft listed them as static
  model data).

**Recommendation: (a).** This changes the ROADMAP draft.

### D7. Kernel physics and `params`

Today `Analysis(d, kernel, params=(...), u=nField(...))` takes an
arbitrary energy / weak kernel. In the model it becomes a kernel term
with its parameters as children (traced, differentiable). The initial
u (which fixes the field shape for kernels) is an argument of
`solve` / `Analysis`, not of the model; the model records only the
field's value shape.

**Recommendation: as above.**

### D8. Regularization: in time, in space, of the algorithm

(Decided 2026-11-28, from the plasticity work: docs/design/plasticity-apex-mc.md
5a-5c.) Rate-independent laws with a threshold (plasticity, damage,
hysteresis, phase change by an equilibrium curve) make the incremental
problem non-smooth, and with softening or non-associated flow
ill-posed: non-unique steps, elastic/plastic flips that make newton
cycle, localization into one row of elements. Regularization is a
general concept with three families, none specific to plasticity:

| family | adds | cures | means |
|---|---|---|---|
| in time (rate) | a time scale tau | the non-uniqueness of the step (flips, snap-backs) | a delayed state (Duvaut-Lions, delay damage), a parallel dashpot (`KelvinVoigt`), pseudo-transient damping (`rayleigh=`) |
| in space | a length scale l | mesh dependence (localization) | a nonlocal or gradient field (e_bar - l^2 lap e_bar = e), phase field, higher-order continua |
| of the algorithm | nothing physical | the cost and robustness of the solution | IMPL-EX, path following (arc length), line search; smoothed surfaces |

In quasi-statics a time scale gives no length scale (5b: the
viscoplastic overstress ~ tau E v / h depends on the mesh); mesh
objectivity needs the space family. The smoothed surfaces (the rounded
apex, the smooth Mohr-Coulomb) are the only plasticity-specific means:
they stay in the criteria.

**The time and algorithm families are wrappers over any law with
state**, as `KelvinVoigt` is; a law does not carry them as options.
They need two general things from the wrapped law:

- `internal`: the names of the state entries that are internal
  variables (they evolve by the law's rate-independent rule: the
  regularization delays or extrapolates them); the rest of the state
  are records the law recomputes (e.g. Damage's e_old, crack).
  Plastic: plastic_strain, kappa, backstress; Damage: damage (kappa,
  the driver's history, is a record: the law's d_bar = d(kappa) is what
  the damage relaxes to); AnisotropicDamage: damage and applied (its D
  grows by increments along the tensile directions, so a record of the
  scalar damage applied to D keeps what a delayed step holds back: a
  step adds the target d_s(kappa) + fatigue minus it; without it the
  held-back part was lost, D froze at w D_bar).
- `stress_at(eps, state) -> (sigma, state)`: the stress at the given
  internal variables, none evolving (the elastic predictor), the
  records recomputed from them. Plastic: C : (eps - ep); Damage: (1 -
  d) C : eps (d clipped to [0, dmax]); AnisotropicDamage: Phi (C : (Phi
  eps Phi)) Phi of the given D. The law's `stress(eps, state)` stays
  the rate-independent update.

The wrappers use these two only: no slot on the law per wrapper (a
first version had `Solid.delayed(eps, state, w)`, a default a law could
override; none did, and it made the base class know every wrapper:
dropped). A law whose state does not fit a wrapper's generic rule
fixes its state (as AnisotropicDamage's `applied`); a rule that differs
in kind (internal variables that do not blend linearly, e.g. a
multiplicative Fp at finite strain; a nonlinear rate) is a subclass of
the wrapper (`Delayed.blend`). And `linearity` (fempy.linearity):
"affine" when the stress at a fixed state is affine in eps
(stress_at's; for laws without internal variables their stress), so an
Implex of it, or such a law without internal variables, makes the
residual affine (the tier linear: newton's linear); "constant" when
also the tangent is the same everywhere (K once per dt); "nonlinear"
the default. `linearity.check(law)` tests a level at random points, and
the tests solve every step of a faster tier again by newton iterations
(Analysis._check_tier). Laws without `internal` (Elastic, Viscoelastic:
already rate dependent, no rate-independent limit to regularize) are a
TypeError in the wrappers (so are the wrappers themselves: Delayed of
an Implex, Implex of a Delayed). The wrappers:

- **`Delayed(law, tau)`**: the internal variables q lag their
  rate-independent value q_bar and relax to it in the time tau, dq/dt
  = (q_bar(eps) - q) / tau; backward Euler: q = q0 + w (q_bar - q0), w
  = dt / (tau + dt), the stress `stress_at(eps, q)`, the tangent by AD
  through the blend. For Plastic it is Duvaut-Lions exactly (today's
  `Plastic(tau=)`: the stress and the backstress are linear in the
  state, so blending the state blends them); for Damage the delay
  damage model (Ladevèze, Allix). tau = 0 or dt None: the law itself;
  tau may be traced. Later: a nonlinear rate of the gap (Allix's
  bounded rate (1 - exp(-a <q_bar - q>)) / tau; a power of it for the
  logarithmic rate effect of clays), the same wrapper with a rate
  function.
- **`Implex(law)`**: IMPL-EX (Oliver, Huespe & Cante 2008, introduced
  for damage and cohesive cracks): the stress for equilibrium
  `stress_at(eps, q_ex)`, q_ex = q0 + r dq_last (r = dt / dt_last
  clipped to [0, 2], 0 on the first step), the new state the law's
  update; the state adds the increments of the internal variables
  (`<name>_increment`) and last_dt. Its tangent dsigma/deps at the
  fixed q_ex. For Plastic the former `implex=True` exactly (the stress
  uses the plastic strain only); a failed update gives a NaN state,
  the stress stays finite (the step is cut). `Implex.linearity`
  "affine" of an "affine" law (Plastic, Damage, AnisotropicDamage);
  `_state_stress(eps, state)` the state's stress and that before the
  step's change (Collapse's gap and released stress).
- **`KelvinVoigt(law, D)`** (as now): a dashpot in parallel with the
  whole law, sigma = law's + D : d eps/dt: on every strain rate (the
  damping of dynamics), the law's own update rate independent. It
  regularizes less than Delayed (measured, the footing level 0 mc:
  the same relaxed limit, twice the iterations: the flips stay in the
  law).

The two differ physically: Delayed puts the dashpot in parallel with
the slider (the viscosity acts on the inelastic rate, the elastic
response instantaneous), KelvinVoigt with the whole element. Order:
`Delayed` and `Implex` wrap the law with state (not each other: Implex
of a Delayed law is an error), `KelvinVoigt` outermost; the materials'
dt reaches every wrapper (`Model.at_dt` recurses through wrappers, not
through `KelvinVoigt` only).

**The families compose across, not within** (2026-11-30). Time and
algorithm cure the same thing, the non-uniqueness of the step: one of
them per law, `Delayed` or `Implex`, not nested (Delayed is a
regularizer; the physics of rate are KelvinVoigt, the viscoelastic
laws). Space cures another, the mesh dependence of localization, and
still needs one of them: the length scale makes the boundary value
problem well posed, not the step smooth. Measured on the drained strip
footing (verification/footing_clay.py's clay, MC, psi = 0, newton, level
0): the symmetric part of the consistent tangent indefinite from s =
0.012 b, every eigenvalue's real part positive (no limit point, the
tangent exact by finite differences); newton stalls at 0.020 b, q ~ 5.5
of ~26 (the line search finds no decrease), and step cuts do not help:
the uniqueness of the rate problem is lost (Hill, Raniecki), not a
step too long. With psi = phi the tangent stays positive definite and
newton reaches the plateau. And the drained peak falls with the mesh
(V = 0.001: 26.7 at level 0, 25.0 at level 1): the missing length
scale, which IMPL-EX only makes computable. So the gradient
regularization, when it comes, is a field (e_bar - l^2 lap e_bar = e,
solved with u as Biot's p, monolithic) driving the law's internal
variables through a coupling effect; `Implex` or `Delayed` wrap the
law as now (Implex: the u - e_bar step linear). To lift then:
`Collapse` and the IMPL-EX groups skip laws with coupling effects.

**The core stops naming plasticity.** Before, `analysis.py` checked
`type(law) is Plastic and law.implex` (`_affine`), and `Collapse`
read the laws' attribute C, the state 'plastic_increment' and the
laws' sy (its step rule: at most dp yield strains a step) and the gap
C : (eps - ep). With the wrappers: `linearity.tier` asks
`law.linearity` of a law without internal variables (Elastic, an
Implex).

`Collapse` reads no law attribute. A collapse is the structure's, not
a law's (a mechanism forms from the geometry, the supports and the
laws together; no law at a point can know it), and its test is
general: eta_W, the elastic share of the deformation change (a
pointwise relative of Bergan's current stiffness parameter; pointwise,
not global: under strength reduction the load stays, the stresses
redistribute), a mechanism of any dissipative solid. Its inputs, from
`stress_at` and the wrappers only:

- the reference stiffness of eta_W's energy norms: dstress_at/deps at
  the zero strain and state per group, by AD (through the wrappers;
  for damage the undamaged stiffness); a given C still allowed (needed
  for a law varying over the points);
- IMPL-EX's error, the gap: the equilibrium stress minus
  `stress_at(eps, q_new)` (the state's stress), which `Implex` has (the
  algorithm's own error: no law knowledge);
- the bound on a step's inelastic change (the bands resolved: the step
  scales with the element size): the stress the internal variables'
  change releases, |stress_at(eps, q1) - stress_at(eps, q0)|_C^-1,
  relative to the state's stress at the point (|.|_C^-1; the stresses
  below 1e-3 of the largest taken at that): Plastic 3 G d_ep / sy for
  Mises flow (1.15 E d_ep / sy at nu = 0.3; less under a pressure),
  the former d_ep in yield strains (`dp`, 10), now `release`, default
  3: under the footing (phi 30, with the weight) the local stress is
  ~45 c, so 10 was ~30x looser than the former bound there (level 0
  mc 1.6125 vs 1.5055, newton 1.5210; 3: 1.5075, 596 steps, the former
  639; 1: 1.5029, 1467 steps); Damage dd / (1 - d); no threshold
  needed;
- the IMPL-EX groups: the `Implex` wrappers (not a state name; not
  those of an `of` varying over the points or with coupling effects:
  their stress not the law's).

Open: `Collapse` is both the stop and `advance`'s step rule
(`next_dt`). Split later into the stop and a general step controller
fed by indicators (eta_W's change, the Implex gap, the released
stress) when it gets a second user (e.g. the error control of
transient steps); kept bundled for now (the examples' API).

**The space family** has a route already for damage (`Damage(e=of(...))`
with a field e_bar - l^2 lap e_bar = e in `Coupled`: D4, Laws) and none
for plasticity yet: an over-nonlocal kappa (Vermeer & Brinkgreve 1994)
or gradient plasticity needs the law to read a nonlocal field in its
yield condition. Planned with the softening laws (HS's, damage-
plasticity), after the consolidation work (the Mohr-Coulomb return,
plasticity step 6, is done); a Helmholtz-filter field is also the density
filter of topology optimization and a smoother of measured data.

**Compatibility:** `Plastic(tau=, dt=, implex=)` and
`drucker_prager(tau=, implex=)`, `mohr_coulomb(tau=, implex=)` are
removed (as density= was): `Delayed(Plastic(...), tau)`,
`Implex(drucker_prager(...))`. The state names of IMPL-EX change
(plastic_increment -> plastic_strain_increment, kappa_increment,
backstress_increment). Results identical (the footing and slope
examples, the tests to round-off).

**Plan** (plasticity step 5d, a commit each, approved one by one):
1. `internal` and `stress_at` on Plastic, Damage, AnisotropicDamage;
   `Delayed`; `Plastic(tau=)` removed, its tests moved to `Delayed`
   (identical); Delayed(Damage): a relaxation test (held strain: d
   to d_bar as (1 + dt / tau)^-n) and a softening bar newton passes
   with it.
2. `Implex`; `Plastic(implex=)` removed; `_affine`, `Collapse` (law
   free: the reference stiffness by AD, the gap and the released
   stress from stress_at) and `Model.at_dt` generic; examples (footing,
   slope) identical up to the step rule's new measure (checked);
   Implex(Damage): a test.
3. Docs: materials docstrings, ROADMAP, docs/design/plasticity-apex-mc.md.

Done: 1. `Delayed`, 2. `Implex`, 3. the docs (the log and the release
calibration: docs/design/plasticity-apex-mc.md 5d).

### D9. The measure of a body; plane stress and generalized plane strain

(Proposed 2026-12-01, for review.) A 2D solid is in plane strain now
(eps_zz = 0, per unit thickness); plane stress only by equivalent
constants (examples/cantilever.py), generalized plane strain not at
all. Axisymmetry is a bool `axisym` passed from `Model(axisymmetric=)`
to every kernel, the factor 2 pi r written out in each: the solid,
diffusion and content kernels (materials._kernel), the load arrays
(assembly._load_arrays), the mass, dashpot, Robin and radiation
kernels and `of` expressions (model.py), Collapse's energy weights
(analysis.py). A coupled problem takes it from its first model
(_monolithic.py: `models[0].axisymmetric`, unchecked).

Two concerns are mixed there, and they belong to different places:

- **the measure** dV = m(x) dA: how much body a point of the mesh
  stands for (a thickness t, the circle 2 pi r, a cross-section A).
  Geometry, the same for every physics on the body: **the Domain**;
- **the out-of-plane kinematics** of a 2D solid: eps_zz = 0 (plane
  strain), sigma_zz = 0 (plane stress), eps_zz uniform and unknown
  (generalized plane strain), u_r / r (axisymmetry). Mechanics only:
  **the solid physics** (Model / Mechanics).

Old fempy had the measure on the domain (domain/domain.py:
`Surface.thickness`, a gScalar, 1 or 2 pi r with an `axis`;
`Curve.cross` = thickness * width; `gvol` times them; `subdomain`
copying both): this returns to it.

#### The measure on the Domain

    d = Domain(coors, conec, "quad4", thickness=0.02)
    d = shapes.grid(...).with_measure(thickness=t)      # meshes made elsewhere
    d = mesh.read(...).with_measure(axisymmetric=True)

- m by the space dimension of the body: 3D 1; 2D the thickness t
  (default 1: per unit thickness, today's results) or 2 pi r
  (`axisymmetric=True`, r = x, the axis x = 0 as today); 1D the
  cross-section area A (`area=`; bars, 1D conduction). Surfaces and
  curves in 3D (membranes, shells, beams later): the same factor of
  their missing dimensions.
- **Inherited** by everything derived from the domain: element groups
  (`subdomain`, `egroup`), `faces`, `boundary`: an edge of a plane body
  has dV = t ds, of an axisymmetric one 2 pi r ds; a node group (point
  loads) t, 2 pi r (a line or ring load, as point loads are over the
  full circle today).
- **Form:** a number, or node values (nnode,) interpolated with the
  shape functions like the coordinates (a tapered plate): then every
  derived domain has it without a parent map (they share the nodes);
  or values per element (steps, step 5): faces need their parent
  element's value.
- **Traced:** a data leaf of the Domain as `coors` (None: 1, no
  multiplication, static); derivatives with respect to t by AD through
  Model and newton (a design variable, a back-calculated thickness).
  The axisymmetric flag is static.
- **Where applied:** `d.dv`, `d.evol`, `d.vol`, `Field.integrate`
  (true volumes, masses, totals); the weights of point kernels
  (`energy`, `weak`: Kernel._points, _basis) and of the load arrays:
  user kernels get the right dV without writing 2 pi r (the ROADMAP's
  "general kernels: write the 2 pi r form" goes). All copies of 2 pi r
  listed above go. Element kernels (`kernel(etype, xe, ue, *pe)`)
  integrate themselves: they get m as a parameter (`d.measure`, a
  gField).
- **Stays with the solid:** the hoop strain u_r / r and its virtual
  work sigma_zz v_r / r (_strain3, the solid kernel: they read the
  domain's flag), u_r = 0 on the axis (`Model(axis=)`, a Dirichlet of
  the solid), the hoop parts of `Input("u.strain")` and geomechanics'
  K0 stresses.
- **Unchanged by it:** u and the stresses for loads given per area or
  volume (K and f both scale by t); point loads per unit thickness
  (times t: totals, as reactions then are); `Macro`'s default volume
  (eField(1).integrate) takes t, its fluxes (reactions / V) do not
  change.
- **Shortcuts:** `Model(axisymmetric=True)` and
  `Analysis(axisymmetric=True)` set the flag on the given domain (a
  `with_measure` copy); `Model.axisymmetric` reads the domain. A
  `Coupled` problem: the measures of its models must agree (one check
  replaces `models[0]`).

#### Plane stress: a wrapper over any solid law

    Mechanics(d, law, plane="stress")       # Model: each group's law wrapped
    PlaneStress(law)                        # the wrapper itself (public)

(As built, step 2: no public `PlaneStress`; the model's bound laws
condense, `plane="stress"` the only way to ask for it.)

- `PlaneStress(law)`: at each Gauss point the out-of-plane strains e =
  (eps_zz, eps_yz, eps_xz) from sigma_zz = sigma_yz = sigma_xz = 0 (the
  shear ones zero for materials symmetric about the plane: isotropic,
  orthotropic with an axis z, rotated about z; solved anyway: a 3 x 3
  system costs little and anisotropy in other orientations stays
  correct), by the local newton (_newton_solve, `custom_root`, as
  Plastic's return): the tangent by implicit differentiation (the
  condensed C_pp - C_pz C_zz^-1 C_zp of the law's consistent tangent;
  newton quadratic, AD to the parameters).
- **Outermost:** around the bound law (D4), so eigenstrains of the
  effects (thermal, hygral, crack strains) and the pore stress take
  part: sigma_zz = 0 is a total-stress condition. Inside it the
  regularizations (`Delayed`, `Implex`); `internal` and `stress_at`
  forwarded, so Collapse and the IMPL-EX checks see through it (as
  through BoundSolid).
- **State:** the law's own entries, then `out_of_plane_strain` (3,):
  the warm start of the local newton, and the result (the thickness
  change t eps_zz; `Analysis.strain` reports eps_zz, the stress zz is
  0). Not stored where nothing reads it (*done 2026-12-03*: an affine
  law, `BoundSolid._stateless`, its warm start unused, and no other
  physics reading it: Coupled keeps it then): the result computed from
  u (`Model.state_field(name, state, u)`, differentiable as the
  stress). The inner iterations evaluate law.stress(eps, old state) again
  and again: pure, the old state does not move.
- **Linear laws:** `linearity` of the wrapper = that of the law; for
  "constant" or "affine" one newton step from e = 0 is exact (chosen
  statically, no loop): Elastic in plane stress is the closed form,
  K once per dt as now.
- `plane=` is for solids on a 2D domain that is not axisymmetric
  (otherwise an error); "strain" (the default) is today's.

#### Generalized plane strain: global unknowns in the kernel

    Mechanics(d, law, plane="generalized")              # N = 0, no bending
    Mechanics(d, law, plane=OutOfPlane(strain=1e-3))    # e0 given
    Mechanics(d, law, plane=OutOfPlane(force=-2e6))     # N given
    Mechanics(d, law, plane=OutOfPlane(moment=(M, 0.0), origin=(0, 0)))

- **Kinematics:** eps_zz = e0 + kx (x - x0) + ky (y - y0) at each point
  (the other out-of-plane strains zero), z = (e0, kx, ky) global
  unknowns; their conjugates (the section's resultants) N = int
  sigma_zz dA, Mx = int sigma_zz (x - x0) dA, My = int sigma_zz (y -
  y0) dA (the first moments of sigma_zz in x and y: Mx is conjugate to
  kx). Plane sections stay plane (Euler-Bernoulli): an axial force
  with bending about both axes, the section's response to them -
  stiffnesses EA, EI, a composite section's neutral axis, nonlinear
  moment-curvature and N-M interaction (plasticity, damage, cracking,
  temperature), residual and thermal stresses. Not shear and torsion:
  those need the warping w(x, y) as a field (the Saint-Venant section
  problem), a later extension.
- **Control:** each pair (e0, N), (kx, Mx), (ky, My) by one of its
  sides: `OutOfPlane(strain=, force=, curvature=(kx, ky),
  moment=(Mx, My))`, None for an entry not given; neither side given:
  e0 free with N = 0, kx and ky fixed at 0 (bending restrained: a long
  body - pipe, tunnel, dam - does not bend freely). `plane=
  "generalized"` is `OutOfPlane()`. `amplitude=` a(t) scales the given
  values in an Analysis (as loads).
- **Origin** (x0, y0): where N acts and about which the moments are
  taken. The solution does not depend on it, only the reported
  moments (M' = M - N d); with N = 0 they do not change at all. Default:
  the geometric centroid of the section, `Domain.centroid` (int x dA /
  A, geometric weights): then "N with M = 0" is a pure axial load of a
  homogeneous section. A composite section's elastic centroid (int E x
  dA / int E dA, its neutral axis) is the user's to pass; after
  yielding there is no fixed neutral axis: a fixed reference (the
  centroid) as moment-curvature curves use.
- **The measure:** the resultants are over the section, not the slice
  of thickness t. A plane-strain model of thickness t is a slice of
  length t; its rows are t (int sigma_zz w dA - N) = int sigma_zz w dV
  - t N (w = 1, x - x0, y - y0): the virtual work of the slice, so K
  of the bordered system stays symmetric for symmetric laws. A constant
  thickness only (node values or values per element of t, `area=`,
  axisymmetric: an error).
- **Where z lives:** a pytree `OutOfPlane` on the Model (z, the given
  resultants, the origin as data; which components are given:
  static), the same object in each group's BoundSolid (bound for it:
  sets eps_zz from z and the position before the law and its
  effects - thermal and hygral eigenstrains, pore stresses act on the
  full 3D strain). So the state update, stresses and strains of the
  results see z with no other plumbing. The result 'strain' has
  eps_zz.
- **newton: global unknowns of a system** (`Global`, a constraint of
  newton, general: also a pressure of an enclosed cavity, a rigid
  reference point later). It says where z is in newton's args (get /
  set), which components are unknowns, and gives the rows R(u, args) =
  the resultants - the given ones (and their force scale, for the
  convergence test). Each iteration: r(u; z), the rows R, K_uz =
  dr/dz (a jvp per free component), K_zu = dR/du (a vjp per free
  component), K_zz = dR/dz, all by AD of the compiled system and rows;
  the bordered system of the Macro path, extended (_solve_border: P =
  [K D, K_uz, B^T], Q = [D^T K; K_zu; B], S0 with the K_zz block;
  Schur complement for CG / AMG). The converged z and the resultants
  set on the Global ('z', 'resultant').
- **Derivatives:** z part of newton's state in the custom_jvp (with
  u, the macro components and the multipliers); the given components
  of z and the given resultants are data of args (derivatives with
  respect to e0, kx, ky, N, M and the parameters through z); the
  incoming tangent of the free components (the start) is zeroed.
- **Analysis:** the Global built per step over the flattened (model,
  state) (the z leaves found by their place in the model's structure),
  the rows from the model (Model._out_of_plane_rows); Static, BDF and
  Newmark (z algebraic: no mass, no damping); the solved z and
  resultants go into the step's model (state update, results) and are
  carried to the next step (the start of newton). A model with free
  components is not of the tier "constant" (K once without z): at
  most "linear". Result: `Analysis.field("out_of_plane")` (recordable)
  and `Analysis.out_of_plane`, the solved OutOfPlane: strain,
  curvature, force, moment. `Model.solve` keeps the solved values on
  the model (its out_of_plane).
- **Not yet (errors):** kernels (no law: no sigma_zz), axisymmetric,
  plane stress with it, Kelvin-Voigt dashpots (their stress has a zz
  part), the strain of the body read by another physics (Coupled; as
  plane stress), a monolithic block. Staggered Coupled carries z as
  Analysis does.
- **Cost:** per iteration the residual and K as before plus the rows
  and 2 x (free components) AD passes of the residual and the rows;
  with 1 to 3 unknowns small next to K.
- **Rejected:** e0 as a third displacement component tied over all
  nodes (the existing Tie / Macro, no newton change): a 3-component u
  on a 2D domain leaks into loads, Dirichlet, masses and results.

#### Compatibility

Defaults keep today's results (t = 1, plane strain): the suite runs
unchanged after each step. `Model(axisymmetric=)`, `Analysis(
axisymmetric=)` and `Model(axis=)` keep working; applications/fwd and
the axisymmetric examples unchanged. examples/cantilever.py drops its
equivalent constants for `plane="stress"` (the same result to
round-off).

#### Plan

Each step its own branch and commit(s), approved one by one.

1. **The measure on the Domain** (branch `domain-measure`):
   thickness / area / axisymmetric, `with_measure`, inheritance by
   derived domains; dv / evol / vol / integrate; the kernel weights;
   the 2 pi r copies removed; the shortcuts; the Coupled check. A
   refactor: results identical. Tests: u independent of t for loads
   per area and reactions proportional to it; a tapered bar (node
   values of A) against its closed form; jax.grad with respect to t;
   the axisymmetric tests through the domain's flag; a user weak kernel
   on an axisymmetric domain (no 2 pi r written) against the material
   one.
   *Done 2026-12-02* (tests/test_measure.py; the suite unchanged).
   Settled in it: `Model(axisymmetric=)` defaults to None (the
   domain's flag; False on an axisymmetric domain is an error); the
   `axisym=` of the materials functions the same (True: a shortcut
   copy); a Load or boundary term given as a domain of its own takes
   the model's measure (a part of the body); a kernel model on an
   axisymmetric domain is allowed now (its weights are right; the hoop
   strain is the kernel's own); element averages (`onelems`) are
   weighted with the measure, the node projections stay geometric.
   Laws need 2D or 3D, so `area=` serves user kernels until 1D solids
   and conduction exist (the tapered bar test is a weak kernel).
2. **Plane stress:** `plane="stress"`. Tests: Elastic
   against E / (1 - nu^2); a rotated orthotropic C against its
   condensed closed form; free thermal expansion (no stress, eps_zz =
   alpha dT); a Mises plate against a thin 3D slab; the tangent against
   finite differences; jax.grad with respect to E; examples/cantilever.py
   native.
   *Done 2026-12-02* (tests/test_plane_stress.py). Settled in it: no
   `PlaneStress` law. Plane stress is an assumption about the body, as
   plane strain and axisymmetry are, chosen on the model only
   (`plane="stress"`); a public wrapper inside a model would condense
   the effective stress under the effects, and every `isinstance(m,
   _Bound)` of linearity, Analysis and Collapse would miss the bound
   law under it. `BoundSolid(plane=True)` condenses around its effects
   (`_condense`), the plain laws of a plane stress model bound for it;
   its linearity tier is that of the law (internal variables:
   nonlinear; Implex: linear, the condensation of an affine stress
   affine). A law outside a model (the materials functions, a user
   kernel) has no plane stress; if needed, a `plane=` of those
   functions as their `axisym=`. Linear laws: the step from e = 0
   statically chosen, no loop. The result 'strain' has the
   out-of-plane strains (the laws at u from the old state, as the
   stress); 'strain_rate' is in-plane. Not yet (errors or a warning):
   Kelvin-Voigt dashpots (their stress has a zz part), the strain of a
   plane stress body read by another physics (Coupled; so no Biot
   consolidation in plane stress: BiotStorage reads the volumetric
   strain, eps_zz in it), Collapse's IMPL-EX gap and release in plane
   stress (unmeasured: the warning).
   examples/cantilever.py: Analysis(plane="stress"), the same results
   to round-off. On the tier "constant" a plane stress model kept r(0)
   only without bound laws and state (here both, the
   out_of_plane_strain entry); for laws affine in the strain it does
   not depend on that entry. *Done 2026-12-03:* `BoundSolid._stateless`
   (plane stress, an affine law without internal variables, no inputs,
   own sources or OutOfPlane) lets `Analysis._stiffness` keep it: one
   residual per step saved, 17-21 % per step on CPU (0.7k-65k nodes,
   quad9), ~0-7 % on GPU. The rest of the gap to plane strain (6-37 %
   on CPU) was the state update: the condensation at every Gauss point
   for the result out_of_plane_strain. *Done 2026-12-03:* the entry is
   not stored for such groups (the state empty, its update compiled
   away), the result computed from u when asked; a physics reading
   'u.out_of_plane_strain' keeps it (Coupled). Per step on CPU (Elastic,
   0.9k-87k nodes, quad4/quad8): the gap to plane strain from 12-52 %
   to -0.3-3.7 %.
3. **Generalized plane strain:** global unknowns of a system in
   newton (`Global`); `plane="generalized"`, `OutOfPlane` with the
   curvatures; `Domain.centroid`. Tests: free thermal expansion of a
   long body (no stress, e0 = alpha dT); an axial force (e0 = N / (E A)
   for one material, the split by stiffness for two); pure bending of a
   rectangle (M = E I k, N = 0); a composite section (the neutral axis
   at the elastic centroid); a linear temperature through the depth,
   free (no stress, k = alpha dT / h) and restrained (sigma = -E alpha
   dT(y)); an unsymmetric section (an angle: biaxial bending with
   I_xy); an elastoplastic rectangle (M -> 1.5 M_y, the closed form
   M(k)); a 3D prism with free ends (its mid-section) against it;
   derivatives with respect to N, M and the parameters; in an Analysis
   with steps; the thickness (the same e0 and resultants for t != 1).
   *Done 2026-12-02* (tests/test_generalized_plane.py). Settled in it:
   the conjugates over the section (t N in the rows, a constant
   thickness only); the default origin the geometric centroid; a free
   curvature needs its moment given (else fixed at 0); the tier at most
   "linear" with free components (linearity.tier); Coupled staggered
   carries z over its rebinding, a monolithic block is an error. The
   elastoplastic moment-curvature is within 0.2 % of beam theory (the
   in-plane stresses of the plastic flow); the 3D prism's mid-section
   within ~0.3 % at L / h = 3. Found on the way: a tangent of an nField
   built by u._new(du) carries the domain's coordinates as tangents
   (forward mode wrong, reverse right): tangents in u.data only.
4. Docs: the module docstrings, ROADMAP (Plane stress, Thickness and
   cross-section, Axisymmetry).
   *Done 2026-12-02:* the model's plane assumptions in fempy.model's
   docstring, Domain.centroid in fempy.domain's, the laws bound for
   them in fempy.materials'; ROADMAP: Generalized plane strain (new),
   Thickness and cross-section done, the plane stress speed note.
5. Thickness per element (steps between parts).
   *Done 2026-12-03:* `with_measure(thickness=eField | dict element
   group -> number)` (also `area=`), a static form flag `_mform =
   "element"` next to `_mkind` (the shape cannot tell (nelem,) from
   (nnode,)). The derivations slice it: `_derived(..., ids)`, a
   subdomain `t[ids]`, faces and boundary `t[pelem]` (each copy of an
   interior face its parent's). A domain made apart
   (`_with_measure_of`: a Load's `where`) finds its elements on the
   body: faces by their parent (`pconec` checked), else the elements
   holding all its nodes (sparse incidence products, cached on the
   topology); several of different values (a point or an interior
   face at a step) an error, of one value fine. Node values from the
   element values (one value at the step's nodes) were rejected: they
   smear the step over the adjacent elements (two bars in series, one
   element each: 7.6 % too stiff). Generalized plane strain: constant
   thickness only, as before. Tests: test_element_thickness.py (bars
   in series in closed form, the gradient per part, conduction through
   a step, the mass, point domains, errors).

#### Open points

- Names: `with_measure`, `area=` (old fempy: `cross`), `OutOfPlane`.
- Gauss to node projections (fields.py: the smoothing weights): with m
  (the L2 projection in the body's measure) or geometric (results as
  now)? Proposed: geometric for now; Gauss points never lie on the
  axis, so 2 pi r would leave no zero rows either way.
- Thickness per element (steps), and per element group: done, step 5.
- The curvatures of generalized plane strain; generalized plane strain
  on axisymmetric bodies (torsion, axial strain) is not planned.

### D10. Generalized boundary conditions of a cell (RVE / SVE)

(Proposed 2026-12-03, for review.) A cell is solved today under three
conditions (examples/rve_homogenization.py): affine (u = H x on the
boundary, the stiffest), periodic, and minimal kinematic (only the
average strain prescribed, by Lagrange multipliers, the softest).
Periodic needs a periodic mesh and material; the other two bound the
answer from both sides and converge slowly with the cell size.
Generalized boundary conditions (M. Wojciechowski, Composite Structures
294 (2022) 115718, elasticity; Studia Geotechnica et Mechanica 45 s1
(2023) 362-369, conduction and flow) lie between them: the average is
prescribed, and the boundary is held to the macro field by springs that
stand for the material outside the cell. Their stiffness is set by one
length, ell. No periodicity is needed, so they suit random cells (soils,
voxel images) and small volume elements (SVE). Old fempy had them
(branch refactoring, fempy/rve: `PoissonSVE.solve_generalized`,
`ElasticSVE` with `dik` / `udik`, the closed-form tangent `CIJKL`, the
self-consistent `solve_self_consistent` / `CIJKL_CS`).

#### The formulation

A cell Omega, its outer boundary dOmega, volume V, x~ = x - x_c (x_c
a reference point, 0 by default), the macro gradient H (a `Macro`):

    Pi = int_Omega psi(grad u) dV
       + 1/2 int_dOmega (u - H x~) . D . (u - H x~) dS      springs
       + Lam : (int_dOmega sym(u (x) n) dS - V H)            average

    D_ik = C_ijkl n_j n_l / ell        (vector field)
    kappa = a_ij n_i n_j / ell         (scalar field: conduction, flow)

C (a) the tangent of the material next to the boundary point. The flux
conjugate to H is the derivative of Pi:

    Sigma = (1/V) dPi/dH = -Lam - (1/V) int_dOmega D u~ (x) x~ dS,
    u~ = u - H x~.

- **Limits:** ell -> 0 gives the affine condition (u~ = 0), ell -> inf
  the minimal kinematic one. In between, the apparent tensor lies
  between the two (in the linear case, by the energy bounds).
- **Hill-Mandel:** Sigma : H = <sigma : eps> + (1/V) int u~ . D . u~ dS.
  The spring energy is part of the macro work.
- **The volume average of the stress equals Sigma.** The boundary
  traction is -D u~ - Lam n and int n (x) x~ dS = V I. So the check
  E.stress == average_stress(residual) of the example still holds.
- **Rigid motions:** for a finite ell the springs remove them: no anchor
  dofs, and K + K_s is nonsingular (AMG / CG with the Schur complement
  work). The centre x_c only shifts the solution rigidly (on a closed
  dOmega: u -> u - H dx_c, w unchanged, int D w dS = 0 by equilibrium,
  so Sigma and C do not depend on it); `recenter` compares cells.
- **Patch test:** a homogeneous cell gives u~ = 0 and C exactly, for
  every ell.

#### What exists, what is missing

In place: `Macro` (strain, stress or mixed control; the flux as the
reaction on H over V); the average by `Lagrange(mean_strain, macro=E)`
(the "average" case of the example); the tangent C = dSigma/dE and
dC/dtheta by AD through newton (return_macro=True), so the closed form
of the paper (eq. 27: R - G^T G* + ...) is not needed; boundary
domains, normals, `eField.onboundary` (by the parent element),
`Domain.centroid`, `Macro(volume=)`.

Missing: **a term of the energy that depends on u and on H.** `Macro`
enters newton only through ties (u = T u_red + D z) and Lagrange rows
(Bz); there is no K_uz or K_zz from an energy. Also missing: the
spring stiffness D from the material (`Springs` is isotropic, k_n and
k_t, without an offset; `Convection` is scalar).

#### Design

- **newton: an energy coupled to Macro**, general (as
  `Lagrange.integral`): `MacroEnergy(d, psi, *params, macro=E)`,
  E(u, H) = int_d psi(u, gu, x, H, *params) dS, d any domain (here the
  boundary). By AD on d, each iteration:

      r_u   += dE/du        (assembled: residual on d)
      K     += d2E/du2      (tangent on d; as Lagrange's hessian)
      K_uz   = d2E/du dz    (a jvp of the residual per free component)
      K_zz   = d2E/dz2      (small, dense)
      f_z   += dE/dz        (the reaction on z)

  In `_solve_border` the macro column K D becomes K D + K_uz (and the
  row, symmetric), the block D^T K D gets D^T K_uz + K_uz^T D + K_zz.
  The same terms go into the reactions fz (convergence, `_state_out`:
  the flux is then the Hill-Mandel Sigma) and into F_z of
  `_newton_ad` / `_border_tangent` (derivatives). Given components of
  H move the springs' offset: the first linear step (lifting) brings
  them in, as for ties. Quadratic psi: newton converges in one step.
- **`Generalized`: the conditions as one constraint**, used as
  `Affine` and `Periodic` are:

      E = Macro(strain=eps)
      g = Generalized(d.boundary, macro=E, D=D)       # or C=C, ell=ell
      u = newton(system, u0, (), constraints=[g])
      E.stress                                         # Sigma
      g.lam                                            # Lam

  A composite: a `Lagrange` (the average, int sym(u (x) n) dS / V - H;
  scalar field: int u n dS / V - H, by `Lagrange.integral`) and a
  `MacroEnergy` (psi = 1/2 u~ . D . u~, u~ = u - H (x - x_c)).
  newton expands composites into their parts where it collects the
  constraints (a `parts()` method; `_find_macros` and the sorting by
  type see the parts), and gives the results back to the composite
  (`lam` of its Lagrange). D given, or C and ell (D = acoustic(C, n) /
  ell). center= (default `Domain.centroid` of the field's domain),
  volume= (the Macro's), value= (the level of a scalar field, see
  Coupled problems). Fixed dofs are allowed but not needed.
- **Control (strain, stress, mixed):** nothing special for the
  springs. Their target is H x~ with the current H: the given
  components move it (a load, by the lifting step), the free ones
  during the solve. The average holds for every component; the flux
  rows (free components only) set Sigma = -Lam - (1/V) int D u~ (x) x~
  dS to the given flux, the springs' part included. Uniaxial stress
  (eps_xx given, Sigma_yy = Sigma_xy = 0): the lateral faces are held
  by springs to a uniform contraction H_yy x~_y, and H_yy is found so
  that the total Sigma_yy = 0 (a cell in a medium under uniaxial
  stress); the local traction there is not zero, its moment int t (x)
  x~ dS is. Linearized: a free component has R_cc = int D x~ x~ dS
  (projected) in the macro block, its column K_uz = -G, and the
  Lagrange coupling; a given one only K_uz H on the right-hand side,
  its flux evaluated after. Pure stress control needs no anchor dofs
  (today it does): a rigid motion of u leaves H x~, and a symmetric H
  has no rotation. With sym=False (finite strain) one rotation
  component must still be fixed: u = W x~ with H = W costs no spring
  energy and gives Sigma = 0. Self-consistent D under mixed control:
  from the full apparent tangent, not the reduced one.
- **The spring stiffness:** D = Q(n) / ell with Q the acoustic tensor,
  Q_ik = C_ijkl n_j n_l (scalar: a_ij n_i n_j). `acoustic(C, n)` in
  fempy.tensor, a general tensor function (also for localization
  checks, det Q(n) = 0, in plasticity and damage). On the boundary
  points: (ndime, ndime) for a vector field, a number for a scalar
  one. C given as a number, an array or a field on the boundary
  (an eField of the cell traced by `onboundary`, as the example's lam
  and mu), or taken from a Model: the tangent of its law at the
  initial state, per parent element (the element mean; a mapped
  `jax.jacfwd` of the stress over the Gauss points, as `_at_points`),
  indexed by `pelem`. D is data (an argument, not compiled in): a
  change of ell or of D does not recompile.
- **ell and self-consistent D:** see the next section.
- **Derivatives:** with respect to the material parameters and to ell
  (dC/dl, dC/dtheta with D depending on theta) the params of
  MacroEnergy must reach newton's custom_jvp. As built (step 1): the
  params stay on the constraint, `MacroEnergy(d, psi, *params)`; traced
  ones are an input of the custom_jvp as the Dirichlet values are (a
  concrete override in the primal solve, their tangents in the rule).
  Proposed before: read from newton's args by position, as Global rows
  read theirs; dropped, it needed the system wrapped to ignore the
  extra args (a new function per call, so a recompile per solve).
- **Model / Analysis:** the terms are newton constraints, so
  `Model(constraints=)` and `Analysis` pass them on unchanged.
- **Cost:** per iteration a residual and a tangent on the boundary,
  ncomp jvps (at most 6 in 3D with sym=True), dense blocks of size
  ncomp: small next to K.
- **Rejected:** H as a `Global` of the system with the springs as a
  model boundary term: Global rows cannot see the multipliers Lam, so
  stress and mixed control would not work. Strain control only (H
  known, the springs a Robin load with the offset H x~, Sigma by a
  correction after the solve): no new newton terms, but no stress or
  mixed control, the point of `Macro`.

#### The length ell and self-consistent D

- **ell:** required (a number or a field on the boundary). It matters
  for small cells (SVEs) and not for representative ones (RVEs). The
  2023 paper used ell / d = 0.33 (d the grain size); old fempy took the
  cell size V^(1/d). The limits (ell = 1e-4 and 1e4 cell sizes) in the
  tests, not in the API.
- **Local D:** D = C_local : n n / ell, known before the solve: one
  solve (a nonlinear cell: frozen per step, one newton per step).
- **Self-consistent D:** D = acoustic(C_s, n) / ell with C_s the
  tensor of the surroundings (the springs' C) equal to the apparent
  tensor of the cell solved with that D: a fixed point, C_s =
  C_app(C_s). C_app depends on D through (K + K_s(D))^-1, so there is
  no closed form (eq. 27 of the 2022 paper has D inside G* and B*)
  and no single solve. A helper over the solve, no newton change
  (`self_consistent`, next section):
  - Newton on F(c) = C_app(c) - C_s(c), c the independent components
    of C_s (6 in 2D, 21 in 3D; a conductivity 3 / 6). D is linear in
    c; dC_app/dc by jacfwd through newton, the jvps tangent solves
    with the same matrix: one factorization and back-substitutions
    per Newton step (the reuse in `_border_tangent` with a direct
    solver to be checked). Expected 2-3 factorizations, against 5-10
    of the fixed-point iteration of old fempy
    (`solve_self_consistent`, `CIJKL_CS`). Start: the local-D result.
  - One cell or a list of cells. A list: one D for all cells, the
    surroundings the ensemble mean, C_s = mean_i C_app_i(C_s), the
    Jacobian the mean of the cells' (`reduce=`: another estimator, e.g.
    the mean of the compliances; which is better: research). The
    result keeps every cell's C_app (all computed with that D), not
    only the mean: the scatter is what the research needs.
  - A scalar isotropic cell (kappa = a_s / ell): one number, a secant
    root-find, 3-4 solves.

#### Apparent tensors, ensembles, applications (decided 2026-12-06)

- **Names:** C_app, the apparent tensor of a cell (Huet: it depends
  on the conditions and the cell's size; only an RVE gives the
  effective one). One cell: the Macro's shape twice (C_ijkl for a
  symmetric strain, minor and major symmetric; (ndime, ndime) for a
  scalar gradient); a list of cells: (n, ...). (Not a k x k matrix of
  the Macro's independent components: its shear columns would be
  doubled, unsymmetric; acoustic needs C_ijkl anyway.) Earlier drafts
  wrote C_bar: dropped, it suggests the effective tensor. C_s: the
  springs' tensor of the self-consistent helper (one cell: C_s =
  C_app).
- **Core, fempy/homogenization.py:**
  - `apparent(cells)`: C_app of a cell, a Model with its conditions
    (`model.with_constraints([...])`; fixed dofs in the Model), under
    any conditions that drive a Macro: `Affine`, `Periodic`,
    `Minimal`, `Generalized` (D given or C and ell), `Lagrange`. The
    Macro is found among the constraints (exactly one), switched to
    strain control, the k unit strains solved with one factorization
    (a linear cell; a nonlinear one: the tangent at the given u and
    state). A list of cells: an array (n, ...). Differentiable in
    forward and reverse mode through newton's rules (the cells'
    material parameters traced): dC_app/dtheta for every kind of
    conditions, not only the self-consistent ones.
  - `self_consistent(cells, reduce=mean, tol=, maxiter=)`: the cells
    with a `Generalized` (C and ell: it keeps ell, so D is rebuilt from
    C_s; D is data of the springs, no recompilation). Returns C_app
    (one cell, or (n, ...) for a list) and C_s. Its derivative by the
    implicit function theorem at the fixed point (`custom_jvp`): the
    Newton loop runs on the primal values only (it must not be traced:
    Application's forward mode runs vmap(jvp) over the run), the
    tangent dc* = (I - dF/dc)^-1 dF/dtheta with the last Newton step's
    Jacobian, then per cell dC_app_i = dC_app_i/dtheta + dC_app_i/dc
    dc*. Linear in the input tangents: reverse mode by transposition.
  - Statistics are not in the core: numpy / jnp over the (n, ...)
    array (mean, std, median, quantiles, covariance).
- **Ensembles are applications, not a core class.** An `Ensemble`
  class (cells, conditions, cached C_app, statistics, derivatives) was
  considered and dropped: it is an `Application` and a `Study`:

      class SVEs(Application):
          parameters = [Parameter("E_inc", 70e9, (10e9, 200e9)), ...]
          outputs = [Output("C_app"), Output("C_mean"), Output("C_std")]

          def setup(self, n=20, seed=0, conditions="periodic", ell=0.3):
              self.domains = [voxel_cell(seed + i) for i in range(n)]

          def build(self, p):             # a list of Models (cells)
              return [cell(d, p, self.conditions, self.ell)
                      for d in self.domains]

          def final(self, cells, result):   # jnp: differentiated
              C = apparent(cells)           # or self_consistent(...)[0]
              return {"C_app": C, "C_mean": C.mean(0),
                      "C_std": C.std(0)}

      app.jacobian("C_std", ["E_inc", "nu_inc"])
      st = Study(app, "studies/sve", free=["E_inc", "nu_inc"])

  Two levels of randomness kept apart: the microstructure in the
  options (n, seed: one run is the whole ensemble at one theta), the
  material parameters in the Study's points. `Study.arrays("C_app")`:
  Y (m, n, ...); `Study.jacobians` of any statistic; the workers make
  the application from its class and options (a deterministic setup:
  the same cells). Comparing conditions: one Study per `conditions`
  option. Limits: parallel over the points (the workers); the cells of
  a run are one batch when they stack (below), else solved in turn;
  cells of different meshes compile each (per worker; the persistent
  cache); the microstructure is not a Study dimension (a seed changes
  the structure; the self-consistent conditions need all the cells in
  one run anyway); a large n puts C_app as JSON in index.jsonl (keep
  it in the npz only, if needed).
- **Batched cells (done 2026-12-08, branch batched-study):**
  `apparent(cells)` (and `self_consistent`, each iteration) solves the
  cells as one batch when they have one structure (`fempy._stack`:
  the treedef and the traced shapes, the constraints without their
  values, the fixed dofs; built on one domain object: voxel cells,
  random material fields on one mesh, meshes moved by their
  coordinates) and their tensor does not depend on the state (every
  law "constant", affine constraints: ties, Dirichlet, Macro and the
  `affine` Lagrange / MacroEnergy parts of Minimal and Generalized;
  the default u and state). One compiled function per structure:
  `jit(vmap)` over the cells of newton's tangent rule
  (`_border_tangent`) in each Macro direction, from the template's
  setup (`_newton_setup`, no solve: state-free); the solves one
  callback for the batch, one factorization per cell (PARDISO /
  SuperLU: a solver per member, kept for the tangent solves of
  derivatives; the border and right-hand side in one solve). The same
  tensors and derivatives (forward, reverse) as in turn, `batch=False`
  the loop; anything else falls back to it. Measured (20 cells, CPU,
  warm): `apparent` 8x8 11-14x, 64x64 3.5-4.3x; `self_consistent` per
  run 8x8 7x, 64x64 2.3x; Jacobians 2.2-4.5x; 256x256 (132k dofs)
  1.9-2.9x (CPU, GPU): the skipped primal newton (two r + K assemblies
  a cell), one factorization a cell either way. Profile before: 80-98%
  of a cell's time overhead (~25 jitted calls through JAX's slow path
  under jacfwd), the solves 2-20%. Open: cells of nonlinear laws (the
  primal: a jittable newton), equal meshes built apart (topology
  compared by identity), the setup of Minimal cells (`_pins`, ~50 ms a
  cell, the same for all: cache it).
- **Compiled steps (done 2026-12-08, branch batched-steps):**
  `fempy._scan.iterate(an, times, record, key)` steps an Analysis,
  each maximal run of equal steps (up to rounding, at least two) that
  qualifies as one `lax.scan`, cached per structure (the treedefs of
  the step model and the model, the integrator and its coefficients,
  the fixed and Dirichlet dofs, the solver's kind, the record). It
  qualifies from the first step of the analysis (its start eager in
  `_scan._start`, without a solve: the integrator chosen, the
  constraints checked, Newmark's initial acceleration; the first step
  stays eager while `analysis._CHECK_TIERS` checks the eager steps'
  tiers, as in the tests, and for BDF(2), whose first step is BDF(1);
  from the first step since 2026-12-09) when the step is of the tier
  "constant" (K once per dt),
  the model has no time among its needs, fixed mass and damping, no
  storage, no free out-of-plane components, only Dirichlet constraints
  (their values per step computed before: amplitudes; the lifting only
  if a value changes) and fixed dofs, the integrator Static, BDF
  (BDF(2) after a step of the same length) or Newmark /
  GeneralizedAlpha, and a solver that keeps a factorization (PARDISO,
  SuperLU, cuDSS). A step in the scan: r0 of the state (one residual
  assembly at u = 0; none for stateless laws), the residual of the
  integrator's affine system at the step's start, one solve with the
  step matrix's kept factorization (`solvers._kept_solver`:
  `_HostLinear.factorize` once, called back with the matrix's values;
  `again` each step, called back with the right-hand side only; a
  `lax.custom_linear_solve` whose derivative solves use the same
  factorization, forward and reverse), the rates, the end forces K u +
  r0 + C v (no second assembly) and the state update. `record` is
  traced on a view of the analysis at each step (u, v, a, t traced,
  the states, the model of the run's leaves, field(): stress of the
  state, the reaction); one that needs t concrete fails to trace: the
  run eager, the structure not tried again. A state update that is
  not finite sends the analysis back to the run's start, stepped
  eagerly (its errors and step cuts as before). After the run the
  analysis is as after its eager steps (u, v, a, the states, the
  carry of the integrator, the Dirichlet reactions, the static
  reaction). Used by `Analysis.run` (not with a callback),
  `Application.run` (not with a failure criterion: evaluated on the
  analysis at each step) and `Application._traced` (jacobian, fit).
  Results equal the eager ones to ~1e-12. The factorization is freed
  after a concrete run; under a transformation (its backward pass
  later) it is kept, the oldest freed beyond `_POOL_MAX` kept or
  `_POOL_DOFS` dofs. `_scan._ENABLED = False` steps everything
  eagerly.
- **Batched runs (2026-12-09, branch batched-points):**
  `_scan.batch(analyses, times, record, key)` steps many analyses
  (one application at other parameter values) as iterate() does,
  returning an iterator of records per analysis. At each round the
  members are grouped by their position, the run's length, the plan's
  key and the shapes of the run's arguments; a group of two or more
  is one `jit(vmap)` of the run over the arguments' leaves (`_args`:
  NumPy where it can, stacked on the host; a leaf the same for all,
  one object or equal NumPy values, not stacked: e.g. the times, the
  domain). The kept factorizations of the batch together
  (`_HostLinear.factorize`/`again`: cuDSS uniform batches, PARDISO on
  threads); the records copied to the host once (NumPy leaves), the
  members' end states split (below). A member that is not
  finite goes back to its run's start, stepped eagerly; a member's
  error is raised by its iterator where it occurred (the others go
  on); a member alone, or of another structure, runs as in iterate.
  The members' end states split by `jnp.unstack` per leaf (a jitted
  split of the whole tree, B x leaves outputs, compiled 80 s at B =
  64). FWD (120 steps), warm, per point (`Application.run_batch`), on
  the GPU node: cuDSS 0.129 / 0.089 / 0.080 s at B = 4 / 16 / 64
  (alone 0.35 s), PARDISO 0.186 / 0.141 / 0.127 s (alone 0.43 s); on
  the CPU no gain (0.56-0.60 s, alone 0.60 s); the first call of a
  batch size 3.5 s at B = 4, 13 s at B = 64.
- **Batched Jacobians (2026-12-10, branch batched-jacobians):**
  `Application.jacobian_batch(output, points, wrt, at, mode)` is one
  differentiation of the runs of all points: f(X) stacks the members'
  outputs, X the wrt parameters of each point (B,); forward mode one
  `jax.jvp` with the directions batched (direction j: parameter j of
  every point at once, the members independent), reverse mode one
  `jax.vjp`, a pullback per component of the value (the same
  component of all members at once). Inside, `_scan.batch` runs the
  traced members of one structure as one `jit(vmap)` too (their
  factorizations kept for the tangent and adjoint solves, not
  released; finiteness not checked, as the eager steps under
  tracing). The records of a batched run are handed over per member
  as one stacked segment (`_scan._Records.take`): sliced per step and
  stacked again, each slice an eager operation under jvp(vmap) of
  ~1.3 ms, they cost 0.15 s a point. Per point: (value, derivatives,
  Result); a build error 'error', a run not converging 'failed' (no
  Jacobian, the others go on), a failure criterion checked by a plain
  run first (as jacobian); the Result of the whole run from the same
  pass (`has_aux`: the outputs per step and final's, traced) when the
  output needs all steps. FWD (basin, 5 parameters), warm, per point
  on the GPU node with cuDSS: forward 0.475 / 0.432 / 0.411 s at B = 4
  / 16 / 64 (alone 1.13 s), reverse (9 pullbacks) 1.39 / 1.02 s at B =
  4 / 16 (alone 3.65 s); the CPU no gain (PARDISO forward 3.07 / 3.01
  s, alone 3.10 s).
- **Traced setup by twins (2026-12-10, branch traced-setup):** under
  jvp(vmap) the setup of a traced member (build, plan, the Newmark
  start's solve, the run's arguments) was ~2750 small jitted calls on
  JAX's slow path at B = 16, ~0.15 s a point. Now the derivatives
  (`Application.jacobian`, `jacobian_batch`) also build each point at
  its plain values, a twin: `_scan.batch(..., plain=twins)` plans on
  the twin (the host's fast paths; no initial acceleration there, and
  M and C known from the structure: `Model._damped`, nothing
  assembled), and when the member's whole run is one run of compiled
  steps from its start, the run's arguments come from the member's
  own model and state leaves by one `jit(vmap)` of the preparation
  for the group (`_scan._preparer`: the step model, the Newmark
  start, K, M, C, `_args`; compiled per structure, times, leaves'
  axes and count). The preparation's structure is the twin's (a
  Model's constraints and amplitudes are static, not leaves: values
  traced there would leak into the cached compilation); the
  member's prescribed values and loads are computed from the member
  itself and given as inputs (V, F), and its lift decided by its own
  values. A preparation that does not trace: the structure not tried
  again by twins (`_NO_TWIN`), the members set up traced as before.
  Reverse mode: the pullbacks of all components batched (jax.vmap of
  the vjp: the transposed preparation and each step's adjoint solve
  once for all; in chunks of `_PULLS` = 1024 cotangents x points).
  The kept factorizations of a derivative freed when it is computed
  (`_scan.released`), not left until the next ones push them out
  (B = 64 did not fit cuDSS's share of the V100S after B = 16). FWD
  (basin, 5 parameters), GPU node, cuDSS, warm, per point: forward
  0.393 / 0.311 / 0.316 s at B = 4 / 16 / 64 (alone 0.955 s; before
  0.475 / 0.432 / 0.411, alone 1.13), reverse 0.741 / 0.624 s at B =
  4 / 16 (alone 1.60 s; before 1.39 / 1.02, alone 3.65). CPU,
  PARDISO: forward alone 2.88 s (3.10),
  batched no gain; reverse alone 4.34 s, batched no gain. Left: the
  traced build of each member (~0.035 s; a build under jax.vmap of
  the members would do it once, but needs a build that vmaps).
- **Reverse-mode memory (2026-12-10):** the reverse pass of a run
  keeps per step what each step's linearization needs. The sparse
  product's einsum (`assembly._ell_product`) kept the gathered rows
  x[col] (nnode x row width x k, 21 times x for quad8 in 2D), five
  products a step: 0.6 GB a point for FWD (5916 dofs, 120 steps),
  B = 64 did not fit the V100S (22.6 GiB at B = 32). The product is
  `jax.checkpoint`ed: x kept, the gather redone in the backward pass.
  The kept residuals 2.44 -> 0.28 GiB at B = 4; peak 0.80 / 2.93 /
  7.55 GiB at B = 4 / 16 / 64, reverse B = 64 0.765 s a point with
  `_PULLS` = 256 (3 chunks of the 9 pullbacks). `_PULLS` raised to
  1024: all 9 in one pass at B = 64, 0.624 s a point, peak 11.4 GiB
  (~12 MB per cotangent x point, the adjoints of the members' matrix
  blocks carried by the backward scan; at most ~12 GB over the base
  for a model of FWD's size). Forward mode and CPU times unchanged
  (+-5%).
- **Application without steps:** `build` may return a Model or a
  list of Models (cells solved in `final`), besides an Analysis or a
  coupled one. Then there is nothing to step: `times` is not required,
  `record` is not called (outputs per run only), `final(models,
  result)` computes the outputs; `check()` inspects the Models
  directly (`_models`), no adapter object and no private `_runs`.
  `run` and `_traced` skip the loop over the steps. Also for any
  steady application, not only homogenization.

#### Coupled problems

- **Scalar fields (Heat, Flow):** the same code. `Macro(grad=G,
  sym=False)` of shape (ndime,) (periodic conduction works today:
  test_macro_scalar_gradient), the average int T n dS / V - G, the
  springs psi = 1/2 kappa (T - G . x~ - T_bar)^2. kappa of a Model
  from the tangent of its flux, dq/d(grad T) at the initial state
  (`_at_points` has the diffusion branch). The level T_bar: a given
  value (`value=` of Generalized, 0 by default); linear conduction
  does not depend on it, lambda(T) and coupled eigenstrains do.
- **Effective coupled properties need no coupled solve:** single-field
  cells, each with its own Macro and generalized conditions.
  Thermoelasticity: C by strain control; the expansion alpha_bar from a
  uniform dT (a given field) with Sigma = 0 (the solved H = alpha_bar
  dT; the springs' target H x~ has the total strain, so the outside
  expands with the cell; a homogeneous cell gives u~ = 0). The
  conductivity from a Heat cell. Biot: drained C; the Biot coefficient
  and modulus from a uniform pore pressure P_bar (Sigma = 0 or eps = 0,
  the fluid content); the permeability from a Flow cell.
- **One cell with both fields:** staggered `Coupled` solves each model
  by its own newton with its own constraints, so a Macro and
  generalized conditions per field should work (T fluctuations feeding
  the eigenstrain); a test in step 2. A monolithic block (Biot,
  verification/footing_clay.py) takes Dirichlet constraints only
  (_monolithic.py): ties, Lagrange, Macro and MacroEnergy there need
  stacking with the field's dof offset (as `_stacked` for Dirichlet)
  and the bordered solve of the block. Needed only for transient cells
  (micro consolidation in FE2): later.

#### Plan

Each step its own branch and commit(s), approved one by one.

1. **MacroEnergy in newton** (branch `macro-energy`; done
   2026-12-03, fempy/tests/test_macro_energy.py): the blocks above
   in `_newton`, `_solve_border` (direct and Schur), `_state_out`,
   `_newton_ad` / `_border_tangent`; composite constraints (`parts()`,
   expanded where newton collects them, results back to the
   composite). Tests: a quadratic E(u, H) against
   its closed form; strain-controlled Sigma(eps) followed by stress
   control with that Sigma (the same u and eps); mixed control; ties
   with MacroEnergy together; direct, AMG and CG solvers; jax.jvp of
   Sigma against finite differences, and with respect to a param of
   psi; a composite of a Lagrange and a MacroEnergy equals the two
   given apart.
2. **`Generalized` and `acoustic`**, split (2026-12-03):
   - **2a** (branch `generalized`; done 2026-12-03,
     fempy/tests/test_generalized.py): D given, or C (given values or
     fields) and ell. Tests of `acoustic`: isotropic C against (lam + 2
     mu) n n + mu (I - n n) (pointwise the `Springs` stiffness k_n =
     (lam + 2 mu) / ell, k_t = mu / ell, so no separate `Springs` test),
     the scalar case, an anisotropic C against the index sum. Tests:
     the patch test (a homogeneous cell: C exact for several ell); ell -> 0
     against `Affine` (u at the nodes too, quad4, quad8, tria3), ell ->
     inf against the average condition; average <= generalized <=
     affine and monotone in ell; the Hill-Mandel identity; E.stress ==
     average_stress(residual); no anchor dofs; stress and mixed
     control; dSigma/dl; a small 3D cell; a scalar field with `value=`.
   - **2b** (branch `generalized-model`; done 2026-12-04,
     fempy/tests/test_generalized_model.py): C from a Model (the
     element-mean law tangent at the initial state, indexed by
     `pelem`). Scalar fields: conduction against old fempy's
     `PoissonSVE.solve_generalized` (branch refactoring: the same kappa,
     its closed-form tensor). The thermal expansion of a two-phase cell
     (Sigma = 0 under a uniform dT); a staggered thermoelastic Coupled
     cell with a Macro and generalized conditions per field.

   As built (2a): V defaults from the boundary alone, by the
   divergence theorem (V = int x . n dS / ndime; a boundary domain has
   no link to its cell; exact for straight-sided cells); x_c = 0 by
   default, as `Affine` (2026-12-04: a gauge on a closed boundary, see
   the formulation). 'where' is the outer boundary only, closed: the
   walls of holes inside the cell are left out (traction free; the
   average over the outer boundary is that over the gross cell, voids
   included). The springs need a quadrature exact for products of the
   shape functions (degree 2p on the faces): with the default one
   point of line2 / tria3 faces (two of line3) alternating nodal
   values cost no spring energy, and ell -> 0 missed `Affine` by
   ~1e-3. `Generalized` raises the face degree of its boundary (the
   parent's bdegree). The same holds for the model's `Springs`,
   `Convection` and `Dashpot` on such faces: since 2026-12-16 all the
   terms without derivatives of a model (the mass and the body forces,
   the capacity, the f of loads, dashpots, springs, convection,
   reactions, radiation) are on the rule of the degree 2p
   (`domain._exact_rule`, by `Domain.with_quadrature`; one more for an
   axisymmetric body, p more for a measure at the nodes), and
   `Generalized` takes its faces from the same rule.

   As built (2b): `Model.moduli(u, state)` (fempy.materials.moduli),
   the laws' tangent moduli at the Gauss points by a jacfwd of the
   point law (`_at_points`, what='moduli'): a solid's d sigma / d eps
   (3 x 3 x 3 x 3, minor symmetric; plane stress condensed in the law),
   a diffusion law's -d q / d grad u (3 x 3). `C=model` takes them at
   zero u and the initial state (an unbound model, its coupling fields
   missing, raises: give `with_fields`, or the model before its
   effects: the moduli of a linear law do not read them); C may also be
   a field of the cell (element means of the faces' parents, by
   `pelem`); 3D moduli of a 2D cell are cut to the in-plane ones. A
   Model takes its constraints when made, so conditions built from it
   are added by `Model.with_constraints` (the axis constraint of an
   axisymmetric solid stays last). Checks: old fempy's tria3 cell with
   an anisotropic inclusion, its faces patched to two Gauss points (it
   had one: the zero-energy mode above), agrees to ~1e-15 for three ell
   (fixture fempy/tests/data/old_poisson_sve.npz); the thermal
   expansion by Levin's uniform field (both phases at the same stress:
   u = e x, the springs unloaded) and Sigma = 0 against e I - C^-1 s I;
   a staggered `Coupled` step of a Heat cell (G given) and a Mechanics
   cell (Sigma = 0) equals the two solved by hand.
   - **2c: holes cut by the cell boundary** (decided 2026-12-04, its own
     step; branch `generalized-holes`, done 2026-12-04,
     fempy/tests/test_generalized_holes.py): the outer solid boundary Gamma_o is then open (int n dS !=
     0), V cannot come from it (`volume=` required) and int sym(u (x) n)
     dS / V = H misses the box patches over the voids. The fluctuation
     form: int_Gamma_o sym(w (x) n) dS = 0, w = u - H x~, i.e. u = H x~
     assumed across the void patches; equivalently the average
     sym(H G) with G = (1/V) int_Gamma_o x~ (x) n dS (= I on a closed
     boundary: today's condition). x_c stays a gauge (everything in w).
     Needs `Lagrange` with a linear macro map (g = h(u) - sym(H G))
     instead of - H. Old fempy (branch legacy-dev, `SVE` in
     fempy/rve/elastic/rve.py) did exactly this: `VOL_outer` = int_outer
     x~ (x) n dS (x~ from the solid's centroid `XC`), the multipliers'
     right-hand side EPS @ VOL_outer (`rhslm_func`), the strain back
     from the boundary by a Lyapunov solve (V^T E + E V = 2 int sym(u
     (x) n) dS, `EPS2func` / `EPS3`), `VOL` = VOL_outer[0, 0] or given
     ("important when internal voids cross the boundary"). Its outer
     boundary group `__OUTER__` was found automatically
     (fempy/domain/domain.py: connected components of the boundary's
     edges by networkx, the outer one with the smallest x; the rest
     `__INNER__`); a helper of that kind (or a closedness check, |int n
     dS| ~ 0, with an error asking for `volume=`) belongs here too.
     Test: a plate with a hole cut by the edge; ell -> 0 against `Affine`
     on Gamma_o, Hill-Mandel, E.stress == average_stress / V_box.

   As built (2c): `Lagrange(..., macro_map=f)`, g = h(u) - f(H) with f
   linear; newton needs nothing else (its g = h(u) + Bz z: Bz = -f of
   each component's basis tensor instead of -I; the flux, the reaction
   Bz^T lam, follows). `Generalized` checks |int n dS| <= 1e-10 |Gamma|
   (`closed`): closed as before (no map; G = I up to round-off); open:
   macro_map sym(H G) (H G for sym=False and a scalar field) and the
   average of u - value (int n dS != 0: the level enters; concrete).
   The volume: `volume=`, else the Macro's, else from a closed
   boundary; open without either is an error; a Macro without a volume
   gets that of the conditions, so its flux is the gross average also
   with holes inside a closed outer boundary (before: per the solid's
   volume, the Macro's default). No outer-boundary helper: Gamma_o is
   selected by the user (the faces on the box's sides; the walls of a
   cut hole join the outer loop, so old fempy's connected-component
   `__OUTER__` would include them, not what the fluctuation form
   wants). Tests: a staircase hole cut at x = 2 (G against its chord),
   ell -> 0 against `Affine` on Gamma_o (quad4, quad8, tria3),
   Hill-Mandel with V_box, E.stress == average_stress(r, V_box), the
   fluctuation's average over Gamma_o zero, x_c a gauge, stress and
   mixed control, ordering in ell, a scalar field (the level does not
   change the flux), a hole inside (gross average), macro_map itself;
   against old fempy's `PlaneStrainSVE` on the same tria3 cell (fixture
   fempy/tests/data/old_elastic_sve.npz, three ell): u to ~1e-17, E.stress
   the box average of the stress of its u, its multipliers = ours / V
   (its rows without the 1/V). Old fempy needed two patches: two Gauss
   points per face (as in 2b), and the springs on the outer group only
   (its `dik_update` assumes the outer group is the whole boundary: a
   shape error otherwise, so its cut holes never had springs).
3. **Apparent tensors and the self-consistent D** (branch
   `self-consistent`; see "Apparent tensors, ensembles,
   applications"), split:
   - **3a** `apparent` (fempy/homogenization.py). Tests: the
     example's per-strain solves (Affine, Periodic, the average) and
     Minimal, Generalized; a homogeneous cell gives C under every
     condition; a list of cells equals the cells one by one; the
     ordering minimal <= generalized <= affine; dC_app/dtheta forward
     = reverse = finite differences; a scalar field.

     As built (3a, 2026-12-07; fempy/tests/test_homogenization.py):
     `apparent(cells, u=None, state=None, t=0.0, **options)`, the
     full tensor (the Macro's shape twice), a jax.jacfwd through
     newton over the Macro's independent components (Model.solve got
     return_macro=True), each split over its symmetric pair; the Macro
     switched to strain control and restored. The scalar periodic
     laminate gives the arithmetic and harmonic means exactly.
     Found on the way: (i) wrong derivatives through newton under
     PARDISO, rarely and only under load (C off by 1e-4 to O(1), a
     deadlock once): XLA runs host callbacks on its threads, also
     while Python goes on, and a tangent solve interleaved with a
     forward one on the shared solver; host solves are now serialized
     (`_HOST_LOCK` in fempy/solvers.py, test_host_solves_serialized).
     (ii) Minimal's tangent solves under PARDISO were accurate to ~3e-9
     only (deterministic; SuperLU exact, PARDISO's refine did not
     help): its singular K bordered by the rigid-motion rows got
     perturbed pivots (~1e-8) in the symmetric indefinite mode;
     `Pardiso` now factorizes such a matrix again as unsymmetric (LU;
     branch `pardiso-fallback`), the tests use the default solver.
   - **3b** Application without steps (fempy/application.py). Tests:
     a list of cells as the model (run, check finds a parameter that
     does not reach them, jacobian forward = reverse = finite
     differences of an output of shape (n, ...) and of a statistic);
     a Study of it (arrays, jacobians, workers); the stepped
     applications unchanged.

     As built (3b, 2026-12-07; fempy/tests/test_application_stepless.py):
     no `self.times` in setup makes the application stepless
     (`app.stepless`; an output per step is then an error), `build`
     checked against the kind (`_build`: a Model or a non-empty list of
     Models without steps, an Analysis with them), a ConvergenceError
     in `final` a 'failed' run (no derivative, also a stored one in a
     Study). `check()` now also reads the data newton takes, traced,
     from the constraints (Macro controls, MacroEnergy params:
     Generalized's D from C and ell; before, only Dirichlet values):
     a parameter reaching the cells only through ell was reported lost.
     Found on the way: a cell built again compiled newton's parts anew
     (a warm run of three 4 x 4 cells 7.4 s, now 0.15 s): the
     constraints are keyed by value (`fempy.pytree.value_key`, branch
     `constraint-cache`; docs/design/application-design.md step 2).
   - **3c** `self_consistent`; derivatives with respect to ell and the
     material parameters (through D(theta)). Tests: Newton and the
     fixed-point iteration reach the same C_s, Newton in 2-3
     factorizations; idempotent on a homogeneous cell; a list of one
     cell equals the cell; C_s the mean of the returned C_app; the
     derivatives (custom_jvp) forward = reverse = finite differences,
     also through an Application; against old fempy's
     `solve_self_consistent` if it runs.

     As built (3c, 2026-12-07; fempy/tests/test_self_consistent.py):
     `self_consistent(cells, reduce=None, tol=1e-10, maxiter=20,
     method="newton", info=None, **options)` -> (C_app, C_s).
     `Generalized` keeps `ell` (on the points of 'where';
     `_springs_D(C, ell)`, `_set_D(D)` swap the springs' params, then
     restored). c: the upper triangle of M_ab = b_a : C : b_b over the
     Macro's basis, back by the dual basis b_a / mult_a (constant
     matrices: a scatter would not transpose). Newton on F(c) =
     reduce(C_app(c)) - c, the value and dG/dc by one vmap(jvp) over c;
     "fixed" the plain iteration. Start: the Voigt mean of the cells'
     moduli (not the local-D result: the cells' own D may be traced by
     an outer jvp, the iteration must run on concrete values; a
     homogeneous cell needs no iteration). custom_jvp over the cells'
     float leaves and the ells: dc = (I - dG/dc)^-1 dG/dtheta at the
     fixed point (dG/dc at c*), dC_app by a jvp in (theta, c); reverse
     mode by transposition. Not under jax.jit (a clear error), no
     second derivatives. Old fempy (PoissonSVE.solve_self_consistent,
     its faces patched to two Gauss points, iterated to 1e-14; fixture
     key A_sc in old_poisson_sve.npz): equal to ~1e-14 for three ell;
     Newton 2-3 iterations, one factorization per evaluation of C_app
     (4 counted), the fixed-point iteration 5-6 (old fempy ~8 to
     1e-14). A warm application run of two cells 0.6 s, a jacobian
     ~1 s; the first compiles the nested derivatives (~10-15 s).
4. **Examples and docs:** examples/rve_homogenization.py gets
   `Generalized` and `Minimal` and an ell sweep. An ensemble application
   (examples/sve_ensemble.py: random voxel cells, the conditions an
   option, C_app and its statistics; a short Study over the materials;
   jacobian of the scatter). A random (non-periodic) voxel cell shows
   the size convergence against the average and affine conditions (as
   example 2 of the 2023 paper). Module docstrings; ROADMAP
   (Homogenization module).

   As built (4, 2026-12-07; the three run in CI as smoke runs):
   - examples/rve_homogenization.py: now a cell Model with groups and
     `apparent` (the hand-made newton system, the Lagrange average and
     the boundary-force check of the old version dropped: Minimal
     replaces the average); Reuss <= minimal <= generalized (ell from
     1e3 to 1e-4 cell sizes, reaching both limits to ~5e-5) <= affine
     <= Voigt, periodic between minimal and affine; self-consistent
     for ell = 1, 0.3 (3 Newton iterations); uniaxial stress by mixed
     control equal to 1 / (C^-1)_11 of the apparent tensors.
   - examples/sve_ensemble.py: an Application without steps; the
     materials element fields on one mesh (masks in the options), so
     the n cells compile once (0.06 s a cell after the first; cells as
     element groups would differ in structure and compile each). Mean
     and scatter per condition, jacobians of C_mean and C_std, a Study
     of 4 Sobol points with stored jacobians.
   - verification/sve_size.py: conduction; windows of L = 2..F voxels tiling
     one random F x F medium (independent random cells left the trends
     inside the scatter). The partition theorem shows: the affine mean
     <K> decreases with L, the minimal <K^-1>^-1 increases (the mean of
     the stiffnesses of the minimal cells is not monotone). ell / d =
     0.33 is not flat in L here (2D, contrast 10: 3.07 -> 2.51 from L =
     2 to 16), ell / d = 1 flatter (2.69 -> 2.45): the paper's ell is
     not general.

#### Naming and `Minimal` (2026-12-04, branch `minimal`)

The conditions of a cell, stiffest to softest, with the usual names
(the table in the docstring of fempy/constraints.py): `Affine` (KUBC),
`Periodic` (PBC), `Generalized` (Robin to H x plus the average),
`Minimal` (MKBC; its traction is the uniform -Lam n / V, so under stress
control it is SUBC, t = Sigma n: one condition, two controls). `Tie`,
`Lagrange` and `MacroEnergy` are the mechanisms underneath, not
conditions; mixed macro control belongs to `Macro` and works with each;
mixed uniform conditions per face are not a class.

- **`Minimal(where, macro, center, volume, value, rigid=True)`:** the
  average of `Generalized` without springs (shared `_average`; G and V
  the same, holes cut by the boundary included). The rigid motions the
  average leaves free are pinned by Lagrange rows on int (u - value) dS
  and int skew((u - value) (x) n) dS, only those: the modes'
  action on the average (translations sym(e (x) int n) / V, rotations
  sym(W G); scaled by the cell size) by an SVD, its null space pinned.
  Equilibrium then makes the rows' multipliers zero (tested), so the
  solution is that of the average alone: Generalized for ell -> inf (the
  same Sigma and strains; u up to the free rigid motion). Closed: all
  modes free (3 rows in 2D, 6 in 3D, 2 for sym=False, 1 for a scalar
  field: its level, = value). The cut cell of the tests: the average
  catches two of three (one row). No anchor dofs; K stays singular, so
  a direct solver.
- **Cut voids under minimal conditions:** the uniform traction must
  balance on the open boundary, Lam . int n dS = 0: the components of
  Sigma along the missing area vanish (a chord cut from x = 2: Sigma_xx
  = Sigma_xy = 0, also Generalized for ell -> inf). Static conditions
  carry no load across a cut void; flux control of those components is
  singular. Physical, not a defect; noted in the docstring.
- **Closedness from the topology** (`_closed`): every corner node of
  line faces, every edge of surface faces, shared by an even number of
  faces. The earlier |int n dS| ~ 0 failed for an axisymmetric measure
  (int n 2 pi r dS != 0 on a closed loop).
- **The volume** (`_cell_volume`, all three): volume=, else the
  Macro's, else int x . n dS / ndime from a closed boundary with no
  measure or a constant thickness; an open boundary needs it (error);
  a Macro without one gets it. `Affine(nodes, macro, center, volume)`
  does this when 'nodes' is a boundary domain and the macro a Macro
  (d.boundary with holes' walls: the solid volume, as before; the outer
  boundary only: the gross one); other node selections keep the Macro's
  default unless volume= is given.

#### Later (not planned)

- **Nonlinear cells (plasticity, damage):** step 2 works as is with an
  elastic D, as a heuristic. Closer: D from the local tangent at the
  start of each step, frozen in the step (the springs then incremental,
  t = t_n + D_t du~: a traction state at the boundary points, which
  fempy has not yet); or self-consistent per step, lagged (D from the
  previous step's C_app: one solve per step).
- **Localization:** with D from the local tangent, a band reaching the
  boundary softens its springs and can leave the cell (close to the
  percolation-path-aligned and weakly periodic conditions). After the
  peak no condition restores scale separation (see FE2 in ROADMAP).
- **Cracks cutting the boundary:** as the holes of 2c (Gamma_o open
  at the crack's mouth); not tested.
- **Holes cut by the boundary in `Affine` and the minimal kinematic
  conditions:** done 2026-12-04 (branch `minimal`, see "Naming and
  Minimal" below); left: a check that H -> sym(H G) is invertible (a
  hole removing most of a side).
- **Monolithic blocks** (Biot cells, transient): ties, Lagrange, Macro
  and MacroEnergy stacked into the block (see Coupled problems).

#### Open points

- Names (settled 2026-12-03): `MacroEnergy`, `Generalized` (a
  composite constraint), `acoustic` (fempy.tensor).
- Default D (settled 2026-12-03): local, D = acoustic(C, n) / ell with
  C of the material next to the boundary point. Self-consistency is a
  loop of solves, not a property of the constraint: the helper of
  step 3 (per cell or over an ensemble) updates the D of a
  `Generalized`, when asked for. Local D reproduces the papers and old
  fempy, takes one solve (one newton per step when frozen in nonlinear
  cells), and softens with a band reaching the boundary; per-cell
  self-consistency has the bias of a cell seeing itself as its
  surroundings, the ensemble version needs a list of cells.
- ell (settled 2026-12-03): required, no default from the cell size.

## 5. Compatibility

- `Analysis(d, physics, ...)` keeps its signature; it builds a Model
  internally. All examples and tests run unchanged in step 1.
- `Analysis.field(name)` and the current properties (`stress`,
  `mises`, ...) keep working; the properties stay as thin aliases
  until results are `field`-only (a separate, decided change).
- `dynamic=` keeps working until `integrator=` lands (step 2), then is
  deprecated.

## 6. Plan

1. **Model**: the class, the pure functions, `Dirichlet` / `Load` /
   `Dashpot` as pytrees; `Analysis` delegates to it. A refactor: no
   change in results, all tests pass as they are; new tests for the
   pure functions and `jax.grad` with respect to a Model.
2. **Integrators**: `Analysis(model, integrator=...)`: static,
   Newmark, GeneralizedAlpha as objects that build the step system;
   then BDF(1, 2) for first-order problems (conduction).
3. **Speed via Model**: only arrays into compiled code (one flatten of
   the structure per model), one compiled state update for all groups,
   load vectors built once and scaled by a(t), a `linear` model flag
   (one assembly per step).
4. **Jittable newton**, then `jit` / `vmap` of `Model.solve`, `Model.step`
   for `lax.scan`.
5. **FE²** on top (host loop first).
6. **Multi-field** (D4 stage 1), each its own commit:
   1. the laws: solid laws on `Solid`, the `KelvinVoigt` type check,
      the `Diffusive` laws (`Fourier`, `Darcy`, `Fick`) and their
      kernel;
   2. `Material` (laws and shared parameters), the physics
      `Mechanics`, `Heat`, `Flow`, `Diffusion`, the volume and Robin
      terms (`Convection`, `Springs`, `Dashpot`), nonlinear boundary
      terms (radiation); single-field tests against exact solutions
      (steady, transient BDF, convection, axisymmetric);
   3. `of` (fields, derived quantities, "x", "t"; in materials, loads,
      boundary terms), the effects, `Coupled` (field names, ordered /
      iterated staggered, prescribed fields), the coupled `Analysis`,
      reassembly of field-dependent matrices; tests (thermal strain
      cases, `jax.grad` through a coupled run). Done: 6.3a (`of` in
      laws, effects, `with_fields`), 6.3b (`Coupled`, the coupled
      `Analysis`), 6.3c (`of` in matrix coefficients, loads and
      boundary terms);
   4. the pavement example (a daily temperature cycle, thermal
      stresses in a viscoelastic layer), ROADMAP. Done:
      examples/pavement_thermal.py; the loads and matrices rebuilt per
      step compiled (one function per model structure);
   5. storage laws with state (enthalpy with ice content, retention
      curves; replaces the H(T) item), rates of another physics' state
      as sources, `EffectiveStress` with several pressures, fatigue
      and gradient damage: the freeze-thaw target. Done: 6.5a (storage
      laws: `Diffusive.content`, `Freezing`, `VanGenuchten`, BDF on the
      content, newton's line search), 6.5a' (newton's test relative to
      the force scale of the terms, `local=`), 6.5b (content terms:
      `BiotStorage`, `Content`), 6.5c (`EffectiveStress`, the
      fixed-stress split; Terzaghi), 6.5d (`Damage` with fatigue,
      `equivalent_strain`, `Reaction`, gradient damage by Coupled,
      Aitken relaxation), 6.5e (`AnisotropicDamage`, `T.sym_function`,
      the ice pressure in `EffectiveStress`; Coupled solves the fields
      ahead of a cycle once); a freeze-thaw example: four fields
      (T, p, u, e), freeze-thaw cycles.
      Found by it: PARDISO's
      symmetric indefinite mode perturbs pivots by absolute size (a
      Darcy matrix in physical units, entries ~1e-16, solved with O(1)
      errors: newton crawled); the matrix is now scaled to max 1
      before PARDISO. The staggered p-u split diverges at the onset of
      softening (the drained tangent stiffness falls to zero: no
      fixed-stress beta helps), so the example keeps the strains below
      the static threshold and lets fatigue accumulate the damage;
      deeper damage needs the monolithic coupling;
   6. `Coupled` monolithic (D4 stage 2), see "Stage 2 plan" in D4:
      6.6a coupling inputs inside the element function, cross blocks
      by AD; 6.6b solver equilibration for mixed units; 6.6c the
      monolithic block as a model (Analysis, newton, AD unchanged);
      6.6d the freeze-thaw example with softening; 6.6e different
      interpolations (Taylor-Hood u-p); 6.6f (optional) exact
      cross-physics state blocks;
   7. to do (after 6.6): Coussy's poromechanics of freezing, completed:
      the compressibilities of liquid and ice and of the pores (N_ll,
      N_li, N_ii), the thermal expansion of liquid water (anomalous
      near 0 C) and of ice, the ice saturation on the deformed
      porosity: one consistent liquid content of the p field (content
      terms reading p, T.ice, u.strain) and the matching pore stress.
      What the model has of it now: the two pressures weighted b S_l,
      b S_i, Clapeyron (p_i = p_l + ds (Tf - T)), the total water mass
      (b tr eps - (1 - rho_i / rho_w) phi S_i), one lumped storage.
      Coussy's equilibrium ice pressure stays force-like at a drained
      surface (p_l = 0): the limit point of the freeze-thaw example is
      not removed by it, hence 8;
      Plan (2026-11-22, for review): Coussy's linearized poromechanics
      of freezing (Coussy 2005, Coussy and Monteiro 2008) as the water
      content of the p field, the pore stress unchanged.
      - *The model:* partial porosities of the liquid L and the ice
        (crystal) C: phi_J = phi0 S_J + b_J tr eps + sum_K p_K / N_JK -
        a_phiJ (T - T0), b_J = b S_J, 1 / N_JK = S_J S_K / N, 1 / N =
        (b - phi0) / K_s (the solid matrix), a_phiJ = 3 alpha_s (b -
        phi0) S_J; densities rho_J (1 + p_J / K_J - 3 alpha_J(T) (T -
        T0)) (water's alpha_L anomalous near 0 C, also supercooled);
        p_C = p_L + ds <Tf - T> (`ice_pressure`), S_C the ice saturation
        of the freezing curve ("T.ice"). The water mass m_L + m_C is
        conserved, the ice does not flow: the content of the flow
        equation m = phi_L rho_L / rho_L0 + phi_C rho_C / rho_L0,
        linearized. It contains what the model has now (phi0 - (1 -
        rho_C / rho_L) phi0 S_C: the expulsion; b tr eps: BiotStorage;
        a lumped storage) and adds: the compressibilities of the pores
        under both pressures (the ice pressure squeezes the liquid's
        pores: N_LC), of the liquid and of the ice, the thermal
        expansion of the phases and of the pores, the ice's share of
        the pore volume change (-(1 - rho_C / rho_L) b S_C tr eps).
      - *7a* `FreezingStorage(p="p", T="T", u="u", ...)`: a coupling
        effect on the p physics giving that content as content terms
        (own p, T, "T.ice", "u.strain"), its parameters from the
        materials (biot, porosity, K_s, the liquid and ice bulk moduli
        and densities, alpha_s; defaults for water and ice), the
        fixed-stress term as BiotStorage (staggered). Replaces
        BiotStorage, the expulsion Content and the lumped storage (an
        error if they are combined).
      - *7b* `water_expansion(T)` (water's volumetric expansion
        coefficient, about -20 ... 40 C, supercooled included) and the
        ice constants; `FreezingStorage` uses them unless given.
      - *7c* Tests: the reduction (N, K_L, K_C -> infinity, no thermal
        terms: the present BiotStorage + expulsion model exactly); an
        undrained frozen specimen with the compressibilities (closed
        form, stiff and soft skeleton as now); the thermal
        pressurization of an unfrozen undrained specimen (closed form);
        the strain of an undrained cooling through freezing against
        Coussy and Monteiro's closed form (dilation, then the
        cryo-suction contraction).
      - *7d* The example on FreezingStorage (the crack porosity terms
        stay); the change of the results; docs.
      Not in it: unsaturated pores and air voids (a gas phase), the
      pore-size dependent freezing (a capillary curve S_C(p_C - p_L)
      instead of S_C(T): non-equilibrium, supercooling), finite
      porosity changes.
      Done: 7a `FreezingStorage` (a BiotStorage subclass: one content
      term of (p, T, T.ice, u.strain), the constant phi dropped from it
      (its roundoff in the BDF difference stalled newton's test when
      nothing changes); parameters from the materials with the
      effect's values as defaults; K_s defaults to K / (1 - biot);
      `thermal=False`; an error with the material's storage= or a
      BiotStorage on the same field; the fixed-stress term as
      BiotStorage's, dropped in a monolithic block); 7b
      `water_density(T)` (Kell 1975: within 0.005 kg/m^3 of the
      tabulated values from -30 to 40 C, supercooled included),
      `water_expansion(T)` (-d ln rho / dT by AD), one set of water and
      ice constants (`RHO_WATER`, `RHO_ICE`, `K_WATER`, `K_ICE`,
      `BETA_ICE`, `MU_WATER`, `L_ICE`, `T_MELT`; `DS_ICE` derived from
      them; the example and the tests use them); all of it, with the
      `Freezing` heat law, in the module `fempy.freezing` (the general
      modules free of freezing; Coupled tests the effect's `holds_biot`
      for the BiotStorage conflict); the crack porosity terms
      (`crack_ice`, `ice_relief`: ad hoc, phi_r uncalibrated) in the
      example (fempy stays general; applications hold their models); 7c tests (test_freezing_storage): Kell's
      values, an undrained frozen element (closed form; the
      compressibilities lower the stiff skeleton's expulsion pressure
      about four times, the soft one's cryo-suction stays), an
      undrained cooling 5 -> -20 C (the closed form per step, monolithic
      and staggered: contraction, dilation by freezing, contraction
      once frozen), the thermal pressurization of a constrained
      unfrozen element, the reduction (incompressible phases, no
      thermal terms: BiotStorage + expulsion + the ice's share of tr
      eps, equal fields over a drained run); 7d the example on
      FreezingStorage (no storage=, porosity in the material, K_s from
      K and biot): its results about unchanged. FreezingStorage's compressibilities matter undrained
      (the frozen element: the expulsion pressure about four times
      lower).
   8. to do: crack porosity: the opening of the damage, eps - C0^-1 :
      sigma', a pore space where ice forms at about the liquid pressure
      (a large pore: no crystallization pressure): the relief of the ice
      pressure grows with the damage (from the first microcracks, also
      fatigue), a stable softening branch, gradual deterioration. Needs
      the damage strain of the solid's law as an input of p's content
      and of the ice pressure's weight (the state recipe of 6.6f; a law
      cannot read its own state in its effects now). Found by the
      experiments of 6.6d: a relief exp(-<e - kappa0> / e_r) of the
      nonlocal strain does nothing (the damage before the limit point is
      fatigue, below kappa0). Also there: de Vree's equivalent strain (k
      = 10) lets the axial load offset the freezing expansion (the
      example survives longer under load, against most experiments);
      Mazars' (positive principal strains) reverses it but needs a
      compressive branch (the Poisson tension of the load alone nearly
      reaches kappa0): the damage driver is part of the recalibration;
      Plan (6.6f with 8, 2026-11-21, for review):
      - *8a own state in a law's effects:* "u.crack" read by u's own
        EffectiveStress (the ice pressure's relief): the bound law
        updates its state at the point, then the effects read the new
        state entries (the same point function: exact tangent by AD,
        staggered and monolithic alike). `Model._own` learns state
        entries of the own law; an `of` of them in an effect is
        evaluated after the update. Done: `Model._own` gives
        "state:<entry>" for them, `_check_own_state` (the law has the
        entry; only pore stresses / content terms read it: the law's
        `of` or an eigenstrain reading it is an error), the bound laws
        evaluate those effects with the new state (`_Bound._src(...,
        state)`); tests: the pore stress on the undamaged part (1 - d)
        b p and its tangent, VanGenuchten's own saturation in a content
        term, the errors.
      - *8b (= 6.6f) state of another physics, exact in a block:* the
        recipe Input(field, "state", law, old state, entry): at the
        point the other law's update from its strain (nodal values,
        differentiated) and old state, its entry; the reading kernel
        gets the block through it. Staggered unchanged (the state
        given); monolithic: the state entries read across the block
        exact instead of lagged (`Monolithic._bound`). Cost: the other
        law once more per point and iteration; measured against the
        lagged form (the freeze-thaw block: K(D)). Done: `materials.StateOf`
        (the other law's update at the point from Input recipes of its
        strain, or value and gradient, and its old state; not a leaf:
        its inner inputs are kernel parameters, so blocks through the
        inputs of that law are exact too, e.g. p by e through the
        damage), `Model._StateSource` (the binding: the recipe per
        element group; lagged where the groups differ, in coefficients
        and on boundaries), `Monolithic` passes them and assembles the
        blocks of all field pairs. Test: a u-p-e block (p's
        permeability of the damage, the damage of e) against central
        differences, scalar and tensor damage; the lagged form fails it
        at the p-e block. The freeze-thaw example: the same results,
        66.6 s against 63.3 s (a weak coupling: about even, as
        expected).
      - *8c the crack strain of the damage laws:* a state entry "crack",
        the volume the damage opens: tr <eps - C0^-1 : sigma'> (the
        positive part: open cracks; scalar damage: d eps; anisotropic:
        along the damaged directions), reversible as the damage law
        (cracks close on unloading). Other physics read "u.crack". Done:
        Damage and AnisotropicDamage carry "crack" (the last state
        entry; scalar: d tr <eps>; anisotropic: tr <eps - C^-1 :
        sigma> with C^-1 applied in Voigt form, `_compliance`); tests:
        uniaxial d e for both, unloading halves it, compression closes
        it, the isotropic limit, a Flow reading "u.crack".
      - *8d crack porosity in the freeze-thaw model:* (i) the crack
        volume is pore space filled with water: the liquid content gains
        (1 - b) phi_c (BiotStorage counts b tr eps); (ii) ice in the
        cracks (large pores: frozen just below Tf, its own narrow curve)
        expels (1 - rho_i / rho_w) phi_c S_c and carries about the
        liquid pressure (no crystallization pressure); (iii) the
        crystallization pressure of the pore ice relieved by the cracks
        it can grow into: its weight S_i / (1 + phi_c / phi_r), phi_r a
        relief porosity (one parameter). All as Content / EffectiveStress
        terms of `of` sources (u.crack, T.ice, T), no new effect classes
        unless they repeat. Done: `crack_ice(T, Tf, dT)` (the cracks'
        narrow freezing curve) and `ice_relief(crack, phi_r)` beside
        `ice_pressure`; the composition: Content("p", of(("u.crack",
        "T"), (1 - b) c - expel c crack_ice(T))), EffectiveStress
        weights 1 - S_i r (liquid) and S_i r (ice pressure), r =
        ice_relief of u's own "u.crack" (8a). Tests: an undrained
        cracked frozen element (p in closed form), sigma_yy = -b (p +
        S_i r ds dT) and its limits.
      - *8e the example:* freeze-thaw with crack porosity: does the
        softening become stable (no limit point), the deterioration
        gradual? Done (a tension-only driver: `tensile_strain`). AnisotropicDamage caps
        D's eigenvalues at dmax (D grew without bound past a failure).
      - *Tests:* 8a own state in an effect (a law whose effect reads its
        damage: the tangent against finite differences); 8b the exact
        state block against finite differences, newton's iterations
        quadratic where lagged ones were linear; 8c the crack strain
        (uniaxial: d eps; anisotropic: the damaged axis only;
        unloading closes it); 8d the content of the cracks (an
        undrained closed form), the relief limits.
   9. later: fields on part of the domain, element activation,
      retention hysteresis, two-way effects.

Each step is its own commit (or a few), approved one by one.

## 7. Risks

- Step 1 touches all of `analysis.py` (~900 lines); the existing tests
  (groups, axisymmetry, dynamics, damping, the derivative through
  `run`) are the safety net, compared before and after.
- Making `Dirichlet` / `Load` pytrees changes objects used by `newton`
  directly; their behaviour there must not change (constraint tests).
- A gradient with respect to a whole model returns cotangents for the
  element tables and coordinates too: correct but wasteful; a filter
  helper or static element tables can come later.
