# Roadmap

This roadmap lists the work planned for fempy. Nothing here is
scheduled. The items are removed from the roadmap when they land, and
they are then listed in the changelog.

## Towards 1.0

Version 1.0 is meant as a promise of a stable API, rather than as a list
of features. The main parts of fempy are in place: the domains and
elements, the material laws and their coupling, the analyses in load
steps, in time and in dynamics, the exact derivatives through whole
histories, and the applications with their studies, fits and batched
runs. However, several extensions planned for later would change the
present interfaces. Therefore these extensions are designed before 1.0,
so that they can be added afterwards without breaking existing code.
Moreover, the API is reviewed once it has been used by others.

### Extensions that shape the API

- **Finite strain.** Large deformations are planned as an option of the
  model (`kinematics="finite"`, next to `plane=` and `axisymmetric=`),
  not as a wrapper of the laws. The small-strain laws are then reused
  through a logarithmic strain, so that their return mappings and
  regularizations run unchanged. Multiplicative plasticity and
  hyperelastic laws follow on the same interface.
- **Interface and jump terms.** Weak-form terms that see both sides of a
  face are needed for cohesive zones, contact, cracks and discontinuous
  Galerkin methods. They require the interior faces of a domain to be
  split into two sides with a pairing between them.
- **Several unknowns in one model.** Fields with different
  interpolations are to be solved in one model, e.g. in the mixed
  displacement-pressure formulation of nearly incompressible solids.
- **A traced Newton solver.** A Newton solver that runs under `jax.jit`
  and `jax.vmap`, next to the present eager one. It allows nonlinear
  runs to be batched, whole histories to be compiled, and derivatives to
  be compiled together with the analysis.

### Stability and quality

- **A review of the API** after the first public versions: names, the
  order of arguments, the set of public names, and a policy of
  deprecation.
- **Continuous integration** on a fresh install with the newest
  dependencies, on Python 3.12 to 3.14, and on further platforms.
- **Compile time.** The compilation by JAX takes most of the time of a
  small analysis. It is to be reduced, and made independent of the size
  of the mesh. Moreover, a domain built again from the same mesh is to
  reuse the programs compiled for the first one. Meshes of nearly the
  same size may share one program, if their sizes are rounded up to a
  few classes by elements that do not contribute. Similarly, template
  meshes of typical domains, morphed to the shape at hand (see below),
  may reuse the programs kept in the compilation cache by earlier runs.

## Later

The following extensions add to the present interfaces, so that they
may come before or after 1.0.

- **Material laws:** nonlinear hardening (e.g. Voce), Hardening Soil
  with small-strain stiffness, Perzyna viscoplasticity, stress-dependent
  granular layers, finite strain viscoelasticity, and Cosserat and
  micromorphic media. Moreover, gradient or nonlocal plasticity, for
  softening and for non-associated flow. Its nonlocal plastic strain is
  to be a field of its own, solved as the nonlocal strain of gradient
  damage, which enters the hardening of the plastic laws, e.g. in the
  over-nonlocal form of Vermeer and Brinkgreve.
- **Analyses:** staged construction (initial stress, activation and
  removal of elements), the central difference integrator, the growth of
  the step after a cut, the dynamics of coupled problems, and base input
  through absorbing boundaries.
- **Multiscale:** FE² with a cell solved at every macroscopic point,
  combined control of macroscopic strains and stresses, and Bloch-Floquet
  conditions.
- **Domains and meshes:** the edges of 3D domains as domains of their
  own, expressions of groups (e.g. `"left & ~top"`), automatic node
  groups, and more built-in shapes. Moreover, the morphing of meshes:
  shape parameters move control points or groups of nodes, and the
  other nodes follow them smoothly. A family of shapes then shares one
  mesh, and therefore one compilation. It is run in batches, with the
  derivatives with respect to the shape parameters.
- **Input and output:** groups written to gmsh files, a reader of
  Abaqus `.inp` files, reading of VTU files, and Gauss-point values in
  the output.
- **Solvers and performance:** assembly over several devices, a tangent
  of lower memory, reuse of the multigrid hierarchy, iterative solvers
  of coupled systems, and studies shared by several nodes of a cluster.
- **Post-processing:** superconvergent patch recovery of stresses.
- **Calibration:** fits of several outputs and data sets together,
  fits that go on when a run fails at a trial point, geometric
  parameters such as layer thicknesses, and Bayesian estimates of the
  uncertainty of the fitted parameters.
