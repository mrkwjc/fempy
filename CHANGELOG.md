# Changelog

Notable changes to fempy are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions
follow [semantic versioning](https://semver.org/spec/v2.0.0.html); before
version 1.0, a minor version may change the API.

## [Unreleased]

## [0.5.3] - 2026-12-26

### Changed

- `CG` multiplies by the matrix faster in its iterations. It copies the
  blocks of the matrix once per solve, so that each product reads them
  in order. The iterations do not change. A solve of an elastic
  cantilever of 1.85 million degrees of freedom with block Jacobi on a
  GPU takes 11.5 s instead of 20.2 s. On the CPU, a solve of an elastic
  cube of 824 000 degrees of freedom with the multigrid takes 19 s
  instead of 24 s.
- Newmark's method no longer evaluates the internal and damping forces
  once more after each step. Only the generalized-alpha method uses
  them.
- The docstrings of `Newmark` and `GeneralizedAlpha` list their
  attributes.
- The docstrings of `Application.grad` and `Application.jacobian`, and
  the pages on the derivatives, say that with an iterative solver the
  reverse mode is usually cheaper for a scalar output.

### Fixed

- `CG` tested the symmetry of the matrix without scaling it. An
  unsymmetric coupling in the rows of small units, e.g. in a coupled
  system in SI units, could then pass as symmetric, and the conjugate
  gradients were used instead of BiCGSTAB. `Matrix.is_symmetric` now
  compares the matrix scaled to a unit diagonal, as the direct solvers
  do.
- Repeated derivatives of runs with a direct solver on the host, e.g.
  calls of `Application.grad`, solved the tangents of each run with the
  solver of the first one. From the second call on, that solver
  factorized them again, beside the run's own factorization. The
  tangents are now solved with the run's own solver. After a derivative,
  an `Application` also frees the factorizations of its runs, and on
  Linux the memory freed is returned to the system. For a plastic plate
  of 185 000 degrees of freedom with PARDISO, the peak host memory of a
  gradient falls from 7.3 to 5.9 GiB, and the memory kept afterwards
  from 6.5 to 3.8 GiB.

## [0.5.2] - 2026-12-25

### Changed

- The elements of a large mesh are assembled in chunks, and a reverse
  pass evaluates their kernels again instead of keeping their
  intermediates; `set_chunk_memory` bounds the memory of a chunk. For
  the steady heat conduction in a slab of 524 288 hexahedra on a GPU,
  the peak memory falls from 3.8 to 1.3 GiB for the solution and from
  5.3 to 2.0 GiB for its gradient, at the same times.
- `Model.solve` solves an affine model in one step, as a step of an
  `Analysis` does, with one evaluation of the residual fewer; the option
  `linear` may still be given. A model without supports now raises
  `ConvergenceError` at once: its matrix is singular.
- The derivative rule of `newton` takes the matrix of an affine solve
  instead of evaluating it again. A gradient of a linear heat problem of
  one million nodes on a GPU takes 1.23 s instead of 1.70 s.
- A direct solver given by its name, e.g. the default `"auto"`, is kept
  between separate solves. PARDISO thus analyses a pattern only once. A
  forward solve of a linear heat problem of one million nodes on 24
  cores takes 2.3 s instead of 5.0 s.
- The documentation says that the kernels of a `Model` differentiate at
  the Gauss points, whatever `set_method` sets. It also says that the
  default solver runs on the CPU, even when JAX computes on a GPU.

### Fixed

- A model with a float32 parameter, e.g. a conductivity per element,
  failed under `jax.grad` with respect to another parameter: the zero
  tangents now keep the dtype of their parameters.
- The assembly with `batch_size` failed for a coupling input (a
  `PointInput`, e.g. of a Biot storage).

## [0.5.1] - 2026-12-23

### Fixed

- Storage laws turn newton's line search on by default only without
  Lagrange constraints, which it does not take (also those of the
  `Minimal` and `Generalized` conditions and the monolithic blocks of
  coupled fields): a model with both raised `ValueError`.
- `Analysis.advance`: `dt_min` bounds the planned step length, so the
  last remainder up to `t_end` may be shorter; it failed before.
- Fields recorded in compiled runs no longer hold a copy of their
  domain for each step. Recording a field took about 0.45 s in a run of
  120 steps of the FWD example and kept a copy of the mesh per step;
  now its cost is not measurable.
- The README on PyPI: its logo and links are absolute, so they are
  shown there.
- Documentation: statements of the theory pages, the guide, the
  docstrings and the examples that the code contradicted.
- The error of `BiotStorage` for a missing modulus names `fixed_stress`
  instead of `beta`.

### Changed

- The theory pages list their symbols and the notation page the common
  ones; symbols with two meanings on one page are renamed, and the
  docstrings follow the pages.
- One form of names and terms, British spelling and hyphenated
  compounds in the docs and docstrings; the errors of the ties
  (prescribed values), of the centre of a disk or a cylinder and of a
  plane-stress body are reworded accordingly.
- The examples and the verification scripts index fields directly and
  record their steps by a `Monitor`.
- The citing page gives the concept DOI of all versions.

## [0.5.0] - 2026-12-21

fempy is rewritten from scratch on JAX. It shares no code with the 0.3
line (2018, tagged `v0.3.1`; its later development is on the
`legacy-dev` branch) and its API is new.

- Domains and elements (lines, triangles, quadrilaterals, tetrahedra,
  hexahedra; linear, quadratic and cubic), fields on the nodes, the
  elements and the Gauss points, weak forms given by energies or
  residuals; meshes from built-in shapes or gmsh.
- Material laws as pytrees with tangents by automatic differentiation:
  elasticity, plasticity (Mises, Hill, Drucker-Prager, Mohr-Coulomb),
  damage and fatigue, viscoelasticity, IMPL-EX and time regularization;
  heat conduction, Darcy flow, diffusion.
- Coupled fields (thermal and hygral expansion, Biot consolidation,
  freezing), monolithic or staggered.
- `Model` and `Analysis`: load stepping and time integration (BDF,
  Newmark, generalized-alpha), Newton with consistent tangents,
  constraints (Dirichlet, ties, periodicity, Lagrange multipliers),
  initial states of the materials, collapse detection; linear solvers
  SuperLU, PARDISO, algebraic multigrid, conjugate gradients and cuDSS.
- Exact derivatives of solutions and whole load histories, in forward
  and reverse mode, with respect to material parameters, loads, boundary
  values and node coordinates.
- Homogenization of RVEs and SVEs with affine, periodic, minimal and
  generalized boundary conditions.
- Applications: models as functions of named parameters, sampling
  studies, least-squares fits and identifiability measures; batched runs
  and Jacobians on the CPU and on GPUs.
- Results written to VTU/PVD, XDMF and gmsh files; exact save and load
  of analyses, restarts, monitors.
- Documentation built with Sphinx, with a gallery of examples.
- Requires Python 3.12 or newer and JAX 0.12 or newer.
