# Changelog

Notable changes to fempy are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions
follow [semantic versioning](https://semver.org/spec/v2.0.0.html); before
version 1.0, a minor version may change the API.

## [Unreleased]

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
