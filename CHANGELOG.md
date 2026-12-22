# Changelog

Notable changes to fempy are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the versions
follow [semantic versioning](https://semver.org/spec/v2.0.0.html); before
version 1.0, a minor version may change the API.

## [Unreleased]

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
