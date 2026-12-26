# When to use fempy

In fempy, a whole analysis is a differentiable function of its
parameters, and such functions are run many times, on the CPU or on
GPUs. This page describes the problems for which fempy is designed, the
size of the models that it solves, and the cost of the compilation by
JAX. Finally, it lists what fempy does not provide so far. The links
lead to the pages of the guide where each feature is explained.

## Problems that fempy is built for

fempy is designed for tasks in which the derivatives of the results
matter. Examples are the calibration of material models against tests,
sensitivity studies, the identifiability of parameters, inverse problems
and design. The derivatives are exact through whole histories, also
through plasticity, damage, coupled fields and dynamics. They are
obtained in the forward and the reverse mode, with respect to the
material parameters, the loads, the boundary values and the coordinates
of the nodes, as described in [Derivatives](derivatives.md).

fempy is also designed for tasks that need many runs of one model.
Examples are parameter studies, fits of many data sets and the data for
surrogate models. An *application* makes a model a function of named
parameters, with its studies and fits, as described in [Applications and
studies](applications.md). The runs of a study are divided among worker
processes on the CPU, or run in batches on one or more GPUs, as
described in [Batched runs and GPU workers](batches.md).

Moreover, fempy suits the development of new models. A material law is
written as a class with a single method, which gives the stress of the
strain and of its internal variables, and its consistent tangent is
obtained by automatic differentiation. The same holds for yield surfaces
and for weak forms given by an energy density. Such laws and forms are
differentiated, compiled and batched in the same way as the built-in
ones, as described in [Extending fempy](extending.md). Fields that act
on each other, e.g. a temperature or a pore pressure and a displacement,
are solved in turn or as one system, as described in [Coupled
fields](coupled.md).

## The size of the models

A model is solved in one process, on one machine. Its linear systems are
solved by PARDISO on the cores of the machine, by cuDSS on a GPU whose
memory holds the factors, or by iterative solvers for large
three-dimensional models. The size of a model is thus limited by the
memory of the machine, or of its GPU. Computations on distributed
memory, in which one model is divided among several machines, are not
planned at present, but they may be added to the roadmap in the future.
The points of a study, by contrast, are spread over the cores and the
GPUs of a machine, since each of them is a run of its own. The choice of
the solver is discussed on the theory page [Linear
solvers](../theory/methods/linear-solvers.md).

## The cost of compilation

JAX compiles each new program before it runs it. In a small model, the
compilation takes most of the time of a single run. The compiled
programs, however, are reused by the following steps and runs of the
same model. Moreover, {func}`fempy.compilation_cache` keeps them on
disk, so that the next runs of a script skip most of the compilation.
Thus fempy gains the most where a model is run many times or over long
histories. A shorter compilation is planned, as listed in the
[roadmap](../roadmap.md).

## What is not provided so far

The following features are not provided so far. Most of them are
planned, as listed in the [roadmap](../roadmap.md).

- The built-in material laws are written for small strains. Large
  deformations are modelled by weak forms of the user's own, e.g. by the
  energy density of a hyperelastic material, as in [Extending
  fempy](extending.md#a-weak-form-of-the-users-own) and in the example
  of a {doc}`large deflection </examples/large_deflection>`. Finite
  strain as an option of a model, with the built-in laws, is planned.
- Contact, cohesive interfaces and cracks as discontinuities need terms
  on both sides of a face, which are not available so far. Cracking is
  modelled by damage in the volume, regularized as described on the
  theory page [Regularizations in
  time](../theory/laws/regularization.md).
- The elements are those of solids and fields, i.e. lines, triangles,
  quadrilaterals, tetrahedra and hexahedra with nodal values. Beams,
  plates and shells are thus modelled as two- or three-dimensional
  bodies.
- Fields of different interpolations are solved together only as coupled
  fields. A mixed formulation of nearly incompressible solids, with the
  displacement and the pressure in one model, is planned.
- The steps that are compiled into a batch are those of a constant
  stiffness, e.g. of linear elasticity, heat conduction or
  viscoelasticity. The points of a nonlinear model, e.g. of plasticity,
  are run in a batch one after another, with the same results. On the
  CPU, such points are best divided among workers. Batches of nonlinear
  runs are planned.

## See also

- [Getting started](../getting-started.md), for a first analysis and its
  derivative.
- [Batched runs and GPU workers](batches.md#which-way-to-choose), for
  the choice between workers and batches on a given machine.
- The [roadmap](../roadmap.md) and the [changelog](../changelog.md).
