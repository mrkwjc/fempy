# Theory

The theory pages present the formulation on which fempy is based. They
give the equations of the built-in laws and methods, describe how these
equations are integrated and solved, and provide the references. Each
law is described together with the symbols of its arguments and the
problems by which it is verified. The notation, which is shared by all
the pages, is given first. An appendix, [Verification
studies](verification.md), compares the results of longer studies with
closed-form and published solutions.

```{toctree}
:maxdepth: 2
:numbered: 1

notation
methods/discretization
laws/elasticity
laws/plasticity
laws/damage
laws/viscoelasticity
laws/regularization
laws/diffusion
laws/freezing
methods/coupling
methods/time-integration
methods/nonlinear-solution
methods/linear-solvers
methods/constraints
methods/derivatives
```

```{toctree}
:maxdepth: 2

verification
```
