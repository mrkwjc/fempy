# Design notes

The notes written while fempy was designed and built: the options
considered, the decisions taken and their reasons, the measurements
behind them, and the plans in their steps. They are working documents
for development, kept as they were written, and they may lag behind the
code. The user guide, the theory and the API reference describe fempy as
it is. The notes are not part of the documentation site.

- [Model](model-design.md): the model and its decisions D1-D10
  (parameters, terms, state, multi-field physics, regularization, the
  measure of a body, generalized boundary conditions).
- [Application](application-design.md): applications, their parameters,
  results and gradients, and studies.
- [Pressure-dependent plasticity](plasticity-apex-mc.md): the
  Drucker-Prager apex and Mohr-Coulomb.
- [FWD back-calculation](fwd-backcalculation.md): design and plan.
- [Roadmap: working notes](roadmap-notes.md): the details behind
  ROADMAP.md, with the measurements.
