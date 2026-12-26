API reference
=============

The most common names are imported into the ``fempy`` namespace (e.g.
``fempy.Analysis`` is :class:`fempy.analysis.Analysis`); the modules hold
the rest.

Domains, fields and assembly
----------------------------

.. autosummary::
   :toctree: generated

   fempy.domain
   fempy.elements
   fempy.quadrature
   fempy.shapes
   fempy.mesh
   fempy.fields
   fempy.assembly
   fempy.tensor
   fempy.pytree

Models and analyses
-------------------

.. autosummary::
   :toctree: generated

   fempy.model
   fempy.analysis
   fempy.materials
   fempy.linearity
   fempy.constraints
   fempy.coupling
   fempy.geomechanics
   fempy.freezing
   fempy.homogenization

Solvers
-------

.. autosummary::
   :toctree: generated

   fempy.solvers

Runs, files and studies
-----------------------

.. autosummary::
   :toctree: generated

   fempy.monitor
   fempy.io
   fempy.application

Compilation cache
-----------------

.. autofunction:: fempy.compilation_cache
