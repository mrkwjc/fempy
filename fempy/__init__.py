"""fempy - finite element method in Python, built on JAX."""

from importlib.metadata import PackageNotFoundError, version

# First: fempy._jax enables double precision (x64) before other modules
# create JAX arrays.
from fempy._jax import compilation_cache

# Common names; the modules hold the rest.
from fempy import shapes, tensor
from fempy.domain import Domain
from fempy.elements import element
from fempy.fields import nField, eField, gField, grad, div, integrate
from fempy.assembly import energy, weak, residual, tangent, load
from fempy.solvers import dofs, solve, newton
from fempy.constraints import (Dirichlet, Tie, Periodic, Affine, Rotation,
                               Lagrange, Macro, MacroEnergy, Generalized,
                               Minimal, Global)
from fempy.model import (Model, Mechanics, Heat, Flow, Diffusion, Load,
                         Acceleration, Gravity, Dashpot, Convection,
                         Radiation, Reaction, Springs, OutOfPlane, absorbing)
from fempy.analysis import (Analysis, Static, BDF, Newmark, GeneralizedAlpha,
                            Collapse)
from fempy.materials import Material, of
from fempy.coupling import (ThermalExpansion, HygroExpansion, BiotStorage,
                            Content, EffectiveStress, InitialStress, Coupled)
from fempy import freezing, geomechanics
from fempy.monitor import Monitor

__all__ = [
    "shapes", "tensor", "freezing", "geomechanics", "Domain", "element",
    "nField", "eField", "gField", "grad", "div", "integrate",
    "energy", "weak", "residual", "tangent", "load",
    "dofs", "solve", "newton",
    "Dirichlet", "Tie", "Periodic", "Affine", "Rotation", "Lagrange", "Macro",
    "MacroEnergy", "Generalized", "Minimal", "Global", "Analysis", "Model",
    "Mechanics", "Heat", "Flow", "Diffusion",
    "Material", "of",
    "ThermalExpansion", "HygroExpansion", "BiotStorage", "Content",
    "EffectiveStress", "InitialStress", "Coupled",
    "Load", "Acceleration", "Gravity", "Dashpot", "Convection", "Radiation",
    "Reaction", "Springs", "OutOfPlane", "absorbing",
    "Static", "BDF", "Newmark", "GeneralizedAlpha", "Collapse", "Monitor",
    "compilation_cache",
]

try:
    __version__ = version("fempy")
except PackageNotFoundError:  # running from a source tree without install
    __version__ = "unknown"
