"""The examples' gallery (conf.py): the scripts in examples/, in the order
listed. Those in EXAMPLES run at the build (their output and figures
shown), those in SHOWN (opening gmsh's window) are shown only; scripts in
neither are left out."""

import os

EXAMPLES = ["cantilever", "large_deflection", "minimal_surface", "plasticity",
            "anisotropic_damage", "footing", "slope", "fwd", "pumping_test",
            "floor_heating", "rve_homogenization", "sve_ensemble", "logo"]
SHOWN = ["bar", "live_wave"]


def files(names):
    """A regex of the files 'names' (*.py; nothing if empty)."""
    return r"(^|/)(%s)\.py$" % "|".join(names) if names else r"^$"


def others(names):
    """A regex of the *.py files not in 'names'."""
    return r"(^|/)(?!(%s)\.py$)[^/]+\.py$" % "|".join(names)


class ExampleOrder:
    """The sort key of the examples: their place in EXAMPLES + SHOWN
    (sphinx-gallery's within_subsection_order, by its name)."""

    def __init__(self, src_dir):
        self.src_dir = src_dir

    def __call__(self, filename):
        stem = os.path.splitext(os.path.basename(filename))[0]
        order = EXAMPLES + SHOWN
        return (order.index(stem) if stem in order else len(order), stem)

    def __repr__(self):
        return "ExampleOrder"
