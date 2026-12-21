"""Sphinx configuration of fempy's documentation.

Build from the repository's root:

    PYTHONPATH=.:$PYTHONPATH sphinx-build -W docs docs/_build/html
"""

import os
import sys

from sphinx.ext.napoleon import Config as NapoleonConfig
from sphinx.ext.napoleon.docstring import NumpyDocstring

# fempy imported by autodoc: on the CPU (importing JAX on a GPU would
# preallocate its memory), from this source tree
os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.abspath(".."))

import fempy  # noqa: E402

project = "fempy"
author = "Marek Wojciechowski"
copyright = "2026, Marek Wojciechowski"
release = fempy.__version__
if release == "unknown":    # a source tree not installed: pyproject's
    import tomllib
    with open(os.path.join(os.path.dirname(__file__), "..",
                           "pyproject.toml"), "rb") as f:
        release = tomllib.load(f)["project"]["version"]
version = ".".join(release.split(".")[:2])

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.mathjax",
    "sphinx.ext.viewcode",
    "sphinx_gallery.gen_gallery",
    "sphinxcontrib.bibtex",
]

source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
# design/: working notes for developers, read in the repository
exclude_patterns = ["_build", "logo", "design", "Thumbs.db", ".DS_Store"]
templates_path = ["_templates"]

# MyST: $...$ and $$...$$ math, amsmath environments, ::: fences,
# definition lists; heading anchors for links to sections
myst_enable_extensions = ["dollarmath", "amsmath", "colon_fence", "deflist"]
myst_heading_anchors = 3

# equations numbered by page in the numbered theory toctree, e.g. (3.1),
# so that a reference to another page's equation is unambiguous
numfig = True
numfig_secnum_depth = 1

# citations of the theory pages: {footcite} in the text, a page's own list
# at its end ({footbibliography}; a key may be cited on several pages)
bibtex_bibfiles = ["references.bib"]

# API reference: one page per public object (autosummary), members in
# source order; the summary tables of a module with __all__ list those
# names only, as autodoc documents
autosummary_generate = True
autosummary_ignore_module_all = False
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "show-inheritance": True}
autodoc_typehints = "none"
add_module_names = False

# Docstrings in the numpydoc format: those of the modules listed here (a
# module, all its docstrings; a class or a function, its own docstring
# only). Any other docstring is shown as plain text (the first paragraph,
# the summary, as text, the rest preformatted)
REST_DOCSTRINGS = {
    "fempy.analysis",
    "fempy.application",
    "fempy.assembly",
    "fempy.compilation_cache",
    "fempy.constraints",
    "fempy.coupling",
    "fempy.domain",
    "fempy.elements",
    "fempy.fields",
    "fempy.freezing",
    "fempy.geomechanics",
    "fempy.homogenization",
    "fempy.io",
    "fempy.linearity",
    "fempy.materials",
    "fempy.mesh",
    "fempy.model",
    "fempy.monitor",
    "fempy.pytree",
    "fempy.quadrature",
    "fempy.shapes",
    "fempy.solvers",
    "fempy.tensor",
}
_ESCAPE = str.maketrans({c: "\\" + c for c in "\\*`|_[]"})

# numpydoc by napoleon, called for the rewritten docstrings only (as an
# extension it would parse the plain ones too: e.g. the summary of a
# property split at a colon): the types linked, the parameters as one
# list (names given together kept together), the return type with the
# description, the attributes as fields (not as objects of their own: no
# duplicates of the properties)
_NUMPYDOC = NapoleonConfig(
    napoleon_google_docstring=False,
    napoleon_use_param=False,
    napoleon_use_rtype=False,
    napoleon_use_ivar=True,
    napoleon_preprocess_types=True,
)


def _rest(name):
    """Whether the docstring of the object 'name' (dotted) is rewritten
    (in REST_DOCSTRINGS, or in a module there)."""
    return any(name == m or m in sys.modules and name.startswith(m + ".")
               for m in REST_DOCSTRINGS)


def _docstring(app, what, name, obj, options, lines):
    """A rewritten docstring from numpydoc, a plain one as text."""
    if not lines:
        return
    if _rest(name):
        lines[:] = NumpyDocstring(lines, _NUMPYDOC, app, what, name, obj,
                                  options).lines()
        return
    while lines and not lines[0].strip():
        del lines[0]
    n = lines.index("") if "" in lines else len(lines)
    summary = [s.translate(_ESCAPE) for s in lines[:n]]
    rest = lines[n:]
    while rest and not rest[0].strip():
        del rest[0]
    lines[:] = summary + (["", ".. code-block:: text", ""]
                          + ["    " + s for s in rest] + [""] if rest else [])


def _short_reference(app, env, node, contnode):
    """A fempy object by its short name (e.g. ConvergenceError in a
    Raises section, Model as a type), if one object has that name."""
    target = node.get("reftarget", "")
    if node.get("refdomain") != "py" or not target \
            or target.startswith("fempy."):
        return None
    py = env.get_domain("py")
    found = [full for full in py.objects
             if full.startswith("fempy.") and full.endswith("." + target)]
    if len(found) != 1:
        return None
    return py.resolve_xref(env, node["refdoc"], app.builder,
                           node["reftype"], found[0], node, contnode)


def _public_bases(app, name, obj, options, bases):
    """The private bases of a class (e.g. _Stepping) replaced by theirs,
    in place."""
    i = 0
    while i < len(bases):
        if getattr(bases[i], "__name__", "").startswith("_"):
            bases[i:i + 1] = [b for b in bases[i].__bases__
                              if b not in bases]
        else:
            i += 1


def setup(app):
    # the Attributes section (instance variables: :ivar:) under its own
    # name, not Sphinx's "Variables"
    from sphinx.domains.python import PyObject
    for field in PyObject.doc_field_types:
        if field.name == "variable":
            field.label = "Attributes"
    app.connect("autodoc-process-docstring", _docstring)
    app.connect("autodoc-process-bases", _public_bases)
    app.connect("missing-reference", _short_reference)


# Examples: a gallery of the scripts in examples/ (sphinx-gallery); which
# ones and their order: _gallery.py
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _gallery import EXAMPLES, SHOWN, files, others  # noqa: E402

sphinx_gallery_conf = {
    "examples_dirs": "../examples",
    "gallery_dirs": "examples",
    "filename_pattern": files(EXAMPLES),
    "ignore_pattern": others(EXAMPLES + SHOWN),
    "within_subsection_order": "_gallery.ExampleOrder",
    "abort_on_example_error": True,
    "remove_config_comments": True,
    "download_all_examples": False,
    "write_computation_times": False,
    "image_scrapers": ("matplotlib",),
}

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable", None),
    "scipy": ("https://docs.scipy.org/doc/scipy", None),
    "jax": ("https://docs.jax.dev/en/latest", None),
    "matplotlib": ("https://matplotlib.org/stable", None),
}

# HTML: Furo, the wordmark (light and dark), viridis accents
html_theme = "furo"
html_title = f"fempy {release}"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["anchor.js"]
html_favicon = "_static/logo/favicon.ico"
# Furo's sidebar with the version switcher under the wordmark (shown on
# the published, versioned site only)
html_sidebars = {
    "**": [
        "sidebar/scroll-start.html",
        "sidebar/brand.html",
        "sidebar/versions.html",
        "sidebar/search.html",
        "sidebar/navigation.html",
        "sidebar/scroll-end.html",
    ]
}
# the GitHub mark (Furo's documentation)
GITHUB_ICON = (
    '<svg stroke="currentColor" fill="currentColor" stroke-width="0" '
    'viewBox="0 0 16 16"><path fill-rule="evenodd" d="M8 0C3.58 0 0 3.58 '
    '0 8c0 3.54 2.29 6.53 5.47 7.59.4.07.55-.17.55-.38 0-.19-.01-.82-.01-'
    '1.49-2.01.37-2.53-.49-2.69-.94-.09-.23-.48-.94-.82-1.13-.28-.15-.68-'
    '.52-.01-.53.63-.01 1.08.58 1.23.82.72 1.21 1.87.87 2.33.66.07-.52.28-'
    '.87.51-1.07-1.78-.2-3.64-.89-3.64-3.95 0-.87.31-1.59.82-2.15-.08-.2-'
    '.36-1.02.08-2.12 0 0 .67-.21 2.2.82.64-.18 1.32-.27 2-.27.68 0 1.36'
    '.09 2 .27 1.53-1.04 2.2-.82 2.2-.82.44 1.1.16 1.92.08 2.12.51.56.82 '
    '1.27.82 2.15 0 3.07-1.87 3.75-3.65 3.95.29.25.54.73.54 1.48 0 1.07-'
    '.01 1.93-.01 2.2 0 .21.15.46.55.38A8.013 8.013 0 0 0 16 8c0-4.42-'
    '3.58-8-8-8z"></path></svg>'
)
html_theme_options = {
    "light_logo": "logo/fempy-wordmark-light.svg",
    "dark_logo": "logo/fempy-wordmark-dark.svg",
    "sidebar_hide_name": True,
    "light_css_variables": {
        "color-brand-primary": "#3b528b",       # viridis 0.25
        "color-brand-content": "#2a788e",       # viridis 0.40
    },
    "dark_css_variables": {
        "color-brand-primary": "#5ec962",       # viridis 0.75
        "color-brand-content": "#35b779",       # viridis 0.65
    },
    # a link to the repository in the footer of every page (no "view
    # source" buttons: the gallery and API pages are generated, not in
    # the repository)
    "footer_icons": [
        {
            "name": "GitHub",
            "url": "https://github.com/mrkwjc/fempy",
            "html": GITHUB_ICON,
            "class": "",
        },
    ],
}
