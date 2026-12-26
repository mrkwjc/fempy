"""
Applications: models with named parameters and outputs.

An :class:`Application` turns a model into a function. Chosen numbers go
in. These are its parameters, such as material constants or loads.
Chosen results come out. These are its outputs, such as a force at each
step or the peak of a temperature. The rest is fixed, that is, the mesh,
the steps and the settings of the solver. In this form, a model is run at
any values of the parameters, differentiated with respect to them, fitted
to measurements and sampled.

An application is a subclass of :class:`Application`. It lists its
parameters (:class:`Parameter`), with the bounds that fits and studies
use by default, and its outputs (:class:`Output`). It defines the
following methods:

- :meth:`Application.setup` makes what does not depend on the
  parameters, that is, the domain and the times of the steps.
- :meth:`Application.build` makes the analysis at given values of the
  parameters.
- :meth:`Application.record` gives the outputs after each step, and
  :meth:`Application.final` gives those of the whole run.
- :meth:`Application.failed` is a failure criterion, if there is one.

An object of this class is then used as follows:

- :meth:`Application.check` verifies that the parameters reach the
  model.
- :meth:`Application.run` runs the model once and returns a
  :class:`Result`.
- :meth:`Application.jacobian` and :meth:`Application.grad` give the
  derivatives of an output with respect to the parameters, by automatic
  differentiation through the run. :meth:`Application.objective` gives a
  function with its gradient for an optimizer.
- :meth:`Application.fit` calibrates the parameters to data by least
  squares. It returns a :class:`Fit`, with their standard deviations.
- :meth:`Application.run_batch`, :meth:`Application.jacobian_batch` and
  :meth:`Application.fit_batch` do the same for many points at once, on a
  GPU.
- A :class:`Study` samples the parameters and runs the points, also by
  several processes or GPUs. It stores the results in a directory, from
  which it goes on after a stop.

Notes
-----
**The parameters are traced by JAX.** The values that ``build`` gets are
passed on into the model. They go to the materials, the loads, the
constraints, or the further arguments of an :class:`~fempy.materials.of`.
A function that reads a parameter from its surroundings (a closure, a
global, an attribute of the application) must be avoided. The compiled
functions would keep the first value, and the later runs would be wrong.
The functions used by the model are defined once, at the level of the
module, and the domain is made in ``setup``. If they were made anew in
``build``, each run would be compiled again. :meth:`Application.check`
finds both mistakes.

**An application may have no steps.** If ``setup`` sets no ``times``,
``build`` returns a :class:`~fempy.model.Model` or a list of them, and
``final`` solves them. This suits steady problems and ensembles of cells
(:mod:`fempy.homogenization`). An example is given with
:class:`Application`.

Examples
--------
Heat flows through a wall of the thickness 1, whose conductivity ``k0 +
k1 T`` depends on the temperature. One side is kept at 0, and the other
is heated to 100:

>>> import jax.numpy as jnp
>>> from fempy import Analysis, Dirichlet, Heat, of, shapes
>>> from fempy import materials as M
>>> from fempy.application import Application, Output, Parameter, Study
>>> def fourier(T, k0, k1):
...     return M.Fourier(k0 + k1 * T)
>>> def ramp(t):
...     return t
>>> class Wall(Application):
...     name, version = "wall", "1"
...     parameters = [
...         Parameter("k0", 1.0, (0.5, 2.0), "W/m/K"),
...         Parameter("k1", 0.01, (1e-3, 1e-1), "W/m/K^2", scale="log")]
...     outputs = [Output("flow", per="step", unit="W"),
...                Output("peak", unit="W")]
...
...     def setup(self, n=4):
...         self.domain = shapes.rectangle(1.0, 1.0, nx=n, ny=1)
...         self.times = [0.25, 0.5, 1.0]
...
...     def build(self, p):
...         law = of("T", fourier, p["k0"], p["k1"])
...         return Analysis(Heat(self.domain, law, constraints=[
...             Dirichlet("left", 0.0),
...             Dirichlet("right", 100.0, amplitude=ramp)]))
...
...     def record(self, an):
...         return {"flow": an.reaction["right"].sum()}
...
...     def final(self, an, result):
...         return {"peak": jnp.nanmax(result.outputs["flow"])}

The option ``n`` is fixed when the application is made, and the
parameters are given to each run. The flow is ``k0 T + k1 T^2 / 2``:

>>> app = Wall(n=2)
>>> app.check()
Wall(n=2)
>>> r = app.run(k0=2.0)
>>> r.status, r.outputs["flow"].round(3).tolist()
('ok', [53.125, 112.5, 250.0])

Its derivatives at the last step are ``T`` and ``T^2 / 2``:

>>> value, d = app.jacobian("flow", ["k0", "k1"])
>>> round(float(d["k0"]), 3), round(float(d["k1"]), 3)
(100.0, 5000.0)

The conductivity is fitted to measured flows, with a standard deviation
of 0.5:

>>> fit = app.fit("flow", [34.0, 75.4, 174.8], ["k0", "k1"], sigma=0.5)
>>> round(float(fit.x["k0"]), 3), round(float(fit.std["k0"]), 3)
(1.254, 0.016)

A study of the peak over the bounds of the parameters is stored in a
directory:

>>> st = Study(app, "studies/wall", free=["k0", "k1"])
>>> points = st.sample(8)
>>> results = st.run()
>>> X, Y = st.arrays("peak")
>>> X.shape, Y.shape
((8, 2), (8,))
"""

import contextlib
import copy
import functools
import inspect
import math
import sys
import time
import traceback

import jax
import jax.numpy as jnp
import numpy as np

from fempy import _scan
from fempy.solvers import ConvergenceError

__all__ = ["Application", "Parameter", "Output", "Result", "Fit",
           "Study"]


_CRITERION = "the failure criterion"     # (a Result's message)


class _NotConverged(ValueError):
    """A run under differentiation that did not converge or met the
    failure criterion (no derivative; a Study's Jacobian entry
    'failed')."""


class Parameter:
    r"""
    Parameter of an application.

    The arguments are kept as attributes of the same names.

    Parameters
    ----------
    name : str
        Name, an identifier of Python. The value is given by it, such as
        ``app.run(sy=260.0)``.
    default : float
        Value that is used when none is given.
    bounds : tuple of float, optional
        Range of the values, ``(lo, hi)``, which includes the default.
        :meth:`Application.fit`, :meth:`Application.objective` and
        :class:`Study` use this range by default. Each of them may be given
        another range, also a wider one. They need finite bounds. The values
        given to a run are not checked against the range.
    unit : str, default ""
        Unit, for information.
    scale : {"linear", "log"}, default "linear"
        Whether the parameter is sampled and optimized in its value or in its
        logarithm. The latter suits positive parameters that are known to an
        order of magnitude, such as a permeability.
    doc : str, default ""
        Description.

    Raises
    ------
    ValueError
        If the name is not an identifier, if the bounds are not in order, if
        the default lies outside of them, or if a parameter of a log scale is
        not positive.

    Notes
    -----
    Samplers and optimizers work in the unit interval of the bounds, with a
    coordinate :math:`z` from 0 to 1. The value is :math:`lo + z (hi - lo)`
    in the linear scale, and :math:`lo \, (hi / lo)^z` in the log scale.

    Examples
    --------
    A permeability lies between 1e-8 and 1e-4. The middle of the unit
    interval is the geometric mean of the bounds:

    >>> from fempy.application import Parameter
    >>> k = Parameter("k", 1e-5, (1e-8, 1e-4), "m/s", scale="log")
    >>> k
    Parameter('k', 1e-05, (1e-08, 0.0001))
    >>> f"{float(k.from_unit(0.5)):.3g}", round(float(k.to_unit(1e-5)), 6)
    ('1e-06', 0.75)
    """

    def __init__(self, name, default, bounds=None, unit="", scale="linear",
                 doc=""):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"Parameter: name {name!r} (an identifier)")
        if scale not in ("linear", "log"):
            raise ValueError(f"Parameter {name!r}: scale 'linear' or 'log', "
                             f"got {scale!r}")
        self.name, self.default, self.bounds = name, float(default), None
        self.unit, self.scale, self.doc = unit, scale, doc
        if scale == "log" and self.default <= 0:
            raise ValueError(f"Parameter {name!r}: a log scale needs "
                             "positive values")
        if bounds is not None:
            self.bounds = lo, hi = self._checked_bounds(bounds)
            if not lo <= self.default <= hi:
                raise ValueError(f"Parameter {name!r}: default "
                                 f"{self.default:g} outside the bounds "
                                 f"({lo:g}, {hi:g})")

    def _checked_bounds(self, bounds):
        """(lo, hi) as floats, in order, positive for a log scale."""
        try:
            lo, hi = map(float, bounds)
        except (TypeError, ValueError):
            raise ValueError(f"Parameter {self.name!r}: bounds {bounds!r}, "
                             "expected (lo, hi)") from None
        if not lo < hi:
            raise ValueError(f"Parameter {self.name!r}: bounds {bounds!r} "
                             "(lo < hi)")
        if self.scale == "log" and lo <= 0:
            raise ValueError(f"Parameter {self.name!r}: a log scale needs "
                             "positive values")
        return lo, hi

    def _with_bounds(self, bounds):
        """The parameter with other bounds (which need not include the
        default), for a fit or an objective."""
        new = copy.copy(self)
        new.bounds = self._checked_bounds(bounds)
        new._bounds()                       # (finite)
        return new

    def __repr__(self):
        b = "" if self.bounds is None else \
            f", ({self.bounds[0]:g}, {self.bounds[1]:g})"
        return f"Parameter({self.name!r}, {self.default:g}{b})"

    def _bounds(self):
        if self.bounds is None:
            raise ValueError(f"Parameter {self.name!r}: no bounds (needed "
                             "to sample or optimize it)")
        lo, hi = self.bounds
        if not (math.isfinite(lo) and math.isfinite(hi)):
            raise ValueError(f"Parameter {self.name!r}: bounds ({lo:g}, "
                             f"{hi:g}) not finite (needed to sample or "
                             "optimize it)")
        return (jnp.log(lo), jnp.log(hi)) if self.scale == "log" else \
            (lo, hi)

    def to_unit(self, value):
        """
        Return the unit coordinate of a value.

        Parameters
        ----------
        value : float or array
            One or several values of the parameter.

        Returns
        -------
        jax.Array or float
            Coordinates, from 0 at the lower bound to 1 at the upper one.

        Raises
        ------
        ValueError
            If the parameter has no bounds.

        See Also
        --------
        from_unit : The inverse.
        """
        lo, hi = self._bounds()
        v = jnp.log(value) if self.scale == "log" else value
        return (v - lo) / (hi - lo)

    def from_unit(self, z):
        """
        Return the value at a unit coordinate.

        Parameters
        ----------
        z : float or array
            Coordinates, from 0 at the lower bound to 1 at the upper one.

        Returns
        -------
        jax.Array or float
            Values of the parameter.

        Raises
        ------
        ValueError
            If the parameter has no bounds.

        See Also
        --------
        to_unit : The inverse.
        """
        lo, hi = self._bounds()
        v = lo + z * (hi - lo)
        return jnp.exp(v) if self.scale == "log" else v

    def _dvalue_dunit(self, value):
        """d value / d z (from_unit) at a value: the chain rule of
        derivatives in the unit interval."""
        lo, hi = self._bounds()
        return float((hi - lo) * (value if self.scale == "log" else 1.0))


class Output:
    """
    Output of an application.

    The arguments are kept as attributes of the same names.

    Parameters
    ----------
    name : str
        Name, an identifier of Python. :meth:`Application.record` or
        :meth:`Application.final` returns the value under this name.
    per : {"run", "step"}, default "run"
        Whether the output has one value per run, from ``final``, or one
        after each step, from ``record``. A value is a number or an array,
        with one shape in all the steps and runs.
    unit : str, default ""
        Unit, for information.
    smooth : bool, default True
        Whether the output is differentiable. A derivative of an output with
        ``smooth=False``, such as the time of a failure, is an error.
    doc : str, default ""
        Description.

    Raises
    ------
    ValueError
        If the name is not an identifier, or if ``per`` is neither "run" nor
        "step".

    Examples
    --------
    A force recorded after each step is declared as follows:

    >>> from fempy.application import Output
    >>> Output("force", per="step", unit="N")
    Output('force', per='step')
    """

    def __init__(self, name, per="run", unit="", smooth=True, doc=""):
        if not isinstance(name, str) or not name.isidentifier():
            raise ValueError(f"Output: name {name!r} (an identifier)")
        if per not in ("step", "run"):
            raise ValueError(f"Output {name!r}: per 'step' or 'run', got "
                             f"{per!r}")
        self.name, self.per, self.unit = name, per, unit
        self.smooth, self.doc = smooth, doc

    def __repr__(self):
        return f"Output({self.name!r}, per={self.per!r})"


class Result:
    """
    Result of a run of an application.

    Results are made by :meth:`Application.run`,
    :meth:`Application.run_batch`, :meth:`Application.jacobian_batch`,
    :meth:`Study.run` and :meth:`Study.load`.

    Attributes
    ----------
    status : str
        How the run ended. It is one of:

        - "ok": all the steps are done.
        - "failed": the failure criterion was met
          (:meth:`Application.failed`), or a step did not converge, also
          when cut, such as at a limit load. This is a result too. The
          outputs hold the steps before the failure, and also the step in
          which the criterion was met.
        - "error": another exception, such as a mistake in the application.
    outputs : dict
        Outputs by name, as arrays. An output per step has all the steps
        along its first axis. After an early end, its values are NaN. An
        output per run is the value itself, or NaN after an error.
    params : dict
        Values of all the parameters, by name.
    times : array
        Times of the steps that are done.
    t_end : float or None
        Last of these times, None if there is none.
    message : str
        Reason why the run failed, or the traceback of an error. Otherwise,
        it is empty.
    wall : float
        Duration in seconds, including the compilation. For a run in a
        batch, it is the duration of the batch divided by the number of its
        points.
    application, version : str
        Name and version of the application.
    options : dict
        Options of the application.

    See Also
    --------
    Study.table : The runs of a study as a table.
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    def __repr__(self):
        return (f"Result({self.application!r}, status={self.status!r}, "
                f"t_end={self.t_end}, outputs={sorted(self.outputs)})")


def _models(an):
    """The model pytrees of an Analysis or a CoupledAnalysis, or the
    Model or list of Models of an application without steps."""
    from fempy.model import Model
    if isinstance(an, Model):
        return [an]
    if isinstance(an, (list, tuple)):
        return list(an)
    runs = getattr(an, "_runs", None)
    return [an.model] if runs is None else [a.model for a in runs.values()]


def _start_values(an):
    """The fields and states from which an Analysis (or each of a
    CoupledAnalysis) starts, as build made it: the initial conditions, not
    in its models; none of an application without steps."""
    runs = getattr(an, "_runs", None)
    runs = [an] if runs is None else list(runs.values())
    return [(a.u.data, a.v.data, a.a.data, a._states) for a in runs
            if hasattr(a, "_states")]


def _float_leaves(models):
    return [x for x in jax.tree_util.tree_leaves(models)
            if isinstance(x, (jax.Array, np.ndarray, float))
            and jnp.issubdtype(jnp.result_type(x), jnp.floating)]


def _constraint_values(models):
    """The data of the models' constraints that newton reads, traced,
    from them (not leaves of the model): the Dirichlet values, the
    controls of the Macros (grad, flux), the params of the MacroEnergy
    terms (e.g. the springs of Generalized: D, from C and ell)."""
    from fempy.constraints import (Dirichlet, MacroEnergy, _expand,
                                   _find_macros)
    from fempy.fields import nField
    out = []
    for m in models:
        cons = _expand(m.constraints)
        u = nField(m.domain, jnp.zeros(m.vshape))
        out += [c.resolve(u)[2] for c in cons if isinstance(c, Dirichlet)]
        out += [(x._given_of("grad"), x._given_of("flux"))
                for x in _find_macros(cons)]
        out += [c.params for c in cons if isinstance(c, MacroEnergy)]
    return _float_leaves(out)


class Application:
    """
    Model with named parameters and outputs, to be subclassed.

    A subclass sets the attributes ``name``, ``version``, ``parameters`` and
    ``outputs``. It defines :meth:`setup`, :meth:`build`, and
    :meth:`record` or :meth:`final`, or both. An application with steps,
    and how it is used, are shown in the overview of
    :mod:`fempy.application`.

    Parameters
    ----------
    **options
        Options of the application, passed to :meth:`setup`, such as the
        number of the elements. They are fixed for all its runs.

    Attributes
    ----------
    name : str
        Name of the application, set by the subclass. Together with the
        version and the options, it identifies the runs in the directory of
        a :class:`Study`.
    version : str
        Version, set by the subclass. Default is "0". It is changed when
        the model changes, so that the stored runs of the earlier model are
        not taken for its own.
    parameters : list of Parameter
        Parameters, set by the subclass. The bounds that they declare are
        those that fits, objectives and studies use by default.
    outputs : list of Output
        Outputs, set by the subclass.
    options : dict
        Options given.
    times : array or None
        Times of the steps, set by :meth:`setup`, or None for an
        application without steps.

    Raises
    ------
    TypeError
        If an option is not known to :meth:`setup`, or if the lists hold
        other objects than parameters and outputs.
    ValueError
        If a name is repeated, if the times are empty or do not increase, or
        if there are outputs per step but no times.

    See Also
    --------
    Study : Many runs, stored in a directory.

    Examples
    --------
    An application without steps gives the extension of an elastic bar of
    the length 1 m, pulled by a stress ``q``. Here ``build`` returns a
    model, and ``final`` solves it:

    >>> from fempy import Dirichlet, Load, Mechanics, shapes
    >>> from fempy import materials as M
    >>> from fempy.application import Application, Output, Parameter
    >>> class Bar(Application):
    ...     name = "bar"
    ...     parameters = [Parameter("E", 200e3, (180e3, 220e3), "MPa"),
    ...                   Parameter("q", 100.0, (50.0, 150.0), "MPa")]
    ...     outputs = [Output("extension", unit="mm")]
    ...
    ...     def setup(self, length=1000.0):
    ...         self.domain = shapes.rectangle(length, 100.0, nx=4, ny=1)
    ...
    ...     def build(self, p):
    ...         return Mechanics(
    ...             self.domain, M.Elastic(M.isotropic(p["E"], 0.3)),
    ...             plane="stress", loads=[Load("right", [p["q"], 0.0])],
    ...             constraints=[Dirichlet("left", comps=0),
    ...                          Dirichlet("bottom", comps=1)])
    ...
    ...     def final(self, model, result):
    ...         u = model.solve()
    ...         return {"extension": u["right"][:, 0].mean()}
    >>> app = Bar()
    >>> round(float(app.run(q=120.0).outputs["extension"]), 6)
    0.6

    The derivative with respect to the stress is ``length / E``:

    >>> value, d = app.grad("extension", ["q"])
    >>> round(float(d["q"]), 6)
    0.005
    """

    name = None
    version = "0"
    parameters = ()
    outputs = ()

    def __init__(self, **options):
        cls = type(self).__name__
        for kind, items in (("Parameter", self.parameters),
                            ("Output", self.outputs)):
            names = [x.name for x in items]
            if not all(type(x).__name__ == kind for x in items):
                raise TypeError(f"{cls}: {kind.lower()}s must be {kind}s")
            if len(set(names)) != len(names):
                raise ValueError(f"{cls}: repeated {kind.lower()} names "
                                 f"{names}")
        self.options = dict(options)
        self.setup(**options)
        times = getattr(self, "times", None)
        if times is None:                       # (no steps)
            steps = self._per("step")
            if steps:
                raise ValueError(
                    f"{cls}: outputs per step {steps} need the times of "
                    "the steps (setup must set self.times; without "
                    "steps the outputs are per run)")
            self.times = None
            return
        if not len(times):
            raise ValueError(f"{cls}: setup must set self.times (the times "
                             "of the steps), not empty")
        times = np.asarray(times, dtype=float)
        if np.any(np.diff(times) <= 0):
            raise ValueError(f"{cls}: self.times must increase")
        self.times = times

    def __repr__(self):
        opts = ", ".join(f"{k}={v!r}" for k, v in self.options.items())
        return f"{type(self).__name__}({opts})"

    # ### To define
    def setup(self, **options):
        """
        Make what does not depend on the parameters. To be defined.

        It is called once, when the application is made. It keeps what
        :meth:`build` needs as attributes of the application, that is, the
        domain and ``self.times``, the increasing times of the steps. If it
        sets no ``times``, the application has no steps.

        Parameters
        ----------
        **options
            Options given to the application. A subclass lists them as
            arguments with default values, such as ``def setup(self, n=10)``.

        Notes
        -----
        The options belong to what identifies a run in a :class:`Study`.
        Therefore, they must be numbers, strings, arrays, functions defined at
        the level of a module, or lists and dicts of them.
        """
        if options:
            raise TypeError(f"{type(self).__name__}: unknown options "
                            f"{sorted(options)}")

    def build(self, p):
        """
        Make the model at given values of the parameters. To be defined.

        Parameters
        ----------
        p : dict
            Values of all the parameters by name, as floats or as traced
            values of JAX.

        Returns
        -------
        Analysis, CoupledAnalysis, Model or list of Model
            Analysis, before its first step. An application without steps
            returns a model or a list of models.

        Notes
        -----
        The values must get into the model, such as into its materials. The
        functions that the model uses must be defined outside of ``build``
        (see the notes of :mod:`fempy.application`). :meth:`check` verifies
        both.
        """
        raise NotImplementedError(f"{type(self).__name__}.build")

    def record(self, an):
        """
        Return the outputs after a step. To be defined if there are any per
        step.

        Parameters
        ----------
        an : Analysis or CoupledAnalysis
            Analysis after the step.

        Returns
        -------
        dict
            Value of each output per step by name, a number or an array.

        Notes
        -----
        For the derivatives of the outputs, the values are traced. Therefore,
        they are calculated with the operators, the methods of the fields and
        :mod:`jax.numpy`, not with NumPy or ``float``. The same holds for
        :meth:`final`.

        Steps may be compiled into one program, which calls ``record`` while
        it is traced. Therefore, it must read the analysis ``an`` that it is
        given, not one kept elsewhere. It must also only return values, since
        a print or a write to a file would not happen at each step.
        """
        return {}

    def final(self, an, result):
        """
        Return the outputs of the whole run. To be defined if there are any
        per run.

        It is also called after a run that failed, but not after an error.

        Parameters
        ----------
        an : Analysis, CoupledAnalysis, Model or list of Model
            Analysis after the last step. Without steps, it is what
            :meth:`build` returned, to be solved here.
        result : Result
            Result so far: the outputs per step (``result.outputs``), the
            parameters and the status. After an early end, the outputs are NaN
            in the steps not done. Thus, a maximum is ``jnp.nanmax``, for
            example.

        Returns
        -------
        dict
            Value of each output per run by name, a number or an array.

        Notes
        -----
        When an output is differentiated, all the values are traced (see
        :meth:`record`). In an application without steps, a
        :class:`~fempy.solvers.ConvergenceError` ends the run as "failed".
        """
        return {}

    def failed(self, an):
        """
        Check whether the run has failed. To be defined if there is a
        criterion.

        It is called after each step, and a true value ends the run with the
        status "failed". The step in which the criterion is met is recorded. A
        step that does not converge is a failure without any criterion. The
        method is not called in an application without steps.

        Parameters
        ----------
        an : Analysis or CoupledAnalysis
            Analysis after the step.

        Returns
        -------
        bool
            Whether the criterion is met. By default, it is never met.

        Notes
        -----
        With a criterion, the steps are run one by one. Without one, steps of
        equal length of a model with a constant stiffness are compiled into
        one program, which is faster. Moreover, :meth:`run_batch` then runs
        the points together.
        """
        return False

    # ### Using it
    def values(self, params=None, **kw):
        """
        Return the values of all the parameters.

        Parameters
        ----------
        params : dict, optional
            Values by name. The other parameters have their defaults.
        **kw
            Values by keyword, which override those of ``params``.

        Returns
        -------
        dict
            Values by name, in the order of the parameters.

        Raises
        ------
        ValueError
            If a name is not that of a parameter.
        """
        given = dict(params or {}, **kw)
        known = {p.name: p.default for p in self.parameters}
        bad = set(given) - set(known)
        if bad:
            raise ValueError(f"{type(self).__name__}: unknown parameters "
                             f"{sorted(bad)} (known: {', '.join(known)})")
        return {**known, **given}

    def _per(self, per):
        return [o.name for o in self.outputs if o.per == per]

    @property
    def stepless(self):
        """Whether the application has no steps (``times`` is None)."""
        return self.times is None

    def _build(self, p):
        """build(p), checked against the kind of application: a Model
        or a list of Models without steps, else something to step."""
        from fempy.model import Model
        an = self.build(p)
        models = isinstance(an, Model) or (
            isinstance(an, (list, tuple)) and len(an) > 0
            and all(isinstance(m, Model) for m in an))
        cls = type(self).__name__
        if self.stepless and not models:
            raise TypeError(
                f"{cls}.build gave {type(an).__name__}: an application "
                "without steps (no self.times) builds a Model or a list "
                "of Models")
        if not self.stepless and isinstance(an, (Model, list, tuple)):
            raise TypeError(
                f"{cls}.build gave {type(an).__name__}: an application "
                "with steps (self.times) builds an Analysis (or a "
                "coupled one); without steps set no self.times")
        return an

    def _final(self, an, result):
        """final of a run: its outputs per run by name."""
        return self._named(self.final(an, result), self._per("run"),
                           "final")

    def _named(self, got, names, where):
        got = dict(got or {})
        if set(got) != set(names):
            raise ValueError(
                f"{type(self).__name__}.{where} gave {sorted(got)}, the "
                f"outputs per {'step' if where == 'record' else 'run'} are "
                f"{sorted(names)}")
        return got

    def run(self, params=None, **kw):
        """
        Run the application once.

        Parameters
        ----------
        params : dict, optional
            Values of the parameters by name. The others have their defaults.
        **kw
            Values by keyword, which override those of ``params``.

        Returns
        -------
        Result
            Outputs and status. A run that does not converge or has an error
            raises nothing. Instead, its status is "failed" or "error", and its
            message tells the reason.

        Raises
        ------
        ValueError
            If a name is not that of a parameter.

        See Also
        --------
        run_batch : Many runs at once.
        Study.run : Runs that are stored.
        """
        p = self.values(params, **kw)
        t0 = time.perf_counter()
        an = got = None
        try:
            an = self._build(p)
            # (runs of equal steps compiled, fempy._scan: record traced
            # at each step; with a failure criterion, of the analysis at
            # each step, all eager)
            key = self.record \
                if type(self).failed is Application.failed else None
            got = _scan.iterate(an, self._times(), self.record, key)
        except Exception:
            return self._collect(p, an, None, t0, traceback.format_exc())
        return self._collect(p, an, got, t0)

    def run_batch(self, points):
        """
        Run the application at many points at once, for a GPU.

        The steps of all the runs are computed together, which makes use of
        the whole GPU. On a CPU, many runs are rather divided among the
        workers of a :class:`Study`.

        Parameters
        ----------
        points : iterable of dict
            Values of the parameters by name, for each point. The others have
            their defaults.

        Returns
        -------
        list of Result
            Results in the order of the points, the same as those of
            :meth:`run` up to round-off. A point that fails does not stop the
            others.

        Raises
        ------
        ValueError
            If a name is not that of a parameter.

        Notes
        -----
        The points that share the structure of the model are run together.
        With a failure criterion (:meth:`failed`), the points are run one by
        one.
        """
        # (fempy._scan.batch: the runs of compiled steps of the points of one
        # structure as one jit(vmap), their kept factorizations together:
        # cuDSS uniform batches, PARDISO on threads)
        ps = [self.values(p) for p in points]
        if type(self).failed is not Application.failed or len(ps) < 2:
            return [self.run(p) for p in ps]
        t0 = time.perf_counter()
        ans, errors = [], {}
        for i, p in enumerate(ps):
            try:
                ans.append(self._build(p))
            except Exception:
                ans.append(None)
                errors[i] = traceback.format_exc()
        built = [i for i, an in enumerate(ans) if an is not None]
        # (each its own twin: planned without Newmark's initial
        # acceleration, the group's start prepared in one compiled call)
        group = [ans[i] for i in built]
        its = dict(zip(built, _scan.batch(group, self._times(),
                                          self.record, self.record,
                                          plain=group)))
        results = [self._collect(p, ans[i], its.get(i), t0, errors.get(i))
                   for i, p in enumerate(ps)]
        wall = (time.perf_counter() - t0) / len(ps)
        for r in results:
            r.wall = wall
        return results

    def _times(self):
        """The times of a run's steps (none: stepless)."""
        return () if self.stepless else self.times

    def _collect(self, p, an, got, t0, error=None):
        """
        The Result of a run at p: the records of its steps from 'got'
        (_scan.iterate or batch, for an), the outputs per run (final);
        error: the traceback of an error before the steps (status
        'error').
        """
        steps, runs = self._per("step"), self._per("run")
        series = {n: [] for n in steps}
        done, status, message = [], "ok", ""
        if error is not None:
            status, message = "error", error
        try:
            for t in (() if got is None else self._times()):
                try:
                    rec = next(got)
                except ConvergenceError as e:
                    status, message = "failed", str(e)
                    break
                done.append(float(t))
                rec = self._named(rec, steps, "record")
                for n in steps:
                    series[n].append(np.asarray(rec[n], dtype=float))
                if self.failed(an):
                    status, message = "failed", _CRITERION
                    break
        except Exception:
            status, message = "error", traceback.format_exc()
        outputs = {}
        for n in steps:
            outputs[n] = _padded(series[n], len(self.times))
        result = Result(application=self.name, version=self.version,
                        options=dict(self.options), params=p, status=status,
                        times=np.array(done), t_end=done[-1] if done else
                        None, outputs=outputs, message=message, wall=None)
        if status != "error":
            try:
                fin = self._final(an, result)
                for n in runs:
                    outputs[n] = np.asarray(fin[n], dtype=float)
            except ConvergenceError as e:
                if not self.stepless:           # (a bug in final)
                    result.status, result.message = "error", \
                        traceback.format_exc()
                else:                           # (cells not converged)
                    result.status, result.message = "failed", str(e)
            except Exception:
                result.status, result.message = "error", \
                    traceback.format_exc()
        for n in runs:
            outputs.setdefault(n, np.array(np.nan))
        result.wall = time.perf_counter() - t0
        return result

    def check(self, params=None, **kw):
        """
        Verify that the parameters reach the model.

        The model is built with traced parameters, and each must change some
        value in it (see Notes). Two builds must also have the same
        structure, so that all the runs use the functions compiled in the
        first one. It is worth calling once, when an application is written.

        Parameters
        ----------
        params : dict, optional
            Values of the parameters at which the check is made. The others
            have their defaults.
        **kw
            Values by keyword, which override those of ``params``.

        Returns
        -------
        Application
            Application itself.

        Raises
        ------
        ValueError
            If a parameter does not reach the model, for example because a
            function reads it from its surroundings. Also, if two builds
            differ, for example because a function or the domain is made in
            :meth:`build`.

        Notes
        -----
        A parameter reaches the model if the derivative of some value in it
        is not zero. Such values are the parameters of the materials, the
        loads, the coordinates, the values of the constraints, or the initial
        solution and state of the analysis. Where a parameter has no effect
        to the first order, such as ``a`` in ``1 + a**2`` at ``a = 0``, the
        check is made at another value, as ``app.check(a=0.5)``.

        Examples
        --------
        A conductivity that is read from the application, not from ``p``, is
        found:

        >>> from fempy import Dirichlet, Heat, shapes
        >>> from fempy import materials as M
        >>> from fempy.application import Application, Output, Parameter
        >>> class Wrong(Application):
        ...     parameters = [Parameter("k", 1.0)]
        ...     outputs = [Output("T")]
        ...
        ...     def setup(self):
        ...         self.domain = shapes.rectangle(1.0, 1.0, nx=2, ny=2)
        ...         self.k = 1.0
        ...
        ...     def build(self, p):
        ...         return Heat(self.domain, M.Fourier(self.k),
        ...                     constraints=[Dirichlet("left", 0.0)])
        >>> Wrong().check()                         # doctest: +ELLIPSIS
        Traceback (most recent call last):
            ...
        ValueError: Wrong: parameters ['k'] do not reach the model ...
        """
        cls = type(self).__name__
        p = self.values(params, **kw)
        names = list(p)
        x = {n: jnp.asarray(p[n], dtype=float) for n in names}

        def leaves(x):
            an = self._build(x)
            models = _models(an)
            return _float_leaves(models) + _constraint_values(models) + \
                _float_leaves(_start_values(an))
        _, lin = jax.linearize(leaves, x)
        lost = []
        for n in names:
            dx = {m: jnp.asarray(float(m == n)) for m in names}
            if not any(bool(jnp.any(t != 0)) for t in lin(dx)):
                lost.append(n)
        if lost:
            raise ValueError(
                f"{cls}: parameters {lost} do not reach the model (read in "
                "a closure or a global?): pass them through the materials, "
                "the loads, the constraints (Dirichlet values, Macro, "
                "Generalized), the initial solution or the args of `of`")
        a = jax.tree_util.tree_structure(_models(self._build(p)))
        b = jax.tree_util.tree_structure(_models(self._build(p)))
        if a != b:
            raise ValueError(
                f"{cls}: two builds differ in structure (a function or a "
                "domain made in build?): each run would compile again; "
                "define the functions once (at module level) and the "
                "domains in setup")
        return self

    # ### Derivatives
    def _output(self, name):
        out = {o.name: o for o in self.outputs}
        if name not in out:
            raise ValueError(f"{type(self).__name__}: no output {name!r} "
                             f"(outputs: {', '.join(out)})")
        if not out[name].smooth:
            raise ValueError(f"{type(self).__name__}: output {name!r} is "
                             "not smooth (smooth=False): no derivative")
        return out[name]

    def _steps(self, at):
        """(the index of the steps at 'at' into the series of steps run,
        the number of steps to run): at an int (a step, negative from
        the end), None (all), an index array or a boolean mask over the
        steps (those steps, the run up to the last)."""
        cls, n = type(self).__name__, len(self.times)
        if at is None:
            return None, n
        if np.ndim(at) == 0:
            k = int(at)
            k = k + n if k < 0 else k
            if not 0 <= k < n:
                raise ValueError(f"{cls}: step {at} of {n}")
            return -1, k + 1
        a = np.asarray(at)
        if a.dtype == bool:
            if a.shape != (n,):
                raise ValueError(f"{cls}: a mask of the steps has {n} "
                                 f"values, got shape {a.shape}")
            k = np.flatnonzero(a)
        else:
            k = a.astype(int).ravel()
            if np.any((k < -n) | (k >= n)):
                raise ValueError(f"{cls}: steps {at} of {n}")
            k = np.where(k < 0, k + n, k)
        if not len(k):
            raise ValueError(f"{cls}: no steps selected")
        return k, int(k.max()) + 1

    def _traced(self, p, o, at, plain=None):
        """The output o of a run at p, through jax operations: per step
        at the steps 'at' (see _steps), per run the final value. plain:
        the values of p without the tracers (a twin built at them plans
        and prepares the compiled steps: _scan.batch's plain)."""
        idx, last = self._steps(at) if o.per == "step" else (None, None)
        an = self._build(p)
        times = () if self.stepless else self.times[:last]
        if plain is None or self.stepless:
            got = _scan.iterate(an, times, self.record, self.record)
        else:
            got = _scan.batch([an], times, self.record, self.record,
                              [self._build(plain)])[0]
        return self._traced_end(p, an, got, times, o, idx)[0]

    def _traced_end(self, p, an, got, times, o, idx, full=False):
        """(the output o, its run's outputs or None) of the traced run
        of 'an' at p yielding its records from 'got' at 'times' (see
        _traced): the outputs per step stacked, per run final's (only
        if the output is per run, or 'full': the whole run, final
        evaluated as far as it traces, else None)."""
        steps = self._per("step")
        series = {m: [] for m in steps}
        take = getattr(got, "take", None)      # (_scan.batch's records)
        k = 0
        while k < len(times):
            seg = None if take is None else take()
            if seg is not None:         # (n compiled steps, stacked)
                rec = self._named(seg[0], steps, "record")
                for m in steps:
                    series[m].append(jnp.asarray(rec[m]))
                k += seg[1]
                continue
            try:
                rec = next(got)
            except ConvergenceError as e:
                raise _NotConverged(f"{type(self).__name__}: the run did "
                                    f"not converge (t = {times[k]:g}): no "
                                    f"derivative ({e})") from None
            rec = self._named(rec, steps, "record")
            for m in steps:
                series[m].append(jnp.asarray(rec[m])[None])
            k += 1
        series = {m: jnp.concatenate(v) for m, v in series.items()}
        if o.per == "step" and not full:
            value = series[o.name] if idx is None else series[o.name][idx]
            return value, None
        times = np.zeros(0) if self.stepless else np.asarray(self.times)
        result = Result(application=self.name, version=self.version,
                        options=dict(self.options), params=p, status="ok",
                        times=times, t_end=times[-1] if len(times) else
                        None, outputs=series, message="", wall=None)
        try:
            fin = self._final(an, result)
        except ConvergenceError as e:
            if o.per == "step":         # (full: the run's outputs lost)
                fin = None
            elif not self.stepless:
                raise
            else:
                raise _NotConverged(f"{type(self).__name__}: final did "
                                    f"not converge: no derivative ({e})") \
                    from None
        except Exception:
            if o.per != "step":
                raise
            fin = None                  # (final does not trace)
        if o.per == "step":
            value = series[o.name] if idx is None else series[o.name][idx]
        else:
            value = jnp.asarray(fin[o.name])
        outs = None if fin is None else {
            **series, **{n: jnp.asarray(v) for n, v in fin.items()}}
        return value, outs

    def jacobian(self, output, wrt=None, at=-1, params=None,
                 mode="forward", **kw):
        """
        Compute the derivatives of an output with respect to parameters.

        They are exact, by automatic differentiation through all the steps
        and the history of the materials, not by finite differences.

        Parameters
        ----------
        output : str
            Name of the output.
        wrt : list of str, optional
            Names of the parameters. Default is all of them.
        at : int, array_like or None, default -1
            Steps of an output per step. They are given as one of:

            - The index of one step, where a negative one counts from the end.
            - The indices of several steps.
            - A boolean mask over the steps.
            - None for all the steps.

            Only the steps up to the last of these are run. For an output per
            run, it is ignored.
        params : dict, optional
            Values of the parameters. The others have their defaults.
        mode : {"forward", "reverse"}, default "forward"
            Mode of the differentiation (see Notes).
        **kw
            Values of parameters by keyword, which override those of
            ``params``.

        Returns
        -------
        value : array
            Output.
        d : dict
            Derivative of the output with respect to each parameter by name,
            with the shape of the output.

        Raises
        ------
        ValueError
            If a name is unknown, if the output is not smooth, if a step is out
            of range, or if the run does not converge or meets the failure
            criterion up to the last step needed.

        See Also
        --------
        grad : The same for an output of one number.
        jacobian_batch : Many points at once.
        Study.jacobians : Derivatives that are stored.

        Notes
        -----
        In the forward mode, one run carries the derivatives with respect to
        all the parameters. It costs a few plain runs. Its memory grows with
        the number of the parameters, not with that of the steps. In the
        reverse mode, one run is followed by a pass backwards for each
        component of the output. It keeps all the steps in memory. With a
        direct solver, it pays off only for many parameters and few
        components, since the forward mode reuses the factorizations of the
        run for all the parameters. With an iterative solver, e.g.
        :class:`~fempy.solvers.CG`, each parameter of the forward mode needs
        a solve of its own in each step. The reverse mode then usually pays
        off already for a few parameters and one component.

        With a failure criterion, a plain run up to the last step needed
        comes first, since the criterion itself is not differentiated.

        :meth:`record` and :meth:`final` must use :mod:`jax.numpy` (see
        there).
        """
        # (forward: jax.vmap of jax.jvp over the directions; reverse: jax.vjp,
        # the pullbacks batched, _pullbacks)
        return self._jacobian(output, wrt, at, self.values(params, **kw),
                              mode)

    def _last(self, o, at):
        """The number of steps run for the output o at 'at'."""
        if self.stepless:
            return 0
        return self._steps(at)[1] if o.per == "step" else len(self.times)

    def _check_run(self, p, last):
        """A plain run at p of the first 'last' steps, the failure
        criterion after each: _NotConverged if it does not converge or
        meets the criterion."""
        cls = type(self).__name__
        an = self._build(p)
        for t in self.times[:last]:
            try:
                an.step(t)
            except ConvergenceError as e:
                raise _NotConverged(f"{cls}: the run did not converge (t "
                                    f"= {t:g}): no derivative ({e})") \
                    from None
            if self.failed(an):
                raise _NotConverged(f"{cls}: {_CRITERION} (t = {t:g}): "
                                    "no derivative")

    def _jacobian(self, output, wrt, at, p, mode, check=True):
        """jacobian at all the parameter values p; check: the check run
        of an application with a failure criterion (_check_run)."""
        if mode not in ("forward", "reverse"):
            raise ValueError(f"mode 'forward' or 'reverse', got {mode!r}")
        o = self._output(output)
        wrt = list(p) if wrt is None else list(wrt)
        self.values(dict.fromkeys(wrt, 0.0))     # (known names)
        if check and not self.stepless and \
                type(self).failed is not Application.failed:
            self._check_run(p, self._last(o, at))
        x = {n: jnp.asarray(p[n], dtype=float) for n in wrt}

        def f(x):
            return self._traced({**p, **x}, o, at, plain=p)

        with _scan.released():          # (the run's factorizations)
            if mode == "forward":
                def push(t):
                    return jax.jvp(f, (x,), (t,))
                dirs = {m: jnp.eye(len(wrt))[i] for i, m in enumerate(wrt)}
                value, D = jax.vmap(push, out_axes=(None, 0))(dirs)
                d = {n: D[i] for i, n in enumerate(wrt)}
            else:                       # (the pullbacks batched)
                value, vjp = jax.vjp(f, x)
                rows = _pullbacks(vjp, jnp.eye(value.size).reshape(
                    (value.size,) + value.shape), 1)
                d = {n: rows[n].reshape(value.shape) for n in wrt}
            value = np.asarray(value)
            d = {n: np.asarray(v) for n, v in d.items()}
        return value, d

    def jacobian_batch(self, output, points, wrt=None, at=-1,
                       mode="forward"):
        """
        Compute the derivatives of an output at many points at once, for a
        GPU.

        Parameters
        ----------
        output : str
            Name of the output.
        points : iterable of dict
            Values of the parameters by name, for each point. The others have
            their defaults.
        wrt, at, mode
            As for :meth:`jacobian`.

        Returns
        -------
        list of tuple
            Tuple ``(value, d, result)`` for each point. Here ``value`` and
            ``d`` are the output and its derivatives, as :meth:`jacobian`
            gives them, and ``result`` is a :class:`Result`. The result is that
            of the whole run if the differentiated run was whole, that is, if
            it went to the last step and gave all the outputs. Otherwise, it is
            None. For a point that failed or had an error, the value and the
            derivatives are None. The result then has the status and the
            message, with outputs of NaN.

        Raises
        ------
        ValueError
            If a name is unknown, if the output is not smooth, or if a step is
            out of range.

        See Also
        --------
        run_batch : The runs without derivatives.
        Study.jacobians : Derivatives that are stored.
        """
        # (the runs together by fempy._scan.batch, traced: one jax.jvp for all
        # the points, the directions batched, or one jax.vjp, a pullback per
        # component of the value)
        ps = [self.values(p) for p in points]
        return self._jacobian_batch(output, wrt, at, ps, mode)

    def _jacobian_batch(self, output, wrt, at, ps, mode, checks=None):
        """jacobian_batch at all the parameter values ps (see there);
        checks: per point whether it needs the check run of the failure
        criterion (_check_run; default all)."""
        if mode not in ("forward", "reverse"):
            raise ValueError(f"mode 'forward' or 'reverse', got {mode!r}")
        o = self._output(output)
        count = len(ps)
        if not count:
            return []
        wrt = list(ps[0]) if wrt is None else list(wrt)
        self.values(dict.fromkeys(wrt, 0.0))     # (known names)
        t0 = time.perf_counter()
        last = self._last(o, at)
        whole = self.stepless or last == len(self.times)
        idx = self._steps(at)[0] if o.per == "step" else None
        if whole and np.ndim(idx) == 0 and idx is not None:
            idx = last - 1              # (the step at 'at' of the whole)
        times = () if self.stepless else self.times[:last]
        status, message = ["ok"] * count, [""] * count
        if not self.stepless and type(self).failed is not \
                Application.failed:
            for i, p in enumerate(ps):
                if checks is not None and not checks[i]:
                    continue
                try:
                    self._check_run(p, last)
                except _NotConverged as e:
                    status[i], message[i] = "failed", str(e)
                except Exception:
                    status[i], message[i] = "error", traceback.format_exc()
        live = [i for i in range(count) if status[i] == "ok"]
        x = {n: jnp.asarray([ps[i][n] for i in live], dtype=float)
             for n in wrt}

        def f(x):
            # (each member's output and its run's outputs, or its error:
            # status and message set; a placeholder of zeros for those)
            qs = [{**ps[i], **{n: x[n][k] for n in wrt}}
                  for k, i in enumerate(live)]
            ans, twins = {}, []
            for k, q in zip(live, qs):
                try:
                    an = self._build(q)
                    # (a twin at the plain values: plans and prepares)
                    twins.append(None if self.stepless else
                                 self._build(ps[k]))
                    ans[k] = an
                except Exception:
                    status[k], message[k] = "error", traceback.format_exc()
            its = dict(zip(ans, _scan.batch(list(ans.values()), times,
                                            self.record, self.record,
                                            twins)))
            vals, outs = {}, {}
            for k, q in zip(live, qs):
                if k not in its:
                    continue
                try:
                    vals[k], outs[k] = self._traced_end(
                        q, ans[k], its[k], times, o, idx, full=whole)
                except _NotConverged as e:
                    status[k], message[k] = "failed", str(e)
                except Exception:
                    status[k], message[k] = "error", traceback.format_exc()
            if not vals:
                return jnp.zeros(len(live)), outs
            z = jnp.zeros_like(next(iter(vals.values())))
            return jnp.stack([vals.get(k, z) for k in live]), outs

        if not live:
            value = D = outs = None
        elif mode == "forward":
            def push(t):
                return jax.jvp(f, (x,), (t,), has_aux=True)
            dirs = {m: jnp.broadcast_to(
                jnp.asarray(np.arange(len(wrt)) == i, dtype=float)[:, None],
                (len(wrt), len(live))) for i, m in enumerate(wrt)}
            with _scan.released():      # (the runs' factorizations)
                value, D, outs = jax.vmap(push, out_axes=(None, 0, None))(
                    dirs)
                D = {n: np.asarray(D[i]) for i, n in enumerate(wrt)}
        else:
            with _scan.released():      # (the pullbacks batched)
                value, vjp, outs = jax.vjp(f, x, has_aux=True)
                shape = value.shape[1:]
                size = int(np.prod(shape))
                cts = jnp.broadcast_to(
                    jnp.eye(size).reshape((size, 1) + shape),
                    (size,) + value.shape)
                rows = _pullbacks(vjp, cts, len(live))
                D = {n: np.moveaxis(np.asarray(rows[n]), 0, -1).reshape(
                    value.shape) for n in wrt}
        wall = (time.perf_counter() - t0) / count
        got = []
        for i, p in enumerate(ps):
            if status[i] != "ok":
                got.append((None, None, self._jac_result(
                    p, status[i], message[i], None, wall)))
                continue
            k = live.index(i)
            run = outs.get(i) if whole else None
            got.append((np.asarray(value[k]),
                        {n: D[n][k] for n in wrt},
                        None if run is None else self._jac_result(
                            p, "ok", "", run, wall)))
        return got

    def _jac_result(self, p, status, message, outs, wall):
        """The Result of a run of jacobian_batch: its outputs 'outs'
        (the whole run's, traced: their values) or, None, a Result of
        the status and message only (the outputs NaN)."""
        n = 0 if self.stepless else len(self.times)
        times = np.zeros(0) if self.stepless else np.asarray(self.times)
        if outs is None:
            outputs = {m: _padded([], n) for m in self._per("step")}
            outputs.update({m: np.array(np.nan) for m in self._per("run")})
            times = np.zeros(0)
        else:
            outputs = {m: np.asarray(v, dtype=float)
                       for m, v in outs.items()}
        return Result(application=self.name, version=self.version,
                      options=dict(self.options), params=p, status=status,
                      times=times, t_end=times[-1] if len(times) else None,
                      outputs=outputs, message=message, wall=wall)

    def grad(self, output, wrt=None, at=-1, params=None, mode="forward",
             **kw):
        """
        Compute the derivatives of an output of one number.

        It is the same as :meth:`jacobian`, with an error if the output is
        not a scalar.

        Parameters
        ----------
        output : str
            Name of the output: one per run, or one per step at the step
            ``at``.
        wrt, at, params, mode, **kw
            As for :meth:`jacobian`. The steps ``at`` are a single one.

        Returns
        -------
        value : array
            Output, of shape ``()``.
        d : dict
            Derivative of the output with respect to each parameter by name.

        Raises
        ------
        ValueError
            If the output is not a scalar, and as for :meth:`jacobian`.

        Notes
        -----
        The reverse mode needs a single pass backwards, whatever the number
        of the parameters. The forward mode is the default, since it is
        cheap with a direct solver, as described for :meth:`jacobian`. With
        an iterative solver, the reverse mode is usually cheaper.
        """
        if self._output(output).per == "step" and at is None:
            raise ValueError(f"{type(self).__name__}.grad: output "
                             f"{output!r} at all steps is not a scalar: "
                             "jacobian")
        value, d = self.jacobian(output, wrt, at, params, mode, **kw)
        if value.shape != ():
            raise ValueError(f"{type(self).__name__}.grad: output "
                             f"{output!r} is not a scalar (shape "
                             f"{value.shape}): jacobian")
        return value, d

    def objective(self, output, free, at=-1, params=None, mode="forward",
                  bounds=None, **kw):
        """
        Create a function with its gradient, for an optimizer.

        The function takes the unit coordinates of the free parameters (see
        :class:`Parameter`). Therefore, all the variables of the optimizer
        are between 0 and 1, whatever their units.

        Parameters
        ----------
        output : str
            Name of the output, a scalar, as for :meth:`grad`.
        free : list of str
            Names of the free parameters, which need bounds.
        at, params, mode, **kw
            As for :meth:`grad`. The parameters that are not free stay at the
            values given here, or at their defaults.
        bounds : dict, optional
            Bounds of free parameters by name, ``{name: (lo, hi)}``, in place
            of the declared ones, also wider. The unit coordinates are then
            those of these bounds.

        Returns
        -------
        callable
            Function ``f(z)`` of an array of unit coordinates, in the order of
            ``free``. It returns the value as a float, and the gradient with
            respect to ``z`` as an array. It also has the following
            attributes:

            - ``f.free``: the list of the names.
            - ``f.to_unit(p)``: the coordinates ``z`` of a dict of values.
            - ``f.from_unit(z)``: the values of the free parameters as a dict.

        Raises
        ------
        ValueError
            If a name is unknown or repeated, or if a free parameter has no
            bounds. The function raises it as :meth:`grad` does, such as if a
            run does not converge.

        Examples
        --------
        The thickness of a wall for a heat flow of 5 is found by minimizing
        the square of the difference:

        >>> from scipy.optimize import minimize
        >>> from fempy import Dirichlet, Heat, shapes
        >>> from fempy import materials as M
        >>> from fempy.application import Application, Output, Parameter
        >>> class Wall(Application):
        ...     parameters = [Parameter("k", 1.0, (0.5, 2.0)),
        ...                   Parameter("width", 10.0, (5.0, 50.0))]
        ...     outputs = [Output("misfit")]
        ...
        ...     def setup(self):
        ...         self.domain = shapes.rectangle(1.0, 1.0, nx=2, ny=1)
        ...
        ...     def build(self, p):
        ...         return Heat(self.domain, M.Fourier(p["k"] / p["width"]),
        ...                     constraints=[Dirichlet("left", 0.0),
        ...                                  Dirichlet("right", 100.0)])
        ...
        ...     def final(self, model, result):
        ...         u = model.solve()
        ...         f = model.field("reaction", u, model.initial_state())
        ...         return {"misfit": (f["right"].sum() - 5.0) ** 2}
        >>> app = Wall()
        >>> f = app.objective("misfit", ["width"])
        >>> z0 = f.to_unit({"width": 10.0})
        >>> sol = minimize(f, z0, jac=True, bounds=[(0, 1)], tol=1e-12)
        >>> round(f.from_unit(sol.x)["width"], 3)
        20.0
        """
        where = f"{type(self).__name__}.objective"
        free = _distinct(free, where)
        base = self.values(params, **kw)
        self.values(dict.fromkeys(free, 0.0))    # (known names)
        pars = self._bounded(free, bounds, where)
        for n in free:
            pars[n]._bounds()

        def fun(z):
            z = np.asarray(z, dtype=float)
            p = {**base, **{n: float(pars[n].from_unit(zi))
                            for n, zi in zip(free, z)}}
            value, d = self.grad(output, free, at, p, mode)
            dz = [float(d[n] * jax.grad(pars[n].from_unit)(float(zi)))
                  for n, zi in zip(free, z)]
            return float(value), np.array(dz)
        fun.free = free
        fun.to_unit = lambda p: np.array(
            [float(pars[n].to_unit(p[n])) for n in free])
        fun.from_unit = lambda z: {n: float(pars[n].from_unit(float(zi)))
                                   for n, zi in zip(free, z)}
        return fun

    def _bounded(self, free, bounds, where):
        """The parameters by name, the free ones named in 'bounds' ({name:
        (lo, hi)} or None) with those bounds."""
        pars = {q.name: q for q in self.parameters}
        bounds = dict(bounds or {})
        extra = sorted(set(bounds) - set(free))
        if extra:
            raise ValueError(f"{where}: bounds of parameters not free "
                             f"{extra}")
        return {**pars, **{n: pars[n]._with_bounds(b)
                           for n, b in bounds.items()}}

    def fit(self, output, data, free, sigma=1.0, x0=None, at=None,
            params=None, mode="forward", prior=None, tie=None,
            derivatives=None, bounds=None, **options):
        r"""
        Fit parameters to data by least squares.

        The free parameters are found that minimize the sum of ``((output -
        data) / sigma)^2``, within their bounds. The derivatives come by
        automatic differentiation. Therefore, each iteration is one
        differentiated run, for any number of the parameters.

        Parameters
        ----------
        output : str
            Name of the output that is compared with the data.
        data : array_like
            Data, with the shape of the output at the steps ``at``. Values of
            NaN are left out.
        free : list of str
            Names of the parameters that are fitted. They need bounds, of
            their own or in ``bounds``.
        sigma : float or array_like, default 1.0
            Standard deviations of the data, one for all or an array that
            broadcasts to the data.
        x0 : dict, optional
            Start, as values of free parameters by name. Default is their
            value in ``params``, or the default one.
        at : int, array_like or None, optional
            Steps of an output per step that are fitted, as for
            :meth:`jacobian`. Default is all of them. The run ends at the last
            of them.
        params : dict, optional
            Values of the parameters that are not free. The others have their
            defaults.
        mode : {"forward", "reverse"}, default "forward"
            Mode of the differentiation, as for :meth:`jacobian`.
        prior : tuple or dict, optional
            Prior of the free parameters (see Notes). It is given as ``(mean,
            cov)``, ``{"mean": mean, "cov": cov}`` or ``{"mean": mean, "L":
            L}``.
        tie : dict, optional
            Parameters that are equal to free ones, ``{name: free name}``, such
            as one damping of all the layers. Their own bounds do not apply.
        derivatives : callable, optional
            Function that gives the derivatives instead of the automatic
            differentiation, such as a surrogate (see Notes). The call
            ``derivatives(params, value)`` returns the derivative of the output
            with respect to each free and tied parameter by name, with the
            shape of the output.
        bounds : dict, optional
            Bounds of free parameters by name, ``{name: (lo, hi)}``, in place
            of the declared ones, also wider. The other parameters keep theirs.
            The start must lie within the bounds. If the default value does
            not, ``x0`` is needed.
        **options
            Options of :func:`scipy.optimize.least_squares`, such as ``xtol``,
            ``ftol``, ``max_nfev`` or ``verbose``.

        Returns
        -------
        Fit
            Fitted values and their statistics.

        Raises
        ------
        ValueError
            If an argument is not valid, or if a run during the fit does not
            converge or meets the failure criterion.

        See Also
        --------
        fit_batch : Many fits at once.

        Notes
        -----
        The parameters are fitted in their unit coordinates :math:`z` (see
        :class:`Parameter`) by the trust region reflective method. With
        ``bounds``, these are the coordinates within them, also those of a
        prior.

        **A prior** adds knowledge of the parameters to that of the data. The
        sum that is minimized becomes

        .. math::

            \sum_i \left( \frac{y_i - d_i}{\sigma_i} \right)^2 +
            \left| \mathbf{L} (\mathbf{z} - \mathbf{z}_{prior}) \right|^2,

        where :math:`y` is the output, :math:`d` the data and
        :math:`\mathbf{z}_{prior}` the mean of the prior. The fit is then the
        most probable value of the posterior. The mean and the matrix refer to
        the unit coordinates of the :math:`k` free parameters:

        - ``cov`` is the covariance, ``(k, k)``, or the variances, ``(k,)``.
          Its inverse is :math:`\mathbf{L}^T \mathbf{L}`.
        - ``L`` is the matrix itself, ``(r, k)``, with any number of rows.
          Thus, the prior may leave some combinations free. For example, rows
          of differences keep the parameters close to each other, but not to
          any value.
        - ``mean`` is an array ``(k,)``, or a function of the output, such as
          an inverse model. The call ``mean(value)`` returns the mean and its
          derivative with respect to the output, ``(k, *value.shape)``.

        **Given derivatives** replace the differentiated runs by plain ones.
        Where they are approximate, the fit converges to the point at which
        they are orthogonal to the residuals. This is the least squares
        solution if the residuals vanish there, and it is close to that
        solution if they are small. The statistics of the fit are then
        approximate too.

        Examples
        --------
        An example is given in the overview of :mod:`fempy.application`.
        """
        return self._fit(output, data, free, sigma, x0, at, params, mode,
                         prior, tie, derivatives, bounds, options)

    def _fit(self, output, data, free, sigma, x0, at, params, mode, prior,
             tie, derivatives, bounds, options, evaluate_at=None):
        """fit (see there); evaluate_at(p) -> (value, {name: d value /
        d name} of the free and tied parameters) at all the parameter
        values p: the evaluations of fit_batch (default: jacobian)."""
        from scipy.linalg import cholesky, solve_triangular
        from scipy.optimize import least_squares

        cls = type(self).__name__
        o = self._output(output)
        free, tie = self._fit_free(free, tie)
        pars = self._bounded(free, bounds, f"{cls}.fit")
        base = self.values(params)
        tied = list(tie)
        start = {n: base[n] for n in free}
        extra = set(x0 or {}) - set(free)
        if extra:
            raise ValueError(f"{cls}.fit: x0 of parameters not free "
                             f"{sorted(extra)}")
        start.update(x0 or {})
        z0 = np.array([float(pars[n].to_unit(start[n])) for n in free])
        out = (z0 < 0) | (z0 > 1)
        if out.any():
            raise ValueError(
                f"{cls}.fit: x0 outside the bounds: " + ", ".join(
                    f"{n} = {start[n]:g} ({pars[n].bounds[0]:g}, "
                    f"{pars[n].bounds[1]:g})"
                    for n, b in zip(free, out) if b))
        data = np.asarray(data, dtype=float)
        sigma = np.broadcast_to(np.asarray(sigma, dtype=float), data.shape)
        use = np.isfinite(data)
        if not use.any():
            raise ValueError(f"{cls}.fit: no finite data")
        if not np.all(sigma[use] > 0):
            raise ValueError(f"{cls}.fit: sigma must be positive")
        if o.per == "step":
            self._steps(at)                     # (checked before a run)
        k = len(free)
        if prior is not None:
            form = (f"{cls}.fit: prior is (mean, cov), {{'mean': ..., "
                    "'cov': ...}} or {'mean': ..., 'L': ...}")
            if isinstance(prior, dict):
                if "mean" not in prior or set(prior) not in (
                        {"mean", "cov"}, {"mean", "L"}):
                    raise ValueError(form)
                mean, pcov, L = prior["mean"], prior.get("cov"), \
                    prior.get("L")
            else:
                try:
                    mean, pcov = prior
                except (TypeError, ValueError):
                    raise ValueError(form) from None
                L = None
            if L is None:
                pcov = np.asarray(pcov, dtype=float)
                if pcov.shape == (k,):
                    pcov = np.diag(pcov)
                if pcov.shape != (k, k):
                    raise ValueError(f"{cls}.fit: prior cov of shape (k,) "
                                     f"or (k, k), k = {k} free parameters, "
                                     f"got {pcov.shape}")
                try:                            # cov = C C^T, L = C^-1
                    C = cholesky(pcov, lower=True)
                except np.linalg.LinAlgError:
                    raise ValueError(f"{cls}.fit: prior cov not symmetric "
                                     "positive definite") from None
                L = solve_triangular(C, np.eye(k), lower=True)
            else:
                L = np.asarray(L, dtype=float)
                if L.ndim != 2 or L.shape[1] != k or not L.size \
                        or not np.isfinite(L).all():
                    raise ValueError(f"{cls}.fit: prior L of shape (r, k), "
                                     f"k = {k} free parameters, finite, got "
                                     f"{L.shape}")
            if not callable(mean):
                mean = np.asarray(mean, dtype=float)
                if mean.shape != (k,):
                    raise ValueError(f"{cls}.fit: prior mean of shape "
                                     f"({k},), got {mean.shape}")

        def point(z):
            p = {**base, **{n: float(pars[n].from_unit(zi))
                            for n, zi in zip(free, z)}}
            return {**p, **{t: p[n] for t, n in tie.items()}}

        def dpdz(z):
            return np.array([float(jax.grad(pars[n].from_unit)(float(zi)))
                             for n, zi in zip(free, z)])

        def model(p):
            """(value by a plain run, derivatives from the model)."""
            if type(self).failed is not Application.failed:
                self._check_run(p, self._last(o, at))
            v = np.asarray(self._traced(p, o, at), dtype=float)
            got = derivatives(p, v)
            missing = sorted(set(free + tied) - set(got))
            if missing:
                raise ValueError(f"{cls}.fit: derivatives(params, value) "
                                 f"without {missing}")
            d = {n: np.asarray(got[n], dtype=float) for n in free + tied}
            bad = [n for n, x in d.items() if x.shape != v.shape]
            if bad:
                raise ValueError(f"{cls}.fit: derivatives of {bad} not of "
                                 f"the value's shape {v.shape}")
            return v, d

        if derivatives is not None and not callable(derivatives):
            raise ValueError(f"{cls}.fit: derivatives(params, value) -> "
                             "{name: d value / d name}, a callable")
        memo, count = {}, [0]

        def prior_terms(z, v, d, dz):
            """The prior's mean m, residuals c = L (z - m) and d c / d z
            (dz: d x / d z of the free parameters)."""
            if not callable(mean):
                return mean, L @ (z - mean), L
            m, dm = mean(v)
            m, dm = np.asarray(m, dtype=float), np.asarray(dm, dtype=float)
            if m.shape != (k,) or dm.shape != (k,) + v.shape:
                raise ValueError(f"{cls}.fit: prior mean(value) -> (m, dm) "
                                 f"of shapes ({k},), {(k,) + v.shape}, got "
                                 f"{m.shape}, {dm.shape}")
            dv = np.stack([np.asarray(d[n]) * s for n, s in zip(free, dz)],
                          axis=-1)              # d value / d z
            dmdz = dm.reshape(k, -1) @ dv.reshape(-1, k)
            return m, L @ (z - m), L @ (np.eye(k) - dmdz)

        def evaluate(z):
            key = np.asarray(z, dtype=float).tobytes()
            if key not in memo:
                if evaluate_at is not None:
                    v, d = evaluate_at(point(z))
                elif derivatives is None:
                    v, d = self.jacobian(output, free + tied, at, point(z),
                                         mode)
                else:
                    v, d = model(point(z))
                for t, n in tie.items():        # x_t = x_n
                    d = {**d, n: d[n] + d[t]}
                if v.shape != data.shape:
                    raise ValueError(f"{cls}.fit: output {output!r} has "
                                     f"shape {v.shape}, the data "
                                     f"{data.shape}")
                r = ((v - data) / sigma)[use]
                J = np.stack([(d[n] / sigma)[use] for n in free], axis=1)
                dz = dpdz(z)
                pr = None if prior is None else \
                    prior_terms(np.asarray(z, dtype=float), v, d, dz)
                count[0] += 1
                if len(memo) >= 4:
                    memo.pop(next(iter(memo)))
                memo[key] = v, r, J, dz, pr
            return memo[key]

        def residuals(z):
            _, r, _, _, pr = evaluate(z)
            return r if pr is None else np.concatenate([r, pr[1]])

        def jacobian(z):
            _, _, J, dz, pr = evaluate(z)
            return J * dz if pr is None else np.vstack([J * dz, pr[2]])

        t0 = time.perf_counter()
        sol = least_squares(residuals, z0, jac=jacobian, bounds=(0.0, 1.0),
                            **options)
        v, r, J, dz, pr = evaluate(sol.x)
        p = point(sol.x)
        res = np.full(data.shape, np.nan)
        res[use] = r
        m = r.size
        x = np.array([p[n] for n in free])
        rel = np.where(x != 0, x, 1.0)
        H = J if pr is None else np.vstack([J, pr[2] / dz])   # (in x)
        with np.errstate(divide="ignore", invalid="ignore"):
            _, sv, Vt = np.linalg.svd(H, full_matrices=False)
            cov = (Vt.T / sv ** 2) @ Vt
            std = np.sqrt(np.diag(cov))
            corr = cov / np.outer(std, std)
        sv_rel = np.linalg.svd(J * rel, compute_uv=False)
        return Fit(
            application=self.name, version=self.version,
            options=dict(self.options), output=output, at=at, free=free,
            tie=tie, params=p, x=dict(zip(free, x)), z=np.asarray(sol.x),
            bounds={n: pars[n].bounds for n in free},
            at_bound=[n for n, a in zip(free, sol.active_mask) if a],
            success=bool(sol.success), message=sol.message,
            evaluations=count[0], cost=float(0.5 * r @ r), m=m, dof=m - k,
            value=v, residuals=res, J=J, cov=cov,
            std=dict(zip(free, std)), corr=corr, sv=sv_rel,
            prior_mean=None if pr is None else pr[0],
            prior_residuals=None if pr is None else pr[1],
            J_prior=None if pr is None else pr[2] / dz,
            cost_prior=0.0 if pr is None else float(0.5 * pr[1] @ pr[1]),
            wall=time.perf_counter() - t0)

    def _fit_free(self, free, tie):
        """(free, tie) of fit checked: free parameters some, distinct and
        known; tie of known parameters, not free, to free ones."""
        cls = type(self).__name__
        free = list(free)
        if not free or len(set(free)) != len(free):
            raise ValueError(f"{cls}.fit: free parameters {free} (some, "
                             "distinct)")
        self.values(dict.fromkeys(free, 0.0))    # (known names)
        tie = dict(tie or {})
        unknown = sorted(set(tie) - {q.name for q in self.parameters})
        if unknown:
            raise ValueError(f"{cls}.fit: tie of unknown parameters "
                             f"{unknown}")
        if set(tie) & set(free):
            raise ValueError(f"{cls}.fit: tied parameters "
                             f"{sorted(set(tie) & set(free))} are free")
        if not set(tie.values()) <= set(free):
            raise ValueError(f"{cls}.fit: tie to parameters not free "
                             f"{sorted(set(tie.values()) - set(free))}")
        return free, tie

    _FIT_OWN = ("data", "sigma", "x0", "params", "prior", "bounds")
    _FIT_NOT_OPTIONS = ("fun", "x0", "jac", "bounds", "args", "kwargs")

    def fit_batch(self, output, problems, free, batch=16, pad=True,
                  gpus=None, **common):
        """
        Fit the parameters to many data sets at once, for a GPU.

        The fits run side by side, and their differentiated runs are computed
        together, as by :meth:`jacobian_batch`. The results are those of
        :meth:`fit`.

        Parameters
        ----------
        output : str
            Name of the output that is compared with the data.
        problems : iterable of dict
            Arguments of each fit that are its own. These are ``data`` and,
            optionally, ``sigma``, ``x0``, ``params``, ``prior`` and ``bounds``
            of :meth:`fit`. They override the common ones.
        free : list of str
            Names of the parameters that are fitted.
        batch : int, default 16
            Largest number of fits that run at the same time. When one ends,
            the next one starts.
        pad : {True, "full", False}, default True
            How a batch is filled up when fewer fits are left, since each new
            size of a batch is compiled. It is one of:

            - True: up to a power of 2.
            - "full": up to the size ``batch``, so that there is one
              compilation.
            - False: not at all.
        gpus : int or list of int, optional
            Worker processes on GPUs. It is either the number of the GPUs,
            with one worker each, or the list of their indices, with a worker
            per entry, such as ``[0, 0, 1, 1]``. The problems are divided among
            the workers in turn. By default, the fits run in this process.
        **common
            Other arguments of :meth:`fit`, common to all the fits. These are
            ``at``, ``mode``, ``tie``, ``sigma``, ``x0``, ``params``,
            ``prior``, ``bounds`` and the options of
            :func:`scipy.optimize.least_squares`. ``derivatives`` is not
            supported.

        Returns
        -------
        list of Fit or Exception
            Fit of each problem, or the exception that it raised, such as the
            ValueError of a run that does not converge. The other fits go on.

        Raises
        ------
        ValueError
            If a common argument is not valid.

        See Also
        --------
        workers : GPU workers that are kept between the calls.

        Notes
        -----
        The workers make the application again from its class and its
        options. Therefore, the class must be defined in a module that they
        can import. The problems and the arguments are sent to the workers,
        so they must be picklable. With ``gpus``, this process computes
        nothing itself. It is then started with ``JAX_PLATFORMS=cpu`` to leave
        the memory of the GPUs to the workers, which share it and the cores
        evenly.

        The points are put into the batches in the order of the problems.
        Therefore, the same call gives the same batches each time.
        """
        # (each fit's least_squares in a thread of its own; an evaluation waits
        # until every running fit asks for one, then all are one
        # _jacobian_batch, from this thread: _fit_batch. With gpus: problem i
        # to worker i mod k, fempy._workers.fit_by_workers)
        problems, free, wrt, args, options = self._fit_batch_args(
            output, problems, free, batch, pad, dict(common))
        spec = (output, free, int(batch), pad, common)
        pool = self.__dict__.get("_fit_pool")
        if pool is not None:
            if gpus is not None:
                raise ValueError(f"{type(self).__name__}.fit_batch: the "
                                 "workers of the open workers block fit "
                                 "(no gpus here)")
            return pool.fit(spec, problems)
        if gpus is not None:
            from fempy._workers import fit_by_workers
            return fit_by_workers(self, spec, problems, gpus)
        return self._fit_batch(output, problems, free, int(batch), pad,
                               args, options, wrt)

    @contextlib.contextmanager
    def workers(self, gpus, cpus=None):
        """
        Keep GPU workers for several calls of :meth:`fit_batch`.

        This is a context manager. The calls inside the block use the same
        processes, which are started at the first call and compile once. They
        are stopped at the end of the block, also after an exception.

        Parameters
        ----------
        gpus : int or list of int
            GPUs of the workers, as for :meth:`fit_batch`.
        cpus : iterable of int, optional
            Cores that the workers share. Default is the cores of this
            process. Each worker gets cores near its GPU.

        Yields
        ------
        object
            Pool of the workers.

        Raises
        ------
        ValueError
            If a block of the same application is open already.

        Examples
        --------
        With four GPUs, in a process started with ``JAX_PLATFORMS=cpu``, the
        workers are used as follows:

        .. code-block:: python

            with app.workers(gpus=4):
                fits = app.fit_batch("flow", problems, ["k0", "k1"])
                more = app.fit_batch("flow", others, ["k0", "k1"])
        """
        if self.__dict__.get("_fit_pool") is not None:
            raise ValueError(f"{type(self).__name__}.workers: a block is "
                             "open already")
        from fempy._workers import FitPool
        pool = self._fit_pool = FitPool(self, gpus, cpus)
        try:
            yield pool
        finally:
            self._fit_pool = None
            pool.close()

    def _fit_batch_args(self, output, problems, free, batch, pad, common):
        """The arguments of fit_batch checked: (problems, free, wrt,
        args, options); 'common' is emptied (into args and options)."""
        cls = type(self).__name__
        if "derivatives" in common:
            raise ValueError(f"{cls}.fit_batch: derivatives not supported")
        if int(batch) < 1:
            raise ValueError(f"{cls}.fit_batch: batch {batch!r}, a number "
                             "of fits at once (>= 1)")
        if pad not in (True, False, "full"):
            raise ValueError(f"{cls}.fit_batch: pad True, 'full' or False, "
                             f"got {pad!r}")
        problems = [dict(q) for q in problems]
        for i, q in enumerate(problems):
            extra = set(q) - set(self._FIT_OWN)
            if extra or "data" not in q:
                raise ValueError(
                    f"{cls}.fit_batch: problem {i} of {sorted(q)}: its own "
                    f"arguments are {list(self._FIT_OWN)}, data needed")
        args = {"sigma": 1.0, "x0": None, "at": None, "params": None,
                "mode": "forward", "prior": None, "tie": None,
                "bounds": None}
        own = {k: common.pop(k) for k in list(common) if k in args}
        args.update(own)
        options = common                    # (least_squares)
        # (the common arguments checked once: their mistakes raise here,
        # not as every problem's error at the end)
        free, tie = self._fit_free(free, args["tie"])
        self._bounded(free, args["bounds"], f"{cls}.fit_batch")
        o = self._output(output)
        if o.per == "step" and not self.stepless:
            self._steps(args["at"])
        if args["mode"] not in ("forward", "reverse"):
            raise ValueError(f"{cls}.fit_batch: mode 'forward' or "
                             f"'reverse', got {args['mode']!r}")
        from scipy.optimize import least_squares
        known = set(inspect.signature(least_squares).parameters) - set(
            self._FIT_NOT_OPTIONS)
        bad = sorted(set(options) - known)
        if bad:
            raise ValueError(f"{cls}.fit_batch: unknown arguments {bad} "
                             "(options of least_squares: "
                             f"{', '.join(sorted(known))})")
        return problems, free, free + list(tie), args, options

    def _fit_batch(self, output, problems, free, batch, pad, args, options,
                   wrt, report=None):
        """The fits of fit_batch (its arguments checked: _fit_batch_args)
        in up to 'batch' threads; report(i, result): called as fit i
        ends (from its thread)."""
        import threading
        cls = type(self).__name__
        results = [None] * len(problems)
        size = min(int(batch), len(problems))
        cond = threading.Condition()
        state = {"next": 0, "running": size, "asked": []}

        def evaluate_at(i, p):              # (in problem i's thread)
            slot = {"i": i, "p": p}
            with cond:
                state["asked"].append(slot)
                cond.notify_all()
                cond.wait_for(lambda: "got" in slot)
            if isinstance(slot["got"], BaseException):
                raise slot["got"]
            return slot["got"]

        def worker():
            while True:
                with cond:
                    i = state["next"]
                    if i >= len(problems):
                        state["running"] -= 1
                        cond.notify_all()
                        return
                    state["next"] += 1
                a = {**args, **problems[i]}
                try:
                    results[i] = self._fit(
                        output, a["data"], free, a["sigma"], a["x0"],
                        a["at"], a["params"], a["mode"], a["prior"],
                        a["tie"], None, a["bounds"], options,
                        evaluate_at=functools.partial(evaluate_at, i))
                except Exception as e:
                    results[i] = e
                if report is not None:
                    report(i, results[i])

        def ready():
            return state["running"] == 0 or (
                state["asked"] and len(state["asked"]) >= state["running"])

        threads = [threading.Thread(target=worker, daemon=True)
                   for _ in range(size)]
        for t in threads:
            t.start()
        while True:
            with cond:
                cond.wait_for(ready)
                if not state["asked"]:
                    break
                slots, state["asked"] = state["asked"], []
            slots.sort(key=lambda q: q["i"])    # (not the threads' order)
            pts = [q["p"] for q in slots]
            checks = [True] * len(pts)
            if pad and len(pts) < size:
                m = size if pad == "full" else \
                    min(size, 1 << (len(pts) - 1).bit_length())
                pts += [pts[0]] * (m - len(pts))
                checks += [False] * (m - len(checks))   # (no check runs)
            try:
                got = self._jacobian_batch(output, wrt, args["at"], pts,
                                           args["mode"], checks)
            except Exception as e:
                got = [e] * len(slots)
            with cond:
                for q, g in zip(slots, got):
                    if isinstance(g, BaseException):
                        q["got"] = g
                    elif g[1] is None:          # (no Jacobian: its status)
                        r = g[2]
                        q["got"] = _NotConverged(
                            f"{cls}.fit_batch: {r.status}: {r.message}") \
                            if r.status == "failed" else RuntimeError(
                                f"{cls}.fit_batch: {r.status}: {r.message}")
                    else:
                        q["got"] = (np.asarray(g[0], dtype=float),
                                    {n: np.asarray(x, dtype=float)
                                     for n, x in g[1].items()})
                cond.notify_all()
        for t in threads:
            t.join()
        return results


class Fit:
    r"""
    Result of a fit of parameters to data.

    Fits are made by :meth:`Application.fit` and
    :meth:`Application.fit_batch`.

    Attributes
    ----------
    x : dict
        Fitted values of the free parameters by name.
    std : dict
        Standard deviations of the fitted values, the square roots of the
        diagonal of ``cov``.
    cov : array
        Covariance of the free parameters, ``(k, k)`` for ``k`` of them (see
        Notes).
    corr : array
        Correlations of the free parameters, ``(k, k)``.
    params : dict
        Values of all the parameters, including the fitted ones.
    free : list of str
        Names of the free parameters, in the order of the arrays here.
    tie : dict
        Tied parameters, ``{name: free name}``.
    at_bound : list of str
        Free parameters that ended at a bound. The covariance is not
        meaningful for them.
    success : bool
        Whether the fit converged.
    message : str
        Reason why the fit ended, from :func:`scipy.optimize.least_squares`.
    value : array
        Output at the fit, with the shape of the data.
    residuals : array
        Weighted residuals, ``(value - data) / sigma``, with the shape of the
        data, and with NaN where the data have it.
    cost : float
        Half the sum of the squares of the residuals.
    m : int
        Number of the data fitted, without those of NaN.
    dof : int
        Degrees of freedom, ``m - k``.
    J : array
        Derivatives of the residuals with respect to the free parameters,
        ``(m, k)``. The column of a parameter includes those of the
        parameters tied to it.
    sv : array
        Singular values of ``J``, with each column multiplied by the value of
        its parameter. They show what the data identify (see Notes).
    z : array
        Unit coordinates of the free parameters (see :class:`Parameter`),
        within ``bounds``.
    bounds : dict
        Bounds of the free parameters in this fit by name.
    evaluations : int
        Number of the points evaluated, each a run with its derivatives.
    wall : float
        Duration in seconds.
    prior_mean : array or None
        Mean of the prior at the fit, in the unit coordinates. This and the
        two attributes below are None without a prior.
    prior_residuals : array or None
        Residuals of the prior, ``L (z - mean)``.
    J_prior : array or None
        Derivatives of the residuals of the prior with respect to the free
        parameters.
    cost_prior : float
        Half the sum of the squares of the residuals of the prior, 0 without
        a prior. The fit minimizes ``cost + cost_prior``.
    output : str
        Name of the fitted output.
    at : int, array_like or None
        Steps fitted, as given.
    application, version : str
        Name and version of the application.
    options : dict
        Options of the application.

    Notes
    -----
    The covariance is that of the linearized problem,
    :math:`(\mathbf{J}^T \mathbf{J})^{-1}`. It is the covariance of the
    parameters if ``sigma`` is the standard deviation of the noise in the
    data. If ``sigma`` is not known, that is, if only weights were given,
    the covariance is ``fit.cov * fit.chi2_dof``. With a prior, it is the
    covariance of the posterior, :math:`(\mathbf{J}^T \mathbf{J} +
    \mathbf{J}_p^T \mathbf{J}_p)^{-1}`.

    A small singular value in ``sv`` belongs to a combination of relative
    changes of the parameters that the data hardly see. With a value of 1,
    a change by 100 % moves the output by about one standard deviation of
    the data.
    """

    def __init__(self, **kw):
        self.__dict__.update(kw)

    @property
    def chi2_dof(self):
        """
        Sum of the squares of the residuals per degree of freedom.

        It is about 1 when the model fits the data within ``sigma``. It is
        larger when the model does not fit, or when ``sigma`` is too small. It
        is NaN when there are no more data than free parameters.
        """
        return 2 * self.cost / self.dof if self.dof > 0 else np.nan

    def __repr__(self):
        x = ", ".join(f"{n}={v:.6g}" for n, v in self.x.items())
        return (f"Fit({self.application!r}, {x}, cost={self.cost:.4g}, "
                f"success={self.success})")

    def summary(self):
        """
        Return the fit as text.

        Returns
        -------
        str
            Table of the parameters with their standard deviations, absolute
            and relative, and the tied parameters. A line with the cost and the
            number of the evaluations follows.
        """
        lines = [f"{'parameter':14s} {'value':>12s} {'std':>11s} "
                 f"{'std %':>8s}"]
        for n, v in self.x.items():
            s = self.std[n]
            rel = 100 * s / abs(v) if v else np.nan
            flag = "  (at a bound)" if n in self.at_bound else ""
            lines.append(f"{n:14s} {v:12.6g} {s:11.3g} {rel:8.3g}{flag}")
        for t, n in getattr(self, "tie", {}).items():
            lines.append(f"{t:14s} {self.params[t]:12.6g}  (= {n})")
        prior = (f" + prior {self.cost_prior:.6g}"
                 if self.prior_mean is not None else "")
        lines.append(f"cost {self.cost:.6g}{prior}, chi2/dof "
                     f"{self.chi2_dof:.4g}, {self.m} data, "
                     f"{self.evaluations} evaluations, {self.wall:.1f} s, "
                     f"{self.message}")
        return "\n".join(lines)


_PULLS = 1024           # cotangents x members in one batched pullback


def _pullbacks(vjp, cts, count):
    """The pullbacks of the cotangents cts (stacked; of 'count' points
    each), batched (jax.vmap of vjp: one backward pass, its solves of
    all at once) in chunks of at most _PULLS // count (memory: the
    transposed setup of each); the first output's, stacked."""
    size = max(1, _PULLS // max(count, 1))
    parts = [jax.vmap(vjp)(cts[i:i + size])[0]
             for i in range(0, len(cts), size)]
    return jax.tree_util.tree_map(lambda *xs: jnp.concatenate(xs), *parts)


def _padded(values, n):
    """The values of the steps done as one array over n steps, NaN after
    them."""
    if not values:
        return np.full(n, np.nan)
    a = np.stack(values)
    out = np.full((n,) + a.shape[1:], np.nan)
    out[:len(a)] = a
    return out


# ### Studies: sets of runs, a store
def _check_batch(batch, where):
    """A batch size (None, or B >= 1 points) checked."""
    if batch is not None and (int(batch) < 1 or batch != int(batch)):
        raise ValueError(f"{where}: batch {batch!r}, a number of points "
                         ">= 1")


def _provenance():
    """fempy's version and git commit (with '+dirty'), jax's version, the
    host: once per process."""
    global _PROVENANCE
    if _PROVENANCE is None:
        import os
        import platform
        import subprocess
        from importlib.metadata import PackageNotFoundError, version
        try:
            fv = version("fempy")
        except PackageNotFoundError:
            fv = None
        here = os.path.dirname(os.path.abspath(__file__))
        try:
            commit = subprocess.run(
                ["git", "-C", here, "rev-parse", "HEAD"], capture_output=True,
                text=True, timeout=10).stdout.strip() or None
            if commit and subprocess.run(
                    ["git", "-C", here, "status", "--porcelain", "--", "."],
                    capture_output=True, text=True, timeout=10).stdout:
                commit += "+dirty"
        except (OSError, subprocess.SubprocessError):
            commit = None
        _PROVENANCE = {"fempy": fv, "commit": commit, "jax": jax.__version__,
                       "host": platform.node()}
    return _PROVENANCE


_PROVENANCE = None


def _distinct(names, where):
    """The names of free parameters as a list, each once."""
    names = list(names)
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: free parameters {names} (distinct)")
    return names


def _option_id(v):
    """What identifies an option that JSON does not take (json's default):
    an array by its type, shape and a hash of its bytes (its repr shows
    8 digits, of a large one a few entries), a function of a module by
    its name, else the repr; an error for one that shows an address:
    another in each process, and of another object later."""
    import hashlib
    if isinstance(v, (np.ndarray, jax.Array)) and \
            np.asarray(v).dtype != object:
        a = np.ascontiguousarray(v)
        return {"array": [a.dtype.str, list(np.shape(v)),
                          hashlib.sha1(a.tobytes()).hexdigest()]}
    if callable(v) and not isinstance(v, type):
        path = getattr(v, "__module__", None), getattr(
            v, "__qualname__", None)
        got = sys.modules.get(path[0])
        for part in (path[1] or "").split("."):
            got = getattr(got, part, None)
        if got is v:
            return ".".join(path)
    text = repr(v)
    if " at 0x" in text:
        raise ValueError(
            f"Study: the option {text} of the application does not identify "
            "its runs in another process: use numbers, strings, arrays, "
            "functions of a module, or lists and dicts of them")
    return text


def _jsonable(v):
    import json
    return json.loads(json.dumps(v, default=repr))


class Study:
    """
    Runs of an application at many points, stored in a directory.

    Some parameters of the application are free, and the others are fixed. A
    study holds a list of points, that is, of values of the free parameters.
    It runs the application at each point and stores each result as soon as
    it is there. It gives all the results as arrays, such as for a
    sensitivity analysis or a surrogate model.

    A study made again with the same arguments finds the runs stored in its
    directory. Thus, a script that was stopped goes on when it is started
    again. More points are added to a study by a larger sample.

    Parameters
    ----------
    app : Application
        Application that is run.
    path : str or path-like
        Directory of the study, made if it does not exist. It holds one
        study.
    free : list of str
        Names of the free parameters. They need finite bounds, declared by
        the application or given in ``bounds``.
    fixed : dict, optional
        Values of other parameters by name. The rest have their defaults.
    cache : bool or str, default True
        Persistent compilation cache of JAX for the runs, in this process and
        in the workers. With it, a later study or worker skips most of the
        compilation. It is one of:

        - True: the cache of :func:`fempy.compilation_cache`, unless JAX has
          one already or the environment variable ``FEMPY_NO_CACHE`` is set.
        - A path: another directory.
        - False: JAX is left as it is.
    bounds : dict, optional
        Bounds of free parameters by name, ``{name: (lo, hi)}``, in place of
        those that the application declares, also wider. The points are
        sampled within them.

    Attributes
    ----------
    app : Application
        Application that is run.
    path : str
        Directory of the study.
    free : list of str
        Names of the free parameters, in the order of the columns of the
        arrays.
    fixed : dict
        Values of the fixed parameters given.
    bounds : dict
        Bounds of the free parameters by name, given or declared.
    points : list of dict
        Points added so far, as values of the free parameters by name.

    Raises
    ------
    ValueError
        If a name is unknown or repeated, if a parameter is both free and
        fixed or has no bounds, if the application has no name or an option
        that does not identify it (see :meth:`Application.setup`), or if the
        directory holds another study.

    See Also
    --------
    Application.fit : The parameters from data.

    Notes
    -----
    A run is identified by the name, the version and the options of the
    application, and by the values of all the parameters (:meth:`key`). It
    is not identified by the bounds. Thus, studies with different bounds may
    share a directory. The files in it are:

    - ``study.json``: the application and the free and fixed parameters.
    - ``points.jsonl``: the points of the samples.
    - ``index.jsonl``: a line for each run, with its key, status,
      parameters, outputs per run, duration and message, its date and host,
      and the versions of fempy (with the git commit) and JAX.
    - ``runs/<key>.npz``: the outputs of a run.
    - ``jacobians.jsonl`` and ``jac/``: the same for the derivatives
      (:meth:`jacobians`).

    Examples
    --------
    The extension of an elastic bar, ``q L / E``, is studied over its two
    parameters:

    >>> import numpy as np
    >>> from fempy import Dirichlet, Load, Mechanics, shapes
    >>> from fempy import materials as M
    >>> from fempy.application import Application, Output, Parameter, Study
    >>> class Bar(Application):
    ...     name = "bar"
    ...     parameters = [Parameter("E", 200e3, (180e3, 220e3), "MPa"),
    ...                   Parameter("q", 100.0, (50.0, 150.0), "MPa")]
    ...     outputs = [Output("extension", unit="mm")]
    ...
    ...     def setup(self):
    ...         self.domain = shapes.rectangle(1000.0, 100.0, nx=4, ny=1)
    ...
    ...     def build(self, p):
    ...         return Mechanics(
    ...             self.domain, M.Elastic(M.isotropic(p["E"], 0.3)),
    ...             plane="stress", loads=[Load("right", [p["q"], 0.0])],
    ...             constraints=[Dirichlet("left", comps=0),
    ...                          Dirichlet("bottom", comps=1)])
    ...
    ...     def final(self, model, result):
    ...         return {"extension": model.solve()["right"][:, 0].mean()}
    >>> st = Study(Bar(), "studies/bar", free=["E", "q"])
    >>> points = st.sample(8)
    >>> [r.status for r in st.run()] == ["ok"] * 8
    True
    >>> X, Y = st.arrays("extension")
    >>> bool(np.allclose(Y, 1000.0 * X[:, 1] / X[:, 0]))
    True

    The study is made again, such as after a stop, with more points. Only
    the new points are run:

    >>> st = Study(Bar(), "studies/bar", free=["E", "q"])
    >>> points = st.sample(16)
    >>> len(st.pending())
    8
    >>> results = st.run()

    The derivatives are computed at the same points. The derivative with
    respect to ``q`` is ``extension / q``:

    >>> entries = st.jacobians("extension")
    >>> X, Y, J = st.jacobian_arrays("extension")
    >>> J.shape, bool(np.allclose(J[:, 1], Y / X[:, 1]))
    ((16, 2), True)

    Sobol' indices are computed by SciPy, which calls the study for the
    points it needs. Most of the variance is that of the load:

    >>> from scipy.stats import sobol_indices, uniform
    >>> indices = sobol_indices(
    ...     func=lambda z: st.evaluate(z.T, "extension"), n=64,
    ...     dists=[uniform(), uniform()], rng=0)
    >>> int(np.argmax(indices.first_order))
    1
    """

    def __init__(self, app, path, free, fixed=None, cache=True,
                 bounds=None):
        import json
        import os
        if not isinstance(app.name, str) or not app.name:
            raise ValueError(f"Study: {type(app).__name__} has no name (its "
                             "attribute 'name'), which identifies the stored "
                             "runs")
        free = _distinct(free, "Study")
        fixed = dict(fixed or {})
        app.values({**dict.fromkeys(free, 0.0), **fixed})   # (known)
        both = set(free) & set(fixed)
        if both:
            raise ValueError(f"Study: parameters both free and fixed: "
                             f"{sorted(both)}")
        # (the parameters, the free ones with the bounds of this study)
        self._pars = app._bounded(free, bounds, "Study")
        for n in free:
            self._pars[n]._bounds()
        self.bounds = {n: self._pars[n].bounds for n in free}
        self.app, self.path, self.free = app, os.fspath(path), free
        self.fixed = {n: float(v) for n, v in fixed.items()}
        self.points = []
        self.cache = cache
        self._pool = None               # (Study.workers: open)
        self._options = json.loads(json.dumps(app.options,
                                              default=_option_id))
        meta = _jsonable({"application": app.name, "version": app.version,
                          "options": self._options, "free": free,
                          "fixed": self.fixed})
        os.makedirs(os.path.join(self.path, "runs"), exist_ok=True)
        fn = os.path.join(self.path, "study.json")
        if os.path.exists(fn):
            with open(fn, encoding="utf-8") as f:
                old = json.load(f)
            if old != meta:
                raise ValueError(
                    f"Study: {self.path} holds another study ({old}); use "
                    "another directory")
        else:
            with open(fn, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=1)

    def __repr__(self):
        return (f"Study({self.app!r}, {self.path!r}, free={self.free}, "
                f"{len(self.points)} points, {len(self.index())} stored)")

    # ### Points
    def _unit_to_point(self, z):
        return {n: float(self._pars[n].from_unit(float(zi)))
                for n, zi in zip(self.free, z)}

    def sample(self, n, plan="sobol", seed=0):
        """
        Add the points of a sampling plan.

        The points fill the bounds of the free parameters, in the logarithm
        for those of a log scale.

        Parameters
        ----------
        n : int
            Number of the points. For a grid, it is the number of the values
            of each parameter.
        plan : {"sobol", "lhs", "grid"}, default "sobol"
            Sampling plan. It is one of:

            - "sobol": a scrambled Sobol' sequence, which fills the space
              evenly, best with a power of two points. A larger ``n`` extends
              the same points.
            - "lhs": a Latin hypercube, with the points of each parameter
              spread evenly over its range.
            - "grid": all the combinations of equally spaced values, including
              the bounds. These are ``n**k`` points for ``k`` free parameters.
        seed : int, default 0
            Seed of the random numbers. The same plan, seed and ``n`` give the
            same points.

        Returns
        -------
        list of dict
            Points, which are also added to ``points``.

        Raises
        ------
        ValueError
            If the plan is not one of these.

        Notes
        -----
        The points are kept in the directory. Therefore, a study that is
        continued on another machine has the same points to the last bit, and
        finds its runs. If the bounds of a parameter are changed, the points
        are those of the new bounds.
        """
        from scipy.stats import qmc
        d = len(self.free)
        if plan == "sobol":
            Z = qmc.Sobol(d, scramble=True, seed=seed).random(n)
        elif plan == "lhs":
            Z = qmc.LatinHypercube(d, seed=seed).random(n)
        elif plan == "grid":
            g = np.linspace(0.0, 1.0, n)
            Z = np.stack(np.meshgrid(*[g] * d, indexing="ij"),
                         -1).reshape(-1, d)
        else:
            raise ValueError(f"Study.sample: plan 'sobol', 'lhs' or 'grid', "
                             f"got {plan!r}")
        name = {"plan": plan, "seed": int(seed)}
        if plan != "sobol":                 # (the whole design depends on n)
            name["n"] = int(n)
        return self.add(self._plan_points(name, Z))

    _MATCH_RTOL = 1e-12     # (a stored point of a plan's computed one)

    def _plan_points(self, name, Z):
        """
        The points of a plan (name: plan, seed, and n where the design
        depends on it) at its unit coordinates Z, as stored in
        points.jsonl: a plan's point keeps the values of its first sample,
        so its key (a hash of the values) on any platform; the values from
        the unit coordinates are computed by JAX (from_unit), whose CPU and
        GPU differ in the last bits. A stored point counts if it has the
        computed values within _MATCH_RTOL: not one of other bounds or
        another scale of the parameters. A point of the plan not in the
        file yet: the values of a stored run or Jacobian equal to its
        computed ones within _MATCH_RTOL (a study run before the file
        existed, on another platform), else the computed ones; then added
        to the file (a directory that cannot be written: not stored). The
        first such entry of a position counts (two processes sampling at
        once).
        """
        import json
        import os
        fn = os.path.join(self.path, "points.jsonl")
        pars = self._pars
        P = np.stack([np.asarray(pars[n].from_unit(z), dtype=float)
                      for n, z in zip(self.free, np.asarray(Z).T)], axis=-1)
        known = self._plan_read(fn, name, P)
        new = [i for i in range(len(Z)) if i not in known]
        if not new:
            return [dict(known[i]) for i in range(len(Z))]
        got = {i: self._unit_to_point(Z[i]) for i in new}
        Q = self._stored_values()
        if len(Q):
            for i, j in zip(new, self._matching(P[new], Q)):
                if j >= 0:
                    got[i] = dict(zip(self.free, map(float, Q[j])))
        try:
            with open(fn, "a", encoding="utf-8") as f:
                f.write("".join(json.dumps({**name, "i": i,
                                            "values": got[i]}) + "\n"
                                for i in new))
        except OSError:
            pass
        known = {**got, **self._plan_read(fn, name, P)}
        return [dict(known[i]) for i in range(len(Z))]

    def _plan_read(self, fn, name, P):
        """Position -> values of the plan 'name' in the points file, of
        those equal to the computed ones P within _MATCH_RTOL (the first
        such entry of a position; damaged lines skipped)."""
        import json
        import os
        out = {}
        if not os.path.exists(fn):
            return out
        tol = self._match_tol(P)
        with open(fn, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                    i, v = e.pop("i"), e.pop("values")
                except (ValueError, KeyError, AttributeError):
                    continue
                if e != name or i in out or not 0 <= i < len(P) or \
                        set(v) != set(self.free):
                    continue
                q = [float(v[n]) for n in self.free]
                if np.all(np.abs(P[i] - q) <= tol[i]):
                    out[i] = dict(zip(self.free, q))
        return out

    def _match_tol(self, Q):
        """The tolerances of _MATCH_RTOL for the values Q (m, d):
        relative; a linear scale: also of its largest bound."""
        pars = self._pars
        s = np.array([0.0 if pars[n].scale == "log" else
                      max(map(abs, pars[n].bounds)) for n in self.free])
        return self._MATCH_RTOL * (np.abs(Q) + s)

    def _stored_values(self):
        """The free parameters' values of the stored runs and Jacobians
        (index.jsonl, then jacobians.jsonl, in the order written), (m, d)."""
        import json
        import os
        out = []
        for name in ("index.jsonl", "jacobians.jsonl"):
            fn = os.path.join(self.path, name)
            if not os.path.exists(fn):
                continue
            with open(fn, encoding="utf-8") as f:
                for line in f:
                    try:
                        p = json.loads(line)["params"]
                        out.append([float(p[n]) for n in self.free])
                    except (ValueError, KeyError, TypeError):
                        continue
        return np.array(out, dtype=float).reshape(-1, len(self.free))

    def _matching(self, P, Q):
        """For each row of P the index of the last row of Q equal to it
        within _MATCH_RTOL in every value (_match_tol), -1: none."""
        tol = self._match_tol(Q)

        def key(v):
            return tuple(float(f"{x:.10e}") for x in v)
        last = {key(q): j for j, q in enumerate(Q)}
        out = []
        for p in np.asarray(P, dtype=float):
            j = last.get(key(p), -1)
            if j < 0 or not np.all(np.abs(Q[j] - p) <= tol[j]):
                hit = np.flatnonzero(np.all(np.abs(Q - p) <= tol, 1))
                j = int(hit[-1]) if len(hit) else -1
            out.append(j)
        return out

    def add(self, points):
        """
        Add points given by their values.

        Parameters
        ----------
        points : iterable of dict
            Values of all the free parameters by name, for each point. They
            are not checked against the bounds.

        Returns
        -------
        list of dict
            Points, with the values as floats.

        Raises
        ------
        ValueError
            If a point does not have the free parameters.
        """
        pts = self._checked(points, "Study.add")
        self.points += pts
        return pts

    def _checked(self, points, where):
        """Points as dicts of the free parameters' values (floats)."""
        pts = []
        for p in points:
            p = {n: float(v) for n, v in dict(p).items()}
            if set(p) != set(self.free):
                raise ValueError(f"{where}: a point of {sorted(p)}, the "
                                 f"free parameters are {sorted(self.free)}")
            pts.append(p)
        return pts

    def params(self, point):
        """
        Return the values of all the parameters at a point.

        Parameters
        ----------
        point : dict
            Values of the free parameters by name.

        Returns
        -------
        dict
            Values by name, including the fixed ones and the defaults.
        """
        return self.app.values({**self.fixed, **point})

    def key(self, point):
        """
        Return the key of the run at a point, its name in the directory.

        Parameters
        ----------
        point : dict
            Values of the free parameters by name.

        Returns
        -------
        str
            Hash of the application (its name, version and options) and of the
            values of all the parameters.
        """
        import hashlib
        import json
        s = json.dumps({"application": self.app.name,
                        "version": self.app.version,
                        "options": self._options,
                        "params": self.params(point)}, sort_keys=True)
        return hashlib.sha1(s.encode()).hexdigest()[:16]

    # ### Runs
    def index(self):
        """
        Return the stored runs.

        Returns
        -------
        dict
            Entry of the run for each key (:meth:`key`). The entry is a dict
            with ``status``, ``params``, ``outputs`` (those per run),
            ``t_end``, ``wall``, ``message`` and where the run was made. If a
            run was repeated, the entry is the last one.

        See Also
        --------
        table : The same as a table.
        load : The whole result of a run.
        """
        import json
        import os
        out = {}
        fn = os.path.join(self.path, "index.jsonl")
        if not os.path.exists(fn):
            return out
        with open(fn, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                except ValueError:
                    continue
                if os.path.exists(self._npz(e["key"])):
                    out[e["key"]] = e
        return out

    def _npz(self, key):
        import os
        return os.path.join(self.path, "runs", f"{key}.npz")

    def pending(self, retry_errors=False):
        """
        Return the points that have no stored run.

        Parameters
        ----------
        retry_errors : bool, default False
            Whether the points whose run ended in an error count as well.

        Returns
        -------
        list of dict
            Points, each once.
        """
        return self._pending(self.index(), retry_errors)

    def _pending(self, idx, retry_errors, points=None):
        """The points (default: the study's) without an entry in idx (key
        -> entry; with retry_errors: also those of an 'error' entry)."""
        seen, out = set(), []
        for p in self.points if points is None else points:
            k = self.key(p)
            e = idx.get(k)
            if k in seen or e is not None and not (
                    retry_errors and e["status"] == "error"):
                continue
            seen.add(k)
            out.append(p)
        return out

    def _use_cache(self):
        """Enable the compilation cache of the runs (see 'cache')."""
        import os
        import jax
        from fempy._jax import compilation_cache
        if self.cache is True:
            if not (jax.config.jax_compilation_cache_dir or
                    os.environ.get("FEMPY_NO_CACHE")):
                compilation_cache()
        elif self.cache:
            compilation_cache(self.cache)

    def run(self, retry_errors=False, verbose=False, workers=1,
            threads=None, cpus=None, timeout=None, batch=None, gpus=None):
        """
        Run the points that have no stored run.

        Each result is stored as soon as its run ends. Therefore, a study
        that is stopped loses only the runs in progress.

        Parameters
        ----------
        retry_errors : bool, default False
            Whether the points whose run ended in an error are run again.
        verbose : bool, default False
            Whether a line is printed after each run.
        workers : int or None, default 1
            Number of processes. With 1, the runs are made in this process.
            None stands for as many as there are cores.
        threads, cpus, timeout, gpus
            As for :meth:`workers`, for the workers of this run.
        batch : int, optional
            Number of points run at once (:meth:`Application.run_batch`), for
            a GPU. With workers, each takes a batch at a time, and the timeout
            is that of a batch. By default, the points are run one by one.

        Returns
        -------
        list of Result
            Results of the runs made now, in the order of the points.

        Raises
        ------
        ValueError
            If an argument is not valid, such as workers given inside a block
            of :meth:`workers`.

        See Also
        --------
        workers : Workers that are kept between the runs.
        arrays : The results as arrays.

        Notes
        -----
        Inside a block of :meth:`workers`, its workers are used, and only
        ``timeout`` and ``batch`` may be given here.
        """
        _check_batch(batch, "Study.run")
        todo = self.pending(retry_errors)
        done = self._by_workers("run", todo, None, verbose, workers,
                                threads, cpus, timeout, batch, gpus)
        if done is not None:
            return done
        self._use_cache()
        size = 1 if batch is None else int(batch)
        results = []
        for i in range(0, len(todo), size):
            chunk = todo[i:i + size]
            got = self._run_task([(self.key(p), self.params(p))
                                  for p in chunk])
            for j, (p, (entry, r)) in enumerate(zip(chunk, got)):
                self._append(entry)
                results.append(r)
                if verbose:
                    print(f"Study: {i + j + 1}/{len(todo)} {r.status} "
                          f"({r.wall:.1f} s) {p}")
        return results

    def _run_task(self, items):
        """The runs of 'items' ((key, params) of each point; several:
        together, Application.run_batch), their outputs files written:
        per item (its index entry, its Result)."""
        ps = [prm for _, prm in items]
        got = self.app.run_batch(ps) if len(ps) > 1 else [self.app.run(
            ps[0])]
        return [(self._save(k, r), r) for (k, _), r in zip(items, got)]

    def _by_workers(self, where, todo, job, verbose, workers, threads,
                    cpus, timeout, batch=None, gpus=None):
        """The points 'todo' done by workers (job None: runs, else a
        Jacobian, see _jac_save; batch=B: B points a task): those of an
        open Study.workers block (timeout: for this call, None: the
        block's), or workers=n > 1 (None: as many as the cores allow) or
        gpus (a worker per GPU, workers=n > 1: n) for this call only;
        None: in this process (workers=1, no gpus, no block)."""
        if self._pool is not None:
            if (workers, threads, cpus, gpus) != (1, None, None, None):
                raise ValueError(f"Study.{where}: the workers of the open "
                                 "Study.workers block run it (no workers, "
                                 "threads, cpus, gpus here)")
            return self._pool.run(todo, verbose, job, timeout, batch)
        if workers is None or workers > 1 or gpus is not None:
            if not todo:
                return []
            n = None if gpus is not None and workers == 1 else workers
            with self.workers(n, threads, cpus, timeout, gpus) as pool:
                return pool.run(todo, verbose, job, batch=batch)
        return None

    def jacobians(self, output, wrt=None, at=-1, mode="forward",
                  points=None, retry_errors=False, verbose=False, workers=1,
                  threads=None, cpus=None, timeout=None, batch=None,
                  gpus=None):
        """
        Compute and store the derivatives of an output at the points.

        Only the points without stored derivatives of the same output,
        parameters and steps are computed. The derivatives of several outputs
        are kept side by side.

        Parameters
        ----------
        output : str
            Name of the output.
        wrt : list of str, optional
            Names of the parameters. Default is the free ones.
        at : int, array_like or None, default -1
            Steps of an output per step, as for :meth:`Application.jacobian`.
        mode : {"forward", "reverse"}, default "forward"
            Mode of the differentiation, as for :meth:`Application.jacobian`.
        points : iterable of dict, optional
            Points to be computed, of those in the study, such as
            ``st.points[:1024]``. Default is all of them.
        retry_errors : bool, default False
            Whether the points whose derivatives ended in an error are
            computed again.
        verbose : bool, default False
            Whether a line is printed after each point.
        workers, threads, cpus, timeout, gpus
            As for :meth:`run`. A point takes several times longer than its
            run.
        batch : int, optional
            Number of points computed at once
            (:meth:`Application.jacobian_batch`), for a GPU. The runs of these
            points are then stored too, if they were whole and not stored yet.

        Returns
        -------
        list of dict
            Entries of the points computed now, in their order, with
            ``status``, ``message``, ``params`` and ``wall``. The status is
            "failed" where the run does not converge or meets the failure
            criterion up to the last step needed. It is "error" after another
            exception.

        Raises
        ------
        ValueError
            If a name is unknown, if the output is not smooth, if a point is
            not in the study, or if another argument is not valid.

        See Also
        --------
        jacobian_arrays : The derivatives as arrays.
        """
        if mode not in ("forward", "reverse"):
            raise ValueError(f"Study.jacobians: mode 'forward' or "
                             f"'reverse', got {mode!r}")
        _check_batch(batch, "Study.jacobians")
        if points is not None:
            points = self._checked(points, "Study.jacobians")
            have = {self.key(p) for p in self.points}
            out = [p for p in points if self.key(p) not in have]
            if out:
                raise ValueError(f"Study.jacobians: points not in the "
                                 f"study ({len(out)}, e.g. {out[0]}): add "
                                 "them first (Study.add)")
        spec, sk = self._jac_spec(output, wrt, at)
        todo = self._pending(self._jac_index(sk), retry_errors, points)
        job = (spec, sk, mode)
        done = self._by_workers("jacobians", todo, job, verbose, workers,
                                threads, cpus, timeout, batch, gpus)
        if done is not None:
            return done
        self._use_cache()
        if batch is not None and batch > 1:
            return self._jac_batches(todo, job, int(batch), verbose)
        entries = []
        for i, p in enumerate(todo):
            e = self._jac_save(self.key(p), self.params(p), job)
            self._append(e, "jacobians.jsonl")
            entries.append(e)
            if verbose:
                print(f"Study: jacobian {i + 1}/{len(todo)} {e['status']} "
                      f"({e['wall']:.1f} s) {p}")
        return entries

    def _jac_batches(self, todo, job, size, verbose):
        """The Jacobians of the points 'todo', 'size' at a time
        (_jac_task), each stored as its batch finishes, a whole run of
        the same pass too where the point has no stored run: their
        entries."""
        entries = []
        for i in range(0, len(todo), size):
            chunk = todo[i:i + size]
            got = self._jac_task([(self.key(p), self.params(p))
                                  for p in chunk], job, True)
            for j, (p, (e, run)) in enumerate(zip(chunk, got)):
                self._append(e, "jacobians.jsonl")
                entries.append(e)
                if run is not None:
                    self._append(run)
                if verbose:
                    print(f"Study: jacobian {i + j + 1}/{len(todo)} "
                          f"{e['status']} ({e['wall']:.1f} s) {p}")
        return entries

    def _jac_task(self, items, job, batched):
        """
        The Jacobians of 'items' ((key, params) of each point; job: spec,
        its key, mode): one at a time (_jac_save), or batched: together
        (Application._jacobian_batch), the whole run of the same pass
        stored too where the point has no stored run; their files
        written: per item (its entry, the index entry of its run so
        stored, else None).
        """
        if not batched:
            return [(self._jac_save(key, prm, job), None)
                    for key, prm in items]
        spec, sk, mode = job
        got, checks, sel = [None] * len(items), [], []
        for k, (key, _) in enumerate(items):
            try:
                checks.append(self._jac_check(key, spec))
                sel.append(k)
            except _NotConverged as e:
                got[k] = ("failed", str(e), None, None, None, 0.0)
        t0 = time.perf_counter()
        try:
            done = self.app._jacobian_batch(
                spec["output"], spec["wrt"], spec["at"],
                [items[k][1] for k in sel], mode, checks)
        except Exception:
            tb = traceback.format_exc()
            done = [(None, None, Result(status="error", message=tb))
                    for _ in sel]
        wall = (time.perf_counter() - t0) / max(len(sel), 1)
        for k, (value, d, r) in zip(sel, done):
            got[k] = ("ok", "", value, d, r, wall) if value is not None \
                else (r.status, r.message, None, None, None, wall)
        out = []
        for (key, prm), g in zip(items, got):
            status, message, value, d, r, wall = g
            e = self._jac_write(key, prm, job, status, message, value, d,
                                wall)
            run = self._save(key, r) if r is not None and \
                self._run_entry(key) is None else None
            out.append((e, run))
        return out

    def _jac_spec(self, output, wrt, at):
        """(spec, its key) of the Jacobians of an output: spec = output,
        wrt (the names sorted; default: the free parameters), at (the
        step: an int from the start, the steps: a list, None: all; an
        output per run: None)."""
        import hashlib
        import json
        o = self.app._output(output)
        wrt = list(self.free if wrt is None else wrt)
        if not wrt or len(set(wrt)) != len(wrt):
            raise ValueError(f"Study.jacobians: wrt {wrt} (distinct "
                             "parameters, at least one)")
        self.app.values(dict.fromkeys(wrt, 0.0))     # (known names)
        if o.per == "run":
            at = None
        elif at is not None:
            idx, last = self.app._steps(at)
            at = last - 1 if np.ndim(at) == 0 else [int(k) for k in idx]
        spec = {"output": output, "wrt": sorted(wrt), "at": at}
        s = json.dumps(spec, sort_keys=True)
        return spec, hashlib.sha1(s.encode()).hexdigest()[:8]

    def _jac_npz(self, key, sk):
        import os
        return os.path.join(self.path, "jac", f"{key}.{sk}.npz")

    def _jac_index(self, sk):
        """The stored Jacobians of the spec key sk: key -> the entry (the
        last of a key; an 'ok' one without its file: none; damaged lines
        skipped)."""
        import json
        import os
        out = {}
        fn = os.path.join(self.path, "jacobians.jsonl")
        if not os.path.exists(fn):
            return out
        with open(fn, encoding="utf-8") as f:
            for line in f:
                try:
                    e = json.loads(line)
                    k, s, st = e["key"], e["spec_key"], e["status"]
                except (ValueError, KeyError, TypeError):
                    continue
                if s != sk:
                    continue
                if st != "ok" or os.path.exists(self._jac_npz(k, sk)):
                    out[k] = e
                else:                   # (its file lost: computed again)
                    out.pop(k, None)
        return out

    def _jac_save(self, key, params, job):
        """The Jacobian of a point (params: all the values; job: spec,
        its key, mode) computed, its file written (atomic): its entry."""
        spec, sk, mode = job
        status, message, value, d = "ok", "", None, None
        t0 = time.perf_counter()
        try:
            check = self._jac_check(key, spec)
            value, d = self.app._jacobian(spec["output"], spec["wrt"],
                                          spec["at"], params, mode, check)
        except _NotConverged as e:
            status, message = "failed", str(e)
        except Exception:
            status, message = "error", traceback.format_exc()
        wall = time.perf_counter() - t0
        return self._jac_write(key, params, job, status, message, value, d,
                               wall)

    def _jac_write(self, key, params, job, status, message, value, d,
                   wall):
        """A point's Jacobian (value, d: an 'ok' one) written (its file,
        atomic): its entry."""
        import os
        spec, sk, mode = job
        if status == "ok":
            fn = self._jac_npz(key, sk)
            os.makedirs(os.path.dirname(fn), exist_ok=True)
            tmp = fn[:-4] + f".{os.getpid()}.tmp.npz"
            np.savez(tmp, value=value, **{f"d_{n}": v for n, v in
                                          d.items()})
            os.replace(tmp, fn)
        return self._jac_entry(key, params, job, status, wall, message)

    def _run_entry(self, key):
        """The index entry of a point's stored run (None: none; see
        index)."""
        import json
        import os
        fn = os.path.join(self.path, "index.jsonl")
        if not os.path.exists(fn) or not os.path.exists(self._npz(key)):
            return None
        e, tag = None, f'"key": "{key}"'
        with open(fn, encoding="utf-8") as f:
            for line in f:
                if tag not in line:
                    continue
                try:
                    got = json.loads(line)
                except ValueError:
                    continue
                if got.get("key") == key:
                    e = got
        return e

    def _jac_check(self, key, spec):
        """From the point's stored run: whether its Jacobian needs the
        check run of the failure criterion (Application._jacobian): not
        if the run passed the steps needed (no stored run or an 'error':
        it does); the run failed at one of them: _NotConverged."""
        e = self._run_entry(key)
        if e is None or e["status"] == "error":
            return True
        if e["status"] == "failed" and self.app.stepless:
            why = (e["message"].splitlines() or [""])[0]
            raise _NotConverged(f"{type(self.app).__name__}: the stored "
                                f"run failed ({why}): no derivative")
        if e["status"] == "failed":
            app = self.app
            times = np.asarray(app.times, dtype=float)
            k = 0 if e["t_end"] is None else \
                int(np.searchsorted(times, e["t_end"], side="right"))
            j = k - 1 if e["message"] == _CRITERION else k  # (the failed)
            if j < app._last(app._output(spec["output"]), spec["at"]):
                why = (e["message"].splitlines() or [""])[0]
                raise _NotConverged(
                    f"{type(app).__name__}: the stored run failed (t = "
                    f"{times[j]:g}: {why}): no derivative")
        return False

    def _jac_entry(self, key, params, job, status, wall, message):
        spec, sk, mode = job
        return _jsonable({
            "key": key, "spec_key": sk, **spec, "mode": mode,
            "status": status, "params": params, "wall": wall,
            "message": message[-2000:],
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **_provenance()})

    def _jac_lost(self, point, job, message, wall=None):
        """The entry of a Jacobian lost with its worker ('error')."""
        return self._jac_entry(self.key(point), self.params(point), job,
                               "error", wall, message)

    @contextlib.contextmanager
    def workers(self, n=None, threads=None, cpus=None, timeout=None,
                gpus=None):
        """
        Keep worker processes for several runs of the study.

        This is a context manager. Inside the block, :meth:`run`,
        :meth:`jacobians` and :meth:`evaluate` use the same processes, which
        compile once. They are stopped at the end of the block, also after an
        exception. The stored runs are kept.

        Parameters
        ----------
        n : int, optional
            Number of the workers. Default is as many as there are cores for
            them. With ``gpus``, they take the GPUs in turn.
        threads : int, optional
            Number of the cores of each worker. Default is one. On GPUs, the
            default is an even share of the cores.
        cpus : iterable of int, optional
            Cores that the workers share. Default is the cores that this
            process may use, such as under ``numactl`` or ``taskset``, one per
            physical core. Each worker is pinned to its own on Linux; on
            other systems, only its number of threads is set.
        timeout : float, optional
            Longest time of a run, or of a batch, in seconds. A worker that
            exceeds it is stopped, its points get the status "error", and a
            new worker goes on. The first run of a worker includes its
            compilation. By default, there is no limit.
        gpus : int or list of int, optional
            Workers on GPUs. It is either the number of the GPUs, with one
            worker each, or the list of their indices, with a worker per
            entry. For example, ``[0, 0, 1, 1]`` puts two workers on each of
            two GPUs, so that one prepares its batch while the other computes.

        Yields
        ------
        object
            Pool of the workers.

        Raises
        ------
        ValueError
            If a block of this study is open already, or if the application
            cannot be made in another process.

        Notes
        -----
        Each worker makes the application again from its class and its
        options. Therefore, the class must be defined in a module or a script,
        not in an interactive session. In a script that starts workers, the
        study itself is run under ``if __name__ == "__main__":``, since each
        worker imports the script.

        A worker that dies is replaced, and its points get the status
        "error". They are run again with ``retry_errors``.

        A worker on a GPU sees only its own GPU, and the workers of one GPU
        share its memory evenly. This process then runs no points. It is
        started with ``JAX_PLATFORMS=cpu``, so that it does not take the
        memory itself.

        Examples
        --------
        The workers are 24 processes first, and then four GPUs with batches of
        64 points:

        .. code-block:: python

            with st.workers(24):
                st.run()
                Y = st.evaluate(Z, "peak")

            with st.workers(gpus=4):
                st.run(batch=64)
        """
        if self._pool is not None:
            raise ValueError("Study.workers: a block is open already")
        from fempy._workers import Pool
        self._use_cache()
        self._pool = Pool(self, n, threads, cpus, timeout, gpus)
        try:
            yield self._pool
        finally:
            pool, self._pool = self._pool, None
            pool.close()

    def _save(self, key, r):
        """Write the outputs file of Result r (atomic); its index entry."""
        import os
        tmp = self._npz(key)[:-4] + f".{os.getpid()}.tmp.npz"
        np.savez(tmp, times=r.times, **{f"out_{n}": v for n, v in
                                        r.outputs.items()})
        os.replace(tmp, self._npz(key))
        runs = {o.name for o in self.app.outputs if o.per == "run"}
        return _jsonable({
            "key": key, "status": r.status, "params": r.params,
            "outputs": {n: np.asarray(r.outputs[n]).tolist()
                        for n in sorted(runs)},
            "t_end": r.t_end, "wall": r.wall, "message": r.message[-2000:],
            "time": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            **_provenance()})

    def _append(self, entry, name="index.jsonl"):
        """Append an entry to index.jsonl (or 'name': jacobians.jsonl; one
        writer: this process)."""
        import json
        import os
        with open(os.path.join(self.path, name), "a", encoding="utf-8") as f:
            f.write(json.dumps(entry) + "\n")
            f.flush()

    def _lost(self, point, message, wall=None):
        """The Result of a run lost with its worker (status 'error', NaN
        outputs)."""
        app = self.app
        outputs = {o.name: np.full(len(app.times), np.nan) if o.per == "step"
                   else np.array(np.nan) for o in app.outputs}
        return Result(application=app.name, version=app.version,
                      options=dict(app.options), params=self.params(point),
                      status="error", times=np.zeros(0), t_end=None,
                      outputs=outputs, message=message, wall=wall)

    def load(self, key):
        """
        Return the result of a stored run.

        Parameters
        ----------
        key : str
            Key of the run, as given by :meth:`key`.

        Returns
        -------
        Result
            Result, with all its outputs.

        Raises
        ------
        KeyError
            If there is no such run.
        """
        e = self.index()[key]
        with np.load(self._npz(key)) as z:
            outputs = {k[4:]: z[k] for k in z.files if k.startswith("out_")}
            times = z["times"]
        return Result(application=self.app.name, version=self.app.version,
                      options=dict(self.app.options), params=e["params"],
                      status=e["status"], times=times, t_end=e["t_end"],
                      outputs=outputs, message=e["message"], wall=e["wall"])

    # ### Exports
    def _output_of(self, output):
        o = {x.name: x for x in self.app.outputs}
        if output not in o:
            raise ValueError(f"Study: no output {output!r}")
        return o[output]

    def _value(self, e, output, at):
        """The output of a stored run (index entry e)."""
        if self._output_of(output).per == "run":
            return np.asarray(e["outputs"][output], dtype=float)
        with np.load(self._npz(e["key"])) as z:
            y = z[f"out_{output}"]
        return y if at is None else y[at]

    def evaluate(self, Z, output, at=-1, status=("ok",), **run):
        """
        Return the output at points given by their unit coordinates.

        The points are added to the study and run, unless they are stored.
        This is the function that an external sampler needs, such as
        :func:`scipy.stats.sobol_indices`.

        Parameters
        ----------
        Z : array_like
            Unit coordinates, from 0 to 1 within the bounds (see
            :class:`Parameter`), ``(m, k)`` for ``m`` points and ``k`` free
            parameters.
        output : str
            Name of the output.
        at : int, array_like or None, default -1
            Steps of an output per step: the index of one or several, or None
            for all.
        status : str or tuple of str, optional
            Status of the runs whose values are used. Default is "ok". The
            values of the others are NaN.
        **run
            Arguments of :meth:`run`, such as ``workers`` or ``batch``.

        Returns
        -------
        array
            Values, ``(m, ...)``, in the order of the points.

        Raises
        ------
        ValueError
            If there is no such output, or if ``Z`` does not have a column for
            each free parameter.
        """
        self._output_of(output)
        status = (status,) if isinstance(status, str) else tuple(status)
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        if Z.ndim != 2 or Z.shape[1] != len(self.free):
            raise ValueError(f"Study.evaluate: points of shape {Z.shape}, "
                             f"expected (m, {len(self.free)}): a column for "
                             f"each of the free parameters {self.free}")
        pts = self.add([self._unit_to_point(z) for z in Z])
        self.run(**run)
        idx, out = self.index(), []
        for p in pts:
            e = idx[self.key(p)]
            y = self._value(e, output, at)
            out.append(y if e["status"] in status else np.full_like(y,
                                                                   np.nan))
        return np.asarray(out)

    def arrays(self, output, at=-1, status=("ok",), unit=False):
        """
        Return the points and an output of the stored runs as arrays.

        Parameters
        ----------
        output : str
            Name of the output.
        at : int, array_like or None, default -1
            Steps of an output per step: the index of one or several, or None
            for all.
        status : str or tuple of str, optional
            Status of the runs that are used. Default is "ok". The points of
            the others are left out.
        unit : bool, default False
            Whether the points are given by their unit coordinates (see
            :class:`Parameter`) instead of their values.

        Returns
        -------
        X : array
            Free parameters, ``(m, k)``, in the order of ``free``.
        Y : array
            Output, ``(m, ...)``.

        Raises
        ------
        ValueError
            If there is no such output.

        Notes
        -----
        The runs are those of the points in ``points``, each once and in
        their order. If no points were added to the study, such as when it is
        only read, they are all the stored runs.
        """
        self._output_of(output)
        status = (status,) if isinstance(status, str) else tuple(status)
        idx = self.index()
        keys = [self.key(p) for p in self.points] if self.points else \
            list(idx)
        pars = self._pars
        X, Y, seen = [], [], set()
        for k in keys:
            e = idx.get(k)
            if e is None or k in seen or e["status"] not in status:
                continue
            seen.add(k)
            x = [e["params"][n] for n in self.free]
            X.append([float(pars[n].to_unit(v)) for n, v in
                      zip(self.free, x)] if unit else x)
            Y.append(self._value(e, output, at))
        d = len(self.free)
        return np.asarray(X, dtype=float).reshape(-1, d), np.asarray(Y)

    def jacobian_arrays(self, output, wrt=None, at=-1, unit=False):
        """
        Return the stored derivatives of an output as arrays.

        Parameters
        ----------
        output, wrt, at
            As given to :meth:`jacobians`.
        unit : bool, default False
            Whether the points are given by their unit coordinates (see
            :class:`Parameter`), and the derivatives are with respect to those.
            The parameters ``wrt`` then need bounds.

        Returns
        -------
        X : array
            Free parameters, ``(m, k)``, in the order of ``free``.
        Y : array
            Output, ``(m, ...)``.
        J : array
            Derivatives of the output, ``(m, ..., n)`` for the ``n`` parameters
            ``wrt``, in their order.

        Raises
        ------
        ValueError
            If a name is unknown, or if the output is not smooth.

        Notes
        -----
        The points are those of :meth:`arrays`. The points whose derivatives
        failed are left out.
        """
        spec, sk = self._jac_spec(output, wrt, at)
        names = list(self.free if wrt is None else wrt)
        idx = self._jac_index(sk)
        keys = [self.key(p) for p in self.points] if self.points else \
            list(idx)
        pars = self._pars
        X, Y, J, seen = [], [], [], set()
        for k in keys:
            e = idx.get(k)
            if e is None or k in seen or e["status"] != "ok":
                continue
            seen.add(k)
            with np.load(self._jac_npz(k, sk)) as z:
                y, d = z["value"], [z[f"d_{n}"] for n in names]
            x = [e["params"][n] for n in self.free]
            if unit:
                x = [float(pars[n].to_unit(v)) for n, v in zip(self.free, x)]
                d = [di * pars[n]._dvalue_dunit(e["params"][n])
                     for di, n in zip(d, names)]
            X.append(x)
            Y.append(y)
            J.append(np.stack(d, axis=-1))
        X = np.asarray(X, dtype=float).reshape(-1, len(self.free))
        if not J:
            return X, np.zeros((0,)), np.zeros((0, len(names)))
        return X, np.asarray(Y), np.asarray(J)

    def table(self):
        """
        Return the stored runs as a table.

        Returns
        -------
        pandas.DataFrame
            Row for each run, with its key, status, parameters and outputs per
            run, the last time and the duration. It also says where the run was
            made: the date, the versions of fempy and JAX, the git commit and
            the host. The method needs pandas.

        Raises
        ------
        ValueError
            If two columns would have one name, such as an output named as a
            parameter. :meth:`arrays` gives the values then.
        """
        import pandas as pd
        after = ("t_end", "wall", "time", "fempy", "commit", "jax", "host")
        names = ["key", "status", *after,
                 *(p.name for p in self.app.parameters),
                 *(o.name for o in self.app.outputs if o.per == "run")]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ValueError(f"Study.table: several columns named {twice} (a "
                             "parameter, an output or a column of the table "
                             "itself): Study.arrays gives the values")
        rows = []
        for e in self.index().values():
            row = {"key": e["key"], "status": e["status"], **e["params"],
                   **e["outputs"]}
            row.update({k: e[k] for k in after})
            rows.append(row)
        return pd.DataFrame(rows)
