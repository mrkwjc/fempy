"""
Monitoring of analysis runs, with time limits and checkpoints.

This module provides the :class:`Monitor` class, which records how an
analysis proceeds through its steps. For each step, a monitor stores one
row with the time reached, the length of the step, the number of Newton
iterations and cuts, and the elapsed wall-clock time. User-defined
metrics, such as a reaction force, are recorded in the same row.

In addition, a monitor keeps one entry for each call of
:meth:`Analysis.run` or :meth:`Analysis.advance`. The entry describes
when and where the call started, which versions of fempy and JAX were
used, and how the call ended. On request, a monitor can also:

- print the rows as the steps are taken,
- end a call after a given time limit, and
- save the analysis at regular intervals to a checkpoint file, from
  which a stopped run can be resumed.

A monitor is attached to an analysis as its ``monitor`` attribute.
Alternatively, it is passed to a run or an advance, which then attaches
it. All subsequent calls record their steps in the same monitor. The
rows of all the calls are available as arrays in
:attr:`~Monitor.history`, and :meth:`~Monitor.plot` draws them, for
example as a load-displacement curve. Steps taken one by one in a
user-written loop are recorded with :meth:`~Monitor.record`.

The monitor is saved together with the analysis by
:meth:`Analysis.save`, and its history continues after the analysis is
loaded. Thus, a long run, such as a cluster job with a time limit, can
be written as a script that is simply started again after it stops.
Each restart continues from the last checkpoint:

.. code-block:: python

    an = Analysis(...)                  # built in the same way each time
    an.monitor = Monitor(tmax=11 * 3600, checkpoint="run.npz")
    if os.path.exists("run.npz"):
        an.load("run.npz")              # the state and the history
    an.run(times[len(an.times):])

Note that the monitor is attached before the analysis is loaded. The
saved history is then loaded into it, while the metrics and the options
are those given in the script.
"""

import contextlib
import time

import numpy as np

__all__ = ["Monitor"]

_FORMAT, _VERSION = "fempy.monitor", 1
_COLUMNS = ("step", "call", "resume", "t", "dt", "iterations", "cuts",
            "sweeps", "wall")


class Monitor:
    r"""
    Record of the steps of an analysis.

    A monitor stores one row for each step of an analysis and one entry
    for each call that took the steps. Optionally, it also prints the
    rows, ends a call after a time limit and saves the analysis to a
    checkpoint file.

    The options are stored as attributes of the same names. They may be
    changed between calls.

    Parameters
    ----------
    metrics : dict, optional
        User-defined quantities recorded after each step. Each key is the
        name of a quantity, and each value is a function ``f(analysis)``
        that returns a number or an array, for example the reactions at a
        boundary. The names must differ from the names of the columns
        (see Notes).
    disp : bool or int, default False
        Whether the rows are printed. If True, every row is printed. If
        an integer ``n``, every ``n``-th row is printed, together with
        the last row of each call.
    tmax : float, optional
        Time limit of each call, in seconds. The stepping stops after the
        first step that exceeds the limit, and ``ended`` is set to
        "tmax". Default is no limit.
    checkpoint : str, optional
        Path of a checkpoint file. The analysis is saved to it by
        :meth:`Analysis.save` every ``interval`` seconds and at the end
        of each call. Default is no checkpoint.
    interval : float, default 600
        Time between checkpoints, in seconds. If 0, the analysis is saved
        after every step.
    initial : bool, default False
        Whether the history starts with a row for the initial state, from
        which the first call starts. The curves then begin at this state,
        for example at a zero reaction. The step length, iterations and
        cuts of this row are 0. The row is not added if the history
        already has rows (in a later call or after a load). It is also
        not added for steps recorded by :meth:`record`.

    Attributes
    ----------
    metrics : dict
        Functions of the metrics, keyed by name. After :meth:`load`, the
        functions are None and must be set again.
    rows : list of dict
        Rows of the steps, in order. :attr:`history` returns them as
        arrays.
    info : list of dict
        Entries of the calls, in order (see Notes).

    Raises
    ------
    ValueError
        If a metric has the name of a column, or if ``disp`` is neither a
        bool nor a positive int.

    See Also
    --------
    fempy.analysis.Analysis.run : Steps that a monitor records.
    fempy.analysis.Analysis.advance : Steps of adaptive length.
    fempy.analysis.Analysis.save : Saves the monitor with the analysis.

    Notes
    -----
    Each row has the following columns:

    - ``step``: index of the row in the history, starting from 0.
    - ``call``: index of the call that recorded the row, starting from
      0. It is also the index of the call's entry in ``info``.
    - ``resume``: number of times the analysis was loaded before the
      step (0, then 1, 2, ...).
    - ``t``: time reached by the step.
    - ``dt``: length of the step.
    - ``iterations``: number of Newton iterations (linear solves) of the
      step, which is 1 for a linear step. If the step was cut, it is the
      largest number among its parts.
    - ``cuts``: number of times the step was halved.
    - ``sweeps``: number of staggered iterations of a
      :class:`~fempy.coupling.CoupledAnalysis`, or 0 for other analyses.
    - ``wall``: seconds since the start of the history. Only the time
      spent in the calls is counted, not the pauses between them.

    These columns are followed by one column for each metric.

    The entry of a call is a dict. When the call starts, it holds the
    following keys:

    - ``call``: kind of the call, "run", "advance" or "record".
    - ``resume``: the value of ``resume`` in the rows of the call.
    - ``start``: date and time at which the call started.
    - ``t``: time of the analysis at the start of the call.
    - ``fempy`` and ``jax``: versions of fempy and JAX.
    - ``commit``: git commit of fempy.
    - ``host``: name of the computer.

    When the call ends, the following keys are added:

    - ``time``: duration of the call, in seconds.
    - ``steps``: number of steps taken.
    - ``t_end``: time reached.
    - ``ended``: reason why the call ended. It is the reason given by
      the analysis ("end", "tmax", "stop", "failed" or "max_steps"; see
      :meth:`Analysis.advance`). If the call was ended by an exception,
      it is "error" or "interrupted", and the exception is stored under
      ``error``.

    A run whose steps are compiled into a single program (see
    :meth:`Analysis.run`) is recorded as well. In this case, the metrics
    are computed inside the program. Therefore, a metric that JAX cannot
    trace, for example one that calls ``float``, makes the steps run one
    by one. The rows of a compiled run are added after the program has
    finished. Their iterations and cuts are those of the analysis at the
    end of the program. Similarly, the time limit and the checkpoints
    take effect only at the end of the program.

    A monitor is saved as plain data, namely its options, rows and
    entries. It is saved by :meth:`save`, or together with the analysis
    by :meth:`Analysis.save`. The functions of the metrics are code, and
    therefore they are not saved. After :meth:`load`, the names of the
    metrics remain, with None in place of the functions. The functions
    must be set again (``monitor.metrics[name] = f``) before further
    steps are recorded.

    :meth:`Analysis.load` puts the saved rows and entries into the
    monitor of the analysis, if it has one. The metrics and options of
    that monitor are kept. Otherwise, a new monitor is created from the
    saved data.

    Examples
    --------
    The bar from the example of :meth:`Analysis.run` is stretched in
    steps of increasing length. The displacement and the pull of its
    right end are recorded as metrics:

    >>> from fempy import Analysis, Dirichlet, Monitor, shapes
    >>> from fempy import materials as M
    >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
    >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
    >>> an = Analysis(d, law, constraints=[
    ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
    ...     Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
    >>> metrics = {"u": lambda an: an.u["right"][:, 0].mean(),
    ...            "P": lambda an: an.reaction["right"][:, 0].sum()}
    >>> results = an.advance(1.0, dt=0.1,
    ...                      monitor=Monitor(metrics, initial=True))

    The history gives the time reached, the iterations and the pull at
    each step. Its first row is the initial state:

    >>> h = an.monitor.history
    >>> h["t"].round(4).tolist()
    [0.0, 0.1, 0.25, 0.475, 0.8125, 1.0]
    >>> h["iterations"].tolist()
    [0, 1, 1, 4, 4, 4]
    >>> h["P"].round(2).tolist()
    [0.0, 8.79, 21.98, 28.55, 28.8, 28.84]

    The pull tends to the limit load of the bar in plane strain,
    :math:`0.1 \cdot 2/\sqrt{3} \cdot 250 \approx 28.87`. The entry of
    the call shows that it reached the end in five steps:

    >>> an.monitor.info[0]["ended"], an.monitor.info[0]["steps"]
    ('end', 5)
    """

    def __init__(self, metrics=None, disp=False, tmax=None,
                 checkpoint=None, interval=600.0, initial=False):
        self.metrics = dict(metrics or {})
        bad = [k for k in self.metrics if k in _COLUMNS]
        if bad:
            raise ValueError(f"Monitor: metric names {bad} are columns of "
                             "the history")
        if not (isinstance(disp, bool) or isinstance(disp, int)
                and disp > 0):
            raise ValueError(f"Monitor: disp is True, False or a positive "
                             f"int (every n-th row), not {disp!r}")
        self.disp, self.tmax, self.initial = disp, tmax, bool(initial)
        self.checkpoint, self.interval = checkpoint, float(interval)
        self.rows = []          # one dict per step
        self.info = []          # one dict per call
        self._resume = 0        # loads of the analysis
        self._wall = 0.0        # the seconds of the history before a call
        self._call = None       # (during a call) its state

    def __repr__(self):
        return (f"Monitor(metrics={list(self.metrics)}, disp={self.disp}, "
                f"tmax={self.tmax}, checkpoint={self.checkpoint!r}; "
                f"{len(self.rows)} rows)")

    # ### Recording (by run / advance)
    def _open(self, an, name, t):
        """Start the call 'name' of analysis 'an' (t: the time its first
        step starts from)."""
        from fempy.application import _provenance
        for k, f in self.metrics.items():
            if not callable(f):
                raise ValueError(
                    f"Monitor: the metric {k!r} has no function (a monitor "
                    f"loaded from a file); set monitor.metrics[{k!r}] = f")
        if self._call is not None:      # (own steps recorded before)
            self._close(an, "end")
        now = time.time()
        self.info.append({"call": name, "resume": self._resume,
                          "start": time.strftime("%Y-%m-%d %H:%M:%S"),
                          "t": float(t), **_provenance()})
        self._call = {"n": len(self.info) - 1, "name": name, "start": now,
                      "wall0": self._wall - now, "saved": now,
                      "t": float(t), "steps": 0, "shown": None}
        if self.initial and not self.rows and name != "record":
            self._start(an, t)

    def _start(self, an, t):
        """The row of the state at t the steps start from (initial; not
        a step: not in the call's 'steps')."""
        c = self._call
        row = {"step": 0, "call": c["n"], "resume": self._resume,
               "t": float(t), "dt": 0.0, "iterations": 0, "cuts": 0,
               "sweeps": 0, "wall": time.time() + c["wall0"]}
        row.update({k: np.asarray(f(an)) for k, f in self.metrics.items()})
        self.rows.append(row)
        if self.disp:
            self._print(row)

    def _close(self, an, ended, error=None):
        c, now = self._call, time.time()
        self.info[c["n"]].update(time=now - c["start"], steps=c["steps"],
                                 t_end=float(an.t), ended=ended)
        if c["steps"] and c["shown"] != len(self.rows) - 1:
            self._print(self.rows[-1])  # (disp=n: the call's last row)
        if error is not None:
            self.info[c["n"]]["error"] = error
        self._wall = now + c["wall0"]
        self._call = None

    @contextlib.contextmanager
    def _calling(self, an, name):
        """The monitor during a run / advance call of analysis 'an'."""
        self._open(an, name, an.t)
        try:
            yield self
        except BaseException as e:
            self._close(an, "interrupted" if isinstance(
                e, KeyboardInterrupt) else "error", f"{type(e).__name__}: {e}")
            raise
        self._close(an, getattr(an, "ended", None) or "end")
        if self.checkpoint is not None:
            an.save(self.checkpoint)

    def _row(self, an, t, metrics=None, inside=False):
        """The row of the step to t (inside: a compiled step, the analysis
        not at it). Returns True if the stepping is to stop (tmax)."""
        c = self._call
        now = time.time()
        row = {"step": len(self.rows), "call": c["n"],
               "resume": self._resume, "t": float(t),
               "dt": float(t) - c["t"],
               "iterations": _int(an, "iterations"),
               "cuts": _int(an, "cuts"), "sweeps": _int(an, "sweeps"),
               "wall": now + c["wall0"]}
        if metrics is None:
            metrics = {k: f(an) for k, f in self.metrics.items()}
        row.update({k: np.asarray(v) for k, v in metrics.items()})
        self.rows.append(row)
        c["t"] = float(t)
        c["steps"] += 1
        if self.disp and row["step"] % self.disp == 0:     # (True: 1)
            self._print(row)
        if inside:
            return False
        if self.checkpoint is not None and \
                now - c["saved"] >= self.interval:
            an.save(self.checkpoint)
            c["saved"] = time.time()
        return self.tmax is not None and now - c["start"] > self.tmax

    def _print(self, row):
        """Prints 'row' (a step: the columns and the metrics)."""
        if not self.disp:
            return
        ms = "".join(f"  {k} {_short(v)}" for k, v in row.items()
                     if k not in _COLUMNS)
        print(f"step {row['step']:5d}  t {row['t']:<11.6g} dt "
              f"{row['dt']:<10.3g} it {row['iterations']:3d}  cuts "
              f"{row['cuts']}  {row['wall']:9.2f}s{ms}")
        if self._call is not None:
            self._call["shown"] = row["step"]

    def record(self, an):
        """
        Record a row after a step taken in a user-written loop.

        :meth:`Analysis.run` and :meth:`Analysis.advance` record their
        steps automatically. This method records steps taken one by one,
        for example with :meth:`Analysis.step`.

        All the steps recorded in this way, up to the next run or
        advance, form one call of the kind "record". Its time limit
        counts from the first of these steps. Checkpoints are saved
        every ``interval`` seconds, but not at the end of the call. The
        ``ended`` key of its entry is set only when the next call starts.

        Parameters
        ----------
        an : Analysis or CoupledAnalysis
            Analysis after the step.

        Returns
        -------
        bool
            True if the time limit has been exceeded, False otherwise.

        Raises
        ------
        RuntimeError
            If called during a run or an advance, for example from its
            callback.
        ValueError
            If a metric has no function, as after :meth:`load`.

        Examples
        --------
        The bar from the example of :class:`Monitor` is stretched by hand
        in four equal steps. The loop ends early if the time limit is
        exceeded:

        >>> from fempy import Analysis, Dirichlet, Monitor, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> an = Analysis(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
        >>> m = an.monitor = Monitor(tmax=600.0)
        >>> for t in [0.25, 0.5, 0.75, 1.0]:
        ...     an = an.step(t)
        ...     if m.record(an):            # the time limit is over
        ...         break
        >>> m.info[0]["call"], m.history["iterations"].tolist()
        ('record', [1, 4, 4, 4])
        """
        c = self._call
        if c is not None and c["name"] != "record":
            raise RuntimeError("Monitor.record: inside a run or advance "
                               "(they record their steps)")
        if c is None:
            self._open(an, "record",
                       self.rows[-1]["t"] if self.rows else 0.0)
            c = self._call
        over = self._row(an, an.t)
        now = time.time()
        self.info[c["n"]].update(time=now - c["start"], steps=c["steps"],
                                 t_end=float(an.t))
        return over

    # ### Results
    @property
    def history(self):
        """Rows of the history as a dict of NumPy arrays.

        Each column and each metric is given as an array whose first axis
        runs over the rows. If a metric is missing in some rows, for
        example because it was added between calls, its values in those
        rows are NaN. If there are no rows, the dict is empty.
        """
        if not self.rows:
            return {}
        keys = list(dict.fromkeys(k for r in self.rows for k in r))
        out = {}
        for k in keys:
            vals = [r.get(k) for r in self.rows]
            if any(v is None for v in vals):
                like = next(np.asarray(v) for v in vals if v is not None)
                vals = [np.full(like.shape, np.nan) if v is None else v
                        for v in vals]
            out[k] = np.array(vals)
        return out

    def plot(self, x="t", y=None, grid=True, fname=None, **kwargs):
        """
        Plot the history.

        Each quantity in ``y`` is plotted against ``x`` on its own axes,
        and the axes are stacked vertically. Plotting one scalar metric
        against another gives, for example, a load-displacement curve. An
        array metric gives one curve for each of its values. The
        iterations, cuts and sweeps are drawn as step lines. If the
        analysis was loaded and continued, a vertical line marks the
        step from which it continued.

        Parameters
        ----------
        x : str, default "t"
            Name of the column or metric on the horizontal axis, for
            example "t", "step" or "wall".
        y : str or list of str, optional
            Names of the columns or metrics to plot, each on its own
            axes. Default is "dt", "iterations", "cuts" and all the
            metrics.
        grid : {True, False, "both"}, default True
            Grid lines to draw. True draws the major grid lines, "both"
            draws the minor ones as well, and False draws none.
        fname : str, optional
            Path of a file to which the figure is saved.
        **kwargs
            Keyword arguments passed to :meth:`matplotlib.axes.Axes.plot`
            for every curve. By default, the curves have small markers,
            at most about 25 per curve.

        Returns
        -------
        matplotlib.figure.Figure
            Figure with one axes for each quantity in ``y``.

        Raises
        ------
        ValueError
            If nothing has been recorded, if a name is neither a column
            nor a metric, or if ``grid`` is not one of the allowed values.

        Examples
        --------
        The bar from the example of :class:`Monitor` is stretched in four
        equal steps, and its load-displacement curve is plotted:

        >>> from fempy import Analysis, Dirichlet, Monitor, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> an = Analysis(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
        >>> metrics = {"u": lambda an: an.u["right"][:, 0].mean(),
        ...            "P": lambda an: an.reaction["right"][:, 0].sum()}
        >>> results = an.run([0.25, 0.5, 0.75, 1.0],
        ...                  monitor=Monitor(metrics, initial=True))
        >>> fig = an.monitor.plot(x="u", y="P")
        >>> fig.axes[0].get_xlabel(), fig.axes[0].get_ylabel()
        ('u', 'P')

        By default, the step lengths, iterations and cuts are plotted
        together with the metrics:

        >>> [ax.get_ylabel() for ax in an.monitor.plot().axes]
        ['dt', 'iterations', 'cuts', 'u', 'P']
        """
        import matplotlib.pyplot as plt
        h = self.history
        if not h:
            raise ValueError("Monitor: nothing recorded")
        names = ["dt", "iterations", "cuts"] + list(
            k for k in h if k not in _COLUMNS) if y is None else (
            [y] if isinstance(y, str) else list(y))
        for k in [x] + names:
            if k not in h:
                raise ValueError(f"Monitor: no {k!r} recorded "
                                 f"({', '.join(h)})")
        fig, ax = plt.subplots(len(names), 1, sharex=True, squeeze=False,
                               figsize=(7, 1.4 + 1.8 * len(names)))
        ax = ax[:, 0]
        xs = h[x]
        resumes = np.flatnonzero(np.diff(h["resume"]) > 0)  # (saved)
        for a, k in zip(ax, names):
            ys = h[k].reshape(len(xs), -1)
            style = dict(drawstyle="steps-pre") if k in (
                "iterations", "cuts", "sweeps") else {}
            lines = a.plot(xs, ys, **{**style, **kwargs})
            _markers(lines, kwargs)
            a.set_ylabel(k)
            _grid(a, grid)
            for i in resumes:
                a.axvline(xs[i], color="tab:red", lw=0.8, ls="-.")
        ax[-1].set_xlabel(x)
        fig.tight_layout()
        if fname is not None:
            fig.savefig(fname)
        return fig

    # ### Saving and loading
    def _plain(self):
        """The monitor as plain data (fempy._archive.encode): options
        (metrics by name), rows as columns (history), info."""
        c = self._call                  # (during a call: its seconds too)
        wall = self._wall if c is None else time.time() + c["wall0"]
        return {"options": {"metrics": list(self.metrics),
                            "disp": self.disp, "tmax": self.tmax,
                            "checkpoint": None if self.checkpoint is None
                            else str(self.checkpoint),
                            "interval": self.interval,
                            "initial": self.initial},
                "history": self.history, "info": self.info,
                "resume": self._resume, "wall": wall}

    @classmethod
    def _from_plain(cls, p):
        o = p["options"]
        m = cls(metrics={k: None for k in o["metrics"]}, disp=o["disp"],
                tmax=o["tmax"], checkpoint=o["checkpoint"],
                interval=o["interval"], initial=o.get("initial", False))
        m._take(p)
        return m

    def _take(self, p):
        """The history, info and counters of plain data p (not the
        options: those of this monitor stay)."""
        h = p["history"]
        n = len(h["step"]) if h else 0
        ints = ("step", "call", "resume", "iterations", "cuts", "sweeps")
        self.rows = [{k: (int(v[i]) if k in ints else float(v[i])
                          if k in _COLUMNS else np.asarray(v[i]))
                      for k, v in h.items()} for i in range(n)]
        self.info = list(p["info"])
        self._resume, self._wall = p["resume"], p["wall"]

    def save(self, path):
        """
        Save the monitor to a file.

        The file contains the options, the rows, the entries of the
        calls and the names of the metrics. The functions of the metrics
        are code, and therefore they are not saved. To save a monitor
        together with its analysis, use :meth:`Analysis.save` instead.

        Parameters
        ----------
        path : str
            Path of the file. The monitor is written as a NumPy archive
            under exactly this name, without an added extension.

        See Also
        --------
        load : Load a monitor from a file.

        Examples
        --------
        The bar from the example of :class:`Monitor` is stretched in two
        steps, and the pull of its right end is recorded. The monitor is
        then saved and loaded back:

        >>> from fempy import Analysis, Dirichlet, Monitor, shapes
        >>> from fempy import materials as M
        >>> d = shapes.rectangle(1.0, 0.1, nx=10, ny=1)
        >>> law = M.Plastic(M.isotropic(200e3, 0.3), M.Mises(250.0))
        >>> an = Analysis(d, law, constraints=[
        ...     Dirichlet("left", comps=0), Dirichlet("bottom", comps=1),
        ...     Dirichlet("right", 0.004, comps=0, amplitude=lambda t: t)])
        >>> metrics = {"P": lambda an: an.reaction["right"][:, 0].sum()}
        >>> results = an.run([0.5, 1.0], monitor=Monitor(metrics))
        >>> an.monitor.save("bar.mon")
        >>> m = Monitor.load("bar.mon")
        >>> m.metrics, m.history["t"].tolist()
        ({'P': None}, [0.5, 1.0])

        The loaded metric has no function. The function is set again
        before the monitor records further steps:

        >>> m.metrics.update(metrics)
        >>> results = an.run([1.5], monitor=m)
        >>> m.history["t"].tolist()
        [0.5, 1.0, 1.5]
        """
        from fempy import _archive
        arrays = {}
        _archive.save(path, _FORMAT, _VERSION,
                      {"monitor": _archive.encode(self._plain(), arrays)},
                      arrays)

    @classmethod
    def load(cls, path):
        """
        Load a monitor from a file.

        Parameters
        ----------
        path : str
            Path of a file written by :meth:`save`, or by
            :meth:`Analysis.save` for an analysis with a monitor.

        Returns
        -------
        Monitor
            The saved monitor. The functions of its metrics are None.

        Raises
        ------
        ValueError
            If the file holds neither a monitor nor an analysis, if it
            was written by a newer version of fempy, or if it holds an
            analysis without a monitor.

        See Also
        --------
        save : Save a monitor to a file, with an example.
        """
        from fempy import _archive
        from fempy.analysis import Analysis
        from fempy.coupling import CoupledAnalysis
        arrays, meta = _archive.load(path, {
            _FORMAT: _VERSION, Analysis._FORMAT: Analysis._VERSION,
            CoupledAnalysis._FORMAT: CoupledAnalysis._VERSION})
        if meta.get("monitor") is None:
            raise ValueError(f"{path}: the analysis had no monitor")
        return cls._from_plain(_archive.decode(meta["monitor"], arrays))


def _int(an, name):
    return int(getattr(an, name, 0))


def _short(v):
    v = np.asarray(v)
    return f"{float(v) + 0.0:.4e}" if v.size == 1 else \
        f"[{v.size} values]"            # (+ 0.0: -0.0 printed as 0)


def _grid(ax, grid):
    """Light grid: True major lines, 'both' also minor, False none."""
    if grid not in (True, False, "both"):
        raise ValueError("grid must be True, False or 'both'")
    if grid:
        ax.grid(True, which="major", color="0.85", lw=0.5)
    if grid == "both":
        ax.minorticks_on()
        ax.grid(True, which="minor", color="0.93", lw=0.4)
    ax.set_axisbelow(True)


_MARKERS = ("o", "s", "^", "v", "D", "<", ">", "p", "*", "h", "X", "P")


def _markers(lines, kwargs, first=0):
    """Default markers: one per line, small, at most about 25 per line;
    own 'marker', 'ms' (or 'markersize') and 'markevery' win."""
    for i, line in enumerate(lines):
        if "marker" not in kwargs:
            line.set_marker(_MARKERS[(first + i) % len(_MARKERS)])
        if "ms" not in kwargs and "markersize" not in kwargs:
            line.set_markersize(3)
        if "markevery" not in kwargs:
            line.set_markevery(max(1, len(line.get_xdata()) // 25))


@contextlib.contextmanager
def _monitoring(an, name, monitor=None):
    """The monitor of analysis 'an' during its call 'name' (run,
    advance): 'monitor' given is attached (an.monitor); None without
    one."""
    if monitor is not None:
        an.monitor = monitor
    m = getattr(an, "monitor", None)
    an.ended = "end"
    if m is None:
        yield None
        return
    with m._calling(an, name):
        yield m
