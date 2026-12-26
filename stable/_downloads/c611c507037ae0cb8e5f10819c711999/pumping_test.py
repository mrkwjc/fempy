r"""
Pumping test: checkpoints and restart
=====================================

Let us consider a well which pumps water at a constant rate :math:`Q` from
a confined aquifer. The aquifer has the thickness :math:`b`, the hydraulic
conductivity :math:`K` and the specific storage :math:`S_s`. The drawdown
of the head around the well, :math:`s(r, t)`, is given by the solution of
Theis (1935):

.. math::

    s = \frac{Q}{4 \pi T} W(u), \qquad u = \frac{r^2 S}{4 T t},
    \qquad W(u) = \int_u^\infty \frac{e^{-v}}{v} \, dv,

where :math:`T = K b` is the transmissivity and :math:`S = S_s b` is the
storativity. The well function :math:`W` is the exponential integral.

A long analysis is run on a cluster as a series of jobs, each of which is
limited in time. Each job runs the same script. The script builds the
analysis, loads the last checkpoint if there is one, and goes on from
there. A :class:`~fempy.monitor.Monitor` saves the checkpoints and keeps
the history of the run across the jobs. In what follows, the analysis is
small and the jobs are imitated, each of them stopping after a number of
steps. The units are metres and days.
"""

import os
import tempfile

import matplotlib.pyplot as plt
import numpy as np
from scipy.special import exp1

from fempy import (BDF, Analysis, Dirichlet, Flow, Load, Material, Monitor,
                   shapes)
from fempy import materials as M

K, b, Ss, Q = 10.0, 10.0, 1e-5, 500.0   # m/day, m, 1/m, m^3/day
T, S = K * b, Ss * b                    # transmissivity, storativity
rw, R = 0.1, 1e4                        # the well's radius, the model's


def theis(r, t):
    return Q / (4 * np.pi * T) * exp1(r ** 2 * S / (4 * T * t))


# %%
# The mesh
# --------
# The aquifer is meshed in :math:`(r, z)`, from the screen of the well at
# :math:`r_w = 0.1` to :math:`R = 10` km. This is far enough for the 10
# days of the test, at whose end the drawdown of Theis there is 1 cm. Near
# the well the drawdown varies as :math:`\ln r`. Therefore the elements
# grow geometrically, with 8 quadratic elements per decade of :math:`r`.
# Since the flow is radial, one element is used across the thickness.

d = shapes.grid(np.geomspace(rw, R, 41), np.array([0.0, b]), etype="quad8")
xy = np.asarray(d.coors)
wells = np.array([rw, 1.0, 10.0, 100.0])    # the well, the observation
at = np.array([np.flatnonzero(np.isclose(xy[:, 0], r) & (xy[:, 1] == 0))[0]
               for r in wells])             # wells: their nodes
print(d)

# %%
# The analysis
# ------------
# The unknown of :class:`~fempy.model.Flow`, :math:`p`, is here the change
# of the head, :math:`-s`. It satisfies the storage equation :math:`S_s
# \dot p + \nabla \cdot \mathbf{q} = 0` with Darcy's law :math:`\mathbf{q}
# = -K \nabla p`. The well draws the flux :math:`Q / (2 \pi r_w b)`
# through its screen, and the head is kept at :math:`R`. The steps start
# from :math:`10^{-6}` day (0.1 s), and they grow by a factor of 1.33,
# i.e. 8 per decade of time. They are integrated by the second-order BDF.
# The first step, from the start, is longer than the next ones, since it
# covers the whole time to it, and it is of the first order. Therefore
# the drawdown is less accurate for a while after it, and the figures
# begin at :math:`10^{-4}` day.

times = np.geomspace(1e-6, 10.0, 57)


def analysis():
    model = Flow(d, Material(storage=Ss, flow=M.Darcy(K)),
                 axisymmetric=True, constraints=[Dirichlet("right", 0.0)],
                 loads=[Load("left", -Q / (2 * np.pi * rw * b))])
    return Analysis(model, integrator=BDF(2))


def drawdown(an):
    """The drawdown at the wells."""
    return -an.u[at]


# %%
# The jobs
# --------
# Each job attaches a monitor, which saves the analysis to the checkpoint
# file every ``interval`` seconds, 600 by default, and at the end of the
# run. The monitor is attached before the checkpoint is loaded, so that it
# takes over the saved history. The run then goes on from the times which
# are not done yet. On a cluster the monitor also stops the run before the
# time of the job is up, e.g. ``Monitor(tmax=11 * 3600, ...)`` for a limit
# of 12 hours. The job is then submitted again until the run is done.
# Here a job ends after 20 steps.

tmp = tempfile.TemporaryDirectory()
path = os.path.join(tmp.name, "pumping_test.npz")


def job(steps):
    a = analysis()
    a.monitor = Monitor(metrics={"s": drawdown}, checkpoint=path)
    if os.path.exists(path):
        a.load(path)
    a.run(times[len(a.times):][:steps], record=["u"])
    return a


while True:
    a = job(20)
    print(f"a job ended at t = {a.t:.4g}, {len(a.times)} steps done")
    if len(a.times) == len(times):
        break

# %%
# The checkpoint file holds the history of the monitor. Thus the progress
# of the run can be read from it by :meth:`Monitor.load
# <fempy.monitor.Monitor.load>` while the jobs go on, without the script.
# There is one entry per call of the run. It gives the number of loads
# before the call, its steps, the times it went through and how it ended.

for i, c in enumerate(Monitor.load(path).info):
    print(f"{c['call']} {i}: resume {c['resume']}, {c['steps']} steps, "
          f"t = {c['t']:.4g} to {c['t_end']:.4g}, {c['ended']}")
tmp.cleanup()                           # (the checkpoint removed)

# %%
# The run does not depend on the stops. The steps after each load go on as
# if there had been none. This holds for the second-order BDF too, which
# takes the two last solutions from the checkpoint. Therefore a run made
# at once gives the same drawdown, up to the round-off.

whole = analysis()
whole.run(times, record=())
print(f"the largest difference: "
      f"{abs(whole.u - a.u).max():.2e} m")

# %%
# The drawdown in time
# --------------------
# The history of the monitor over the three jobs shows the lengths of the
# steps and the drawdowns at the wells. The loads of the checkpoint are
# marked by the vertical lines, and the solution of Theis is dashed. Later
# in the test, the drawdowns fall on straight lines with the slope
# :math:`2.3 \, Q / (4 \pi T)` per decade of time (Cooper and Jacob,
# 1946). This is how a pumping test gives the transmissivity.

h = a.monitor.history
shown = h["t"] >= 1e-4
fig = a.monitor.plot(x="t", y=["dt", "s"], ms=4)
ax = fig.axes
for i, r in enumerate(wells):
    line = ax[1].lines[i]
    line.set(ls="none")
    ax[1].annotate(f"r = {r:g} m", (times[-1], h["s"][-1, i]),
                   xytext=(8, 0), textcoords="offset points", va="center",
                   color=line.get_color(), annotation_clip=False)
    ax[1].plot(times, theis(r, times), "k--", lw=0.8,
               label="Theis" if i == 0 else None)
ax[1].legend(loc="upper left")
ax[0].set(xscale="log", yscale="log", ylabel="dt [day]",
          xlim=(1e-4, times[-1]), ylim=(0.5 * h["dt"][shown].min(),
                                        2 * h["dt"][shown].max()))
ax[1].set(xlabel="t [day]", ylabel="drawdown s [m]")
fig.tight_layout(rect=(0, 0, 0.88, 1))  # (room for the labels)
plt.show()

err = np.abs(h["s"] - theis(wells, h["t"][:, None]))[shown].max(0)
print("the largest difference from Theis at t >= 1e-4 day: " + ", ".join(
    f"{100 * e:.1f} cm (r = {r:g} m)" for r, e in zip(wells, err)))

# %%
# The cone of depression
# ----------------------
# The drawdowns along the aquifer are shown at five times, including those
# of the earlier jobs, since the checkpoint holds the recorded results. The
# cone spreads by a decade of :math:`r` in two decades of time, because
# :math:`u` then stays the same.

base = d.ngroup("bottom", sort="x")
r = xy[base, 0]
fig, ax = plt.subplots(figsize=(7, 4))
for i, t in enumerate([1e-3, 1e-2, 1e-1, 1.0, 10.0]):
    k = int(np.argmin(np.abs(np.log(np.array(a.times) / t))))
    ax.plot(r, -a.results["u"][k][base], "o", ms=3, color=f"C{i}",
            label=f"t = {a.times[k]:g} day")
    ax.plot(r, theis(r, a.times[k]), "-", lw=0.8, color=f"C{i}")
ax.set(xscale="log", xlabel="r [m]", ylabel="drawdown s [m]",
       xlim=(rw, R))
ax.grid(True, color="0.85", lw=0.5)
ax.legend()
plt.tight_layout()
plt.show()
