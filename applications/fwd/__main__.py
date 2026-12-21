"""
The FWD test with the default parameters (applications.fwd.model): the
deflection basin and the delays of the peaks behind the load's peak.

Run from the repository root:
    python -m applications.fwd              # the table
    python -m applications.fwd --plot       # also the histories
"""

import sys

import numpy as np

from applications.fwd.model import FWD
from fempy.model import amplitude


def main(argv):
    app = FWD()
    print(f"{app.domain}, {2 * app.domain.nnode} dofs; {len(app.times)} "
          f"steps of {app.times[0] * 1e3:g} ms; boundaries: {app.boundary}")
    r = app.run()
    print(f"{r.status}: {r.wall:.1f} s")
    basin, at = r.outputs["basin"], r.outputs["peak_time"]
    a = np.array([amplitude(app.amplitude)(t) for t in app.times])
    t_load = app.times[np.argmax(a)]      # (the load's peak)
    print(f"\n{'r [m]':>6} {'peak [um]':>10} {'at [ms]':>8} {'delay [ms]':>11}")
    for g, b, t in zip(app.geophones, basin, at):
        print(f"{g:6.2f} {b:10.1f} {t * 1e3:8.1f} "
              f"{(t - t_load) * 1e3:11.1f}")
    if "--plot" in argv:
        import matplotlib.pyplot as plt

        h, t = r.outputs["deflection"], app.times * 1e3
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        for k, g in enumerate(app.geophones):
            ax1.plot(t, h[:, k], label=f"{g:g} m")
        ax1.plot(t, a * h.max(), "k:", label="load (scaled)")
        ax1.set_xlabel("t [ms]")
        ax1.set_ylabel("deflection [um]")
        ax1.legend(fontsize=8)
        ax2.plot(app.geophones, basin, "o-")
        ax2.invert_yaxis()
        ax2.set_xlabel("r [m]")
        ax2.set_ylabel("peak deflection [um]")
        ax2.set_title("deflection basin")
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
