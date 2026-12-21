"""
The pavement over three days, with the WLF shift and with the asphalt
law at 20 C (applications.pavement.model).

Printed: the last of three days, every two hours: the air and asphalt
temperatures, the horizontal stress at the asphalt surface with and
without the WLF shift, and the elastic stress that the instantaneous
(unrelaxed) modulus at 20 C would give.

Run from the repository root:
    python -m applications.pavement             # the table
    python -m applications.pavement --plot      # also plots (matplotlib)
"""

import sys

import numpy as np

from applications.pavement.model import (ASPHALT, DAY, HOUR, PRONY, Pavement,
                                         air)


def main(argv):
    app, ref = Pavement(), Pavement(wlf=False)
    p = app.values()
    times, n = app.times, app.steps
    print(f"{app.domain}; {len(times)} steps of {DAY / n / 60:.0f} min, "
          "heat and mechanics")
    wlf = app.run()
    print(f"with the WLF shift: {wlf.wall:.1f} s")
    r20 = ref.run()
    print(f"at 20 C only: {r20.wall:.1f} s")

    s, T = wlf.outputs["stress"], wlf.outputs["T_surface"]
    E0 = p["E_inf"] + p["stiffness"] * sum(E for E, _ in PRONY)
    elastic = -E0 * p["alpha"] * (T - app.T0) / (1 - p["nu"])
    T_i = wlf.outputs["T_bottom"]
    print(f"\n{'hour':>5} {'air':>6} {'surface':>8} {f'{ASPHALT} m':>7} "
          f"{'sigma_xx [MPa]: WLF':>20} {'20 C':>6} {'elastic':>8}")
    for i in range(len(times) - n, len(times), 4):
        t = times[i]
        print(f"{(t % DAY) / HOUR:5.0f} {float(air(t, *app.climate)):6.1f} "
              f"{T[i]:8.1f} {T_i[i]:7.1f} {s[i] / 1e6:20.2f} "
              f"{r20.outputs['stress'][i] / 1e6:6.2f} {elastic[i] / 1e6:8.2f}")
    i = len(times) - n + int(np.argmax(s[-n:]))
    print(f"\nmax tension at the surface on day {len(times) // n}: "
          f"{wlf.outputs['max_tension'] / 1e6:.2f} MPa at "
          f"{(times[i] % DAY) / HOUR:.1f} h")

    if "--plot" in argv:
        import matplotlib.pyplot as plt

        th = times / HOUR
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4))
        ax1.plot(th, [float(air(t, *app.climate)) for t in times], "k:",
                 label="air")
        ax1.plot(th, T, label="asphalt surface")
        ax1.plot(th, T_i, label="asphalt bottom")
        ax1.set_xlabel("t [h]")
        ax1.set_ylabel("T [C]")
        ax1.legend(fontsize=8)
        ax2.plot(th, s / 1e6, label="WLF shift")
        ax2.plot(th, r20.outputs["stress"] / 1e6, "--", label="law at 20 C")
        ax2.set_xlabel("t [h]")
        ax2.set_ylabel("sigma_xx at the surface [MPa]")
        ax2.legend(fontsize=8)
        plt.tight_layout()
        plt.show()


if __name__ == "__main__":
    main(sys.argv[1:])
