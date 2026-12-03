"""
check_labels_near_setpoint.py - do the cabin labels look different once the cabin is at 21 degC?

Reads Data/labels/id_labels.csv (from id_step3_fit.py, one row per 120 s window) and compares the
cabin parameters p1, p2, p8 for windows with the cabin air near the 21 degC setpoint against all
windows, separately for rule-based and signal runs. Also prints how often p2 sits at a search limit
(0.1 or 10): many windows at a limit mean p2 is not identifiable there.

    python check_labels_near_setpoint.py            # band 19..23 degC
    python check_labels_near_setpoint.py 20 22      # other band
"""
import csv
import os
import sys

import numpy as np

LO, HI = (float(sys.argv[1]), float(sys.argv[2])) if len(sys.argv) == 3 else (19.0, 23.0)
rows = list(csv.DictReader(open(os.path.join("Data", "labels", "id_labels.csv"), encoding="utf-8")))
cab = np.array([float(r["cabAirT"]) - 273.15 for r in rows])
T = np.array([float(r["T_amb_C"]) for r in rows])
sig = np.array([r["profile"].startswith("SIG") for r in rows])
P = {k: np.array([float(r[k]) for r in rows]) for k in ("p1", "p2", "p8")}
near = (cab >= LO) & (cab <= HI)


def line(name, m):
    if not m.any():
        return f"{name:34s} {0:6d}   (no windows)"
    lim = np.mean((P["p2"][m] <= 0.1001) | (P["p2"][m] >= 9.999)) * 100
    return (f"{name:34s} {m.sum():6d}   " + "  ".join(f"{np.median(P[k][m]):6.2f}" for k in ("p1", "p2", "p8"))
            + f"   {lim:5.0f} %")


print(f"Cabin labels, all windows vs. cabin air {LO:g}..{HI:g} degC (medians)\n")
print(f"{'':34s} {'windows':>6s}   {'p1':>6s}  {'p2':>6s}  {'p8':>6s}   p2 at limit")
for grp, g in (("all runs", np.ones_like(sig)), ("rule-based", ~sig), ("signal runs", sig)):
    print(line(f"{grp}: all windows", g))
    print(line(f"{grp}: cabin {LO:g}..{HI:g} degC", g & near))
print()
print(line(f"-7 degC, cabin {LO:g}..{HI:g} degC", (T == -7) & near))
print("\nFor reference: the original lookup gives p2 = 8..10 around 21 degC at -7 degC.")
