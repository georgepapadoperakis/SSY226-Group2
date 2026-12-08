r"""
plot_rmse_controllers.py - cabin-air RMSE vs the 21 degC setpoint for closed-loop runs (rule-based / NMPC / NN-NMPC).

Reads only Results\<run>\comparison_results.mat (small, fast). Two figures:
  fig_rmse_bars.png   RMSE over the whole run and after the warm-up (two panels, each with its own scale)
  fig_rmse_time.png   (a) cabin air temperature vs the setpoint, (b) RMSE in a moving 5-min window over time
plus rmse.csv with the numbers.

Run from the repo folder (default: the -7 degC WLTC runs: rule-based, NMPC with the table, NMPC with the 8p network):
    python train_30s\plot_rmse_controllers.py
    python train_30s\plot_rmse_controllers.py --T -7 --runs run_A run_B run_C --labels "Rule-based controller" "NMPC, linear interpolation" "NMPC, neural network"
"""
import argparse
import csv
import textwrap
import os
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

REPO = Path(__file__).resolve().parent.parent
RES = REPO / "Results"
SETPOINT = 21.0
DEFAULT_RUNS = ["run_2026_11_17_09_32_31", "run_2026_11_30_03_27_56", "run_2026_12_07_19_18_20"]
DEFAULT_LABELS = ["Rule-based controller", "NMPC, linear interpolation", "NMPC, neural network"]
# colour + dash per line (dash = second cue, so the lines can be told apart without colour)
STYLES = [dict(color="#8C8C8C", ls=(0, (4, 2)), hatch="//"),
          dict(color="#0072B2", ls="-", hatch=None),
          dict(color="#D55E00", ls=(0, (6, 1.5, 1.5, 1.5)), hatch=None),
          dict(color="#009E73", ls=(0, (1, 1.5)), hatch=None),
          dict(color="#CC79A7", ls=(0, (3, 1, 1, 1, 1, 1)), hatch=None)]
INK, INK2 = "#0b0b0b", "#52514e"


def load_cabin(folder, T):
    """Cabin air temperature on a 1-s grid (0..3600 s) from comparison_results.mat."""
    r = loadmat(str(RES / folder / "comparison_results.mat"), squeeze_me=True, struct_as_record=False)["results"]
    ctrl = r._fieldnames[0]                                   # 'rule' or 'nmpc'
    s = getattr(getattr(r, ctrl), f"T{abs(T)}")
    t, y = np.asarray(s.t_cabAir_C, float), np.asarray(s.T_cabAir_C, float)
    t, i = np.unique(t, return_index=True)
    tt = np.arange(0, min(3600, np.floor(t[-1])) + 1)
    return tt, np.interp(tt, t, y[i]), float(s.E_total_Wh)


def rmse(e):
    return float(np.sqrt(np.mean(e ** 2)))


def main():
    ap = argparse.ArgumentParser(description="Cabin-air RMSE of closed-loop runs")
    ap.add_argument("--T", type=int, default=-7, help="ambient temperature of the runs [degC]")
    ap.add_argument("--cycle", default="WLTC", help="drive cycle name for the titles")
    ap.add_argument("--runs", nargs="+", default=DEFAULT_RUNS, help="run folders in Results")
    ap.add_argument("--labels", nargs="+", default=None, help="legend names, one per run")
    ap.add_argument("--warmup", type=float, default=1000.0, help="end of the warm-up [s]")
    ap.add_argument("--window", type=float, default=300.0, help="moving RMSE window [s]")
    a = ap.parse_args()
    labels = a.labels or (DEFAULT_LABELS if a.runs == DEFAULT_RUNS else a.runs)
    if len(labels) != len(a.runs):
        raise SystemExit("give one --labels entry per run")
    out = RES / ("rmse_controllers_" + time.strftime("%Y_%m_%d_%H_%M"))
    os.makedirs(out, exist_ok=True)
    Tstr = f"{str(a.T).replace('-', '−')} °C"

    D = []
    for f, lab in zip(a.runs, labels):
        t, cab, E = load_cabin(f, a.T)
        e = cab - SETPOINT
        hit = np.nonzero(cab >= 20.0)[0]
        D.append(dict(lab=lab, t=t, cab=cab, e=e, E=E, all=rmse(e), after=rmse(e[t >= a.warmup]),
                      t20=float(t[hit[0]]) if hit.size else np.nan, folder=f))
        print(f"  {lab:28s} RMSE whole run {D[-1]['all']:5.2f} K   after {a.warmup:.0f} s {D[-1]['after']:5.2f} K   "
              f"({f})")

    plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})

    # ---- figure 1: bars, two panels with their own scale ----
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, key, ttl in ((axs[0], "all", f"(a) Whole run, 0–3600 s"),
                         (axs[1], "after", f"(b) After the warm-up, {a.warmup:.0f}–3600 s")):
        v = [d[key] for d in D]
        for i, (d, s) in enumerate(zip(D, STYLES)):
            ax.bar(i, d[key], 0.62, color=s["color"], alpha=0.6 if s["hatch"] else 0.95, hatch=s["hatch"],
                   edgecolor="white", lw=0.6)
            ax.text(i, d[key] + max(v) * 0.02, f"{d[key]:.2f} K", ha="center", va="bottom", fontsize=9.5, color=INK)
        ax.set_xticks(range(len(D)), [textwrap.fill(d["lab"], 14) for d in D], fontsize=9)
        ax.set_ylim(0, max(v) * 1.18)
        ax.set_ylabel("cabin-air RMSE vs 21 °C (K)")
        ax.set_title(ttl, fontsize=10.5)
        ax.grid(axis="y", color="0.92", lw=0.6); ax.set_axisbelow(True)
    fig.suptitle(f"Cabin comfort at {Tstr}, {a.cycle}: RMSE of the cabin air temperature vs the 21 °C setpoint",
                 fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_rmse_bars.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)

    # ---- figure 2: over time ----
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True, gridspec_kw=dict(height_ratios=[1, 1]))
    n = int(a.window)
    order = sorted(range(len(D)), key=lambda i: 1 if i == 0 else 0)     # rule-based (first) drawn on top
    for i in order:
        d, s = D[i], STYLES[i]
        a1.plot(d["t"], d["cab"], color=s["color"], ls=s["ls"], lw=1.4, zorder=3 if i == 0 else 2)
        k = np.ones(n) / n
        mov = np.sqrt(np.convolve(d["e"] ** 2, k, mode="same"))
        a2.plot(d["t"], mov, color=s["color"], ls=s["ls"], lw=1.4, zorder=3 if i == 0 else 2)
    a1.axhline(SETPOINT, color=INK2, ls=(0, (1, 2)), lw=0.9)
    a1.text(40, SETPOINT + 0.6, "setpoint 21 °C", ha="left", va="bottom", fontsize=9, color=INK2)
    a1.set_ylabel("cabin air (°C)")
    a1.set_title("(a) Cabin air temperature", fontsize=10.5)
    a2.set_yscale("log")
    a2.set_ylabel(f"RMSE in a moving {a.window / 60:.0f}-min window (K)")
    a2.set_xlabel("Time (s)")
    a2.set_title(f"(b) Cabin-air error over time (log scale)", fontsize=10.5)
    for ax in (a1, a2):
        ax.axvline(a.warmup, color=INK2, ls=(0, (3, 3)), lw=0.8)
        ax.grid(color="0.92", lw=0.6)
        ax.set_xlim(0, 3600)
    a2.text(a.warmup + 20, a2.get_ylim()[1] * 0.6, "end of warm-up", fontsize=9, color=INK2, va="top")
    h = [Line2D([], [], color=STYLES[i]["color"], ls=STYLES[i]["ls"], lw=2,
                label=f"{D[i]['lab']}  (RMSE {D[i]['all']:.2f} K, after warm-up {D[i]['after']:.2f} K)")
         for i in range(len(D))]
    fig.suptitle(f"Cabin comfort at {Tstr}, {a.cycle}", y=0.995, fontsize=11)
    fig.legend(handles=h, loc="upper center", ncol=1, frameon=False, bbox_to_anchor=(0.5, 0.965), fontsize=9.5)
    fig.tight_layout(rect=(0, 0, 1, 0.885))
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig_rmse_time.{ext}", dpi=200 if ext == "png" else None)
    plt.close(fig)

    with open(out / "rmse.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["controller", "run", "T_amb_C", "cycle", "rmse_whole_K", f"rmse_after_{a.warmup:.0f}s_K",
                    "t_to_20C_s", "E_total_Wh"])
        for d in D:
            w.writerow([d["lab"], d["folder"], a.T, a.cycle, f"{d['all']:.3f}", f"{d['after']:.3f}",
                        f"{d['t20']:.0f}", f"{d['E']:.0f}"])
    print(f"\nSaved fig_rmse_bars.png, fig_rmse_time.png, rmse.csv in {out}")


if __name__ == "__main__":
    main()
