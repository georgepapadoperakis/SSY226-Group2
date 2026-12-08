r"""
plot_nn_vs_original_nmpc.py - closed loop: the NMPC FED BY THE TRAINED NETWORK vs the ORIGINAL NMPC (lookup table).

Every line in the plots is an NMPC run, except one thin grey dashed rule-based line kept as a reference
(leave it out with --no-rule).  Abdirahman's rule-based runs are not drawn here: they are training data, not a
controller (plot_vs_original_nmpc.py still draws them).

Which runs:
  * -7 degC WLTC: the runs that are already in the -7 table (table2_T7.txt):
        original NMPC           run_2026_11_30_03_27_56
        NN, 21 degC selection   run_2026_11_30_21_26_29
        NN, 30 s, cabin         run_2026_12_01_20_26_17
        NN, 30 s, all 11        run_2026_12_03_12_57_24
        NN, all 11, ABD data    run_2026_12_05_16_21_16   (left out by default: it used the table 98 % of the time)
  * every network run that run_scenarios wrote into Results\scenarios.csv with status ok
  * runs you started by hand: --run <network name> <run folder>

A scenario (temperature, drive cycle) is plotted only if it has at least one NMPC + network run.
Scenarios without one are listed at the end with the MATLAB command that makes the run.

Usage (from the repo folder; reads the Simscape logs, about 1 min per run; nothing is changed):
    python train_30s\plot_nn_vs_original_nmpc.py
    python train_30s\plot_nn_vs_original_nmpc.py --run george_30s_all_abd_nmpc run_2026_12_07_12_00_00
    python train_30s\plot_nn_vs_original_nmpc.py --nets george_30s_all george_30s_all_abd_nmpc
    python train_30s\plot_nn_vs_original_nmpc.py --no-rule
Writes Results\nn_vs_original_nmpc_<date>\ : nn_vs_nmpc_<T>_<cycle>.png/.pdf, summary_WLTC.png/.pdf, summary.csv
"""
import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parent.parent
for d in (REPO, REPO / "Source Files", Path(__file__).resolve().parent):
    if (d / "convert_simlogs.py").exists():
        sys.path.insert(0, str(d))
        break
import convert_simlogs as CS                                     # same signal reading as the training data

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
except ImportError:
    sys.exit("matplotlib is missing: python -m pip install matplotlib")

RES = REPO / "Results"
WLTC = "DriveCycle"
CYCLE_NAME = {WLTC: "WLTC"}
SETPOINT = 21.0
PAPER = {-5: (2280, 1820), -7: (2570, 1900), -10: (3020, 2180)}           # Table 2: rule, NMPC [Wh]

# -7 degC WLTC runs that exist already (matched to table2_T7.txt by their energies)
REF_M7 = {"rule": "run_2026_11_17_09_32_31", "interp": "run_2026_11_30_03_27_56"}
NN_M7 = {"george": "run_2026_11_30_21_26_29",
         "george_30s": "run_2026_12_01_20_26_17",
         "george_30s_all": "run_2026_12_03_12_57_24",
         "george_30s_all_abd": "run_2026_12_05_16_21_16"}
FB_M7 = {"george_30s_all_abd": 98.2}                             # measured table fallback [% of steps]
DEFAULT_SKIP = {"george_30s_all_abd"}                            # ran on the table 98 % of the time

# line styles: colour + dash pattern (the dash is the second cue, so the lines can be told apart without colour)
NMPC = dict(color="#0072B2", ls="-", lw=1.7, label="NMPC, original (lookup table)")
RULE = dict(color="#8C8C8C", ls=(0, (4, 2)), lw=1.0, label="Rule-based (reference)")
NET = {"george_30s_all_abd_nmpc": ("NMPC + NN: all 11, rule-based + signals, NMPC cabin", "#D55E00", "-"),
       "george": ("NMPC + NN: 21 °C selection", "#009E73", (0, (6, 2))),
       "george_30s": ("NMPC + NN: 30 s, cabin", "#CC79A7", (0, (6, 2, 1, 2))),
       "george_30s_all": ("NMPC + NN: 30 s, all 11", "#E69F00", (0, (1, 1.5))),
       "george_30s_all_abd": ("NMPC + NN: all 11, ABD data", "#56B4E9", (0, (3, 1, 1, 1, 1, 1)))}
NET_ORDER = list(NET)
EXTRA_COLOURS = ["#000000", "#999933", "#882255"]


def net_style(name, fb):
    if name in NET:
        lab, c, ls = NET[name]
    else:                                                        # a network not in the list above
        c = EXTRA_COLOURS[sum(map(ord, name)) % len(EXTRA_COLOURS)]
        lab, ls = f"NMPC + NN: {name}", (0, (2, 1))
    if np.isfinite(fb) and fb >= 1:
        lab += f" (table {fb:.0f} % of steps)"
    return dict(color=c, ls=ls, lw=1.5, label=lab)


def tstr(T):
    return f"{str(T).replace('-', '−')} °C"


# ----------------------------------------------------------------------------- which runs
def parse_simlog_name(folder):
    """(T, cycle) of an NMPC run folder, from the name of its simlog file."""
    for f in sorted((RES / folder).glob("simlog_nmpc_*.mat")):
        m = re.match(r"^simlog_nmpc_T(p?)(\d+)(?:_(.+))?\.mat$", f.name)
        if m:
            T = int(m.group(2)) * (1 if m.group(1) else -1)
            return T, (m.group(3) or WLTC)
    return None


def scenarios(args):
    """{(T, cycle): {'rule': folder, 'interp': folder, 'nets': {name: (folder, fallback_pct)}}}"""
    S = {(-7, WLTC): dict(REF_M7, nets={k: (v, FB_M7.get(k, np.nan)) for k, v in NN_M7.items()})}
    f = RES / "scenarios.csv"
    if f.exists():
        for row in csv.DictReader(open(f, encoding="utf-8")):
            if row.get("status", "").strip() != "ok" or row.get("folder", "-") == "-":
                continue
            s = S.setdefault((int(float(row["T_amb_C"])), row["cycle"]), {"nets": {}})
            c = row["controller"]
            if c in ("rule", "interp"):
                s[c] = row["folder"]
            else:
                try:
                    fb = float(row["fallback_pct"])
                except ValueError:
                    fb = np.nan
                s["nets"][row["sched_mode"]] = (row["folder"], fb)
    for name, folder in args.run or []:
        tc = parse_simlog_name(folder)
        if tc is None:
            sys.exit(f"--run {name} {folder}: no simlog_nmpc_*.mat in Results\\{folder}")
        S.setdefault(tc, {"nets": {}})["nets"][name] = (folder, np.nan)
        print(f"added by hand: {name} at {tstr(tc[0])} {CYCLE_NAME.get(tc[1], tc[1])} -> {folder}")
    keep = (lambda n: n in args.nets) if args.nets else (lambda n: n not in DEFAULT_SKIP or args.all)
    for s in S.values():
        s["nets"] = {n: v for n, v in s["nets"].items() if keep(n)}
    return dict(sorted(S.items()))


# ----------------------------------------------------------------------------- reading
def sim_file(folder, ctrl, T, cycle):
    tag = f"T{abs(T)}" if T <= 0 else f"Tp{T}"
    sfx = "" if cycle == WLTC else "_" + cycle
    f = RES / folder / f"simlog_{ctrl}_{tag}{sfx}.mat"
    return f if f.exists() else None


def energy(folder, ctrl, T):
    """[compressor, heater, blower, pumps, fan, total] Wh from comparison_results.mat (as make_fig4)."""
    try:
        r = loadmat(str(RES / folder / "comparison_results.mat"), squeeze_me=True, struct_as_record=False)["results"]
        s = getattr(getattr(r, ctrl), f"T{abs(T)}")
        return np.array([s.E_comp_Wh, s.E_heater_Wh, s.E_blower_Wh, s.E_pump_motor_Wh + s.E_pump_bat_Wh,
                         s.E_fan_Wh, s.E_total_Wh], float)
    except Exception:
        return np.full(6, np.nan)


def read_run(folder, ctrl, T, cycle):
    f = sim_file(folder, ctrl, T, cycle)
    if f is None:
        print(f"  (no simlog_{ctrl} for {tstr(T)} {cycle} in {folder})")
        return None
    print(f"  reading {folder}\\{f.name} ...", flush=True)
    r = CS.convert(str(f))[3]
    g = lambda k: np.asarray(r[k], float)
    d = dict(t=g("t_resampled"), cab=g("cabAirTmeasC"), bat=g("batTmeasC"), mot=g("motTmeasC"),
             inv=g("invTmeasC"), pin=10 * g("compPinMpa"), pout=10 * g("compPoutMpa"), comp=g("compNrpm"),
             blow=g("cabAirMfIn"), E=energy(folder, ctrl, T), folder=folder)
    d["rmse"] = float(np.sqrt(np.nanmean((d["cab"] - SETPOINT) ** 2)))
    hit = np.nonzero(d["cab"] >= 20.0)[0]
    d["t20"] = float(d["t"][hit[0]]) if hit.size else np.nan
    return d


# ----------------------------------------------------------------------------- figures
def style():
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 9.5,
                         "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def scenario_figure(T, cycle, lines, out):
    """lines: list of (data, style dict, zorder), drawn in that order."""
    style()
    P = [("cab", "(a) Cabin air temperature", "°C"), ("bat", "(b) Battery temperature", "°C"),
         ("mot", "(c) Motor temperature", "°C"), ("inv", "(d) Inverter temperature", "°C"),
         ("pin", "(e) Low-side pressure $p_\\mathrm{in}$", "bar"),
         ("pout", "(f) High-side pressure $p_\\mathrm{out}$", "bar"),
         ("comp", "(g) Compressor speed", "rpm"), ("blow", "(h) Blower air flow", "kg/s")]
    fig, axs = plt.subplots(4, 2, figsize=(11, 11.8), sharex=True)
    for ax, (k, title, unit) in zip(axs.ravel(), P):
        thin = 0.6 if k in ("comp", "blow") else 1.0             # the actuator signals are noisy
        for d, s, z in lines:
            ax.plot(d["t"], d[k], color=s["color"], ls=s["ls"], lw=s["lw"] * thin, zorder=z)
        if k == "cab":
            ax.axhline(SETPOINT, color="0.25", ls=(0, (1, 2)), lw=0.9, zorder=1)
        if k == "bat":
            ax.axhline(15.0, color="0.6", ls=(0, (1, 2)), lw=0.8, zorder=1)
        ax.set_title(title, fontsize=10)
        ax.set_ylabel(unit)
        ax.grid(color="0.92", lw=0.6)
    for ax in axs[-1]:
        ax.set_xlabel("Time (s)")
        ax.set_xlim(0, 3600)
    handles = [Line2D([], [], color=s["color"], ls=s["ls"], lw=s["lw"] + 0.5, label=s["label"]) for _, s, _ in lines]
    fig.legend(handles=handles, loc="upper center", ncol=2, frameon=False, bbox_to_anchor=(0.5, 1.0),
               fontsize=9, handlelength=3.2)
    fig.suptitle(f"Closed loop at {tstr(T)}, {CYCLE_NAME.get(cycle, cycle)}: "
                 f"NMPC with network parameters vs original NMPC", y=0.925, fontsize=11)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.89, bottom=0.05, hspace=0.32, wspace=0.18)
    base = out / f"nn_vs_nmpc_{'m' if T < 0 else 'p'}{abs(T)}_{cycle}"
    for ext in ("png", "pdf"):
        fig.savefig(f"{base}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {base.name}.png / .pdf")


def summary_figure(rows, out):
    W = [r for r in rows if r["cycle"] == WLTC]
    temps = sorted({r["T"] for r in W}, reverse=True)
    if not temps:
        return
    keys = []
    for r in W:                                                  # order: rule, original, networks
        if r["key"] not in keys:
            keys.append(r["key"])
    keys.sort(key=lambda k: (k != "rule", k != "interp", NET_ORDER.index(k) if k in NET_ORDER else 99))
    sty = {r["key"]: r["style"] for r in W}
    style()
    fig, axs = plt.subplots(1, 3, figsize=(max(12.5, 3 * len(keys) * len(temps) * 0.55), 4.3))
    bw = 0.84 / len(keys)
    x = np.arange(len(temps))
    for a, (col, title, unit) in zip(axs, [("E_total", "Total energy", "Wh"),
                                           ("rmse", "Cabin-air RMSE vs 21 °C", "K"),
                                           ("t20", "Cabin first at 20 °C", "s")]):
        top = np.nanmax([r[col] for r in W] + [1])
        for i, k in enumerate(keys):
            for j, T in enumerate(temps):
                v = next((r[col] for r in W if r["T"] == T and r["key"] == k), None)
                xx = x[j] + (i - (len(keys) - 1) / 2) * bw
                if v is None or not np.isfinite(v):
                    a.text(xx, top * 0.02, "not run", rotation=90, ha="center", va="bottom", fontsize=7, color="0.45")
                    continue
                s = sty[k]
                a.bar(xx, v, bw * 0.9, color=s["color"], alpha=0.55 if k == "rule" else 0.95,
                      hatch="//" if k == "rule" else None, edgecolor="white", lw=0.5)
        if col == "E_total":
            for j, T in enumerate(temps):
                if T in PAPER:
                    a.plot([x[j] - 0.45, x[j] + 0.45], [PAPER[T][0]] * 2, color="0.15", lw=1.1, ls="--")
                    a.plot([x[j] - 0.45, x[j] + 0.45], [PAPER[T][1]] * 2, color="0.15", lw=1.1)
        a.set_xlim(-0.5, len(temps) - 0.5)                         # keeps the "not run" labels inside
        a.set_xticks(x, [tstr(T) for T in temps])
        a.set_title(title, fontsize=10)
        a.set_ylabel(unit)
        a.grid(axis="y", color="0.92", lw=0.6)
        a.set_axisbelow(True)
    h = [plt.Rectangle((0, 0), 1, 1, facecolor=sty[k]["color"], alpha=0.55 if k == "rule" else 0.95,
                       hatch="//" if k == "rule" else None, edgecolor="white") for k in keys]
    lab = [sty[k]["label"] for k in keys]
    h += [Line2D([], [], color="0.15", ls="--", lw=1.1), Line2D([], [], color="0.15", lw=1.1)]
    lab += ["Paper Table 2, rule-based", "Paper Table 2, NMPC"]
    fig.legend(h, lab, loc="upper center", ncol=3, frameon=False, bbox_to_anchor=(0.5, 1.12), fontsize=8.5)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.86, bottom=0.1, wspace=0.3)
    for ext in ("png", "pdf"):
        fig.savefig(str(out / f"summary_WLTC.{ext}"), dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print("  saved summary_WLTC.png / .pdf")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="NMPC + network vs original NMPC, closed loop")
    ap.add_argument("--run", nargs=2, action="append", metavar=("NETWORK", "FOLDER"),
                    help="add a network run started by hand, e.g. --run george_30s_all_abd_nmpc run_2026_12_07_12_00_00")
    ap.add_argument("--nets", nargs="+", help="show only these networks (SCHED_MODE names)")
    ap.add_argument("--all", action="store_true", help="also show george_30s_all_abd (98 %% table fallback)")
    ap.add_argument("--no-rule", action="store_true", help="leave out the rule-based reference line")
    ap.add_argument("--out", help="output folder (default Results\\nn_vs_original_nmpc_<date>)")
    args = ap.parse_args()

    S = scenarios(args)
    todo = {k: v for k, v in S.items() if v["nets"] and "interp" in v}
    missing = [k for k, v in S.items() if not v["nets"] and "interp" in v]
    if not todo:
        sys.exit("No scenario has both an NMPC + network run and an original-NMPC run.")
    out = Path(args.out) if args.out else RES / ("nn_vs_original_nmpc_" + time.strftime("%Y_%m_%d_%H_%M"))
    os.makedirs(out, exist_ok=True)

    rows = []
    for (T, cycle), F in todo.items():
        print(f"\n{tstr(T)}, {CYCLE_NAME.get(cycle, cycle)}:", flush=True)
        d = read_run(F["interp"], "nmpc", T, cycle)
        if d is None:
            continue
        runs = [("interp", "interp", d, NMPC, 2)]
        for name in sorted(F["nets"], key=lambda n: NET_ORDER.index(n) if n in NET_ORDER else 99):
            folder, fb = F["nets"][name]
            dn = read_run(folder, "nmpc", T, cycle)
            if dn is not None:
                runs.append((name, name, dn, net_style(name, fb), 4 if name == NET_ORDER[0] else 3))
                runs[-1][2]["fb"] = fb
        if "rule" in F and not args.no_rule:
            dr = read_run(F["rule"], "rule", T, cycle)
            if dr is not None:
                runs.insert(0, ("rule", "-", dr, RULE, 5))         # thin, on top, so it is never hidden
        if not any(k not in ("rule", "interp") for k, *_ in runs):
            print("  no network run could be read, skipped")
            continue
        lines = sorted(((d_, s, z) for _, _, d_, s, z in runs), key=lambda L: L[2])   # draw order = zorder
        scenario_figure(T, cycle, lines, out)
        for key, mode, d_, s, _ in runs:
            rows.append(dict(T=T, cycle=cycle, key=key, mode=mode, style=s, folder=d_["folder"],
                             fb=d_.get("fb", np.nan), E=d_["E"], E_total=d_["E"][5], rmse=d_["rmse"], t20=d_["t20"]))

    summary_figure(rows, out)
    with open(out / "summary.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["T_amb_C", "cycle", "controller", "sched_mode", "folder", "table_fallback_pct",
                    "E_compressor_Wh", "E_heater_Wh", "E_blower_pumps_fan_Wh", "E_total_Wh",
                    "saving_vs_rule_pct", "energy_vs_original_nmpc_pct", "cabin_rmse_K", "t_to_20C_s"])
        for r in rows:
            same = [q for q in rows if q["T"] == r["T"] and q["cycle"] == r["cycle"]]
            ref_rule = next((q["E_total"] for q in same if q["key"] == "rule"), np.nan)
            ref_nmpc = next((q["E_total"] for q in same if q["key"] == "interp"), np.nan)
            E = r["E"]
            pct = lambda a, b: f"{100 * (a / b - 1):+.1f}" if np.isfinite(a) and np.isfinite(b) else ""
            w.writerow([r["T"], CYCLE_NAME.get(r["cycle"], r["cycle"]), r["style"]["label"], r["mode"], r["folder"],
                        f"{r['fb']:.1f}" if np.isfinite(r["fb"]) else "",
                        f"{E[0]:.0f}", f"{E[1]:.0f}", f"{E[2] + E[3] + E[4]:.0f}", f"{E[5]:.0f}",
                        f"{100 * (1 - r['E_total'] / ref_rule):.1f}" if np.isfinite(ref_rule) else "",
                        "" if r["key"] == "interp" else pct(r["E_total"], ref_nmpc),
                        f"{r['rmse']:.2f}", f"{r['t20']:.0f}" if np.isfinite(r["t20"]) else "never"])
    print("\n" + open(out / "summary.csv", encoding="utf-8").read())
    print(f"Saved in {out}")

    if missing:
        print("\nNo NMPC + network run yet (only rule-based / original NMPC) at:")
        for T, cycle in missing:
            print(f"  {tstr(T)}, {CYCLE_NAME.get(cycle, cycle)}")
        print("Make them in MATLAB, e.g. for the WLTC temperatures of priority 1:\n"
              "  >> run_scenarios(1, {'george_30s_all_abd_nmpc'})\n"
              "(rule-based and original NMPC are already done there and are skipped)")


if __name__ == "__main__":
    main()
