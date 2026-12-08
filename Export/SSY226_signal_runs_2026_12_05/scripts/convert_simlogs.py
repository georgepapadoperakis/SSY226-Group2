"""
convert_simlogs.py  -  scan + convert the Simscape runs of RunThermalComparison(_EXTENDED)

Reads every Results/run_*/simlog_rule_*.mat DIRECTLY (no MATLAB needed), checks it, and writes
one compact 1 Hz file per run in the same format as Data/tuning_data_*.mat (struct 'resampled'
+ 'envTemp'), so the Python training scripts can read it.

Temperature and speed profile are taken from INSIDE the log (ambient air temperature and the
vehicle speed that the model actually used), not from the file name: the file names of the
batch do not carry the sign (T10 can be +10 or -10 degC).

Run (from the project folder; needs: pip install h5py numpy scipy matplotlib):
    python convert_simlogs.py                  # all runs
    python convert_simlogs.py --limit 3        # quick test on the 3 newest runs

Output in Data/converted/:
    tuning_data_m10_NEDC.mat      one file per run (m10 = -10 degC, p5 = +5 degC, 0 = 0 degC)
    scan_summary.csv              one line per run: checks, setpoint, energy, regime flag
    scan_overview.png             cabin air and battery temperature of all runs, per profile
Runtime: about 3-5 s per run.

NEW (29 Nov 2026): also converts the SIGNAL runs (forced NMPC-like inputs, no controller):
folders with a SIGNAL_RUN.txt (written by run_signal_runs.m) and a simlog_nmpc_*.mat.
They are saved as tuning_data_<temp>_SIG<seed>_<profile>.mat with profile "SIG<seed>_<profile>",
so a single signal run can be held out as a test set via TEST_PROFILES in train_param_nn.py.
Signal runs shorter than 3590 s (the 15 s test runs) are skipped.
"""
import argparse
import glob
import json
import os
import re
import sys

import h5py
import numpy as np
from scipy.io import savemat

# ----------------------------------------------------------------------------- settings
SETPOINT_C = 21.0
TRAIN_TEMP_RANGE = (-30.0, 0.0)          # heating scope used for training; outside = flagged
EXPECTED_VMAX = {"DriveCycle": 130.0, "NEDC": 120.0, "FTP75": 91.25, "HWFET": 96.4,
                 "US06": 129.2, "CLTC": 114.0, "ZeroSpeed": 0.0}   # km/h, to verify the profile

SIG = {   # name in the output file : (simlog path, conversion to the output unit)
    "motTmeasC":   ("Motor.Motor.M.T", lambda v: v - 273.15),
    "invTmeasC":   ("Inverter.Inverter.M.T", lambda v: v - 273.15),
    "dcdcTmeasC":  ("DCDC.DC_DC_Converter.M.T", lambda v: v - 273.15),
    "compPinMpa":  ("Compressor.Compressor.A.p", None),
    "compPoutMpa": ("Compressor.Compressor.B.p", None),
    "cabAirTmeasC": ("Cabin.Cabin_Air_Volume.T_I", lambda v: v - 273.15),
    "compNrpm":    ("Compressor.Compressor.omega", None),
    "cabAirMfIn":  ("Blower.Blower.mdot_A", None),
    "motPumpNrpm": ("Motor_Pump.Motor_Pump.omega", None),
    "batPumpNrpm": ("Battery_Pump.Battery_Pump.omega", None),
    "heaterQ":     ("Heater.Controlled_Heat_Flow_Rate_Source.S", None),
    "radFanrpm":   ("Radiator.Fan.omega", None),
    "motQmeas":    ("Motor.Controlled_Heat_Flow_Rate_Source.S", None),
    "invQmeas":    ("Inverter.Controlled_Heat_Flow_Rate_Source.S", None),
    "dcdcQmeas":   ("DCDC.Controlled_Heat_Flow_Rate_Source.S", None),
    "batImeas":    ("Battery.Current_Demand.i", None),
    "ambTC":       ("Cabin.Environment_Air.T", lambda v: v - 273.15),
    "clntHeaterTOut": ("Heater.Heater_Coolant_Volume.T_I", None),          # logged in degC
    "clntInvTOutK": ("Inverter.Coolant_Jacket.B.T", None),
    "vehSpeedKmh": ("Condenser_Evaporator.Ram_Pressure.V", None),
}
PACK_T = [f"Battery.Pack_{k}.Thermal_Model.Battery_Thermal_Mass.T" for k in range(1, 5)]
PACK_SOC = [f"Battery.Pack_{k}.Lithium_Cell_1RC.Em_table.SOC" for k in range(1, 5)]
WALLS = ["Cabin.Cabin_Heat_Transfer.Glass_Thermal_Mass.M.T",
         "Cabin.Cabin_Heat_Transfer.Doors_Thermal_Mass.M.T",
         "Cabin.Cabin_Heat_Transfer.Roof_Thermal_Mass.M.T"]
WALL_C = np.array([36.4 * 840, 75.0 * 500, 30.0 * 500])   # same weighting as validate_com_fig2
NEEDED = [p for p, _ in SIG.values()] + PACK_T + PACK_SOC + WALLS


# ----------------------------------------------------------------------------- reading
def _txt(ds):
    return ds[:].ravel().astype(np.uint16).tobytes().decode("utf-16-le")


def read_simlog(fn, wanted):
    """{path: (time, values)} for the wanted signals of a saved simscape.logging.Node."""
    with h5py.File(fn, "r") as f:
        c = f["#refs#/c"]
        T = c["sharedTimes"]
        times = {}
        for i in range(T["group"].shape[0]):
            g = int(f[T["group"][i, 0]][()].ravel()[0])
            times[g] = f[T["times"][i, 0]][()].ravel()
        S = c["series"]
        want, out = set(wanted), {}
        for i in range(S["path"].shape[0]):
            p = _txt(f[S["path"][i, 0]])
            if p in want:
                g = int(f[S["group"][i, 0]][()].ravel()[0])
                out[p] = (times[g], f[S["values"][i, 0]][()].ravel())
    return out


def profile_from_name(base):
    # ORIG m = re.match(r"^simlog_rule_Tp?\d+(?:_(.+))?$", base)
    m = re.match(r"^simlog_(?:rule|nmpc)_Tp?\d+(?:_(.+))?$", base)   # NEW: also nmpc (signal runs)
    return (m.group(1) if m and m.group(1) else "DriveCycle") if m else None


def temp_tag(T):
    T = int(round(T))
    return f"m{-T}" if T < 0 else (f"p{T}" if T > 0 else "0")


# ----------------------------------------------------------------------------- one run
def signal_seed(fn):
    """NEW: seed of a signal run (from SIGNAL_RUN.txt next to the simlog), or None for a normal run."""
    txt = os.path.join(os.path.dirname(fn), "SIGNAL_RUN.txt")
    if not os.path.isfile(txt):
        return None
    m = re.search(r"seed\s+(\d+)", open(txt, encoding="utf-8", errors="ignore").read())
    return int(m.group(1)) if m else 0


def convert(fn):
    base = os.path.splitext(os.path.basename(fn))[0]
    prof = profile_from_name(base)
    D = read_simlog(fn, NEEDED)
    missing = [p for p in NEEDED if p not in D]
    if missing:
        raise ValueError(f"missing signals: {missing[:4]}{' ...' if len(missing) > 4 else ''}")
    t_end = min(D[p][0][-1] for p in NEEDED)
    tt = np.arange(0, np.floor(t_end) + 1)                   # 1 Hz grid
    at = lambda p: np.interp(tt, D[p][0], D[p][1])
    r = {}
    for name, (p, conv) in SIG.items():
        v = at(p)
        r[name] = conv(v) if conv else v
    r["batTmeasC"] = np.mean([at(p) for p in PACK_T], 0) - 273.15
    r["batSocMeas"] = np.mean([at(p) for p in PACK_SOC], 0)
    r["cabIntTInK"] = np.stack([at(p) for p in WALLS], 1) @ WALL_C / WALL_C.sum()
    r["vehSpeedMs"] = r["vehSpeedKmh"] / 3.6
    r["t_resampled"] = tt
    Tamb = float(np.median(r["ambTC"]))
    return base, prof, Tamb, r


def checks(prof, Tamb, r):
    """Per-run scan: completeness, profile verification, comfort, energy, regime."""
    t = r["t_resampled"]
    cab = r["cabAirTmeasC"]
    reach = np.where(cab >= SETPOINT_C - 1.0)[0]
    vmax = float(r["vehSpeedKmh"].max())
    if prof in EXPECTED_VMAX:
        exp = EXPECTED_VMAX[prof]
    elif prof and prof.startswith("CONST"):
        exp = float(prof[5:])
    else:
        exp = np.nan
    prof_ok = bool(np.isfinite(exp) and abs(vmax - exp) <= 1.0) if np.isfinite(exp) else None
    nan = int(sum(np.isnan(v).sum() for k, v in r.items() if isinstance(v, np.ndarray)))
    heater_kWh = float(np.trapezoid(r["heaterQ"], t) / 3.6e6)
    regime = "train" if TRAIN_TEMP_RANGE[0] <= Tamb <= TRAIN_TEMP_RANGE[1] else (
        "warm (outside heating scope)" if Tamb > TRAIN_TEMP_RANGE[1] else "extreme cold")
    flags = []
    if t[-1] < 3590: flags.append("INCOMPLETE")
    if nan: flags.append("NaN")
    if prof_ok is False: flags.append("PROFILE MISMATCH")
    if len(reach) == 0: flags.append("setpoint not reached")
    return dict(T_amb_C=round(Tamb, 2), profile=prof, sim_end_s=float(t[-1]),
                vmax_kmh=round(vmax, 1), vmax_expected=exp, profile_ok=prof_ok,
                distance_km=round(float(np.trapezoid(r["vehSpeedMs"], t) / 1000), 2),
                t_setpoint_s=float(t[reach[0]]) if len(reach) else np.nan,
                cabin_end_C=round(float(cab[-1]), 2), cabin_min_after_1800s_C=round(float(cab[t >= 1800].min()), 2),
                battery_end_C=round(float(r["batTmeasC"][-1]), 2),
                heater_kWh=round(heater_kWh, 3), heater_on_share=round(float((r["heaterQ"] > 10).mean()), 3),
                comp_mean_rpm=round(float(r["compNrpm"].mean()), 0),
                pout_max_MPa=round(float(r["compPoutMpa"].max()), 3), nan_values=nan,
                regime=regime, flags="; ".join(flags) or "ok")


# ----------------------------------------------------------------------------- main
def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))   # paths relative to this script's folder
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("--results", default="Results", help="folder with run_* subfolders")
    ap.add_argument("--out", default=os.path.join("Data", "converted"))
    ap.add_argument("--limit", type=int, default=0, help="only the N newest runs (0 = all)")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.results, "run_*", "simlog_rule_*.mat")), key=os.path.getmtime)
    # NEW: add the signal runs (simlog_nmpc_* in folders that have a SIGNAL_RUN.txt)
    sig = [f for f in glob.glob(os.path.join(a.results, "run_*", "simlog_nmpc_*.mat")) if signal_seed(f) is not None]
    files = sorted(files + sig, key=os.path.getmtime)
    if not files:
        sys.exit(f"No {a.results}/run_*/simlog_rule_*.mat found (run from the project folder).")
    if a.limit:
        files = files[-a.limit:]
    os.makedirs(a.out, exist_ok=True)
    print(f"{len(files)} simlog files -> {a.out}")

    rows, kept, curves = [], {}, {}
    for i, fn in enumerate(files, 1):
        print(f"[{i}/{len(files)}] {os.path.relpath(fn, a.results)} ... ", end="", flush=True)
        try:
            base, prof, Tamb, r = convert(fn)
            c = checks(prof, Tamb, r)
            # ORIG key = (temp_tag(Tamb), prof)
            # ORIG out = os.path.join(a.out, f"tuning_data_{key[0]}_{prof}.mat")
            # NEW: signal runs get their own name and profile tag; short test runs are skipped
            seed = signal_seed(fn)
            if seed is not None:
                if r["t_resampled"][-1] < 3590:
                    print(f"signal run shorter than 3590 s, skipped")
                    continue
                prof = f"SIG{seed}_{prof}"
            key = (temp_tag(Tamb), prof)
            out = os.path.join(a.out, f"tuning_data_{key[0]}_{prof}.mat")
            dup = kept.get(key)
            # newest run wins (files are sorted oldest -> newest); the older one is reported
            savemat(out, {"resampled": {k: v for k, v in r.items()}, "envTemp": float(round(Tamb)),
                          "profile": prof, "source": os.path.relpath(fn, a.results).replace("\\", "/"),
                          "setpoint_C": SETPOINT_C}, do_compression=True)
            if dup:
                for row in rows:
                    if row["output"] == out:
                        row["flags"] += "; replaced by a newer run"
                        row["output"] = ""
            kept[key] = fn
            curves[key] = (r["t_resampled"], r["cabAirTmeasC"], r["batTmeasC"], Tamb, prof)
            rows.append(dict(source=os.path.relpath(fn, a.results), output=out, **c))
            print(f"{Tamb:+.0f} degC, {prof}: {c['flags']}")
        except Exception as e:
            rows.append(dict(source=os.path.relpath(fn, a.results), output="", flags=f"ERROR: {e}"))
            print(f"ERROR: {e}")

    # ---- summary table
    cols = ["source", "output", "T_amb_C", "profile", "regime", "flags", "sim_end_s", "vmax_kmh",
            "vmax_expected", "profile_ok", "distance_km", "t_setpoint_s", "cabin_end_C",
            "cabin_min_after_1800s_C", "battery_end_C", "heater_kWh", "heater_on_share",
            "comp_mean_rpm", "pout_max_MPa", "nan_values"]
    summ = os.path.join(a.out, "scan_summary.csv")
    with open(summ, "w", encoding="utf-8") as f:
        f.write(",".join(cols) + "\n")
        for row in rows:
            f.write(",".join(json.dumps(row.get(k, "")) if isinstance(row.get(k, ""), str)
                             else str(row.get(k, "")) for k in cols) + "\n")

    ok = [r for r in rows if r.get("output")]
    print(f"\n{len(ok)} runs converted, {sum(1 for r in rows if 'ERROR' in r['flags'])} errors.")
    for reg in ["train", "warm (outside heating scope)", "extreme cold"]:
        print(f"  {reg:30s} {sum(1 for r in ok if r.get('regime') == reg):4d} runs")
    bad = [r for r in ok if r["flags"] != "ok"]
    if bad:
        print("Runs with flags (see scan_summary.csv):")
        for r in bad:
            print(f"  {r['T_amb_C']:+6.1f} degC  {r['profile']:10s}  {r['flags']}")
    print(f"Saved {summ}")

    # ---- overview figure: per profile, cabin air and battery over time, coloured by ambient
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import cm, colors
        profs = sorted({k[1] for k in curves}, key=lambda p: (p != "DriveCycle", p))
        temps = [v[3] for v in curves.values()]
        norm = colors.Normalize(vmin=min(temps), vmax=max(temps))
        cmap = matplotlib.colormaps["Blues_r"] if hasattr(matplotlib, "colormaps") else cm.get_cmap("Blues_r")
        fig, ax = plt.subplots(2, len(profs), figsize=(3.2 * len(profs), 6.5), sharex=True, sharey="row",
                               squeeze=False, facecolor="#fcfcfb")
        for j, p in enumerate(profs):
            for (tag, pp), (t, cab, bat, Tamb, _) in sorted(curves.items(), key=lambda kv: kv[1][3]):
                if pp != p:
                    continue
                col = cmap(0.15 + 0.75 * norm(Tamb))
                ax[0, j].plot(t, cab, color=col, lw=1.1)
                ax[1, j].plot(t, bat, color=col, lw=1.1)
            ax[0, j].axhline(SETPOINT_C, color="#8a8a86", lw=0.8, ls=":")
            ax[0, j].set_title(p, fontsize=10, loc="left")
            ax[1, j].set_xlabel("Time (s)")
            for a_ in ax[:, j]:
                a_.grid(True, color="#e6e5e1", lw=0.6); a_.set_facecolor("#fcfcfb")
                a_.spines[["top", "right"]].set_visible(False)
        ax[0, 0].set_ylabel("Cabin air (°C)"); ax[1, 0].set_ylabel("Battery (°C)")
        sm = cm.ScalarMappable(norm=norm, cmap=cmap); sm.set_array([])
        fig.colorbar(sm, ax=ax, shrink=0.8, label="Ambient temperature (°C)")
        fig.suptitle("All runs: cabin air (top) and battery (bottom); dotted = 21 °C setpoint",
                     x=0.01, ha="left", fontsize=11)
        fig.savefig(os.path.join(a.out, "scan_overview.png"), dpi=120, facecolor=fig.get_facecolor(),
                    bbox_inches="tight")
        print(f"Saved {os.path.join(a.out, 'scan_overview.png')}")
    except Exception as e:
        print(f"(overview figure skipped: {e})")


if __name__ == "__main__":
    main()
