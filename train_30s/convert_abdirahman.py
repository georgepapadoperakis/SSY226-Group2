r"""
convert_abdirahman.py - Abdirahman's rule-based runs -> our format (Data/converted style)

His files (branch abdirxgeorgos, training_data/rule_based/training_data_rule_T<|T|>_<CYCLE>.mat, struct
'trainingData') are written as tuning_data_<temp>_ABD_<CYCLE>.mat (struct 'resampled'), so our scripts can read
them. The signals are mapped exactly as his own loader (gamma_net.load_new_profile) reads them:
  cabin interior  = his m*cp-weighted wall temperature (cabIntTw_C)
  supervisor      = inverter coolant INLET temperature (clntInvTin_C) and heater coolant outlet (heaterClntTout_C)

Run from the repo folder, after unzipping his data into Data\abdirahman\ :
    python train_30s\convert_abdirahman.py
Reads   Data/abdirahman/**/training_data_rule_T*_*.mat
Writes  Data/converted_abd/tuning_data_m10_ABD_WLTCHW.mat, ...   (Data/converted is not touched)
"""
import glob
import os
import re
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat, savemat

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "Data" / "abdirahman"
OUT = REPO / "Data" / "converted_abd"
C2K = 273.15
WALL_C = np.array([36.4 * 840, 75.0 * 500, 30.0 * 500])      # glass, doors, roof (same as convert_simlogs.py)


def temp_tag(T):
    T = int(round(T))
    return "0" if T == 0 else (f"m{-T}" if T < 0 else f"p{T}")


def convert(path):
    d = loadmat(path, squeeze_me=True, struct_as_record=False)["trainingData"]
    f = lambda name: np.asarray(getattr(d, name), float).ravel()
    has = lambda name: name in d._fieldnames and np.isfinite(f(name)).all()
    Tamb = float(d.T_amb_C)
    t = f("t_s")
    N = len(t)
    if has("cabIntTw_C"):
        cab_int_C = f("cabIntTw_C")
    else:                                                  # older exports: weight the three walls ourselves
        cab_int_C = np.stack([f("glassT_C"), f("doorsT_C"), f("roofT_C")], 1) @ WALL_C / WALL_C.sum()
    r = {
        "t_resampled": t,
        "motTmeasC": f("motT_C"), "invTmeasC": f("invT_C"), "dcdcTmeasC": f("dcdcT_C"),
        "batSocMeas": f("batSoc"), "batTmeasC": f("batT_C"),
        "compPinMpa": f("compPin_MPa"), "compPoutMpa": f("compPout_MPa"),
        "cabIntTInK": cab_int_C + C2K, "cabAirTmeasC": f("cabAirT_C"),
        "compNrpm": f("compNrpm"), "cabAirMfIn": f("cabAirMfIn_kgs"),
        "motPumpNrpm": f("motPumpNrpm"), "batPumpNrpm": f("batPumpNrpm"),
        "heaterQ": f("heaterQ_W"), "radFanrpm": f("radFanrpm"),
        "motQmeas": f("motQgen_W"), "invQmeas": f("invQgen_W"), "dcdcQmeas": f("dcdcQgen_W"),
        "batImeas": f("batI_A"),
        "clntHeaterTOut": f("heaterClntTout_C"),            # degC, as in our files
        "clntInvTOutK": f("clntInvTin_C") + C2K,            # his supervisor input (inlet), in K
        "vehSpeedKmh": f("vehSpeed_kmh"), "vehSpeedMs": f("vehSpeed_kmh") / 3.6,
        "ambTC": np.full(N, Tamb),
    }
    cycle = str(d.cycle)
    return Tamb, cycle, r


def main():
    files = sorted(glob.glob(str(SRC / "**" / "training_data_rule_T*_*.mat"), recursive=True))
    if not files:
        sys.exit(f"No files training_data_rule_T*_*.mat under {SRC}. Unzip his data there first.")
    os.makedirs(OUT, exist_ok=True)
    print(f"Converting {len(files)} runs from {SRC}")
    for p in files:
        Tamb, cycle, r = convert(p)
        bad = [k for k, v in r.items() if not np.isfinite(v).all()]
        if bad:
            print(f"  WARNING {os.path.basename(p)}: NaN in {bad}")
        prof = f"ABD_{cycle}"
        out = OUT / f"tuning_data_{temp_tag(Tamb)}_{prof}.mat"
        savemat(str(out), {"resampled": r, "envTemp": float(round(Tamb)), "profile": prof,
                           "source": "abdirxgeorgos:training_data/rule_based/" + os.path.basename(p)})
        print(f"  {os.path.basename(p):36s} -> {out.name}   ({Tamb:+.0f} degC, {cycle}, {r['t_resampled'][-1]:.0f} s)")
    print(f"\nDone: {len(files)} files in {OUT}")


if __name__ == "__main__":
    main()
