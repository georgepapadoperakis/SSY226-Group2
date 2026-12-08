r"""
check_ood_run.py - which network input left the training range in a closed-loop run?

get_tuneS uses the lookup table instead of the network whenever ANY input is outside the network's training
range (env_lo/env_hi in nn_<name>.mat). This script reads the run's Simscape log the same way convert_simlogs.py
does, builds the network inputs every second exactly as get_tuneS does (batI_avg = mean of the last 120 s) and
reports, per input, how often and from when it was outside the range.

Run from the repo folder:
    python train_30s\check_ood_run.py                                   (newest NMPC run, nn_george_30s_all_abd.mat)
    python train_30s\check_ood_run.py run_2026_12_05_16_21_16 george_30s_all_abd george_30s_all
"""
import glob
import os
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

REPO = Path(__file__).resolve().parent.parent
for d in (REPO, REPO / "Source Files", Path(__file__).resolve().parent):
    if (d / "convert_simlogs.py").exists():
        sys.path.insert(0, str(d))
        break
import convert_simlogs as CS                                      # same signal reading as the training data


def features(r):
    g = lambda k: np.asarray(r[k], float)
    I = g("batImeas")
    bavg = np.array([I[max(0, i - 119):i + 1].mean() for i in range(len(I))])
    return {
        "Tamb_C": g("ambTC"), "batT_C": g("batTmeasC"), "cabAirT_C": g("cabAirTmeasC"), "batI_avg": bavg,
        "p_in_bar": 10 * g("compPinMpa"), "p_out_bar": 10 * g("compPoutMpa"),
        "motT_C": g("motTmeasC"), "invT_C": g("invTmeasC"), "dcdcT_C": g("dcdcTmeasC"),
        "cabIntT_C": g("cabIntTInK") - 273.15, "SOC": g("batSocMeas"),
    }


def main():
    args = sys.argv[1:]
    if args and args[0].startswith("run_"):
        run = REPO / "Results" / args.pop(0)
    else:
        runs = sorted(d for d in glob.glob(str(REPO / "Results" / "run_*"))
                      if glob.glob(os.path.join(d, "simlog_nmpc_T*.mat")))
        if not runs:
            sys.exit("No Results\\run_* folder with simlog_nmpc_T*.mat")
        run = Path(runs[-1])
    nets = args or ["george_30s_all_abd", "george_30s_all"]
    log = sorted(glob.glob(str(run / "simlog_nmpc_T*.mat")))[0]
    print(f"Run: {run.name}   log: {os.path.basename(log)}  (reading, ~1 min) ...", flush=True)
    _, _, Tamb, r = CS.convert(log)
    F = features(r)
    t = np.asarray(r["t_resampled"], float)
    print(f"  {len(t)} s at {Tamb:+.0f} degC\n")
    for name in nets:
        f = REPO / f"nn_{name}.mat"
        if not f.exists():
            print(f"(skipped nn_{name}.mat: not found)\n")
            continue
        m = loadmat(str(f), squeeze_me=True)
        feats = [str(x) for x in np.atleast_1d(m["features"])]
        lo, hi = np.atleast_1d(m["env_lo"]).astype(float), np.atleast_1d(m["env_hi"]).astype(float)
        any_out = np.zeros(len(t), bool)
        print(f"nn_{name}.mat")
        print(f"  {'input':10s} {'run min':>8s} {'run max':>8s}   {'net range':>17s}   {'outside':>7s}  from")
        for k, n in enumerate(feats):
            if n not in F:
                print(f"  {n:10s} (not computed here)")
                continue
            v = F[n]
            out = (v < lo[k]) | (v > hi[k])
            any_out |= out
            first = f"t = {t[out][0]:.0f} s" if out.any() else ""
            flag = "  <--" if out.mean() > 0.05 else ""
            print(f"  {n:10s} {v.min():8.2f} {v.max():8.2f}   {lo[k]:7.2f} .. {hi[k]:7.2f}   {100 * out.mean():6.1f}%  "
                  f"{first}{flag}")
        print(f"  => outside on {100 * any_out.mean():.1f}% of the seconds (MATLAB gamma_log counts the same thing)\n")


if __name__ == "__main__":
    main()
