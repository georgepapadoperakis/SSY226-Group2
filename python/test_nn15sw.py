"""
Test of the trained network nn15sw (models/nn15sw/), no MATLAB needed (about 1 min):

 1. Open loop: 30-s horizon RMSE on the unseen rule-based WLTC runs at -1/-3/-8/-11 C.
 2. Closed loop: 30-s horizon RMSE on the NMPC's own runs at -6/-8/-11/-13 C (data_cache/CNN15SW_*, made from the runs
    in ../Results/run_*_WLTCHW_nmpc-nn15sw/ when you have run the NMPC yourself; newer runs replace the cached ones).
 3. Cabin-air tracking of those NMPC runs (setpoint 21 C).

30-s horizon RMSE = every 30 s the COM starts from the true Simscape (HFM) state and predicts 30 s ahead (the NMPC horizon)
with the gamma from the network, the inputs that were applied and the true disturbances; error at every second.

    python test_nn15sw.py
"""
import numpy as np, torch
from gamma_freerun import *

torch.set_grad_enabled(False)
H, SP = 30, 21.0
ST = [("T_cair", 8, 1.0), ("T_cint", 7, 1.0), ("T_b", 4, 1.0), ("T_mot", 0, 1.0), ("T_inv", 1, 1.0),
      ("T_dcdc", 2, 1.0), ("p_in", 5, 1e5), ("p_out", 6, 1e5)]            # (name, state index, unit): K and bar
net, norm = load_gamma15()
com_torch.set_fixes(True, **K_CAL)                                        # the fixed COM
out = []


def say(s=""):
    print(s); out.append(s)


def rmse(errs):
    r = torch.cat(errs).double().pow(2).mean((0, 1)).sqrt()
    return [float(r[i]) / u for _, i, u in ST]


def table(title, rows, unit_note="K, bar"):
    say(f"\n{title} ({unit_note})")
    say(f"{'':14s}" + "".join(f"{n:>8s}" for n, _, _ in ST))
    for lab, vals in rows:
        say(f"{lab:14s}" + "".join(f"{v:8.3f}" if n != "p_out" else f"{v:8.2f}" for (n, _, _), v in zip(ST, vals)))


def horizon_errors(prof):
    W = make_windows(prof, H=H, stride=30)
    return simulate(W, net(norm(features(W)))) - W["x_true"]             # (windows, 30, 9)


# 1) open loop ------------------------------------------------------------------------------------------------------
PB = load_profiles(list(TEST_KEYS) + [0]); fill_speed(PB, PB[0])
E = {k: horizon_errors(PB[k]) for k in TEST_KEYS}
table("1. Open loop, 30-s RMSE, rule-based WLTC (never in training)",
      [(f"-{k} C", rmse([E[k]])) for k in TEST_KEYS] + [("pooled", rmse(list(E.values())))])

# 2) closed loop ----------------------------------------------------------------------------------------------------
build_closedloop_cache(models=["nn15sw"])
TS = sorted(int(f.name.split("minus")[1][:-4]) for f in DATA_CACHE.glob("CNN15SW_minus*C.pt"))
if not TS:
    say("\n2. no closed-loop runs found (data_cache/CNN15SW_* or ../Results/run_*_WLTCHW_nmpc-nn15sw)")
else:
    CL = load_profiles([f"CNN15SW_{T}" for T in TS] + [0]); fill_speed(CL, CL[0])
    E = {T: horizon_errors(CL[f"CNN15SW_{T}"]) for T in TS}
    table("2. Closed loop, 30-s RMSE on the NMPC's own runs (WLTC)",
          [(f"-{T} C", rmse([E[T]])) for T in TS] + [("pooled", rmse(list(E.values())))])

    # 3) cabin tracking: cabin air temperature = state 8 (K), 1 Hz
    say(f"\n3. Cabin-air tracking of the NMPC runs (setpoint {SP:.0f} C)")
    say(f"{'':14s}{'t to 21 C [s]':>14s}{'mean 10-60 min':>16s}{'RMSE 10-60 min':>16s}{'max overshoot':>15s}")
    for T in TS:
        c = CL[f"CNN15SW_{T}"]["x"][:, 8].numpy() - 273.15
        t = np.arange(len(c))
        first = lambda v: float(t[np.argmax(c >= v)]) if (c >= v).any() else np.nan
        m = t >= 600
        t20 = first(SP - 1)
        after = t >= (t20 if np.isfinite(t20) else 600)
        t21 = first(SP)
        say(f"{f'-{T} C':14s}{('never' if np.isnan(t21) else f'{t21:.0f}'):>14s}{c[m].mean():>14.2f} C"
            f"{np.sqrt(((c[m] - SP) ** 2).mean()):>14.2f} K{max(0.0, c[after].max() - SP):>13.2f} K")
com_torch.set_fixes(False)
(RESULTS_PY / "test_nn15sw.txt").write_text("\n".join(out) + "\n", encoding="utf-8")
