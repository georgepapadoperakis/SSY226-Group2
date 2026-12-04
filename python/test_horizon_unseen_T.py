"""
30-s prediction-horizon test of the COM on WLTC (the paper's drive cycle) at ambient temperatures the networks
never saw, between -15 and 0 °C.

Training used 0/-5/-10/-15/-20/-30 °C (rule-based WLTCHW, NEDC, US06; v2 also NMPC runs at -5/-15/-20 °C).
Test runs: every rule-based WLTC run in data_cache/ at -1 ... -14 °C except -5 and -10 (e.g. -3, -6, -7, -12):
Results/run_*_WLTCHW_rule/training_data_rule_T<T>_WLTCHW.mat from run_unseen_T_rule.m, cached by build_unseen_T_cache().

Every 30 s along each run, the COM starts from the true HFM state and predicts 30 s ahead (as in the NMPC) with
the true inputs; γ from the interpolation table (paper) or the 15-parameter networks v1 / v2 / v3 (v3 when
models/nn15v3/ exists: v2 recipe + step-signal data).

    python test_horizon_unseen_T.py                  # all cached unseen temperatures
    python test_horizon_unseen_T.py 3 6 7 12         # selected |T|
Output: results/horizon_unseen_T.pt (read by make_figures_horizon_unseen_T.py)
"""
import sys, time
import torch
from gamma_freerun import *

torch.set_grad_enabled(False)
TRAINED_T = (0, 5, 10, 15, 20, 30)
OUT = RESULTS_PY / "horizon_unseen_T.pt"
METHODS = ("table", "nn15v1", "nn15v2") + tuple(m for m in ("nn15v3", "nn15g")
                                               if (HERE / "models" / m / "gamma15_fixed_com.pt").exists())
H = 30


def build_unseen_T_cache(results_dir=None):
    """Cache new rule-based WLTC runs (training_data_rule_T<T>_WLTCHW.mat) as data_cache/WLTCHW_minus<T>C.pt."""
    import glob, os
    results_dir = Path(results_dir) if results_dir else REPO / "Results"
    for path in sorted(glob.glob(str(results_dir / "run_*_WLTCHW*" / "training_data_rule_T*_WLTCHW.mat"))):
        T = int(os.path.basename(path).split("_T")[1].split("_")[0])
        if T in TRAINED_T or T > 15:
            continue
        cache = cache_file(T)
        if cache.exists():                                       # keep the committed caches (-7, -12)
            continue
        torch.save(load_new_profile(path), cache)
        print(f"  cached -{T} °C: {path} -> {cache.name}")


if __name__ == "__main__":
    build_unseen_T_cache()
    if len(sys.argv) > 1:
        KEYS = [int(a.lstrip("-")) for a in sys.argv[1:]]
    else:
        KEYS = [T for T in range(1, 15) if T not in TRAINED_T and cache_file(T).exists()]
    t0 = time.time()
    log = lambda *a: print(f"[{(time.time() - t0) / 60:4.1f} min]", *a, flush=True)
    log(f"test temperatures (WLTC): {[-T for T in KEYS]} °C")

    PB = load_profiles(KEYS + [0])
    fill_speed(PB, PB[0])
    table = TableGamma(REPO / "Data" / "tunedVariables_minus5_minus10.mat")
    nn15, norm15 = load_gamma15(HERE / "models" / "gamma15_fixed_com.pt")
    nnF, normF = load_gamma15(HERE / "models" / "nn15v2" / "gamma15_fixed_com.pt")
    if "nn15v3" in METHODS:
        nn3, norm3 = load_gamma15(HERE / "models" / "nn15v3" / "gamma15_fixed_com.pt")
    if "nn15g" in METHODS:      # branch abdirxgeorgos: our rule runs + Giorgos's step runs, 25 Nov plant
        nnG, normG = load_gamma15(HERE / "models" / "nn15g" / "gamma15_fixed_com.pt")

    res = dict(keys=KEYS, methods=METHODS, H=H, err={})
    for m in METHODS:
        if m == "table":
            com_torch.set_fixes(False)
        else:
            com_torch.set_fixes(True, **K_CAL)
        res["err"][m] = {}
        for k in KEYS:
            W = make_windows(PB[k], H=H, stride=30)
            g = (table(W["Tamb"].numpy(), W["x0"].numpy()) if m == "table" else
                 nn15(norm15(features(W))) if m == "nn15v1" else
                 nnF(normF(features(W))) if m == "nn15v2" else
                 nnG(normG(features(W))) if m == "nn15g" else nn3(norm3(features(W))))
            res["err"][m][k] = (simulate(W, g) - W["x_true"]).float()          # (windows, H, 9)
        log(f"done: {m}")
    com_torch.set_fixes(False)
    torch.save(res, OUT)

    ST = [("T_cair", 8, 1), ("T_cint", 7, 1), ("T_b", 4, 1), ("T_mot", 0, 1), ("T_inv", 1, 1), ("T_dcdc", 2, 1), ("p_in", 5, 1e5), ("p_out", 6, 1e5)]
    print("\n30-s horizon RMSE, WLTC, all test temperatures (K, bar)")
    print(f"{'':10s}" + "".join(f"{n:>8s}" for n, _, _ in ST))
    for m in METHODS:
        E = torch.cat(list(res["err"][m].values())).double()
        rm = E.pow(2).mean((0, 1)).sqrt()
        print(f"{m:10s}" + "".join(f"{rm[i] / sc:8.2f}" for _, i, sc in ST))
    log(f"saved {OUT}")
