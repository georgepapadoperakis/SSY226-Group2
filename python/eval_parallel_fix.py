"""
Coolant-loop fix (29 Nov 2026): open-loop check of the 15-γ networks with the plant's real loop state.

With the NMPC in the loop the HFM coolant loops run in PARALLEL (the .slx serial/parallel switch passes its unconnected
NMPC input), and the COM now closes the battery loop on itself in parallel mode (com_torch.heaterMdl). The closed-loop
caches carry cmdParallelSerial = 0 (gamma_net.build_closedloop_cache).

30-s horizon RMSE (how the NMPC uses the COM), fixed COM, for
    nn15     models/gamma15_fixed_com.pt              (rule-based data only)
    nn15c    models/closedloop/gamma15_fixed_com.pt   (rule + NMPC runs, trained with the wrong loop state)
    nn15pc   models/parallel/gamma15_fixed_com.pt     (rule + NMPC runs, correct loop state)
on the -10 °C NMPC runs (never trained on) with the correct state (parallel) and the old assumption (serial),
and on the 8 rule-based test runs (serial; must not get worse).
Run from the python folder:  python eval_parallel_fix.py      Output: results/parallel_fix_eval.pt
"""
import torch
from gamma_freerun import *

torch.set_grad_enabled(False)
HERE_M = HERE / "models"
NETS = {n: HERE_M / sub / "gamma15_fixed_com.pt" for n, sub in (("nn15v1", ""), ("nn15v2", "nn15v2"))}
NETS = {n: p for n, p in NETS.items() if p.exists()}
CL = [k for k in (cl_key(m, 10) for m in CL_MODELS) if cache_file(k).exists()]
RULE_TEST = ["UDDS_0", "UDDS_7", "UDDS_12", "UDDS_20", "UDDS_25", 7, "NEDC_12", "US06_7"]
PB = load_profiles(CL + RULE_TEST + [0])
fill_speed(PB, PB[0])
com_torch.set_fixes(True, **K_CAL)
ST = [("T_mot", 0), ("T_inv", 1), ("T_dcdc", 2), ("T_b", 4), ("T_cair", 8), ("p_in", 5), ("p_out", 6)]
res = {}


def rmse(net, norm, keys, ps=None):
    P, T = [], []
    for k in keys:
        W = make_windows(PB[k], H=30, stride=10)
        if ps is not None:
            W["ctrl"]["cmdParallelSerial"] = torch.full_like(W["ctrl"]["cmdParallelSerial"], float(ps))
        P.append(simulate(W, net(norm(features(W))))); T.append(W["x_true"])
    return horizon_rmse(torch.cat(P), torch.cat(T))


print(f"closed-loop test runs: {CL}")
print(f"{'30-s RMSE (K, bar)':44s}" + "".join(f"{n:>8s}" for n, _ in ST))
for n, path in NETS.items():
    net, norm = load_gamma15(path)
    for lab, keys, ps in (("NMPC -10 °C, parallel (real)", CL, None), ("NMPC -10 °C, serial (old)", CL, 1),
                          ("rule-based test runs", RULE_TEST, None)):
        r = rmse(net, norm, keys, ps); res[(n, lab)] = r
        print(f"{n:7s} {lab:36s}" + "".join(f"{r[i].item():8.2f}" for _, i in ST), flush=True)
# Cabin-air bias: mean (predicted - actual) 30-s change, per part of the hour, parallel loop state. A positive bias
# after warm-up means the NMPC thinks the cabin warms faster than it does (nn15pc: cabin too cold in closed loop).
print("\ncabin-air bias, mean predicted - actual 30-s change (K), NMPC -10 °C runs, parallel")
PER = [(0, 120), (120, 300), (300, 1200), (1200, 2400), (2400, 3600)]
print(f"{'':8s}" + "".join(f"{f'{a}-{b} s':>12s}" for a, b in PER))
for n, path in NETS.items():
    net, norm = load_gamma15(path); acc = {p: [] for p in PER}
    for k in CL:
        W = make_windows(PB[k], H=30, stride=10); pr = simulate(W, net(norm(features(W))))
        d = (pr[:, -1, 8] - W["x_true"][:, -1, 8]); k0 = W["k0"]
        for a, b in PER:
            acc[(a, b)].append(d[(k0 >= a) & (k0 < b)])
    bias = {p: torch.cat(v).mean().item() for p, v in acc.items()}; res[(n, "cabin_bias")] = bias
    print(f"{n:8s}" + "".join(f"{bias[p]:+12.2f}" for p in PER), flush=True)
torch.save(res, RESULTS_PY / "parallel_fix_eval.pt")
print("saved", RESULTS_PY / "parallel_fix_eval.pt")
