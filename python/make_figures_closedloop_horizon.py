"""
Closed-loop prediction error: 30-s horizon RMSE of each prediction model on ITS OWN NMPC run (WLTC, -10 °C).

Each NMPC run (Results/run_*_WLTCHW_nmpc-<model>/training_data_nmpc_T10_WLTCHW.mat, cached by
gamma_net.build_closedloop_cache()) is the closed loop with that model inside the NMPC. Every 30 s along the run, the
model starts from the true HFM state and predicts 30 s ahead with the inputs the NMPC applied and the true
disturbances, i.e. the prediction quality in the conditions where the NMPC actually used the model.

    γ from table  -> NMPC run with the table (original COM)      cache CTABLE_minus10C.pt
    v1            -> NMPC run with nn15 (v1)                       CNN15_minus10C.pt
    v2            -> NMPC run with nn15pwh (= v2)                  CNN15PWH_minus10C.pt
    v3            -> NMPC run with nn15v3                          CNN15V3_minus10C.pt   (if present)

    python make_figures_closedloop_horizon.py
Output: figures/closedloop_horizon/closedloop_horizon30_rmse.{pdf,pgf,png}, results/closedloop_horizon.pt
"""
import shutil, subprocess
import numpy as np
import torch
import matplotlib
from gamma_freerun import *

USE_TEX = shutil.which("pdflatex") is not None
if USE_TEX:
    matplotlib.use("pgf")
import matplotlib.pyplot as plt

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "legend.fontsize": 6.5, "legend.frameon": True,
                     "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0})
if USE_TEX:
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "text.usetex": True, "pgf.rcfonts": False,
                         "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}"})
torch.set_grad_enabled(False)

OUT = HERE / "figures" / "closedloop_horizon"; OUT.mkdir(parents=True, exist_ok=True)
H = 30
# (key, own closed-loop run, legend, colour, network file or None for the table)
METH = [("table", "CTABLE_10", r"$\gamma$ from interpolation table (paper)", "#E69F00", None),
        ("nn15v1", "CNN15_10", r"$\gamma$ from 15-parameter neural network, v1", "#56B4E9", "gamma15_fixed_com.pt"),
        ("nn15v2", "CNN15PWH_10", r"$\gamma$ from 15-parameter neural network, v2", "#D55E00",
         "nn15v2/gamma15_fixed_com.pt"),
        ("nn15v3", "CNN15V3_10", r"$\gamma$ from 15-parameter neural network, v3 (+ step data)", "#009E73",
         "nn15v3/gamma15_fixed_com.pt")]
build_closedloop_cache()
METH = [m for m in METH if cache_file(m[1]).exists() and (m[4] is None or (HERE / "models" / m[4]).exists())]
NM = len(METH)

PB = load_profiles([m[1] for m in METH] + [0])
fill_speed(PB, PB[0])
table = TableGamma(REPO / "Data" / "tunedVariables_minus5_minus10.mat")
err = {}
for key, run, lab, col, net in METH:
    W = make_windows(PB[run], H=H, stride=30)
    if net is None:
        com_torch.set_fixes(False)
        g = table(W["Tamb"].numpy(), W["x0"].numpy())
    else:
        com_torch.set_fixes(True, **K_CAL)
        nn, norm = load_gamma15(HERE / "models" / net)
        g = nn(norm(features(W)))
    err[key] = (simulate(W, g) - W["x_true"]).double()                     # (windows, H, 9)
    print(f"  {key:7s} on {run}: {W['x0'].shape[0]} windows")
com_torch.set_fixes(False)
torch.save(dict(methods=[m[0] for m in METH], runs=[m[1] for m in METH], H=H, err=err),
           RESULTS_PY / "closedloop_horizon.pt")

rmse = lambda k, i, sc=1.0: float(err[k][:, :, i].pow(2).mean().sqrt()) / sc
SYM = {8: r"$T_{\mathrm{cair}}$", 7: r"$T_{\mathrm{cint}}$", 4: r"$T_{\mathrm{b}}$", 0: r"$T_{\mathrm{mot}}$",
       1: r"$T_{\mathrm{inv}}$", 2: r"$T_{\mathrm{dcdc}}$", 3: r"$\mathrm{SoC}$", 5: r"$p_{\mathrm{in}}$",
       6: r"$p_{\mathrm{out}}$"}
GROUPS = [([8, 7, 4, 0, 1, 2], "RMSE (K)", 1.0, "(a) Temperatures."),
          ([3], r"RMSE ($10^{-3}$\,\%)", 1e-5, "(b) State of charge."),
          ([5, 6], "RMSE (bar)", 1e5, "(c) Refrigerant pressures.")]

print("\n30-s horizon RMSE, each model on its own NMPC run (WLTC -10 °C)")
print(f"{'':8s}" + "".join(f"{SYM[i].strip('$'):>14s}" for g in GROUPS for i in g[0]))
for key, *_ in METH:
    print(f"{key:8s}" + "".join(f"{rmse(key, i, sc):14.3f}" for sel, _, sc, _ in GROUPS for i in sel))

fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.6), gridspec_kw=dict(width_ratios=[6, 1.3, 2.2]))
for ax, (sel, yl, sc, cap) in zip(axs, GROUPS):
    xs = np.arange(len(sel)); w = 0.78 / NM
    for j, (key, run, lab, col, net) in enumerate(METH):
        v = [rmse(key, i, sc) for i in sel]
        ax.bar(xs + (j - (NM - 1) / 2) * w, v, w, color=col, edgecolor="black", linewidth=0.4, label=lab,
               hatch="//" if key == "table" else "")
    ax.set_xticks(xs); ax.set_xticklabels([SYM[i] for i in sel]); ax.set_ylabel(yl)
    ax.text(0.5, -0.25, cap, transform=ax.transAxes, ha="center", va="top")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2 if NM == 4 else NM, handlelength=2.2, borderpad=0.4, columnspacing=1.5)
fig.subplots_adjust(left=0.07, right=0.99, top=0.86 if NM < 4 else 0.80, bottom=0.25, wspace=0.42)
base = str(OUT / "closedloop_horizon30_rmse")
fig.savefig(base + ".pdf")
if USE_TEX:
    fig.savefig(base + ".pgf")
plt.close(fig)
if shutil.which("pdftoppm"):
    subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", base + ".pdf", base], check=True)
print("  ->", base)
