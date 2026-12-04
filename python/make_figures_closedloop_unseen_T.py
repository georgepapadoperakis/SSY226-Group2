"""
Closed-loop prediction error at ambient temperatures the γ network never saw (WLTC): for every NMPC run of a model
(run_closedloop_unseen_T.m), the 30-s horizon RMSE of that model on its own run, per ambient temperature.

Each run: every 30 s the model starts from the true HFM state and predicts 30 s ahead with the inputs the NMPC
applied and the true disturbances. The -10 °C runs (NMPC test temperature) are shown too, marked as such.

    python make_figures_closedloop_unseen_T.py                    table and v3 (whichever have runs)
    python make_figures_closedloop_unseen_T.py nn15v3             one model
    python make_figures_closedloop_unseen_T.py table nn15v2 nn15v3
Output in figures/closedloop_horizon/ (suffix = the models, e.g. _table_nn15v3):
    closedloop_rmse_vs_ambient_<models>    lines, 8 states (no SoC)
    closedloop_rmse_per_ambient_<models>   grouped bars, all 9 states
    closedloop_table_unseen_T_<models>.tex
"""
import re, shutil, subprocess, sys
import numpy as np
import torch
import matplotlib
from gamma_freerun import *

USE_TEX = shutil.which("pdflatex") is not None
if USE_TEX:
    matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "legend.fontsize": 6.5, "legend.frameon": True,
                     "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0})
if USE_TEX:
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "text.usetex": True, "pgf.rcfonts": False,
                         "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}"})
torch.set_grad_enabled(False)

# key: (network file or None = table, legend, short name, colour, line style, cache prefix)
ALL = {"table": (None, r"$\gamma$ from interpolation table (paper)", "Tab.", "#E69F00", "-.", "CTABLE_"),
       "nn15v1": ("gamma15_fixed_com.pt", r"$\gamma$ from 15-parameter neural network, v1", "v1", "#56B4E9", "-",
                  "CNN15_"),
       "nn15v2": ("nn15v2/gamma15_fixed_com.pt", r"$\gamma$ from 15-parameter neural network, v2", "v2", "#D55E00",
                  "-", "CNN15PWH_"),
       "nn15v3": ("nn15v3/gamma15_fixed_com.pt", r"$\gamma$ from 15-parameter neural network, v3 (+ step data)",
                  "v3", "#009E73", "-", "CNN15V3_")}
OUT = HERE / "figures" / "closedloop_horizon"; OUT.mkdir(parents=True, exist_ok=True)
H = 30
SKIP = (0, 5, 15, 20, 30)                                      # training temperatures; -10 °C kept as reference

build_closedloop_cache()


def temps_of(prefix):
    ts = []
    for f in DATA_CACHE.glob(f"{prefix}*.pt"):
        m = re.fullmatch(re.escape(prefix[:-1]) + r"_(minus)?(\d+)C\.pt", f.name)
        if m:
            ts.append(int(m.group(2)))
    return sorted(T for T in ts if T not in SKIP)


MODELS = sys.argv[1:] or [m for m in ("table", "nn15v3") if temps_of(ALL[m][5])]
MODELS = [m for m in MODELS if temps_of(ALL[m][5])]
if not MODELS:
    raise SystemExit("no closed-loop runs found")
table = TableGamma(REPO / "Data" / "tunedVariables_minus5_minus10.mat")
err = {}                                                       # err[model][|T|] = (windows, H, 9)
for m in MODELS:
    net, lab, short, col, ls, pre = ALL[m]
    TS = temps_of(pre)
    PB = load_profiles([f"{pre}{T}" for T in TS] + [0])
    fill_speed(PB, PB[0])
    if net is None:
        com_torch.set_fixes(False)
    else:
        com_torch.set_fixes(True, **K_CAL)
        nn, norm = load_gamma15(HERE / "models" / net)
    err[m] = {}
    for T in TS:
        W = make_windows(PB[f"{pre}{T}"], H=H, stride=30)
        g = table(W["Tamb"].numpy(), W["x0"].numpy()) if net is None else nn(norm(features(W)))
        err[m][T] = (simulate(W, g) - W["x_true"]).double()
    print(f"  {m}: own NMPC runs at {[-T for T in TS]} °C")
com_torch.set_fixes(False)
rmse = lambda m, T, i, sc=1.0: float(err[m][T][:, :, i].pow(2).mean().sqrt()) / sc
SUF = "_".join(MODELS)

PAN = [(8, r"Cabin air temperature $T_{\mathrm{cair}}$", "RMSE (K)", 1.0),
       (7, r"Cabin interior temperature $T_{\mathrm{cint}}$", "RMSE (K)", 1.0),
       (4, r"Battery temperature $T_{\mathrm{b}}$", "RMSE (K)", 1.0),
       (0, r"Motor temperature $T_{\mathrm{mot}}$", "RMSE (K)", 1.0),
       (1, r"Inverter temperature $T_{\mathrm{inv}}$", "RMSE (K)", 1.0),
       (2, r"DC-DC temperature $T_{\mathrm{dcdc}}$", "RMSE (K)", 1.0),
       (3, r"Battery state of charge $\mathrm{SoC}$", r"RMSE ($10^{-3}$\,\%)", 1e-5),
       (5, r"Low-side pressure $p_{\mathrm{in}}$", "RMSE (bar)", 1e5),
       (6, r"High-side pressure $p_{\mathrm{out}}$", "RMSE (bar)", 1e5)]
REF = r"open marker: $-10\,^{\circ}$C, NMPC test temperature (rule-based runs at $-10\,^{\circ}$C used in training)"


def save(fig, name):
    base = str(OUT / name)
    fig.savefig(base + ".pdf")
    if USE_TEX:
        fig.savefig(base + ".pgf")
    plt.close(fig)
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", base + ".pdf", base], check=True)
    print("  ->", base)


# ── 1. RMSE against the ambient temperature, closed loop, without SoC ─────────────────────────────────────────
PAN8 = [p for p in PAN if p[0] != 3]
fig, axs = plt.subplots(2, 4, figsize=(7.16, 4.9))
for n, (ax, (i, cap, yl, sc)) in enumerate(zip(axs.flat, PAN8)):
    for T in (0, 5, 10, 15):
        ax.axvline(-T, color="0.75", lw=0.6, ls=":", zorder=0)
    for m in MODELS:
        net, lab, short, col, ls, pre = ALL[m]
        TS = sorted(err[m])
        ax.plot([-T for T in TS], [rmse(m, T, i, sc) for T in TS], color=col, ls=ls, lw=1.3 if m != "table" else 1.0,
                marker="o", ms=3, label=lab + ", closed loop (own NMPC run)")
        if 10 in TS:
            ax.plot([-10], [rmse(m, 10, i, sc)], ls="none", marker="o", ms=5, mfc="white", mec=col, mew=1.0)
    ax.set_xlim(-15.5, 0.5); ax.set_xticks([-15, -10, -5, 0]); ax.set_ylim(bottom=0)
    ax.set_xlabel(r"Ambient temperature ($^{\circ}$C)", labelpad=1); ax.set_ylabel(yl)
    ax.text(0.5, -0.36, f"({'abcdefgh'[n]}) {cap}.", transform=ax.transAxes, ha="center", va="top")
h, l = axs[0, 0].get_legend_handles_labels()
h.append(Line2D([], [], ls="none", marker="o", ms=5, mfc="white", mec="0.3")); l.append(REF)
fig.legend(h, l, loc="upper center", ncol=1, handlelength=2.6, borderpad=0.4)
fig.subplots_adjust(left=0.07, right=0.99, top=0.88 - 0.025 * (len(MODELS) - 1), bottom=0.15, wspace=0.42,
                    hspace=0.72)
save(fig, f"closedloop_rmse_vs_ambient_{SUF}")

# ── 2. Grouped bars per ambient temperature, all nine states ─────────────────────────────────────────────────
srt = sorted({T for m in MODELS for T in err[m]}, reverse=True)
xs = np.arange(len(srt)); NM = len(MODELS); w = 0.8 / NM
fig, axs = plt.subplots(3, 3, figsize=(7.16, 6.9))
for n, (ax, (i, cap, yl, sc)) in enumerate(zip(axs.flat, PAN)):
    for j, m in enumerate(MODELS):
        net, lab, short, col, ls, pre = ALL[m]
        have = [k for k, T in enumerate(srt) if T in err[m]]          # missing runs: no bar
        v = [rmse(m, srt[k], i, sc) for k in have]
        bars = ax.bar(xs[have] + (j - (NM - 1) / 2) * w, v, w, color=col, edgecolor="black", linewidth=0.3,
                      label=lab + ", closed loop (own NMPC run)", hatch="//" if m == "table" else "")
        for b, T in zip(bars, [srt[k] for k in have]):
            if T == 10:
                b.set_alpha(0.55)
    ax.set_xticks(xs); ax.set_xticklabels([f"$-{T}$" + ("$^\\dagger$" if T == 10 else "") for T in srt], fontsize=6)
    ax.set_xlabel(r"Ambient temperature ($^{\circ}$C)", labelpad=1); ax.set_ylabel(yl); ax.set_ylim(bottom=0)
    ax.text(0.5, -0.34, f"({'abcdefghi'[n]}) {cap}.", transform=ax.transAxes, ha="center", va="top")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=1, handlelength=2.2, borderpad=0.4)
fig.subplots_adjust(left=0.07, right=0.99, top=0.93 - 0.02 * (NM - 1), bottom=0.095, wspace=0.32, hspace=0.68)
save(fig, f"closedloop_rmse_per_ambient_{SUF}")

# ── 3. LaTeX table ───────────────────────────────────────────────────────────────────────────────────────────
SYM = [(8, r"$T_{\mathrm{cair}}$", 1.0), (7, r"$T_{\mathrm{cint}}$", 1.0), (4, r"$T_{\mathrm{b}}$", 1.0),
       (0, r"$T_{\mathrm{mot}}$", 1.0), (1, r"$T_{\mathrm{inv}}$", 1.0), (2, r"$T_{\mathrm{dcdc}}$", 1.0),
       (5, r"$p_{\mathrm{in}}$", 1e5), (6, r"$p_{\mathrm{out}}$", 1e5)]


def cells(vals):
    vals = np.array(vals, dtype=float); r = np.round(vals, 2); ok = ~np.isnan(r)
    best = np.nanmin(r) if ok.any() else np.nan
    tie = ok.sum() < 2 or bool((r[ok] == best).all())          # one value or all equal: no bold
    return [("--" if np.isnan(v) else (r"\textbf{%.2f}" % v if (x == best and not tie) else "%.2f" % v))
            for x, v in zip(r, vals)]


tex = [r"% Closed-loop 30-s prediction RMSE, WLTC, unseen ambient temperatures. Needs \usepackage{booktabs}.",
       r"\begin{table*}[t]", r"\centering",
       r"\caption{Closed-loop prediction error on WLTC: RMSE of 30-s predictions of each model along its own NMPC "
       r"run (started from the reference state every 30\,s, inputs applied by the NMPC), temperatures in K and "
       r"pressures in bar, at ambient temperatures not used in training and at the NMPC test temperature "
       r"$-10\,^{\circ}$C ($^{\dagger}$). " + "; ".join(f"{ALL[m][2]} = {ALL[m][1]}" for m in MODELS)
       + (r". Best per group in bold." if NM > 1 else ".") + "}",
       rf"\label{{tab:closedloop_unseen_T_{SUF}}}", r"\setlength{\tabcolsep}{3pt}",
       r"\begin{tabular}{l " + " ".join(["c" * NM] * len(SYM)) + "}", r"\toprule",
       "Ambient & " + " & ".join(rf"\multicolumn{{{NM}}}{{c}}{{{s}}}" for _, s, _ in SYM) + r" \\"]
if NM > 1:
    tex += ["".join(rf"\cmidrule(lr){{{2 + NM * n}-{1 + NM * (n + 1)}}}" for n in range(len(SYM))),
            "temperature" + "".join(" & " + ALL[m][2] for m in MODELS) * len(SYM) + r" \\"]
tex.append(r"\midrule")
for T in sorted(srt):
    row = sum((cells([rmse(m, T, i, sc) if T in err[m] else np.nan for m in MODELS]) for i, _, sc in SYM), [])
    tex.append(rf"$-{T}\,^{{\circ}}$C" + (r"$^{\dagger}$" if T == 10 else "") + " & " + " & ".join(row) + r" \\")
unseen = [T for T in srt if T != 10 and all(T in err[m] for m in MODELS)]
if unseen:
    def allrm(m, i, sc):
        E = torch.cat([err[m][T] for T in unseen])
        return float(E[:, :, i].pow(2).mean().sqrt()) / sc
    row = sum((cells([allrm(m, i, sc) for m in MODELS]) for i, _, sc in SYM), [])
    tex += [r"\midrule", "All unseen & " + " & ".join(row) + r" \\"]
tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
(OUT / f"closedloop_table_unseen_T_{SUF}.tex").write_text("\n".join(tex) + "\n")
print("  ->", OUT / f"closedloop_table_unseen_T_{SUF}.tex")
