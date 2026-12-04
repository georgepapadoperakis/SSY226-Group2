"""
Figures + LaTeX table of the 30-s prediction-horizon test on WLTC at unseen ambient temperatures (-15 ... 0 °C),
from results/horizon_unseen_T.pt (python test_horizon_unseen_T.py). Same style as make_figures_open_loop_nn15v2.py.

    python make_figures_horizon_unseen_T.py
Output in figures/horizon_unseen_T/ (PDF + PGF for LaTeX, PNG for a quick look):
    horizon30_rmse_unseen_T     30-s RMSE, all test temperatures together (temperatures + refrigerant pressures)
    rmse_vs_ambient             30-s RMSE of each state against the ambient temperature (lines)
    horizon30_rmse_per_ambient  the same as grouped bars, one group per test temperature
    horizon30_table_unseen_T.tex, horizon30_table_unseen_T_soc_pressure.tex   (all nine COM states)
"""
import shutil, subprocess
from pathlib import Path
import numpy as np
import torch
import matplotlib

HERE = Path(__file__).absolute().parent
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

R = torch.load(HERE / "results" / "horizon_unseen_T.pt", weights_only=False)
OUT = HERE / "figures" / "horizon_unseen_T"; OUT.mkdir(parents=True, exist_ok=True)
KEYS = list(R["keys"])
TAMB = [-k for k in KEYS]
TRAINED = [0, -5, -10, -15]                       # training temperatures inside the plotted range
METH = [("table", r"$\gamma$ from interpolation table (paper)", "#E69F00", "-.", 0.9),
        ("nn15v1", r"$\gamma$ from 15-parameter neural network, v1", "#56B4E9", "-", 0.9),
        ("nn15v2", r"$\gamma$ from 15-parameter neural network, v2", "#D55E00", "-", 1.3),
        ("nn15v3", r"$\gamma$ from 15-parameter neural network, v3 (+ step data)", "#009E73", "-", 1.3)]
METH = [m for m in METH if m[0] in R["methods"]]
NM = len(METH)
# all nine COM states: (index, caption, y label, divisor, decimals in the table)
PAN = [(8, r"Cabin air temperature $T_{\mathrm{cair}}$", "RMSE (K)", 1.0, 2),
       (7, r"Cabin interior temperature $T_{\mathrm{cint}}$", "RMSE (K)", 1.0, 2),
       (4, r"Battery temperature $T_{\mathrm{b}}$", "RMSE (K)", 1.0, 2),
       (0, r"Motor temperature $T_{\mathrm{mot}}$", "RMSE (K)", 1.0, 2),
       (1, r"Inverter temperature $T_{\mathrm{inv}}$", "RMSE (K)", 1.0, 2),
       (2, r"DC-DC temperature $T_{\mathrm{dcdc}}$", "RMSE (K)", 1.0, 2),
       (3, r"Battery state of charge $\mathrm{SoC}$", r"RMSE ($10^{-3}$\,\%)", 1e-5, 1),
       (5, r"Low-side pressure $p_{\mathrm{in}}$", "RMSE (bar)", 1e5, 2),
       (6, r"High-side pressure $p_{\mathrm{out}}$", "RMSE (bar)", 1e5, 2)]
SYM = {8: r"$T_{\mathrm{cair}}$", 7: r"$T_{\mathrm{cint}}$", 4: r"$T_{\mathrm{b}}$", 0: r"$T_{\mathrm{mot}}$",
       1: r"$T_{\mathrm{inv}}$", 2: r"$T_{\mathrm{dcdc}}$", 3: r"$\mathrm{SoC}$", 5: r"$p_{\mathrm{in}}$",
       6: r"$p_{\mathrm{out}}$"}
LET = "abcdefghi"


def meth_order(i):
    """Drawing order; for the SoC (identical for all three, it does not depend on γ) the table is drawn last."""
    return METH[1:] + METH[:1] if i == 3 else METH


def soc_note(ax, i):
    if i == 3:
        ax.text(0.97, 0.06, r"identical for all three" "\n" r"(no $\gamma$ in the SoC equation)",
                transform=ax.transAxes, ha="right", va="bottom", fontsize=6.5)


def E(m, keys):
    return torch.cat([R["err"][m][k] for k in keys]).double()          # (windows, H, 9)


def rmse(m, keys, i, sc=1.0):
    return float(E(m, keys)[:, :, i].pow(2).mean().sqrt()) / sc


def save(fig, name):
    base = str(OUT / name)
    fig.savefig(base + ".pdf")
    if USE_TEX:
        fig.savefig(base + ".pgf")
    plt.close(fig)
    if shutil.which("pdftoppm"):
        subprocess.run(["pdftoppm", "-png", "-r", "150", "-singlefile", base + ".pdf", base], check=True)
    print("  ", base)


def finish_grid(fig, axs, xlabel):
    for n, (ax, (_, cap, yl, _, _)) in enumerate(zip(axs.flat, PAN)):
        ax.set_xlabel(xlabel, labelpad=1); ax.set_ylabel(yl); ax.set_ylim(bottom=0)
        ax.text(0.5, -0.34, f"({LET[n]}) {cap}.", transform=ax.transAxes, ha="center", va="top")
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=min(NM, 3) if NM != 4 else 2, handlelength=2.6, borderpad=0.4, columnspacing=1.5)
    fig.subplots_adjust(left=0.07, right=0.99, top=0.945 if NM < 4 else 0.925, bottom=0.095, wspace=0.32, hspace=0.68)


def best_bold(vals, d=2):
    """Bold the best value(s) of a group (ties: all of them; nothing if all three are equal)."""
    r = np.round(vals, d); best = r.min(); tie_all = bool((r == best).all())
    return [((r"\textbf{%%.%df}" if (x == best and not tie_all) else "%%.%df") % d) % v for x, v in zip(r, vals)]


print("figures ->", OUT)

# ── 1. 30-s RMSE, all test temperatures together: bar chart (as horizon30_rmse) ──────────────────────────────
GROUPS = [([8, 7, 4, 0, 1, 2], "RMSE (K)", 1.0, "(a) Temperatures."),
          ([3], r"RMSE ($10^{-3}$\,\%)", 1e-5, "(b) State of charge."),
          ([5, 6], "RMSE (bar)", 1e5, "(c) Refrigerant pressures.")]
fig, axs = plt.subplots(1, 3, figsize=(7.16, 2.6), gridspec_kw=dict(width_ratios=[6, 1.3, 2.2]))
for ax, (sel, yl, sc, cap) in zip(axs, GROUPS):
    xs = np.arange(len(sel)); w = 0.78 / NM
    for j, (m, lab, c, ls, lw) in enumerate(METH):
        v = [rmse(m, KEYS, i, sc) for i in sel]
        bars = ax.bar(xs + (j - (NM - 1) / 2) * w, v, w, color=c, edgecolor="black", linewidth=0.4, label=lab,
                      hatch="//" if j == 0 else "")
        if sc == 1e5 and NM < 4:
            for b, val in zip(bars, v):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.06, f"{val:.2f}", ha="center",
                        va="bottom", fontsize=6)
    ax.set_xticks(xs); ax.set_xticklabels([SYM[i] for i in sel]); ax.set_ylabel(yl)
    ax.text(0.5, -0.25, cap, transform=ax.transAxes, ha="center", va="top")
h, l = axs[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=min(NM, 3) if NM != 4 else 2, handlelength=2.2, borderpad=0.4, columnspacing=1.5)
axs[2].set_ylim(0, max(5.0, 1.15 * max(rmse(m, KEYS, 6, 1e5) for m, *_ in METH)))
fig.subplots_adjust(left=0.07, right=0.99, top=0.86 if NM < 4 else 0.80, bottom=0.25, wspace=0.42)
save(fig, "horizon30_rmse_unseen_T")

# ── 2. 30-s RMSE against the ambient temperature (lines) ─────────────────────────────────────────────────────
order = np.argsort(TAMB)
fig, axs = plt.subplots(3, 3, figsize=(7.16, 6.9))
for ax, (i, cap, yl, sc, _) in zip(axs.flat, PAN):
    for T in TRAINED:
        ax.axvline(T, color="0.75", lw=0.6, ls=":", zorder=0)
    for m, lab, c, ls, lw in meth_order(i):
        v = np.array([rmse(m, [kk], i, sc) for kk in KEYS])
        ax.plot(np.array(TAMB)[order], v[order], color=c, ls=ls, lw=lw, marker="o", ms=2.2, label=lab)
    ax.set_xlim(-15.5, 0.5); ax.set_xticks([-15, -10, -5, 0]); soc_note(ax, i)
finish_grid(fig, axs, r"Ambient temperature ($^{\circ}$C)")
save(fig, "rmse_vs_ambient")

# ── 3. 30-s RMSE per ambient temperature: grouped bars (one group per test temperature) ──────────────────────
srt = sorted(KEYS, reverse=True)                     # -14 ... -1 °C from left to right
fig, axs = plt.subplots(3, 3, figsize=(7.16, 6.9))
xs = np.arange(len(srt)); w = 0.82 / NM
for ax, (i, cap, yl, sc, _) in zip(axs.flat, PAN):
    for j, (m, lab, c, ls, lw) in enumerate(METH):
        v = [rmse(m, [kk], i, sc) for kk in srt]
        ax.bar(xs + (j - (NM - 1) / 2) * w, v, w, color=c, edgecolor="black", linewidth=0.25, label=lab, hatch="//" if j == 0 else "")
    ax.set_xticks(xs); ax.set_xticklabels([f"$-{kk}$" for kk in srt], fontsize=5.5)
    ax.tick_params(axis="x", length=1.5, pad=1.5)
finish_grid(fig, axs, r"Ambient temperature ($^{\circ}$C)")
save(fig, "horizon30_rmse_per_ambient")

# ── 5. LaTeX tables: (a) temperatures, (b) state of charge and pressures ─────────────────────────────────────
CAPTION = (r"on the WLTC drive cycle at ambient temperatures not used in training: RMSE of 30-s predictions "
           r"started from the reference state every 30\,s ($N = 30$, $\Delta t = 1$\,s). Tab.\ = interpolation "
           r"table, original COM (paper); v1, v2 = $\gamma$ networks with 15 parameters (v2: parallel-loop COM, "
           r"cabin-weighted, NMPC runs in training)" + (r"; v3 = v2 retrained with step-signal runs" if NM == 4 else "")
           + r". Best per group in bold.")


COLNAME = {"table": "Tab.", "nn15v1": "v1", "nn15v2": "v2", "nn15v3": "v3"}


def table(name, label, caption, panels):
    rows = []
    for kk in sorted(KEYS) + ["All"]:
        keys = KEYS if kk == "All" else [kk]
        cells = sum((best_bold([rmse(m, keys, i, sc) for m, *_ in METH], d) for i, _, _, sc, d in panels), [])
        rows.append(("All" if kk == "All" else rf"$-{kk}\,^{{\circ}}$C", cells))
    head = " & ".join(rf"\multicolumn{{{NM}}}{{c}}{{{SYM[i]} {yl.replace('RMSE ', '')}}}" for i, _, yl, _, _ in panels)
    rules = "".join(rf"\cmidrule(lr){{{2 + NM * n}-{1 + NM * (n + 1)}}}" for n in range(len(panels)))
    tex = [r"% " + caption.split(" over the")[0] + r" over the 30-s horizon. Needs \usepackage{booktabs}.",
           r"\begin{table*}[t]", r"\centering",
           rf"\caption{{{caption}}}", rf"\label{{{label}}}", r"\setlength{\tabcolsep}{3.5pt}",
           r"\begin{tabular}{l " + " ".join(["c" * NM] * len(panels)) + "}", r"\toprule",
           rf"Ambient & {head} \\", rules,
           "temperature" + "".join(" & " + COLNAME[m] for m, *_ in METH) * len(panels) + r" \\", r"\midrule"]
    tex += [("\\midrule\n" if l == "All" else "") + f"{l} & {' & '.join(c)} \\\\" for l, c in rows]
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (OUT / name).write_text("\n".join(tex) + "\n")
    print("  ", OUT / name)


table("horizon30_table_unseen_T.tex", "tab:horizon30_unseen_T",
      r"Temperature prediction error over the NMPC horizon " + CAPTION, PAN[:6])
table("horizon30_table_unseen_T_soc_pressure.tex", "tab:horizon30_unseen_T_soc_p",
      r"State-of-charge and refrigerant-pressure prediction error over the NMPC horizon " + CAPTION
      + r" The state of charge does not depend on $\gamma$, so all three are equal.", PAN[6:])
