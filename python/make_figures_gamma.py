"""
γ over time for the 11-γ network (original COM) and the 15-γ network (fixed COM), LaTeX-style figure.

The networks are evaluated every second along a rule-based reference run (HFM state + 30-s input preview at each
second, as the NMPC sees it). Plotted is the multiplier the COM actually uses: for the fixed COM that is the
network output times GAMMA_SCALE (and γ10 to the power 1.5), see com_torch.py. γ12 is an exponent (0 = original COM).

    python make_figures_gamma.py                 # UDDS -12 °C (test run, never trained on)
    python make_figures_gamma.py --key UDDS_25   # another run, key as in gamma_net.TEST_KEYS

Output: figures/gamma/gamma_<CYCLE>_<T>.{pdf,pgf,png}
"""
import argparse, shutil, subprocess
import numpy as np
import torch
import matplotlib

from gamma_net import load_profiles, features, cache_name, HERE
from gamma_freerun import load_gamma11, load_gamma15
import com_torch

USE_TEX = shutil.which("pdflatex") is not None
if USE_TEX:
    matplotlib.use("pgf")
import matplotlib.pyplot as plt
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter

plt.rcParams.update({"font.family": "serif", "font.size": 8, "axes.linewidth": 0.6, "xtick.major.width": 0.5,
                     "ytick.major.width": 0.5, "legend.fontsize": 7, "legend.frameon": True,
                     "legend.fancybox": False, "legend.edgecolor": "black", "legend.framealpha": 1.0})
if USE_TEX:
    plt.rcParams.update({"pgf.texsystem": "pdflatex", "text.usetex": True, "pgf.rcfonts": False,
                         "pgf.preamble": r"\usepackage[T1]{fontenc}\usepackage{mathptmx}"})

# what each γ multiplies in the COM (com_torch.py)
NAMES = {1: "Cabin interior rate", 2: "Cabin air rate", 3: "Battery rate", 4: "Inverter rate", 5: "Motor rate",
         6: "Condenser heat", 7: "Battery UA", 8: "Interior-air heat", 9: "Evaporator heat",
         10: r"$p_{\mathrm{out}}$ rate", 11: r"$p_{\mathrm{in}}$ rate", 12: "Suction density exp.",
         13: "Heat exchanger UA", 14: "Motor UA", 15: "Inverter UA"}

ap = argparse.ArgumentParser()
ap.add_argument("--key", default="UDDS_12")
a = ap.parse_args()
key = int(a.key) if a.key.isdigit() else a.key
prof = load_profiles([key])[key]
H = 30


@torch.no_grad()
def gammas(net, norm):
    X, U = prof["x"], prof["u"]; N = len(X)
    TA = torch.full((N,), float(prof["Tamb"]), dtype=X.dtype)
    kk = torch.clamp(torch.arange(N)[:, None] + torch.arange(H)[None, :], max=N - 1)
    est = {n: prof["est"][n][kk] for n in ("motQmeas", "invQmeas", "dcdcQmeas", "batImeas", "speed")}
    return net(norm(features(dict(Tamb=TA, x0=X, u=U[kk], est=est)))).numpy()


g11 = gammas(*load_gamma11())
g15 = gammas(*load_gamma15())
for i, k in com_torch.GAMMA_SCALE.items():          # effective multipliers of the fixed COM
    g15[:, i - 1] = k * g15[:, i - 1] ** com_torch.GAMMA_POWER.get(i, 1.0)
t = np.arange(len(g11))

fig, axs = plt.subplots(3, 5, figsize=(7.16, 4.6))
for i, ax in enumerate(axs.flat, start=1):
    if i <= 11:
        ax.plot(t, g11[:, i - 1], color="#56B4E9", lw=0.8, label=r"NN (11 $\gamma$), original COM")
    ax.plot(t, g15[:, i - 1], color="#0072B2", lw=1.1, label=r"NN (15 $\gamma$), fixed COM")
    if i != 12:
        ax.set_yscale("log")
        ax.axhline(1, color="grey", lw=0.5, ls=":")
        v = np.concatenate([g15[:, i - 1]] + ([g11[:, i - 1]] if i <= 11 else []))
        lo = 10.0 ** np.floor(np.log10(min(v.min(), 1.0))); hi = 10.0 ** np.ceil(np.log10(max(v.max(), 1.0)))
        ax.set_ylim(lo, hi)
        ax.yaxis.set_major_locator(LogLocator(base=10, numticks=6))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{y:g}"))
        ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0, t[-1]); ax.set_xticks([0, 1800, 3600]); ax.set_xticklabels(["0", "1,800", "3,600"])
    ax.tick_params(labelsize=6.5)
    ax.set_title(rf"({'abcdefghijklmno'[i - 1]}) $\gamma_{{{i}}}$: {NAMES[i]}", fontsize=7, pad=3)
    if i > 10:
        ax.set_xlabel("Time (s)")
h, l = axs[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=2, handlelength=2.4)
fig.subplots_adjust(left=0.05, right=0.975, top=0.88, bottom=0.09, wspace=0.38, hspace=0.62)

out = HERE / "figures" / "gamma"; out.mkdir(parents=True, exist_ok=True)
base = str(out / f"gamma_{cache_name(key)[:-3]}")
for ext in (["pdf", "pgf"] if USE_TEX else ["pdf"]):
    fig.savefig(f"{base}.{ext}")
fig.savefig(f"{base}.png", dpi=250)
print("->", base)
