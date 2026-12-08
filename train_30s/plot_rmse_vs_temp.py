r"""
plot_rmse_vs_temp.py - 30-s prediction error of the control model per state vs ambient temperature
(same layout as the group's figure: 8 panels, one point per ambient temperature, one line per parameter source).

For every run in Data/converted (our Simscape runs) the control model is started at the measured state every 15 s,
gets the inputs Simscape got for the next 30 s (RK4, 1 s, as the NMPC) and its prediction is compared with Simscape.
RMSE over all windows and steps of all runs at that temperature. Lines:
    lookup table            -> p1..p11 from the interpolation table (paper)
    nn_george.mat           -> our one-step network with the 21 degC selection (SCHED_MODE = 'george')
    nn_george_30s.mat       -> our 30-s trained network, cabin only (SCHED_MODE = 'george_30s')
    nn_george_30s_all.mat   -> our 30-s trained network, all 11 parameters (SCHED_MODE = 'george_30s_all')
    nn_george_30s_all_abd.mat -> the same, trained on Abdirahman's 18 rule runs + our step runs (our rule runs = test)
Open marker = -7 degC, the temperature that was never used for training (both networks).

Two figures: one over the rule-based runs, one over the signal runs (NMPC-like inputs).

Run from the repo folder:
    python train_30s\plot_rmse_vs_temp.py                          (lookup table + the two networks above)
    python train_30s\plot_rmse_vs_temp.py george_30s george_6in_pressure   (other networks: nn_<name>.mat)
Writes Results/rmse_vs_temp_<date>/ : rmse_vs_temp_rule.png/.pdf, rmse_vs_temp_signal.png/.pdf, rmse_vs_temp.csv
Needs matplotlib (python -m pip install matplotlib). Uses the cached fluid properties of train_param_nn_30s.py.
"""
import os
import sys
import time

import numpy as np
import torch

import train_param_nn_30s as T30                      # same folder: data, windows, networks, 30-s simulation

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
except ImportError:
    sys.exit("matplotlib is missing: python -m pip install matplotlib")

# ------------------------------------------------------------------ settings
DEFAULT_NETS = [("george", "NN, one-step labels (21 °C selection)"),
                ("george_30s", "NN, 30-s training (cabin p1, p2, p8)"),
                ("george_30s_all", "NN, 30-s training (all 11 parameters)"),
                ("george_30s_all_abd", "NN, 30-s, all 11, Abdirahman's rule data + step runs")]
TEST_TEMPS = T30.TEST_TEMPS                           # open marker (never used in training)
# panel: (state index in the model, caption, unit)  -- same order as the group's figure
PANELS = [(8, "(a) Cabin air temperature $T_\\mathrm{cair}$.", "K"),
          (7, "(b) Cabin interior temperature $T_\\mathrm{cint}$.", "K"),
          (4, "(c) Battery temperature $T_\\mathrm{b}$.", "K"),
          (0, "(d) Motor temperature $T_\\mathrm{mot}$.", "K"),
          (1, "(e) Inverter temperature $T_\\mathrm{inv}$.", "K"),
          (2, "(f) DC-DC temperature $T_\\mathrm{dcdc}$.", "K"),
          (5, "(g) Low-side pressure $p_\\mathrm{in}$.", "bar"),
          (6, "(h) High-side pressure $p_\\mathrm{out}$.", "bar")]
STATE_NAMES = ["motT", "invT", "dcdcT", "SOC", "batT", "p_in", "p_out", "cabIntT", "cabAirT"]
# Okabe-Ito colours (checked for colour-blind separation); line style differs too
STYLE = {"lookup table": dict(color="#E69F00", ls="-.", lw=1.5)}
NET_STYLES = [dict(color="#0072B2", ls="--", lw=1.5), dict(color="#009E73", ls="-", lw=1.8),
              dict(color="#CC79A7", ls=":", lw=1.8), dict(color="#56B4E9", ls=(0, (5, 1)), lw=1.5)]


def sources(W, names):
    """{label: gamma [W, 11]} for the lookup table and every network file that exists."""
    out = {"lookup table": W["tab"]}
    for i, (name, label) in enumerate(names):
        f = T30.REPO / f"nn_{name}.mat"
        if not f.exists():
            print(f"  (skipped nn_{name}.mat: not in {T30.REPO})")
            continue
        gam, ood = T30.mat_net_gamma(str(f), W)
        print(f"  nn_{name}.mat: outside its training range (table used) on {100 * ood:.0f}% of the windows")
        out[label] = gam
        STYLE[label] = NET_STYLES[i % len(NET_STYLES)]
    return out


def rmse_table(W, gammas, mask):
    """rows: (temperature, source) -> RMSE of the 9 states (K, bar) over the windows in mask."""
    Tamb = W["Tamb"].numpy()
    res = {}
    for T in sorted(set(Tamb[mask])):
        idx = np.where(mask & (Tamb == T))[0]
        Wt = T30.sub(W, idx)
        for src, gam in gammas.items():
            res[(T, src)] = T30.horizon_rmse_batched(Wt, gam[torch.as_tensor(idx)]).numpy()
        print(f"    {T:+5.0f} degC: {len(idx)} windows", flush=True)
    return res


def plot(res, srcs, title, out_base):
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "stix", "font.size": 9,
                         "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6})
    temps = sorted({T for T, _ in res})
    fig, axs = plt.subplots(2, 4, figsize=(11.5, 6.4))
    for ax, (si, cap, unit) in zip(axs.ravel(), PANELS):
        top, ys = 0.0, []
        for src in srcs:
            y = np.array([res[(T, src)][si] for T in temps])
            st = STYLE[src]
            ax.plot(temps, y, color=st["color"], ls=st["ls"], lw=st["lw"], marker="o", ms=4.5, zorder=3)
            for T, v in zip(temps, y):                               # open marker at the unseen temperature
                if T in TEST_TEMPS:
                    ax.plot([T], [v], marker="o", ms=7.5, mfc="white", mec=st["color"], mew=1.6, ls="none",
                            zorder=4)
            top = max(top, np.nanmax(y))
            ys.append(y)
        if len(ys) > 1 and all(np.allclose(y, ys[0], rtol=0.01, atol=1e-4) for y in ys[1:]):
            ax.set_title("all lines coincide", fontsize=7.5,
                         color="0.4", pad=4)
        ax.set_ylim(0, 1.12 * top if top > 0 else 1)
        ax.set_xlim(min(temps) - 1.5, max(temps) + 1.5)
        ax.set_xlabel("Ambient temperature (°C)")
        ax.set_ylabel(f"RMSE ({unit})")
        ax.grid(axis="x", ls=":", lw=0.6, color="0.6")
        ax.text(0.5, -0.34, cap, transform=ax.transAxes, ha="center", va="top", fontsize=9.5)
    handles = [Line2D([], [], color=STYLE[s]["color"], ls=STYLE[s]["ls"], lw=STYLE[s]["lw"], marker="o", ms=4.5,
                      label=s) for s in srcs]
    handles.append(Line2D([], [], ls="none", marker="o", ms=7.5, mfc="white", mec="0.35", mew=1.6,
                          label=", ".join(f"{t:g}".replace("-", "\u2212") for t in TEST_TEMPS) + " °C: never used in training"))
    fig.legend(handles=handles, loc="upper center", ncol=3 if len(handles) > 4 else 2, frameon=True, edgecolor="0.2", fontsize=9,
               bbox_to_anchor=(0.5, 1.0))
    fig.suptitle(title, y=0.905, fontsize=9.5, color="0.25")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.82, bottom=0.12, wspace=0.42, hspace=0.62)
    for ext in ("png", "pdf"):
        fig.savefig(f"{out_base}.{ext}", dpi=200 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out_base}.png / .pdf")


def main():
    names = [(a, f"nn_{a}") for a in sys.argv[1:]] or DEFAULT_NETS
    out = T30.REPO / "Results" / ("rmse_vs_temp_" + time.strftime("%Y_%m_%d_%H_%M"))
    os.makedirs(out, exist_ok=True)
    print("Loading our runs (cached fluid properties) ...", flush=True)
    profs = T30.load_all_ours()
    table = T30.G.TableGamma(T30.TABLE_FILE)
    W = T30.cat([T30.windows(p, table, n, T30.group_of(p)) for n, p in profs.items()])
    gammas = sources(W, names)
    srcs = list(gammas)
    sig = W["sig"].numpy() > 0
    csv = ["data,T_amb_C,source," + ",".join(STATE_NAMES)]
    for key, mask, title in [("rule", ~sig, "30-s prediction error on the rule-based Simscape runs"),
                             ("signal", sig, "30-s prediction error on the signal runs (NMPC-like inputs)")]:
        if not mask.any():
            continue
        print(f"\n{title}:", flush=True)
        res = rmse_table(W, gammas, mask)
        plot(res, srcs, title, str(out / f"rmse_vs_temp_{key}"))
        for (T, s), v in sorted(res.items(), key=lambda kv: (kv[0][0], srcs.index(kv[0][1]))):
            csv.append(f"{key},{T:g},{s.replace(',', ';')}," + ",".join(f"{x:.4f}" for x in v))
        # short print: cabin air and p_out per temperature
        print(f"    {'':6s}" + "".join(f"{s[:24]:>26s}" for s in srcs) + "   (cabin air K / p_out bar)")
        for T in sorted({T for T, _ in res}):
            print(f"    {T:+5.0f} " + "".join(f"{res[(T, s)][8]:>15.3f} / {res[(T, s)][6]:6.2f}  " for s in srcs))
    (out / "rmse_vs_temp.csv").write_text("\n".join(csv) + "\n", encoding="utf-8")
    print(f"\nSaved in {out}")


if __name__ == "__main__":
    main()
