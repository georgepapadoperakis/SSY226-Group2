r"""
param_identifiability.py - which of p1..p11 can the training data actually pin down?   (reads only, changes nothing)

Same data, same 30-s windows, same control model and same loss as train_param_nn_30s.py (Abdirahman's 18
rule-based runs + our step-signal runs, cabin interior as the NMPC measures it). For every window the 11
parameters are set to the lookup-table values; then ONE parameter at a time is changed by +-10 % and the change
of the 30-s prediction is measured. From that:

  1. Effect:        how much the 30-s error changes if a parameter is doubled or halved (the others at the table).
                    Almost no change -> the data cannot tell its value: the network can put it anywhere.
  2. Confusion:     two parameters that change the prediction in the same way cannot be told apart (only their
                    combination can). Measured with the collinearity index (Brun et al. 2001): a set of parameters
                    is learnable together while the index stays below 10.
  3. Learnable set: parameters added in order of effect while the index stays below 10, for
                    all data / only Abdirahman's rule-based runs / only the step-signal runs.
  4. Per run:       which runs carry the information on each parameter -> which step signals are missing.

Run from the repo folder (about 2-3 min):
    python train_30s\param_identifiability.py
    python train_30s\param_identifiability.py --stride 15        (all training windows, slower)
Writes Results\param_identifiability_<date>\ : identifiability.txt, per_run.csv,
       fig_effect.png, fig_param_state.png, fig_runs.png, fig_confusion.png
"""
import argparse
import csv
import os
import time
from pathlib import Path

import numpy as np
import torch

import train_param_nn_30s as T          # import first: sets the loss weights exactly as the training does
G = T.G

PN = [f"p{i}" for i in range(1, 12)]
MEANING = ["cabin interior (walls) heating rate", "cabin air heating rate", "battery heating rate",
           "inverter heating rate", "motor heating rate", "condenser term in the p_out equation",
           "battery heat-exchanger strength", "heat flow cabin walls -> cabin air", "evaporator term in the p_in equation",
           "p_out rate", "p_in rate"]
SHORT = ["walls", "cabin air", "battery", "inverter", "motor", "condenser", "bat. HX", "walls->air",
         "evaporator", "p_out rate", "p_in rate"]
STATES = ["motT", "invT", "dcdcT", "SOC", "batT", "p_in", "p_out", "cabIntT", "cabAirT"]
DELTA = 0.1                                  # +-10 % (in log units) for the sensitivities


# ----------------------------------------------------------------------------- data (as the training)
def load_windows(stride):
    print("Loading the training runs (step signals + Abdirahman's rule-based) ...", flush=True)
    profs = T.load_all_ours(pattern="tuning_data_*_SIG*.mat")
    profs.update(T.load_all_ours(T.CONV_ABD, T.CACHE_ABD, "put his data in Data\\abdirahman and run "
                                 "python train_30s\\convert_abdirahman.py first"))
    table = G.TableGamma(T.TABLE_FILE)
    T.STRIDE = stride
    ws = [T.windows(p, table, name, T.group_of(p)) for name, p in profs.items()]
    W = T.cat(ws)
    print(f"  {len(profs)} runs, {W['x0'].shape[0]} windows of {T.H} s (a new one every {stride} s)", flush=True)
    return W, profs


def run_label(name):
    """'m10_ABD_WLTCHW' -> 'rule WLTCHW -10', 'm7_SIG2_DriveCycle' -> 'SIG2 -7'."""
    tag, kind = name.split("_")[0], name.split("_")[1]
    T_ = "0" if tag == "0" else ("-" + tag[1:] if tag.startswith("m") else tag)
    return f"rule {name.split('_')[2]} {T_}" if kind == "ABD" else f"{kind} {T_}"


def run_order(name):
    tag, kind = name.split("_")[0], name.split("_")[1]
    T_ = 0 if tag == "0" else int(tag[1:])
    return (kind != "ABD", name.split("_")[2] if kind == "ABD" else "", T_, kind)


@torch.no_grad()
def rollout(W, gamma, bs=2048):
    out = []
    for s in range(0, W["x0"].shape[0], bs):
        idx = list(range(s, min(s + bs, W["x0"].shape[0])))
        out.append(G.simulate(T.sub(W, idx), gamma[idx]))
    return torch.cat(out)


# ----------------------------------------------------------------------------- identifiability tools
def corr(F):
    d = np.sqrt(np.clip(np.diag(F), 1e-300, None))
    return F / np.outer(d, d)


def coll_index(C, K):
    """Collinearity index of the parameter set K (Brun et al. 2001): 1/sqrt(smallest eigenvalue)."""
    if len(K) < 2:
        return 1.0
    lam = np.linalg.eigvalsh(C[np.ix_(K, K)]).min()
    return 1.0 / np.sqrt(max(lam, 1e-12))


def greedy_set(F, effect, thr, min_effect):
    """Add parameters in order of effect while the collinearity index stays below thr."""
    C = corr(F)
    K, why = [], {}
    for i in np.argsort(-effect):
        if effect[i] < min_effect:
            why[i] = "too little effect"
            continue
        if coll_index(C, K + [i]) < thr:
            K.append(i)
        else:
            j = max(K, key=lambda k: abs(C[i, k]))
            why[i] = f"confused with {PN[j]} (corr {C[i, j]:+.2f})"
    return K, why


# ----------------------------------------------------------------------------- figures
def figures(out, eff2, eff05, S_state, share, runs, C, status):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LinearSegmentedColormap, LogNorm
    except ImportError:
        print("(matplotlib missing: no figures)")
        return
    plt.rcParams.update({"font.family": "serif", "font.size": 9.5, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})
    ink, ink2 = "#0b0b0b", "#52514e"
    seq = LinearSegmentedColormap.from_list("seq", ["#f4f8fd", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])
    div = LinearSegmentedColormap.from_list("div", ["#1c5cab", "#86b6ef", "#f0efec", "#ef9a99", "#c13332"])
    short = [f"{p}  {m}" for p, m in zip(PN, MEANING)]

    # 1) effect of doubling / halving each parameter on the 30-s error (signed: below 0 = the error gets SMALLER)
    fig, ax = plt.subplots(figsize=(11, 5.0))
    x = np.arange(11)
    ax.bar(x - 0.2, eff05, 0.38, color="#2a78d6", edgecolor="white", lw=0.6, label="parameter halved (x0.5)")
    ax.bar(x + 0.2, eff2, 0.38, color="#eb6834", edgecolor="white", lw=0.6, label="parameter doubled (x2)")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.axhline(0, color=ink, lw=0.7)
    for yy in (2.0, -2.0):
        ax.axhline(yy, color=ink2, ls=(0, (3, 2)), lw=0.8)
    ax.text(-0.55, 2.3, "+-2 %: below this the data hardly sees the parameter", fontsize=8, color=ink2, va="bottom")
    ax.set_xticks(x, [f"{p}\n{m}\n{st}" for p, m, st in zip(PN, SHORT, status)], fontsize=8)
    ax.set_xlim(-0.6, 10.6)
    lim = max(np.abs(eff05).max(), np.abs(eff2).max()) * 3
    ax.set_ylim(-lim, lim)
    ax.set_ylabel("change of the 30-s error (%)")
    ax.set_title("Change of the 30-s prediction error when ONE parameter is halved or doubled (others at the lookup "
                 "table)\nbelow 0: the error gets smaller, so the table value of that parameter is off", fontsize=10)
    ax.grid(axis="y", color="0.92", lw=0.6); ax.set_axisbelow(True)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    fig.tight_layout(); fig.savefig(out / "fig_effect.png", dpi=180); plt.close(fig)

    # 2) which state each parameter moves
    fig, ax = plt.subplots(figsize=(8.5, 5.6))
    M = np.maximum(S_state, 1e-4)
    im = ax.imshow(M, cmap=seq, norm=LogNorm(vmin=max(1e-3, M.max() * 1e-4), vmax=M.max()), aspect="auto")
    ax.set_xticks(range(9), STATES); ax.set_yticks(range(11), short, fontsize=8.5)
    ax.set_title("Which predicted state each parameter moves\n(RMS change over 30 s per 100 % parameter change, "
                 "in loss-scale units; cabIntT is not scored)", fontsize=10)
    for i in range(11):
        for s in range(9):
            ax.text(s, i, f"{S_state[i, s]:.2g}", ha="center", va="center", fontsize=6.8,
                    color="white" if M[i, s] > M.max() * 0.03 else ink)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(out / "fig_param_state.png", dpi=180); plt.close(fig)

    # 3) where the information on each parameter comes from (share per run)
    fig, ax = plt.subplots(figsize=(max(10, 0.42 * len(runs) + 3), 5.6))
    im = ax.imshow(100 * share, cmap=seq, vmin=0, vmax=max(10, (100 * share).max()), aspect="auto")
    ax.set_xticks(range(len(runs)), [run_label(r) for r in runs], rotation=90, fontsize=7.5)
    ax.set_yticks(range(11), short, fontsize=8.5)
    for i in range(11):
        for r in range(len(runs)):
            v = 100 * share[i, r]
            if v >= 1:
                ax.text(r, i, f"{v:.0f}", ha="center", va="center", fontsize=6.5,
                        color="white" if v > 0.45 * max(10, (100 * share).max()) else ink)
    n_abd = sum(r.split("_")[1] == "ABD" for r in runs)
    ax.axvline(n_abd - 0.5, color=ink, lw=1.0)
    ax.set_title("Where the information on each parameter comes from (% per run; each row sums to 100)\n"
                 "left: Abdirahman's rule-based runs    right: step-signal runs", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8, label="%")
    fig.tight_layout(); fig.savefig(out / "fig_runs.png", dpi=180); plt.close(fig)

    # 4) confusion between parameters (correlation of their effects)
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    im = ax.imshow(C, cmap=div, vmin=-1, vmax=1)
    ax.set_xticks(range(11), PN); ax.set_yticks(range(11), PN)
    for i in range(11):
        for j in range(11):
            ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=7,
                    color="white" if abs(C[i, j]) > 0.75 else ink)
    ax.set_title("Do two parameters change the prediction in the same way?\n"
                 "(+-1 = same effect: only their combination can be learned)", fontsize=10)
    fig.colorbar(im, ax=ax, shrink=0.8)
    fig.tight_layout(); fig.savefig(out / "fig_confusion.png", dpi=180); plt.close(fig)
    print("  saved fig_effect.png, fig_param_state.png, fig_runs.png, fig_confusion.png")


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description="Which of p1..p11 can the training data determine?")
    ap.add_argument("--stride", type=int, default=30, help="a new 30-s window every STRIDE s (training: 15)")
    ap.add_argument("--ci", type=float, default=10.0, help="collinearity-index limit (Brun et al.: 10..15)")
    ap.add_argument("--min-effect", type=float, default=2.0,
                    help="smallest error change [%%] for doubling OR halving that counts as an effect")
    ap.add_argument("--out", help="output folder (default Results\\param_identifiability_<date>)")
    args = ap.parse_args()
    out = Path(args.out) if args.out else T.REPO / "Results" / ("param_identifiability_" + time.strftime("%Y_%m_%d_%H_%M"))
    os.makedirs(out, exist_ok=True)

    t0 = time.time()
    W, profs = load_windows(args.stride)
    tab = W["tab"].clone()
    sc = G.loss_scale(W)
    wts = G.STATE_W.clone()
    N, H = W["x0"].shape[0], T.H

    print("30-s rollouts with the lookup table, then each parameter changed alone ...", flush=True)
    X0 = rollout(W, tab)
    L0 = G.scaled_loss(X0, W["x_true"], sc).item()
    J = torch.zeros(N, H, 9, 11, dtype=G.DT)           # d(prediction)/d(log p_i), in loss units incl. state weight
    Js = torch.zeros(11, 9, dtype=G.DT)                # per state, without the state weight
    eff2, eff05 = np.zeros(11), np.zeros(11)
    wl = lambda X: (((X - W["x_true"]) / sc).pow(2) * wts).mean((1, 2)).numpy()   # loss per window
    Lw0, Lw2, Lw05 = wl(X0), np.zeros((N, 11)), np.zeros((N, 11))
    for i in range(11):
        res = {}
        for name, f in (("up", np.exp(DELTA)), ("dn", np.exp(-DELTA)), ("x2", 2.0), ("x05", 0.5)):
            g = tab.clone(); g[:, i] = g[:, i] * f
            res[name] = rollout(W, g)
        d = (res["up"] - res["dn"]) / (2 * DELTA) / sc
        Js[i] = d.pow(2).mean((0, 1)).sqrt()
        J[..., i] = d * wts.sqrt()
        Lw2[:, i], Lw05[:, i] = wl(res["x2"]), wl(res["x05"])
        eff2[i] = 100 * (Lw2[:, i].mean() / Lw0.mean() - 1)
        eff05[i] = 100 * (Lw05[:, i].mean() / Lw0.mean() - 1)
        print(f"  {PN[i]:>3s}: error change x0.5 {eff05[i]:+8.2f} %   x2 {eff2[i]:+8.2f} %", flush=True)

    Jf = J.reshape(N, H * 9, 11)
    F_all = torch.einsum("nki,nkj->ij", Jf, Jf).numpy() / (N * H * 9)
    effect = np.maximum(np.abs(eff2), np.abs(eff05))
    sens = np.sqrt(np.diag(F_all))
    C = corr(F_all)

    # learnable sets for all data / rule-based only / step signals only
    is_sig = W["sig"].numpy() > 0
    sets = {}
    for lab, m in (("all training data", np.ones(N, bool)), ("only Abdirahman's rule-based runs", ~is_sig),
                   ("only the step-signal runs", is_sig)):
        Jm = Jf[torch.as_tensor(np.where(m)[0])]
        Fm = torch.einsum("nki,nkj->ij", Jm, Jm).numpy() / max(1, m.sum() * H * 9)
        # effect on this subset's own 30-s error (doubling or halving, whichever is larger)
        eff_m = 100 * np.maximum(np.abs(Lw2[m].mean(0) / Lw0[m].mean() - 1), np.abs(Lw05[m].mean(0) / Lw0[m].mean() - 1))
        sets[lab] = (greedy_set(Fm, eff_m, args.ci, args.min_effect), coll_index(corr(Fm), list(range(11))))

    # information per run
    runs = sorted(profs, key=run_order)
    info_w = Jf.pow(2).sum(1).numpy()                   # [N, 11]
    info = np.stack([info_w[W["run"] == r].sum(0) for r in runs], 1)   # [11, R]
    share = info / np.clip(info.sum(1, keepdims=True), 1e-300, None)

    K_all, why_all = sets["all training data"][0]
    status = []
    for i in range(11):
        status.append("learnable" if i in K_all else ("weak" if why_all.get(i, "").startswith("too") else
                                                      "confused w. " + why_all[i].split()[2]))

    # ---------------- text report
    Lines = ["Which of p1..p11 can the training data pin down?  (30-s windows, model and loss as train_param_nn_30s.py)",
             f"{len(profs)} runs ({(~is_sig).sum()} windows rule-based, {is_sig.sum()} windows step-signal), "
             f"{N} windows of {H} s. Parameters at the lookup table; 30-s error with the table = {L0:.3f} (loss units).",
             "", "1) Effect: change of the 30-s error when ONE parameter is halved / doubled (others at the table)",
             f"   (below {args.min_effect:g} % for both: the data hardly sees this parameter)", "",
             f"   {'':4s} {'meaning':42s} {'x0.5':>9s} {'x2':>9s}   {'moves mostly':18s} status"]
    for i in range(11):
        top = np.argsort(-Js[i].numpy())[:2]
        Lines.append(f"   {PN[i]:4s} {MEANING[i]:42s} {eff05[i]:+8.2f}% {eff2[i]:+8.2f}%   "
                     f"{', '.join(STATES[s] for s in top):18s} {status[i]}")
    Lines += ["", f"2) Learnable together (collinearity index < {args.ci:g}; parameters added in order of effect)", ""]
    for lab, ((K, why), ci_full) in sets.items():
        Lines.append(f"   {lab}: {', '.join(PN[k] for k in sorted(K)) or '-'}   ({len(K)} of 11; index of all 11 = {ci_full:.0f})")
        for i in sorted(why):
            Lines.append(f"      {PN[i]:4s} not learnable: {why[i]}")
        Lines.append("")
    lam, V = np.linalg.eigh(C)
    Lines += ["3) Combinations the data cannot see (smallest eigenvalues of the effect correlation):"]
    for e in range(3):
        comp = [(PN[i], V[i, e]) for i in np.argsort(-np.abs(V[:, e])) if abs(V[i, e]) >= 0.3]
        txt = "  and  ".join(f"{p} {'up' if v > 0 else 'down'}" for p, v in comp)
        Lines.append(f"   eigenvalue {lam[e]:.1e}: {txt}  -> almost the same 30-s prediction")
    Lines += ["", "4) Where the information comes from (share of each parameter's information, %):",
              f"   {'':4s} {'rule-based':>10s} {'step signals':>12s}   best run"]
    for i in range(11):
        sr = 100 * share[i, [k for k, r in enumerate(runs) if r.split('_')[1] == 'ABD']].sum()
        best = runs[int(np.argmax(share[i]))]
        Lines.append(f"   {PN[i]:4s} {sr:9.0f}% {100 - sr:11.0f}%   {run_label(best)} ({100 * share[i].max():.0f} %)")
    Lines += ["", "Note: the step signals move all inputs at the same time, and the battery pump always equals the "
              "motor pump.", "Parameters whose effects are confused need a signal that moves ONE thing at a time "
              "(e.g. only the battery pump, only the blower)."]
    txt = "\n".join(Lines)
    print("\n" + txt)
    (out / "identifiability.txt").write_text(txt + "\n", encoding="utf-8")

    with open(out / "per_run.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["run"] + [f"{p}_share_pct" for p in PN])
        for r_i, r in enumerate(runs):
            w.writerow([run_label(r)] + [f"{100 * share[i, r_i]:.2f}" for i in range(11)])
    figures(out, eff2, eff05, Js.numpy(), share, runs, C, status)
    print(f"\nSaved in {out}   ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
