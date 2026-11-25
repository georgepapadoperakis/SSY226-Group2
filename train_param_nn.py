"""
train_param_nn.py  -  Step 4: train the network that gives the physics COM its parameters p1..p11.

Input : Data/labels/id_labels.csv   (from id_step3_fit.py: one row per 120 s window)
        Results/id_pre/<run>.mat     (from id_step2_precompute.m, only for the evaluation)
Output: nn_george.mat               -> get_tuneS.m (SCHED_MODE = 'george') and
                                       validate_com_fig2({'interp','george'})
        param_nn_output/results.txt, param_nn_output/params_vs_temp.png

What it does
  inputs  : outside temperature, temperatures and pressures of the system, 2-min mean battery
            current  (all known inside the NMPC when get_tuneS is called)
  outputs : p1..p11   (the network predicts log(p), so p is always positive)
  test    : same held-out runs as for the dynamics network: all NEDC, all CONST60, all -7 degC.
  score   : not "how close are the parameters" (different p can give the same behaviour), but
            "how well does the physics model with these parameters match Simscape"
            (misfit of the rate of change, as in id_step3; 0 = perfect, 1 = no better than
            "nothing changes"). Compared with p = 1 and with the best possible p (the labels).

Run from the project folder:   python train_param_nn.py      (about a minute)
"""
import csv
import os

import numpy as np
import torch
import torch.nn as nn
from scipy.io import savemat

import id_step3_fit as s3          # same folder: reuses the file reader and the window settings

# ------------------------------------------------------------------ settings
LABELS = os.path.join("Data", "labels", "id_labels.csv")
OUT = "param_nn_output"
NET_FILE = "nn_george.mat"
TEST_PROFILES = ["NEDC", "CONST60"]   # set both to [] for the final model trained on everything
TEST_TEMPS = [-7]
# network inputs, names as get_tuneS.m understands them (_C = degC, _bar = bar)
# FEATURES = ["Tamb_C", "motT_C", "invT_C", "batT_C", "cabIntT_C", "cabAirT_C",   # ORIG
#             "p_in_bar", "p_out_bar", "batI_avg"]
# NEW: only inputs that stay inside the training range under the NMPC. The training data come from the
# rule-based controller; with the 9 inputs above get_tuneS fell back to the original parameters 91 % of the
# time in closed loop (cabin interior: training range only up to ~13.5 degC).
FEATURES = ["Tamb_C", "batT_C", "cabAirT_C", "batI_avg"]
# NEW: parameters that keep the ORIGINAL value (written into nn_george.mat as from_interp, used by get_tuneS)
FROM_INTERP = [3, 4, 5, 6, 7, 9, 10, 11]
# loss weight per parameter: cabin air (p2, p8) and battery (p3) count most (Prashant)
P_WEIGHT = np.array([1.0, 3.0, 3.0, 0.5, 0.5, 1.0, 0.5, 3.0, 1.0, 1.0, 1.0])
HIDDEN = 32
EPOCHS = 3000
LR = 3e-3
WEIGHT_DECAY = 1e-4
ENV_MARGIN = 0.10      # OOD fallback in MATLAB: inputs more than 10 % of the range outside training
SEED = 0

STATES = ["motT", "invT", "dcdcT", "SOC", "batT", "p_in", "p_out", "cabIntT", "cabAirT"]


def feature_matrix(rows):
    out = []
    for r in rows:
        f = []
        for n in FEATURES:
            if n == "Tamb_C":
                f.append(r["T_amb_C"])
            elif n.endswith("_C"):
                f.append(r[n[:-2]] - 273.15)
            elif n.endswith("_bar"):
                f.append(r[n[:-4]] / 1e5)
            else:
                f.append(r[n])
        out.append(f)
    return np.array(out, float)


def group_of(r):
    if r["profile"] in TEST_PROFILES:
        return "TEST unseen cycle " + r["profile"]
    if r["T_amb_C"] in TEST_TEMPS:
        return f"TEST unseen temp {r['T_amb_C']:g}"
    return "train"


# ------------------------------------------------------------------ model rates for given p
def window_misfits(R, w0, p):
    """Misfit per state of the physics model's rate of change with parameters p, one window."""
    Xd, XD = R["Xd_meas"], R["XD"].astype(float)
    col = {n: i for i, n in enumerate(R["Pname"])}
    i0 = col["P0"]
    sl = slice(w0, w0 + s3.WIN)
    ok = np.isfinite(Xd[:, sl]).all(0) & np.isfinite(XD[:, sl, :]).all((0, 2))
    idx = np.arange(w0, w0 + s3.WIN)[ok]
    y, P0 = Xd[:, idx], XD[:, idx, i0]
    p7cols = sorted([(1.0, i0)] + [(float(n.split("=")[1]), i) for n, i in col.items() if n.startswith("p7=")])
    lp = np.log([v for v, _ in p7cols])
    Gtab = np.stack([XD[4, idx, c] for _, c in p7cols])
    q = np.clip(np.log(p[6]), lp[0], lp[-1])
    k = int(np.clip(np.searchsorted(lp, q) - 1, 0, len(lp) - 2))
    w = (q - lp[k]) / (lp[k + 1] - lp[k])
    A = XD[8, idx, col["p8=0"]]; C = XD[6, idx, col["p6=0"]]; G = XD[5, idx, col["p9=0"]]
    m = {0: p[4] * P0[0], 1: p[3] * P0[1], 7: p[0] * P0[7],
         4: p[2] * ((1 - w) * Gtab[k] + w * Gtab[k + 1]),
         8: p[1] * (A + p[7] * (P0[8] - A)),
         6: p[9] * (C + p[5] * (P0[6] - C)),
         5: p[10] * (G + p[8] * (P0[5] - G))}
    return {s: s3.rel_misfit(y[s], v) for s, v in m.items()}


# ------------------------------------------------------------------ main
def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(SEED); np.random.seed(SEED)

    with open(LABELS) as fh:
        rows = list(csv.DictReader(fh))
    for r in rows:
        for k, v in r.items():
            if k not in ("run", "profile"):
                r[k] = float(v)
    X = feature_matrix(rows)
    P = np.array([[r[f"p{i + 1}"] for i in range(11)] for r in rows])
    Y = np.log(P)
    grp = np.array([group_of(r) for r in rows])
    tr = grp == "train"
    print(f"{len(rows)} windows: {tr.sum()} train, {(~tr).sum()} test")

    # validation part of the training data (whole runs) for early stopping
    runs_tr = sorted(set(r["run"] for r, t in zip(rows, tr) if t))
    rng = np.random.default_rng(SEED)
    val_runs = set(rng.choice(runs_tr, size=max(1, len(runs_tr) // 6), replace=False))
    is_val = np.array([r["run"] in val_runs for r in rows]) & tr
    fit = tr & ~is_val

    xm, xs = X[fit].mean(0), X[fit].std(0) + 1e-9
    ym, ys = Y[fit].mean(0), Y[fit].std(0) + 1e-3        # p7 is constant -> tiny std, fine
    t = lambda a: torch.tensor(a, dtype=torch.float32)
    Xn, Yn = t((X - xm) / xs), t((Y - ym) / ys)
    wP = t(P_WEIGHT / P_WEIGHT.mean())

    net = nn.Sequential(nn.Linear(len(FEATURES), HIDDEN), nn.Tanh(),
                        nn.Linear(HIDDEN, HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, 11))
    opt = torch.optim.Adam(net.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    loss_fn = lambda a, b: (((a - b) ** 2) * wP).mean()
    fi, vi = torch.tensor(np.where(fit)[0]), torch.tensor(np.where(is_val)[0])
    best, best_state, since = np.inf, None, 0
    for ep in range(EPOCHS):
        net.train(); opt.zero_grad()
        l = loss_fn(net(Xn[fi]), Yn[fi]); l.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            lv = loss_fn(net(Xn[vi]), Yn[vi]).item()
        if lv < best - 1e-5:
            best, best_state, since = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            since += 1
        if ep % 500 == 0:
            print(f"epoch {ep:5d}  train {l.item():.4f}  val {lv:.4f}")
        if since > 300:
            print(f"early stop at epoch {ep}")
            break
    net.load_state_dict(best_state)
    with torch.no_grad():
        P_nn = np.exp(net(Xn).numpy() * ys + ym)
    P_nn = np.clip(P_nn, s3.P_LO, s3.P_HI)

    # ---------------- evaluation: misfit of the physics model with different parameter choices
    P_const = np.exp(np.median(Y[tr], 0))                # one fixed set: median of the training labels
    choices = {"p = 1": lambda i: np.ones(11), "fixed (median)": lambda i: P_const,
               "network": lambda i: P_nn[i], "best (labels)": lambda i: P[i]}
    res = {}                                              # (group, choice, state) -> list
    files = {}
    for i, r in enumerate(rows):
        if r["run"] not in files:
            files = {r["run"]: s3.load_mat(os.path.join(s3.IN_DIR, r["run"] + ".mat"))}
        R = files[r["run"]]
        for cname, fn in choices.items():
            for s, v in window_misfits(R, int(r["t_start"]), fn(i)).items():
                res.setdefault((grp[i], cname, s), []).append(v)

    L = [f"Inputs: {FEATURES}",
         f"{tr.sum()} training windows ({len(val_runs)} runs of them for early stopping), "
         f"{(~tr).sum()} test windows.",
         "",
         "Misfit of the physics model's rate of change vs Simscape (median over windows;",
         "0 = perfect, 1 = no better than 'nothing changes'). Lower is better.",
         "  p = 1          : no tuning",
         "  fixed (median) : one parameter set for all conditions",
         "  network        : parameters from the network (what the NMPC would use)",
         "  best (labels)  : the best possible parameters per window (limit for any scheduler)"]
    order = [0, 1, 4, 5, 6, 7, 8]
    for g in sorted(set(grp), key=lambda s: (s != "train", s)):
        L.append(f"\n== {g}  ({(grp == g).sum()} windows)")
        L.append(f"{'':16s}" + "".join(f"{STATES[s]:>9s}" for s in order))
        for c in choices:
            L.append(f"{c:16s}" + "".join(f"{np.median(res[(g, c, s)]):9.3f}" for s in order))
    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(OUT, "results.txt"), "w") as fh:
        fh.write(txt + "\n")

    # ---------------- export for MATLAB (format of get_tuneS.m)
    rngF = X[tr].max(0) - X[tr].min(0)
    lins = [m for m in net if isinstance(m, nn.Linear)]
    col = lambda a: np.asarray(a, float).reshape(-1, 1)
    d = {"features": np.array(FEATURES, dtype=object).reshape(-1, 1), "x_mean": col(xm), "x_std": col(xs),
         "n_layers": float(len(lins)), "act": "tanh", "out_transform": "exp",
         "y_mean": col(ym), "y_std": col(ys),
         "p_lo": col(np.full(11, s3.P_LO)), "p_hi": col(np.full(11, s3.P_HI)),
         "env_lo": col(X[tr].min(0) - ENV_MARGIN * rngF), "env_hi": col(X[tr].max(0) + ENV_MARGIN * rngF),
         "from_interp": np.array(FROM_INTERP, float).reshape(1, -1)}          # NEW
    for i, lin in enumerate(lins, 1):
        d[f"W{i}"] = lin.weight.detach().double().numpy()
        d[f"b{i}"] = col(lin.bias.detach().double().numpy())
    savemat(NET_FILE, d)
    torch.save(net.state_dict(), os.path.join(OUT, "param_nn.pt"))
    print(f"\nExported {NET_FILE}  (SCHED_MODE = 'george' in MATLAB)")

    # ---------------- plot: labels vs network per temperature
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        T = np.array([r["T_amb_C"] for r in rows]); temps = sorted(set(T))
        fig, ax = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
        for i in range(11):
            a = ax.flat[i]
            a.plot(temps, [np.median(P[T == v, i]) for v in temps], "-o", color="#4C72B0", label="labels (median)")
            a.plot(temps, [np.median(P_nn[T == v, i]) for v in temps], "-s", color="#C44E52", label="network (median)")
            a.set_yscale("log"); a.axhline(1, color="0.6", lw=0.8); a.grid(alpha=0.3); a.set_title(f"p{i + 1}")
        ax.flat[0].legend(fontsize=8)
        ax.flat[11].axis("off")
        for a in ax[-1]:
            a.set_xlabel("ambient temperature [°C]")
        fig.tight_layout(); fig.savefig(os.path.join(OUT, "params_vs_temp.png"), dpi=120)
    except Exception as e:
        print("plot skipped:", e)


if __name__ == "__main__":
    main()