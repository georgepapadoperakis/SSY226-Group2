"""
id_step3_fit.py  -  Step 3 of the parameter identification: find the best p1..p11 per 2-minute window.

Input : Results/id_pre/<run>.mat   (from id_step2_precompute.m, one file per run)
Output: Data/labels/id_labels.csv  one row per window: run info, mean conditions, p1..p11, fit quality
        Data/labels/id_step3_report.txt
        Data/labels/id_step3_overview.png

Idea (simple version)
  For every second, step 2 stored
     - how fast each state REALLY changed in Simscape   (Xd_meas)
     - how fast the physics model SAYS it changes, for a few parameter settings (XD)
  Each parameter only scales one part of the model, so from those few settings the model's
  answer can be rebuilt for ANY p1..p11:
     motT     dx1 = p5 * a                    invT    dx2 = p4 * a
     batT     dx5 = p3 * g(p7)  (p7 from grid)  cabInt  dx8 = p1 * a
     cabAir   dx9 = p2 * (A + p8*B)
     p_in     dx6 = p11 * (p9*E + G)          p_out   dx7 = p10 * (C + p6*D)
     (dcdcT and SOC have no parameter.)
  For every 120 s window we pick the p values that make the model's rate of change match the
  measured one best (least squares). Search range 0.1..10, like the existing tunedVariables.
  A weak pull towards p = 1 (PRIOR) keeps a parameter at its nominal value when the window
  contains no information about it (e.g. the state hardly changes).

Run from the project folder:   python id_step3_fit.py      (takes a few minutes)
"""
import glob
import os

import numpy as np

# ------------------------------------------------------------------ settings
IN_DIR = os.path.join("Results", "id_pre")
OUT_DIR = os.path.join("Data", "labels")
WIN = 120            # window length [s], same as get_tuneS (batI_avg) and the existing labels
MIN_SAMPLES = 60     # skip windows with fewer valid seconds
P_LO, P_HI = 0.1, 10.0
NGRID = 81           # search grid points per parameter (log-spaced 0.1..10)
PRIOR = 0.01         # pull towards p = 1  (0 = none). Cost = misfit/signal + PRIOR * sum(log(p)^2)
# NEW (29 Nov 2026): how to fit the pressure parameters p6 (p_out) and p9 (p_in)
#   "rate"  : original - match the measured rate of change dp/dt (does not work for the pressures:
#             they change within seconds, the fit explains almost nothing, p10 runs to the 0.1 limit)
#   "level" : choose p6 / p9 so that the model's pressure is AT REST at the measured pressure
#             (p_out: C + p6*D = 0,  p_in: G + p9*E = 0). This fixes the pressure LEVEL the model
#             settles at; p10 / p11 (only the speed) are then fitted on the rate as before.
PRESSURE_FIT = "level"

STATE_NAMES = ["motT", "invT", "dcdcT", "SOC", "batT", "p_in", "p_out", "cabIntT", "cabAirT"]
GRID = np.logspace(np.log10(P_LO), np.log10(P_HI), NGRID)
LOGG = np.log(GRID)


# ------------------------------------------------------------------ loading
def load_mat(f):
    """Read one id_pre file (MATLAB v7 or v7.3) into a dict of numpy arrays / strings."""
    try:
        import scipy.io as sio
        m = sio.loadmat(f, squeeze_me=True)
        out = {k: v for k, v in m.items() if not k.startswith("__")}
        out["Pname"] = [str(s) for s in np.atleast_1d(out["Pname"])]
        for k in ("profile", "source"):
            out[k] = str(out.get(k, ""))
        return out
    except NotImplementedError:      # v7.3 file -> HDF5
        import h5py
        out = {}
        with h5py.File(f, "r") as h:
            for k in h.keys():
                if k.startswith("#"):
                    continue
                d = h[k]
                if k == "Pname":
                    out[k] = ["".join(chr(c) for c in np.array(h[r]).ravel()) for r in np.array(d).ravel()]
                elif d.dtype == np.uint16 and k in ("profile", "source"):
                    out[k] = "".join(chr(c) for c in np.array(d).ravel())
                else:
                    out[k] = np.squeeze(np.array(d).T)
        return out


# ------------------------------------------------------------------ fitting helpers
def fit_one(y, a):
    """dx = p * a.  Returns p and relative misfit."""
    S = float(y @ y) + 1e-30
    cost = ((y[None, :] - GRID[:, None] * a[None, :]) ** 2).sum(1) / S + PRIOR * LOGG ** 2
    i = int(np.argmin(cost))
    return GRID[i], cost[i] - PRIOR * LOGG[i] ** 2


def fit_two_affine(y, A, B):
    """dx = p * (A + q*B).  Returns p, q, relative misfit."""
    S = float(y @ y) + 1e-30
    best = (np.inf, 1.0, 1.0, 1.0)
    for j, q in enumerate(GRID):
        m = A + q * B
        c = ((y[None, :] - GRID[:, None] * m[None, :]) ** 2).sum(1) / S + PRIOR * (LOGG ** 2 + LOGG[j] ** 2)
        i = int(np.argmin(c))
        if c[i] < best[0]:
            best = (c[i], GRID[i], q, c[i] - PRIOR * (LOGG[i] ** 2 + LOGG[j] ** 2))
    return best[1], best[2], best[3]


def fit_bat(y, Gtab, p7vals):
    """dx = p3 * g(p7), g interpolated (linear in log p7) between the stored p7 settings."""
    S = float(y @ y) + 1e-30
    lp = np.log(p7vals)
    best = (np.inf, 1.0, 1.0, 1.0)
    for j, q in enumerate(GRID):
        k = np.clip(np.searchsorted(lp, LOGG[j]) - 1, 0, len(lp) - 2)
        w = (LOGG[j] - lp[k]) / (lp[k + 1] - lp[k])
        m = (1 - w) * Gtab[k] + w * Gtab[k + 1]
        c = ((y[None, :] - GRID[:, None] * m[None, :]) ** 2).sum(1) / S + PRIOR * (LOGG ** 2 + LOGG[j] ** 2)
        i = int(np.argmin(c))
        if c[i] < best[0]:
            best = (c[i], GRID[i], q, c[i] - PRIOR * (LOGG[i] ** 2 + LOGG[j] ** 2))
    return best[1], best[2], best[3]


def level_fit(C, D):
    """NEW: p so that C + p*D is as close to 0 as possible (model at rest at the measured state)."""
    den = float(D @ D)
    if den < 1e-30:
        return 1.0
    return float(np.clip(-float(C @ D) / den, P_LO, P_HI))


def rms(v):
    return float(np.sqrt(np.mean(v ** 2)))


def rel_misfit(y, m):
    return float(((y - m) ** 2).sum() / ((y ** 2).sum() + 1e-30))


# ------------------------------------------------------------------ one run
def fit_run(R):
    X, Xd, XD = R["X"], R["Xd_meas"], R["XD"].astype(float)      # (9,N), (9,N), (9,N,nP)
    names = R["Pname"]
    col = {n: i for i, n in enumerate(names)}
    i0 = col["P0"]
    # battery: model answer for every stored p7 value (P0 is p7 = 1)
    p7cols = [(1.0, i0)] + [(float(n.split("=")[1]), i) for n, i in col.items() if n.startswith("p7=")]
    p7cols.sort()
    p7vals = np.array([v for v, _ in p7cols])
    N = X.shape[1]
    mode = np.atleast_1d(R.get("mode", np.full(N, np.nan))).astype(float)
    batI = np.atleast_1d(R.get("batImeas", np.full(N, np.nan))).astype(float)
    spd = np.atleast_1d(R.get("vehSpeedKmh", np.full(N, np.nan))).astype(float)

    rows = []
    for w0 in range(0, N - WIN + 1, WIN):
        sl = slice(w0, w0 + WIN)
        ok = np.isfinite(Xd[:, sl]).all(0) & np.isfinite(XD[:, sl, :]).all((0, 2))
        if ok.sum() < MIN_SAMPLES:
            continue
        idx = np.arange(w0, w0 + WIN)[ok]
        y = Xd[:, idx]
        P0 = XD[:, idx, i0]
        p = np.ones(11)
        mis_nom, mis_fit = {}, {}

        def rec(s, m_fit):
            mis_nom[s] = rel_misfit(y[s], P0[s])
            mis_fit[s] = rel_misfit(y[s], m_fit)

        # motor (p5), inverter (p4), cabin interior (p1): one multiplier each
        for s, k in ((0, 4), (1, 3), (7, 0)):
            p[k], _ = fit_one(y[s], P0[s])
            rec(s, p[k] * P0[s])
        # battery: p3 * g(p7)
        Gtab = np.stack([XD[4, idx, c] for _, c in p7cols])
        p[2], p[6], _ = fit_bat(y[4], Gtab, p7vals)
        k = np.clip(np.searchsorted(np.log(p7vals), np.log(p[6])) - 1, 0, len(p7vals) - 2)
        wgt = (np.log(p[6]) - np.log(p7vals[k])) / (np.log(p7vals[k + 1]) - np.log(p7vals[k]))
        rec(4, p[2] * ((1 - wgt) * Gtab[k] + wgt * Gtab[k + 1]))
        # cabin air: p2 * (A + p8*B)
        A = XD[8, idx, col["p8=0"]]; B = P0[8] - A
        p[1], p[7], _ = fit_two_affine(y[8], A, B)
        rec(8, p[1] * (A + p[7] * B))
        # p_out: p10 * (C + p6*D)
        C = XD[6, idx, col["p6=0"]]; D = P0[6] - C
        # ORIG p[9], p[5], _ = fit_two_affine(y[6], C, D)
        # ORIG rec(6, p[9] * (C + p[5] * D))
        p10_rate, p6_rate, _ = fit_two_affine(y[6], C, D)               # original (rate) fit
        if PRESSURE_FIT == "level":                                      # NEW
            p[5] = level_fit(C, D)
            p[9], _ = fit_one(y[6], C + p[5] * D)
        else:
            p[9], p[5] = p10_rate, p6_rate
        rec(6, p[9] * (C + p[5] * D))
        lvl_out = (rms(C + D), rms(C + p6_rate * D), rms(C + p[5] * D))  # NEW: how far from rest
        # p_in: p11 * (p9*E + G)
        G = XD[5, idx, col["p9=0"]]; E = P0[5] - G
        # ORIG p[10], p[8], _ = fit_two_affine(y[5], G, E)          # same form: p11*(G + p9*E)
        # ORIG rec(5, p[10] * (G + p[8] * E))
        p11_rate, p9_rate, _ = fit_two_affine(y[5], G, E)                # original (rate) fit
        if PRESSURE_FIT == "level":                                      # NEW
            p[8] = level_fit(G, E)
            p[10], _ = fit_one(y[5], G + p[8] * E)
        else:
            p[10], p[8] = p11_rate, p9_rate
        rec(5, p[10] * (G + p[8] * E))
        lvl_in = (rms(G + E), rms(G + p9_rate * E), rms(G + p[8] * E))   # NEW

        xm = X[:, sl].mean(1)
        md = mode[sl][np.isfinite(mode[sl])]
        row = dict(run=R["_name"], T_amb_C=float(R["T_amb_C"]), profile=R["profile"], t_start=w0,
                   n_valid=int(ok.sum()),
                   mode=float(np.bincount(md.astype(int)).argmax()) if md.size and (md >= 0).all() else np.nan,
                   batI_avg=float(np.nanmean(batI[sl])), speed_kmh=float(np.nanmean(spd[sl])))
        for i, n in enumerate(STATE_NAMES):
            row[n] = float(xm[i])
        for i in range(11):
            row[f"p{i + 1}"] = float(p[i])
        for s in mis_nom:
            row[f"misfit_nom_{STATE_NAMES[s]}"] = mis_nom[s]
            row[f"misfit_fit_{STATE_NAMES[s]}"] = mis_fit[s]
        # NEW: distance from rest of the model pressure at the measured state (lower = model settles
        # closer to the measured pressure): nominal p=1, original rate fit, used fit
        for nm, (a, b, c) in (("p_out", lvl_out), ("p_in", lvl_in)):
            row[f"rest_nom_{nm}"], row[f"rest_rate_{nm}"], row[f"rest_fit_{nm}"] = a, b, c
        rows.append(row)
    return rows


# ------------------------------------------------------------------ main
def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    files = sorted(glob.glob(os.path.join(IN_DIR, "tuning_data_*.mat")))
    if not files:
        raise SystemExit(f"No files in {IN_DIR}. Run id_step2_precompute in MATLAB first.")
    os.makedirs(OUT_DIR, exist_ok=True)
    rows = []
    for n, f in enumerate(files, 1):
        R = load_mat(f)
        R["_name"] = os.path.splitext(os.path.basename(f))[0]
        r = fit_run(R)
        rows += r
        print(f"[{n}/{len(files)}] {R['_name']}: {len(r)} windows")

    import csv
    keys = list(rows[0].keys())
    with open(os.path.join(OUT_DIR, "id_labels.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    # ---------------- report
    P = np.array([[r[f"p{i + 1}"] for i in range(11)] for r in rows])
    T = np.array([r["T_amb_C"] for r in rows])
    L = []
    L.append(f"{len(rows)} windows of {WIN} s from {len(files)} runs.  Search range {P_LO}..{P_HI}, PRIOR={PRIOR}\n")
    L.append("How well does the model's rate of change match Simscape?  (misfit = 1 - R^2, lower is better)")
    L.append(f"{'state':9s} {'nominal p=1':>12s} {'fitted p':>10s}")
    for s in (0, 1, 4, 5, 6, 7, 8):
        n = STATE_NAMES[s]
        a = np.median([r[f"misfit_nom_{n}"] for r in rows]); b = np.median([r[f"misfit_fit_{n}"] for r in rows])
        L.append(f"{n:9s} {a:12.3f} {b:10.3f}")
    L.append("\nParameters: median and share of windows at the search limit (0.1 or 10)")
    L.append(f"{'':5s} {'median':>7s} {'25%':>7s} {'75%':>7s} {'at limit':>9s}")
    for i in range(11):
        q = np.percentile(P[:, i], [50, 25, 75])
        lim = np.mean((P[:, i] <= P_LO * 1.001) | (P[:, i] >= P_HI * 0.999))
        L.append(f"p{i + 1:<4d} {q[0]:7.3f} {q[1]:7.3f} {q[2]:7.3f} {100 * lim:8.0f}%")
    L.append("\nMedian per ambient temperature")
    L.append("T_amb " + " ".join(f"{'p' + str(i + 1):>6s}" for i in range(11)))
    for t in sorted(set(T)):
        L.append(f"{t:5.0f} " + " ".join(f"{v:6.2f}" for v in np.median(P[T == t], 0)))
    # NEW (29 Nov 2026): rule-based runs vs signal runs, and pressure parameters by high-side pressure
    sig = np.array([str(r["profile"]).startswith("SIG") for r in rows])
    pout = np.array([r["p_out"] / 1e5 for r in rows])
    L.append("\nNEW: rule-based vs signal runs  (median misfit, nominal p=1 -> fitted p)")
    for name, m in (("rule-based", ~sig), ("signal", sig)):
        if m.any():
            idx = np.where(m)[0]
            parts = []
            for s_ in (5, 6, 8):
                n_ = STATE_NAMES[s_]
                a = np.median([rows[i][f"misfit_nom_{n_}"] for i in idx])
                b = np.median([rows[i][f"misfit_fit_{n_}"] for i in idx])
                parts.append(f"{n_} {a:.3f}->{b:.3f}")
            L.append(f"  {name:10s} {m.sum():5d} windows   " + "   ".join(parts))
    L.append(f"\nNEW: pressure fit = '{PRESSURE_FIT}'.  How far is the model's pressure from rest at the")
    L.append("     measured pressure? (median, relative to nominal p=1; lower = settles closer to the measured level)")
    L.append(f"{'':12s} {'rate fit':>9s} {'used fit':>9s}")
    for nm in ("p_out", "p_in"):
        for name, m in (("rule-based", ~sig), ("signal", sig)):
            if m.any():
                idx = np.where(m)[0]
                a = np.median([rows[i][f"rest_rate_{nm}"] / (rows[i][f"rest_nom_{nm}"] + 1e-30) for i in idx])
                b = np.median([rows[i][f"rest_fit_{nm}"] / (rows[i][f"rest_nom_{nm}"] + 1e-30) for i in idx])
                L.append(f"  {nm:5s} {name:10s} {a:9.3f} {b:9.3f}")
    L.append("\nNEW: pressure parameters (median) by high-side pressure p_out")
    L.append(f"{'p_out band':12s} {'windows':>8s} {'p6':>6s} {'p9':>6s} {'p10':>6s} {'p11':>6s}")
    for lo, hi in ((0, 12), (12, 22), (22, 30), (30, 60)):
        m = (pout >= lo) & (pout < hi)
        if m.any():
            L.append(f"{lo:3d}-{hi:<3d} bar  {m.sum():8d} " + " ".join(f"{np.median(P[m, i]):6.2f}" for i in (5, 8, 9, 10)))
    txt = "\n".join(L)
    print("\n" + txt)
    with open(os.path.join(OUT_DIR, "id_step3_report.txt"), "w") as fh:
        fh.write(txt + "\n")

    # ---------------- overview plot: each parameter vs ambient temperature
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(3, 4, figsize=(15, 9), sharex=True)
        temps = np.array(sorted(set(T)))
        for i in range(11):
            a = ax.flat[i]
            a.scatter(T + np.random.uniform(-0.6, 0.6, T.size), P[:, i], s=4, alpha=0.25, color="#4C72B0")
            med = [np.median(P[T == t, i]) for t in temps]
            a.plot(temps, med, "-o", color="#C44E52", ms=4, lw=2, label="median")
            a.set_yscale("log"); a.set_ylim(P_LO * 0.8, P_HI * 1.25)
            a.axhline(1, color="0.6", lw=0.8)
            a.set_title(f"p{i + 1}"); a.grid(alpha=0.3)
        ax.flat[11].axis("off")
        for a in ax[-1]:
            a.set_xlabel("ambient temperature [°C]")
        fig.suptitle("Identified parameters per 120 s window (dots) and median per temperature (red)")
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "id_step3_overview.png"), dpi=120)
    except Exception as e:      # plotting is optional
        print("plot skipped:", e)
    print(f"\nWritten: {OUT_DIR}/id_labels.csv, id_step3_report.txt, id_step3_overview.png")


if __name__ == "__main__":
    main()
