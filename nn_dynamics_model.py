"""
nn_dynamics_model.py  -  Option B: a neural network that REPLACES the control-oriented model

No gamma, no labels: the network learns the thermal dynamics directly from the Simscape
runs. It reads the converted runs in Data/converted/ (from convert_simlogs.py): one run per
ambient temperature AND speed profile.

    x(k+1) = x(k) + NN( x(k), u(k), d(k) )          one step = 1 s, as in the MPC
    SOC(k+1) = SOC(k) - I_bat(k) * dt / Q           exact physics, no network needed

    x  (8)  motor, inverter, DC-DC, battery, p_in, p_out, cabin interior, cabin air
    u  (6)  compressor speed, blower flow, motor pump, battery pump, heater power, radiator fan
    d  (6)  ambient temperature, vehicle speed, battery current, motor / inverter / DC-DC heat

Training is MULTI-STEP: the network rolls forward on its own predictions (up to 120 s) and is
penalised on the whole trajectory, so it stays accurate over the MPC horizon (30 s) instead of
drifting. Cabin air and battery temperature count more in the loss (STATE_WEIGHT).

Split (fixed before training, see settings):
    test  = every run of an unseen drive cycle (NEDC), an unseen constant speed (CONST60) and an
            unseen temperature (-7 degC)
    train = all other runs with 0 >= T_amb >= -30 degC
    out-of-range = warm runs and -35/-40 degC: never trained on, reported separately

Run (from the project folder):   python nn_dynamics_model.py
Outputs in nn_dynamics_output/:
    results.txt                 summary per group: free run (Table-1 style) and 30 s horizon
    results_per_run.csv         the same errors for every single run
    freerun_<run>.png           Fig.-2 style plots, network vs Simscape, for some test runs
    nn_dynamics.pt              trained model (PyTorch)
    nn_dynamics_weights.mat     weights + normalisation, for building the model in CasADi/MATLAB
and in the project folder:
    nn_dynamics.mat             same weights; validate_com_fig2({'interp','dynamics'}) uses it
Runtime: about 10-20 minutes on a laptop CPU (it depends on the number of training steps,
not on the number of runs).
"""
import glob
import os
import time

import numpy as np
import torch
import torch.nn as nn
from scipy.io import loadmat, savemat
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

os.chdir(os.path.dirname(os.path.abspath(__file__)))
torch.set_default_dtype(torch.float64)

# ----------------------------------------------------------------------------- settings
RUN_GLOB = os.path.join("Data", "converted", "tuning_data_*.mat")   # from convert_simlogs.py
TRAIN_RANGE = (-30, 0)                    # degC; runs outside are only evaluated ("out-of-range")
TEST_PROFILES = ["NEDC", "CONST60"]       # unseen drive cycle / unseen constant speed
TEST_TEMPS = [-7]                         # unseen temperature (the paper's -7 degC)
EXCLUDE = []                              # (T, profile) pairs to ignore completely
PLOT_RUNS = [(-10, "NEDC"), (-20, "CONST60"), (-7, "DriveCycle"), (-7, "US06")]
OUT = "nn_dynamics_output"
HIDDEN = 64
CURRICULUM = [(1, 2000), (10, 2000), (30, 2000), (120, 1500)]   # (rollout length s, iterations)
BATCH = 64
LR = 1e-3
H_MPC = 30
SEED = 0

STATES = ["motT", "invT", "dcdcT", "batT", "p_in", "p_out", "cabIntT", "cabAirT"]
STATE_LABEL = ["Motor", "Inverter", "DC-DC", "Battery", "p_in", "p_out", "Cabin interior", "Cabin air"]
STATE_UNIT = ["degC"] * 4 + ["bar"] * 2 + ["degC"] * 2
# loss weight per state: cabin air and battery are what the controller regulates (Prashant),
# pressures only need to stay in a reasonable range
STATE_WEIGHT = [1.0, 1.0, 1.0, 3.0, 0.5, 0.5, 1.0, 3.0]
INPUTS = ["compN", "blower", "motPump", "batPump", "heater", "fan"]
DISTS = ["Tamb", "speed", "batI", "motQ", "invQ", "dcdcQ"]


# ----------------------------------------------------------------------------- data
def load_run(f):
    """Returns ((T, profile), run dict with X (N x 8), SOC, U (N x 6), D (N x 6)) or a reason."""
    m = loadmat(f, squeeze_me=True, struct_as_record=False)
    T = int(np.asarray(m["envTemp"]).ravel()[0])
    prof = str(m["profile"]) if "profile" in m else "DriveCycle"
    key = (T, prof)
    r = m["resampled"]
    has = lambda n: hasattr(r, n)
    g = lambda n: np.asarray(getattr(r, n), float).ravel()
    if not has("radFanrpm"):
        return key, None, "no radiator fan signal (radFanrpm): original-format file"
    X = np.c_[g("motTmeasC"), g("invTmeasC"), g("dcdcTmeasC"), g("batTmeasC"),
              g("compPinMpa") * 10, g("compPoutMpa") * 10,          # MPa -> bar
              g("cabIntTInK") - 273.15, g("cabAirTmeasC")]
    heater = g("heaterQ") if has("heaterQ") else 4000.0 * g("heaterCmd")
    batpump = g("batPumpNrpm") if has("batPumpNrpm") else g("motPumpNrpm")
    U = np.c_[g("compNrpm"), g("cabAirMfIn"), g("motPumpNrpm"), batpump, heater, g("radFanrpm")]
    D = np.c_[np.full(len(X), float(T)), g("vehSpeedMs"), g("batImeas"),
              g("motQmeas"), g("invQmeas"), g("dcdcQmeas")]
    return key, dict(X=X, SOC=g("batSocMeas"), U=U, D=D, t=g("t_resampled"), file=f), None


def load_all():
    files = sorted(glob.glob(RUN_GLOB))
    runs, skipped = {}, {}
    for f in files:
        key, run, why = load_run(f)
        if key in EXCLUDE:
            skipped[key] = "excluded (EXCLUDE)"
        elif run is None:
            skipped[key] = why
        elif key in runs:
            raise ValueError(f"Two files for {key}: {runs[key]['file']} and {f}")
        else:
            runs[key] = run
    if not runs:
        raise FileNotFoundError(f"No {RUN_GLOB} found (run convert_simlogs.py first)")
    return runs, skipped


def group_of(key):
    T, prof = key
    if not (TRAIN_RANGE[0] <= T <= TRAIN_RANGE[1]):
        return "out-of-range"
    if prof in TEST_PROFILES:
        return f"TEST unseen cycle {prof}"
    if T in TEST_TEMPS:
        return f"TEST unseen temp {T:+d}"
    return "train"


def name_of(key):
    return f"{key[0]:+d}C_{key[1]}"


# ----------------------------------------------------------------------------- model
class Norm:
    def __init__(self, Z):
        self.m = torch.tensor(Z.mean(0))
        self.s = torch.tensor(np.maximum(Z.std(0), 1e-6))


class DynamicsNN(nn.Module):
    """x(k+1) = x(k) + dx_scale * MLP(normalised [x, u, d])"""

    def __init__(self, nx, nu, nd, xn, un, dn, dxs, hidden=HIDDEN):
        super().__init__()
        self.xn, self.un, self.dn = xn, un, dn
        self.register_buffer("dxs", dxs)
        self.net = nn.Sequential(nn.Linear(nx + nu + nd, hidden), nn.Tanh(),
                                 nn.Linear(hidden, hidden), nn.Tanh(), nn.Linear(hidden, nx))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)          # starts as "nothing changes"

    def step(self, x, u, d):
        z = torch.cat([(x - self.xn.m) / self.xn.s, (u - self.un.m) / self.un.s, (d - self.dn.m) / self.dn.s], -1)
        return x + self.dxs * self.net(z)

    def rollout(self, x0, U, D):
        """x0 (B,8), U (B,H,6), D (B,H,6) -> (B,H,8) predicted states at k+1..k+H"""
        x, out = x0, []
        for k in range(U.shape[1]):
            x = self.step(x, U[:, k], D[:, k])
            out.append(x)
        return torch.stack(out, 1)


def sample_windows(runs, keys, H, n, rng):
    X0, U, D, Y = [], [], [], []
    for _ in range(n):
        r = runs[keys[rng.integers(len(keys))]]
        k = rng.integers(0, len(r["X"]) - H - 1)
        X0.append(r["X"][k]); U.append(r["U"][k:k + H]); D.append(r["D"][k:k + H]); Y.append(r["X"][k + 1:k + H + 1])
    t = lambda a: torch.tensor(np.array(a))
    return t(X0), t(U), t(D), t(Y)


# ----------------------------------------------------------------------------- main
def main():
    os.makedirs(OUT, exist_ok=True)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    log = open(os.path.join(OUT, "results.txt"), "w")

    def say(s=""):
        print(s); log.write(s + "\n"); log.flush()

    t0 = time.time()
    runs, skipped = load_all()
    groups = {}
    for key in sorted(runs):
        groups.setdefault(group_of(key), []).append(key)
    train = groups.get("train", [])
    say(f"{len(runs)} runs loaded from {RUN_GLOB}")
    for gname in sorted(groups, key=lambda g: (g != "train", g)):
        ks = groups[gname]
        say(f"  {gname:28s} {len(ks):3d} runs  (temps {sorted({k[0] for k in ks})}, "
            f"profiles {sorted({k[1] for k in ks})})")
    for key, why in sorted(skipped.items()):
        say(f"  skipped {name_of(key)}: {why}")
    if not train:
        raise ValueError("No training runs left")

    # ---- normalisation from training runs only
    cat = lambda f: np.vstack([runs[k][f] for k in train])
    dX = np.vstack([np.diff(runs[k]["X"], axis=0) for k in train])
    xn, un, dn = Norm(cat("X")), Norm(cat("U")), Norm(cat("D"))
    dxs = torch.tensor(np.maximum(dX.std(0), 1e-6))
    x_std = torch.tensor(cat("X").std(0))           # loss: errors relative to each state's spread
    w_state = torch.tensor(STATE_WEIGHT) / np.mean(STATE_WEIGHT)   # ... times the state weights

    # ---- SOC by Coulomb counting: fit 1/capacity on training runs
    dsoc = np.concatenate([np.diff(runs[k]["SOC"]) for k in train])
    I = np.concatenate([runs[k]["D"][:-1, 2] for k in train])
    k_soc = -float(dsoc @ I / (I @ I))              # SOC(k+1) = SOC(k) - k_soc * I(k)
    say(f"SOC model: SOC(k+1) = SOC(k) - {k_soc:.3e} * I_bat   (capacity = {1 / k_soc / 3600:.1f} Ah)")

    model = DynamicsNN(len(STATES), len(INPUTS), len(DISTS), xn, un, dn, dxs)
    opt = torch.optim.Adam(model.parameters(), lr=LR)

    # ---- multi-step training with a growing rollout length
    say("\nTraining (rollout length grows so the model stays stable over long horizons) ...")
    for H, iters in CURRICULUM:
        for it in range(iters):
            X0, U, D, Y = sample_windows(runs, train, H, BATCH, rng)
            loss = ((((model.rollout(X0, U, D) - Y) / x_std) ** 2) * w_state).mean()
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        say(f"   rollout {H:4d} s: final loss {loss.item():.5f}   ({time.time() - t0:.0f} s)")
        for g_ in opt.param_groups:
            g_["lr"] *= 0.6

    # ---- evaluation: every run, free run (batched) and 30 s horizon
    keys = sorted(runs)
    n_min = min(len(runs[k]["X"]) for k in keys)
    with torch.no_grad():
        X0 = torch.tensor(np.stack([runs[k]["X"][0] for k in keys]))
        Uall = torch.tensor(np.stack([runs[k]["U"][:n_min - 1] for k in keys]))
        Dall = torch.tensor(np.stack([runs[k]["D"][:n_min - 1] for k in keys]))
        P = model.rollout(X0, Uall, Dall).numpy()
    FR = {k: np.vstack([runs[k]["X"][:1], P[i]]) for i, k in enumerate(keys)}

    def horizon_err(r, H=H_MPC, stride=10):
        ks = np.arange(0, len(r["X"]) - H - 1, stride)
        X0 = torch.tensor(r["X"][ks])
        U = torch.tensor(np.stack([r["U"][k:k + H] for k in ks]))
        D = torch.tensor(np.stack([r["D"][k:k + H] for k in ks]))
        Y = np.stack([r["X"][k + 1:k + H + 1] for k in ks])
        with torch.no_grad():
            Pp = model.rollout(X0, U, D).numpy()
        hold = np.repeat(r["X"][ks][:, None], H, 1)      # baseline: "nothing changes"
        rm = lambda A: np.sqrt(((A - Y) ** 2).mean(axis=(0, 1)))
        return rm(Pp), rm(hold)

    res = {}
    for k in keys:
        e = FR[k] - runs[k]["X"][:n_min]
        h_nn, h_hold = horizon_err(runs[k])
        res[k] = dict(fr_rmse=np.sqrt((e ** 2).mean(0)), fr_mae=np.abs(e).mean(0), h_nn=h_nn, h_hold=h_hold)

    with open(os.path.join(OUT, "results_per_run.csv"), "w") as f:
        f.write("run,T_amb_C,profile,group," + ",".join(f"freerun_rmse_{s_}" for s_ in STATES) + ","
                + ",".join(f"h30_rmse_{s_}" for s_ in STATES) + "\n")
        for k in keys:
            f.write(f"{name_of(k)},{k[0]},{k[1]},{group_of(k)}," + ",".join(f"{v:.4f}" for v in res[k]["fr_rmse"])
                    + "," + ",".join(f"{v:.4f}" for v in res[k]["h_nn"]) + "\n")

    order = sorted(groups, key=lambda g: (g != "train", g))
    say("\n[1] Free run over the full 3600 s drive from the initial state only (the paper's Table-1 test).")
    say("    Mean RMSE per group; temperatures in degC, pressures in bar.")
    say("    " + f"{'group':30s}{'runs':>5s}" + "".join(f"{s_[:9]:>10s}" for s_ in STATE_LABEL))
    for gname in order:
        m = np.mean([res[k]["fr_rmse"] for k in groups[gname]], 0)
        say("    " + f"{gname:30s}{len(groups[gname]):5d}" + "".join(f"{v:10.2f}" for v in m))
    say("    For orientation: the paper's physics model reaches RMSE ~1.0-1.5 degC (cabin air) and")
    say("    ~1.5-1.9 degC (battery) at -5/-7/-10 degC on WLTC.")

    say(f"\n[2] {H_MPC} s prediction horizon (what the MPC uses), restarted every 10 s from the true state.")
    say("    Mean RMSE per group: network / 'nothing changes' (the network must be clearly lower).")
    say("    " + f"{'group':30s}" + "".join(f"{s_[:9]:>15s}" for s_ in STATE_LABEL))
    for gname in order:
        a_ = np.mean([res[k]["h_nn"] for k in groups[gname]], 0)
        b_ = np.mean([res[k]["h_hold"] for k in groups[gname]], 0)
        say("    " + f"{gname:30s}" + "".join(f"{x:7.3f}/{y:<7.3f}" for x, y in zip(a_, b_)))
    say("    Every single run: results_per_run.csv")

    # ---- plots for some test runs (Fig. 2 style)
    for key in [k for k in PLOT_RUNS if k in runs] or keys[:1]:
        r, Xp = runs[key], FR[key]
        t = r["t"][:n_min]
        fig, ax = plt.subplots(2, 3, figsize=(14, 7), facecolor="#fcfcfb")
        for a, i in zip(ax.flat, [7, 3, 0, 6, 4, 5]):
            a.set_facecolor("#fcfcfb")
            a.plot(t, r["X"][:n_min, i], color="#3d3d3a", ls="--", lw=1.5, label="Simscape reference")
            a.plot(t, Xp[:, i], color="#2a78d6", lw=1.8, label="Neural network (free run)")
            a.set_title(f"{STATE_LABEL[i]} ({STATE_UNIT[i]})", loc="left", fontsize=10)
            a.grid(True, color="#e6e5e1", lw=0.6); a.spines[["top", "right"]].set_visible(False)
        for a in ax[1]:
            a.set_xlabel("Time (s)")
        ax[0, 0].legend(fontsize=8, frameon=False)
        fig.suptitle(f"{key[0]:+d} degC, {key[1]} ({group_of(key)}): free run over the whole drive from "
                     "the initial state", x=0.01, ha="left", fontsize=11)
        fig.tight_layout(); fig.savefig(os.path.join(OUT, f"freerun_{name_of(key)}.png"), dpi=130); plt.close(fig)

    # ---- save
    torch.save({"state_dict": model.state_dict(), "k_soc": k_soc, "train": train,
                "groups": groups}, os.path.join(OUT, "nn_dynamics.pt"))
    lin = [m for m in model.net if isinstance(m, nn.Linear)]
    w = {f"W{i+1}": l.weight.detach().numpy() for i, l in enumerate(lin)}
    w.update({f"b{i+1}": l.bias.detach().numpy()[:, None] for i, l in enumerate(lin)})
    w.update(x_mean=xn.m.numpy()[:, None], x_std=xn.s.numpy()[:, None], u_mean=un.m.numpy()[:, None],
             u_std=un.s.numpy()[:, None], d_mean=dn.m.numpy()[:, None], d_std=dn.s.numpy()[:, None],
             dx_scale=dxs.numpy()[:, None], k_soc=k_soc, act="tanh",
             states=np.array(STATES, dtype=object), inputs=np.array(INPUTS, dtype=object),
             dists=np.array(DISTS, dtype=object),
             units="states: degC (temperatures), bar (pressures); u: rpm, kg/s, rpm, rpm, W, rpm; "
                   "d: degC, m/s, A, W, W, W",
             formula="x_next = x + dx_scale .* (W3*tanh(W2*tanh(W1*z+b1)+b2)+b3), "
                     "z = [(x-x_mean)./x_std; (u-u_mean)./u_std; (d-d_mean)./d_std]")
    savemat(os.path.join(OUT, "nn_dynamics_weights.mat"), w)
    savemat("nn_dynamics.mat", w)     # project folder: validate_com_fig2 finds it as mode 'dynamics'

    say(f"\nSaved model, weights and plots in {OUT}/  (total {time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()