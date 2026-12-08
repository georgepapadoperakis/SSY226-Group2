"""
train_param_nn_30s.py - our parameter network, trained over 30-s predictions instead of one-step labels.

Same data, same network inputs and the same MATLAB format as train_param_nn.py; only the TRAINING changes:
  one-step (train_param_nn.py): labels = p that match the model's rate of change per second, then fit the labels
  30 s     (this file)        : start the control model at the measured state, give it the inputs Simscape got for
                                the next 30 s, predict the 30 s (RK4, 1 s, as the NMPC), compare the predicted
                                states with Simscape, and train the network directly on that error.
The control model in PyTorch is Abdirahman's port (com_torch.py, checked against MATLAB), used here with the
ORIGINAL model (set_fixes(False)) = our dynamics_mexfreeNew.m. p1, p2, p8 (cabin) come from the network, the
other parameters from the lookup table (as get_tuneS with from_interp), so the result is used in MATLAB like
our other networks: SCHED_MODE = 'george_30s'  ->  nn_george_30s.mat.

Folder: train_30s/ directly in the repo folder, with com_torch.py, gamma_net.py and fluid_props_coolprop.py
(Abdirahman's files, unchanged). All paths are taken from this folder's location, so it runs from anywhere:
    python train_30s\train_param_nn_30s.py          (from the repo folder)
Reads   <repo>/Data/converted/tuning_data_*.mat   (our runs, from convert_simlogs.py: rule-based + signal runs)
        <repo>/Data/tunedVariables_minus5_minus10.mat   (the lookup table, as the NMPC)
        <repo>/nn_george*.mat                     (our earlier networks, for the comparison)
Writes  <repo>/nn_george_30s.mat                  (for MATLAB, next to the other networks)
        <repo>/param_nn_output_30s/results_30s.txt
        train_30s/data_cache/ours/*.pt             (fluid properties per run, computed once: ~15 s per run)

NEW (3 Dec): ALL_FROM_NN = True -> the network gives ALL 11 parameters (nothing from the lookup table).
  - 4 more inputs (motor, inverter, DC-DC, cabin interior temperature), because the table looks up p5, p4, p6, p1
    by exactly these temperatures
  - the network first copies the lookup table (a few seconds), then the 30-s training improves all 11 from there
  - writes nn_george_30s_all.mat (SCHED_MODE = 'george_30s_all') and param_nn_output_30s_all/, so
    nn_george_30s.mat (cabin only) stays.   ALL_FROM_NN = False gives the cabin-only version as before.

NEW (5 Dec): RULE_DATA = "abdirahman" -> ONLY Abdirahman's 18 rule-based runs (WLTCHW, NEDC, US06 at
  0..-30 degC; Data/converted_abd, made by convert_abdirahman.py) + our step-signal runs (Data/converted/*_SIG*).
  Our own rule-based runs are not loaded at all. The 3 step runs at -7 degC (TEST_TEMPS) are kept out as the
  unseen test; set TEST_TEMPS = [] to train on all 9 step runs, as Abdirahman's nn15g.
  Writes nn_george_30s_all_abd.mat (SCHED_MODE = 'george_30s_all_abd') and param_nn_output_30s_all_abd/.
  RULE_DATA = "ours" gives the version before.

NEW (6 Dec): NMPC_CABINT = True -> the model is used as the NMPC uses it in closed loop. The NMPC's measured
  cabin-interior state (x_meas(8)) is the CABIN AIR temperature (found with the debug log in get_tuneS), while our
  data holds the wall temperature. So every 30-s window now starts with cabin interior = cabin air, the cabin
  interior is not scored (weight 0), and it is not a network input (it would only repeat cabin air).
  Names get "_nmpc": nn_george_30s_all_abd_nmpc.mat (SCHED_MODE = 'george_30s_all_abd_nmpc').
  The report and plot_rmse_vs_temp.py then also evaluate the older networks under these closed-loop conditions.

NEW (7 Dec): NMPC_CABINT = False + WALLS_NO_INPUT + TABLE_PARAMS = [7, 9, 11]. The closed-loop test of the _nmpc
  network (+51 % energy at -7 degC) showed that starting the windows with cabin interior = cabin air pushes p2 about
  10x below the table (the model then thinks heating barely warms the cabin, so the NMPC over-heats).
  param_identifiability.py showed: with the TRUE wall temperature the table already predicts the cabin well, and
  p7, p9, p11 cannot be learned from the data (almost no effect on the 30-s prediction). So now:
  - every window starts with the true wall temperature (as the lookup table was tuned), cabin interior scored x2
  - the wall temperature is still NOT a network input (in the NMPC it is the cabin air -> out of range)
  - the network gives p1-p6, p8, p10; p7, p9, p11 come from the lookup table (from_interp, as get_tuneS supports)
  Writes nn_george_30s_8p_abd_walls.mat (SCHED_MODE = 'george_30s_8p_abd_walls'); the other networks stay.
  The report also shows the 30-s error with cabin interior = cabin air (what the NMPC feeds the model).

The report compares, on the SAME 30-s windows: the lookup table, our earlier networks (nn_george*.mat in the
repo folder: one-step labels) and the new 30-s network, per test group. That 30-s error is what the NMPC needs.
"""
import glob
import math
import os
import time

# ORIG NMPC_CABINT = True                                # NEW (6 Dec): cabin interior as the NMPC measures it (see above)
NMPC_CABINT = False                                    # NEW (7 Dec): False = true wall temperature at the window start
# ORIG os.environ.setdefault("GAMMA_STATE_W", "8:4,7:2")     # loss weight: cabin air x4, cabin interior x2
os.environ.setdefault("GAMMA_STATE_W", "8:4,7:0" if NMPC_CABINT else "8:4,7:2")   # cabin air x4; cabin interior
                                                       # x2, or not scored when it is not measured (NMPC_CABINT)

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
from scipy.io import savemat

import gamma_net as G
from com_torch import set_fixes

set_fixes(False)                                       # original control model = our MATLAB model

# ------------------------------------------------------------------ settings
REPO = G.REPO
CONV = REPO / "Data" / "converted"
CACHE = G.DATA_CACHE / "ours"
ALL_FROM_NN = True                                     # NEW: all 11 parameters from the network (False = p1, p2, p8)
RULE_DATA = "abdirahman"                               # NEW (5 Dec): "abdirahman" = his 18 rule runs + our step runs;
                                                       #              "ours" = our rule runs + our step runs (before)
CONV_ABD = REPO / "Data" / "converted_abd"             # NEW: his runs in our format (convert_abdirahman.py)
CACHE_ABD = G.DATA_CACHE / "abd"                       # NEW
WALLS_NO_INPUT = True                                  # NEW (7 Dec): wall temperature never a network input
TABLE_PARAMS = [7, 9, 11]                              # NEW (7 Dec): from the lookup table (1-based); [] = all 11 from NN
# ORIG NET_NAME = "george_30s_all" if ALL_FROM_NN else "george_30s"                     # NEW
# ORIG NET_NAME = ("george_30s_all" if ALL_FROM_NN else "george_30s") + ("_abd" if RULE_DATA == "abdirahman" else "") \
# ORIG            + ("_nmpc" if NMPC_CABINT else "")                                    # NEW: _nmpc
NET_NAME = ("george_30s" + (("_all" if not TABLE_PARAMS else f"_{11 - len(TABLE_PARAMS)}p") if ALL_FROM_NN else "")
            + ("_abd" if RULE_DATA == "abdirahman" else "")
            + ("_nmpc" if NMPC_CABINT else ("_walls" if WALLS_NO_INPUT else "")))       # NEW (7 Dec): _8p, _walls
# ORIG OUT = REPO / ("param_nn_output_30s_all" if ALL_FROM_NN else "param_nn_output_30s")
OUT = REPO / ("param_nn_output_" + NET_NAME[len("george_"):])
# ORIG NET_OUT = REPO / "nn_george_30s.mat"                   # SCHED_MODE = 'george_30s' in MATLAB
NET_OUT = REPO / f"nn_{NET_NAME}.mat"                   # SCHED_MODE = NET_NAME in MATLAB
TABLE_FILE = REPO / "Data" / "tunedVariables_minus5_minus10.mat"

# ORIG FEATURES = ["Tamb_C", "batT_C", "cabAirT_C", "batI_avg", "p_in_bar", "p_out_bar"]   # as get_tuneS
# ORIG FEATURES = ["Tamb_C", "batT_C", "cabAirT_C", "batI_avg", "p_in_bar", "p_out_bar"] + \
# ORIG            (["motT_C", "invT_C", "dcdcT_C", "cabIntT_C"] if ALL_FROM_NN else [])   # names as get_tuneS
# ORIG FEATURES = ["Tamb_C", "batT_C", "cabAirT_C", "batI_avg", "p_in_bar", "p_out_bar"] + \
# ORIG            (["motT_C", "invT_C", "dcdcT_C"] if ALL_FROM_NN else []) + \
# ORIG            (["cabIntT_C"] if ALL_FROM_NN and not NMPC_CABINT else [])          # names as get_tuneS
FEATURES = ["Tamb_C", "batT_C", "cabAirT_C", "batI_avg", "p_in_bar", "p_out_bar"] + \
           (["motT_C", "invT_C", "dcdcT_C"] if ALL_FROM_NN else []) + \
           (["cabIntT_C"] if ALL_FROM_NN and not NMPC_CABINT and not WALLS_NO_INPUT else [])   # NEW: WALLS_NO_INPUT
# ORIG NET_PARAMS = [0, 1, 7]                                 # p1, p2, p8 from the network (0-based)
# ORIG NET_PARAMS = list(range(11)) if ALL_FROM_NN else [0, 1, 7]   # which parameters the network gives (0-based)
NET_PARAMS = [i for i in range(11) if i + 1 not in TABLE_PARAMS] if ALL_FROM_NN else [0, 1, 7]   # NEW (0-based)
# ORIG FROM_INTERP = [3, 4, 5, 6, 7, 9, 10, 11]               # the rest from the lookup table (1-based, for MATLAB)
# ORIG FROM_INTERP = [] if ALL_FROM_NN else [3, 4, 5, 6, 7, 9, 10, 11]   # the rest from the table (1-based, MATLAB)
FROM_INTERP = list(TABLE_PARAMS) if ALL_FROM_NN else [3, 4, 5, 6, 7, 9, 10, 11]   # NEW: from the table (1-based)
PRETRAIN_ITERS = 1500 if ALL_FROM_NN else 0            # NEW: first copy the lookup table, then the 30-s training
TEST_PROFILES = ["NEDC", "CONST60"]                    # held out, as in train_param_nn.py
TEST_TEMPS = [-7]
H = 30                                                 # prediction length [s] = NMPC horizon
STRIDE = 15                                            # a new window every 15 s
SIG_WEIGHT = 1.0                                       # signal-run windows drawn this many times more often
HIDDEN = 32
# ORIG ITERS = 400
ITERS = 800 if ALL_FROM_NN else 400                    # more to learn with 11 parameters
BATCH = 256
LR = 3e-3
SEED = 0
ENV_MARGIN = 0.10
P_LO, P_HI = 0.1, 10.0
BATI_AVG_S = 120                                       # battery-current average over the last 120 s (get_tuneS)
C2K = G.C2K


# ------------------------------------------------------------------ our runs -> profiles (with fluid properties)
def load_converted(path):
    """Data/converted/tuning_data_*.mat (convert_simlogs.py) -> profile in Abdirahman's format."""
    d = sio.loadmat(path, squeeze_me=True, struct_as_record=False)
    r, Tamb = d["resampled"], float(d["envTemp"])
    f = lambda a: np.asarray(a, float).ravel()
    x = np.stack([f(r.motTmeasC) + C2K, f(r.invTmeasC) + C2K, f(r.dcdcTmeasC) + C2K, f(r.batSocMeas),
                  f(r.batTmeasC) + C2K, f(r.compPinMpa) * 1e6, f(r.compPoutMpa) * 1e6,
                  f(r.cabIntTInK), f(r.cabAirTmeasC) + C2K], 1)
    u = np.stack([f(r.compNrpm), f(r.cabAirMfIn), f(r.motPumpNrpm), f(r.batPumpNrpm),
                  f(r.heaterQ), f(r.radFanrpm)], 1)
    inv = f(r.clntInvTOutK)
    inv = inv + C2K if np.nanmax(inv) < 200 else inv
    # supervisor (model-side) commands, as the NMPC's model gets them; coolant heater outlet is logged in degC
    ctrl = G.supervisor_commands(Tamb + C2K, f(r.compNrpm), f(r.motPumpNrpm), inv, f(r.clntHeaterTOut) + C2K)
    heat = (f(r.motQmeas), f(r.invQmeas), f(r.dcdcQmeas), f(r.batImeas), f(r.vehSpeedKmh))
    prof = G._profile(int(round(abs(Tamb))), Tamb, x, u, heat, ctrl)
    prof["profile"] = str(d["profile"])
    prof["batI"] = torch.as_tensor(f(r.batImeas), dtype=G.DT)
    return prof


# ORIG def load_all_ours():
def load_all_ours(CONV=CONV, CACHE=CACHE, hint="run convert_simlogs.py first",
                  pattern="tuning_data_*.mat"):                    # NEW: folder and file pattern as arguments
    os.makedirs(CACHE, exist_ok=True)
    # ORIG files = sorted(glob.glob(str(CONV / "tuning_data_*.mat")))
    files = sorted(glob.glob(str(CONV / pattern)))
    if not files:
        # ORIG raise FileNotFoundError(f"No runs in {CONV}: run convert_simlogs.py first")
        raise FileNotFoundError(f"No runs in {CONV}: {hint}")
    profs = {}
    for i, fn in enumerate(files):
        name = os.path.basename(fn)[len("tuning_data_"):-4]
        cache = CACHE / f"{name}.pt"
        if cache.exists() and os.path.getmtime(cache) >= os.path.getmtime(fn):
            profs[name] = torch.load(cache, weights_only=False)
        else:
            t0 = time.time()
            profs[name] = load_converted(fn)
            torch.save(profs[name], cache)
            print(f"  [{i + 1}/{len(files)}] {name}: fluid properties in {time.time() - t0:.0f} s", flush=True)
    return profs


def group_of(prof):
    if RULE_DATA == "abdirahman":                        # NEW: his rule runs + our step runs; -7 degC step runs = test
        if prof["profile"].startswith("SIG") and prof["Tamb"] in TEST_TEMPS:
            return f"TEST unseen temp {prof['Tamb']:g} (signal runs)"
        return "train"
    if prof["profile"] in TEST_PROFILES:
        return "TEST unseen cycle " + prof["profile"]
    if prof["Tamb"] in TEST_TEMPS:
        sig = " (signal runs)" if prof["profile"].startswith("SIG") else ""
        return f"TEST unseen temp {prof['Tamb']:g}{sig}"
    return "train"


# ------------------------------------------------------------------ windows with our network inputs
def feature_block(names, w, batI_avg):
    x0 = w["x0"]
    col = {"Tamb_C": w["Tamb"], "motT_C": x0[:, 0] - C2K, "invT_C": x0[:, 1] - C2K, "batT_C": x0[:, 4] - C2K,
           "cabIntT_C": x0[:, 7] - C2K, "dcdcT_C": x0[:, 2] - C2K, "cabAirT_C": x0[:, 8] - C2K, "p_in_bar": x0[:, 5] / 1e5,
           "p_out_bar": x0[:, 6] / 1e5, "batI_avg": batI_avg}
    return torch.stack([col[n] for n in names], 1)


def windows(prof, table, run, group):
    w = G.make_windows(prof, H=H, stride=STRIDE)
    if NMPC_CABINT:                                      # NEW: start the cabin interior at the cabin air, as the NMPC
        w["x0"] = w["x0"].clone()
        w["x0"][:, 7] = w["x0"][:, 8]
    k0 = w["k0"].numpy()
    bi = prof["batI"].numpy()
    w["batI_avg"] = torch.as_tensor([np.nanmean(bi[max(0, k - BATI_AVG_S + 1):k + 1]) for k in k0], dtype=G.DT)
    w["tab"] = table(w["Tamb"].numpy(), w["x0"].numpy())
    W = len(k0)
    w["run"] = np.array([run] * W)
    w["group"] = np.array([group] * W)
    w["sig"] = torch.full((W,), float(prof["profile"].startswith("SIG")), dtype=G.DT)
    return w


def cat(ws):
    out = {}
    for k, v in ws[0].items():
        if torch.is_tensor(v):
            out[k] = torch.cat([w[k] for w in ws])
        elif isinstance(v, np.ndarray):
            out[k] = np.concatenate([w[k] for w in ws])
        elif isinstance(v, dict):
            out[k] = {n: torch.cat([w[k][n] for w in ws]) for n in v}
    out["T"] = None
    return out


def sub(w, idx):
    idx_t = torch.as_tensor(idx)
    o = {}
    for k, v in w.items():
        if torch.is_tensor(v):
            o[k] = v[idx_t]
        elif isinstance(v, np.ndarray):
            o[k] = v[np.asarray(idx)]
        elif isinstance(v, dict):
            o[k] = {n: a[idx_t] for n, a in v.items()}
        else:
            o[k] = v
    return o


# ------------------------------------------------------------------ the network (same shape and output as ours)
class Net(nn.Module):
    def __init__(self, mu, sd, ym):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(len(FEATURES), HIDDEN), nn.Tanh(), nn.Linear(HIDDEN, HIDDEN), nn.Tanh(),
                               nn.Linear(HIDDEN, 11)).double()
        nn.init.zeros_(self.f[-1].weight); nn.init.zeros_(self.f[-1].bias)   # starts at the table medians
        self.register_buffer("mu", mu); self.register_buffer("sd", sd); self.register_buffer("ym", ym)

    def forward(self, z):
        # ORIG logp = self.f((z - self.mu) / self.sd) + self.ym                       # y_std = 1 (log units)
        logp = self.logp_raw(z)                                                  # y_std = 1 (log units)
        return torch.exp(logp.clamp(math.log(P_LO), math.log(P_HI)))

    def logp_raw(self, z):                                                       # NEW (used by the pretraining)
        return self.f((z - self.mu) / self.sd) + self.ym


def pretrain_on_table(net, Z, tab, iters, seed=0):
    """NEW: the network first learns to give the lookup-table values (log p, all 11), so the 30-s training starts
    from the table instead of from one constant value per parameter."""
    if iters <= 0:
        return
    g = torch.Generator().manual_seed(seed)
    target = torch.log(tab.clamp(P_LO, P_HI))
    opt = torch.optim.Adam(net.parameters(), lr=1e-2)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, iters)
    t0 = time.time()
    for it in range(iters):
        idx = torch.randint(0, len(Z), (min(4096, len(Z)),), generator=g)
        loss = (net.logp_raw(Z[idx]) - target[idx]).pow(2).mean()
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
    with torch.no_grad():
        err = (torch.log(net(Z)) - target).abs().median(0).values
    print(f"  copy of the lookup table in {time.time() - t0:.0f} s; median |log error| per parameter: "
          + " ".join(f"p{i + 1}={e:.2f}" for i, e in enumerate(err.tolist())), flush=True)


def gamma_from(p_net, tab):
    g = tab.clone()
    g[:, NET_PARAMS] = p_net[:, NET_PARAMS]
    return g


# ------------------------------------------------------------------ earlier networks (MATLAB files), same windows
def mat_net_gamma(path, w):
    """gamma [W, 11] of an exported network (nn_george*.mat), as get_tuneS computes it (incl. OOD fallback)."""
    m = sio.loadmat(path, squeeze_me=True)
    names = [str(s) for s in np.atleast_1d(m["features"])]
    z = feature_block(names, w, w["batI_avg"]).numpy()
    h = (z - np.ravel(m["x_mean"])) / np.ravel(m["x_std"])
    nL = int(m["n_layers"])
    for i in range(1, nL + 1):
        h = h @ np.atleast_2d(m[f"W{i}"]).T + np.ravel(m[f"b{i}"])
        if i < nL:
            h = np.tanh(h)
    p = np.exp(h * np.ravel(m["y_std"]) + np.ravel(m["y_mean"]))
    p = np.clip(p, np.ravel(m["p_lo"]), np.ravel(m["p_hi"]))
    tab = w["tab"].numpy()
    if "from_interp" in m:
        fi = np.atleast_1d(m["from_interp"]).astype(int) - 1
        p[:, fi] = tab[:, fi]
    ood = ((z < np.ravel(m["env_lo"])) | (z > np.ravel(m["env_hi"]))).any(1)
    p[ood] = tab[ood]
    return torch.as_tensor(p, dtype=G.DT), ood.mean()


@torch.no_grad()
def horizon_rmse_batched(w, gamma, bs=2048):
    se, n = torch.zeros(9, dtype=G.DT), 0
    for s in range(0, w["x0"].shape[0], bs):
        idx = list(range(s, min(s + bs, w["x0"].shape[0])))
        ws = sub(w, idx)
        err = (G.simulate(ws, gamma[idx]) - ws["x_true"]) / torch.tensor([1, 1, 1, 1, 1, 1e5, 1e5, 1, 1], dtype=G.DT)
        se += err.pow(2).sum((0, 1)); n += err.shape[0] * err.shape[1]
    return (se / n).sqrt()


# ------------------------------------------------------------------ main
def main():
    torch.manual_seed(SEED); np.random.seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    # ORIG print("Loading our runs ...", flush=True)
    # ORIG profs = load_all_ours()
    if RULE_DATA == "abdirahman":                        # NEW: ONLY our step runs + Abdirahman's 18 rule-based runs
        print("Loading our step-signal runs (not our rule-based runs) ...", flush=True)
        profs = load_all_ours(pattern="tuning_data_*_SIG*.mat")
        print("Loading Abdirahman's rule-based runs ...", flush=True)
        profs.update(load_all_ours(CONV_ABD, CACHE_ABD, "put his data in Data\\abdirahman and run "
                                   "python train_30s\\convert_abdirahman.py first"))
    else:
        print("Loading our runs ...", flush=True)
        profs = load_all_ours()
    n_sig = sum(p["profile"].startswith("SIG") for p in profs.values())          # NEW: show what is used
    n_abd = sum(p["profile"].startswith("ABD_") for p in profs.values())
    print(f"  runs: {n_abd} Abdirahman rule-based, {n_sig} step-signal, "
          f"{len(profs) - n_abd - n_sig} our rule-based", flush=True)
    table = G.TableGamma(TABLE_FILE)
    print("Cutting 30-s windows ...", flush=True)
    ws = [windows(p, table, name, group_of(p)) for name, p in profs.items()]
    W = cat(ws)
    grp = W["group"]
    tr = grp == "train"
    runs_tr = sorted(set(W["run"][tr]))
    rng = np.random.default_rng(SEED)
    val_runs = set(rng.choice(runs_tr, size=max(1, len(runs_tr) // 6), replace=False))
    is_val = np.isin(W["run"], list(val_runs)) & tr
    fit = tr & ~is_val
    print(f"{len(profs)} runs, {len(grp)} windows of {H} s: {fit.sum()} for training, {is_val.sum()} validation, "
          f"{(~tr).sum()} test", flush=True)

    Z = feature_block(FEATURES, W, W["batI_avg"])
    mu, sd = Z[fit].mean(0), Z[fit].std(0) + 1e-6
    ym = torch.log(W["tab"][fit].median(0).values.clamp(P_LO, P_HI))
    net = Net(mu, sd, ym)
    pretrain_on_table(net, Z[fit], W["tab"][fit], PRETRAIN_ITERS)              # NEW (only when ALL_FROM_NN)
    Wf, Wv = sub(W, np.where(fit)[0]), sub(W, np.where(is_val)[0])
    Zf, Zv = Z[fit], Z[is_val]
    sc = G.loss_scale(Wf)                                    # balanced per-state scale (p_out at 3 bar)
    prob = np.where(Wf["sig"].numpy() > 0, SIG_WEIGHT, 1.0); prob /= prob.sum()

    opt = torch.optim.Adam(net.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=10)
    vb = np.random.default_rng(1).choice(len(Zv), size=min(1024, len(Zv)), replace=False)
    Wvb = sub(Wv, vb)
    best, best_state, t0 = np.inf, None, time.time()
    for it in range(ITERS):
        idx = rng.choice(len(Zf), size=min(BATCH, len(Zf)), replace=False, p=prob)
        wb = sub(Wf, idx)
        pred = G.simulate(wb, gamma_from(net(Zf[idx]), wb["tab"]))
        loss = G.scaled_loss(pred, wb["x_true"], sc)
        # ORIG opt.zero_grad(); loss.backward()
        # ORIG torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        # ORIG opt.step()
        if torch.isfinite(loss):                         # NEW: skip a batch where the model blew up (NaN)
            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if it % 10 == 0 or it == ITERS - 1:
            with torch.no_grad():
                lv = G.scaled_loss(G.simulate(Wvb, gamma_from(net(Zv[vb]), Wvb["tab"])), Wvb["x_true"], sc).item()
            sched.step(lv)
            if lv < best:
                best, best_state = lv, {k: v.clone() for k, v in net.state_dict().items()}
            print(f"  iter {it:4d}  train {loss.item():8.4f}  val {lv:8.4f}  lr {opt.param_groups[0]['lr']:.1e}"
                  f"  {time.time() - t0:5.0f} s", flush=True)
    # ORIG net.load_state_dict(best_state)
    if best_state is not None:                           # NEW: keep the current net if no validation was finite
        net.load_state_dict(best_state)

    # ---------------- report: 30-s prediction error per group, table vs earlier networks vs new network
    with torch.no_grad():
        g_new = gamma_from(net(Z), W["tab"])
    choices = {"lookup table": (W["tab"], 0.0)}
    for f in sorted(glob.glob(str(REPO / "nn_george*.mat"))):
        if os.path.abspath(f) == os.path.abspath(NET_OUT):
            continue
        try:
            # ORIG choices[os.path.basename(f)[:-4] + " (one-step)"] = mat_net_gamma(f, W)
            nm = os.path.basename(f)[:-4]
            choices[nm + (" (30-s)" if "30s" in nm else " (one-step)")] = mat_net_gamma(f, W)
        except Exception as e:                                   # noqa: BLE001
            print(f"  (skipped {os.path.basename(f)}: {e})")
    # ORIG choices["NEW: 30-s training"] = (g_new, 0.0)
    # ORIG choices["NEW: 30-s, all 11 from NN" if ALL_FROM_NN else "NEW: 30-s training"] = (g_new, 0.0)
    # ORIG choices[("NEW: 30-s, all 11 from NN" if ALL_FROM_NN else "NEW: 30-s training")
    # ORIG         + (", ABD data" if RULE_DATA == "abdirahman" else "")] = (g_new, 0.0)
    new_label = (("NEW: 30-s, all 11 from NN" if not TABLE_PARAMS else f"NEW: 30-s, {len(NET_PARAMS)} from NN")
                 if ALL_FROM_NN else "NEW: 30-s training") + (", ABD data" if RULE_DATA == "abdirahman" else "")
    choices[new_label] = (g_new, 0.0)                                           # NEW (7 Dec): label with 8 from NN
    # ORIG names = ["motT", "invT", "batT", "p_in", "p_out", "cabIntT", "cabAirT"]
    # ORIG sidx = [0, 1, 4, 5, 6, 7, 8]
    names = ["motT", "invT", "dcdcT", "batT", "p_in", "p_out", "cabIntT", "cabAirT"]
    sidx = [0, 1, 2, 4, 5, 6, 7, 8]
    L = [f"30-s prediction error (RMSE over all windows and steps; K, bar), {H}-s windows every {STRIDE} s.",
         "This is the error the NMPC sees: start at the measured state, Simscape's inputs for 30 s."]
    if NMPC_CABINT:                                      # NEW
        L += ["Cabin interior starts at the cabin air temperature, as in the NMPC; its column is not a model "
              "error (the NMPC never measures it)."]
    L += [""]
    for g in sorted(set(grp), key=lambda s: (s != "train", s)):
        m = grp == g
        Wg = sub(W, np.where(m)[0])
        L.append(f"== {g}  ({m.sum()} windows)")
        L.append(f"{'':34s}" + "".join(f"{n:>9s}" for n in names) + "   OOD")
        for c, (gam, ood) in choices.items():
            e = horizon_rmse_batched(Wg, gam[torch.as_tensor(np.where(m)[0])])
            o = ood if np.isscalar(ood) else 0.0
            L.append(f"{c:34s}" + "".join(f"{e[i].item():9.3f}" for i in sidx) + f"  {100 * o:4.0f}%")
        L.append("")
    if not NMPC_CABINT:          # NEW (7 Dec): the same windows started as the NMPC feeds the model (walls = cabin air)
        Wn = dict(W); Wn["x0"] = W["x0"].clone(); Wn["x0"][:, 7] = W["x0"][:, 8]
        tab_n = table(Wn["Tamb"].numpy(), Wn["x0"].numpy())                 # the table looks p1 up by this state too
        with torch.no_grad():
            g_new_n = gamma_from(net(feature_block(FEATURES, Wn, Wn["batI_avg"])), tab_n)
        L += ["Same windows, but started as the NMPC feeds the model in closed loop: cabin interior = cabin air.",
              "(Not trained on. Shows how table and network behave inside the NMPC; cabIntT column not meaningful.)", ""]
        for g in sorted(set(grp), key=lambda s: (s != "train", s)):
            idx = np.where(grp == g)[0]
            Wg = sub(Wn, idx)
            L.append(f"== {g}, cabin interior = cabin air  ({len(idx)} windows)")
            L.append(f"{'':34s}" + "".join(f"{n:>9s}" for n in names))
            for c, gam in (("lookup table", tab_n), (new_label, g_new_n)):
                e = horizon_rmse_batched(Wg, gam[torch.as_tensor(idx)])
                L.append(f"{c:34s}" + "".join(f"{e[i].item():9.3f}" for i in sidx))
            L.append("")
    T = W["Tamb"].numpy(); cab = W["x0"][:, 8].numpy() - C2K
    for T_ in (-7, -10):
        m = (T == T_) & (cab >= 19) & (cab <= 23)
        if m.any():
            L.append(f"p2 at {T_} degC with cabin 19..23 degC: new network {np.median(g_new[m, 1].numpy()):.2f}, "
                     f"lookup table {np.median(W['tab'][m, 1].numpy()):.2f}")
    m7 = T == -7                                         # NEW (7 Dec): every parameter, to spot odd values early
    if m7.any():
        L.append("median at -7 degC, new network / lookup table: " + "  ".join(
            f"p{i + 1} {np.median(g_new[m7, i].numpy()):.2f}/{np.median(W['tab'][m7, i].numpy()):.2f}" for i in range(11)))
    txt = "\n".join(L)
    print("\n" + txt)
    with open(OUT / "results_30s.txt", "w", encoding="utf-8") as fh:
        fh.write(txt + "\n")

    # ---------------- export for MATLAB (same format as train_param_nn.py, read by get_tuneS)
    Ztr = Z[tr].numpy(); rngF = Ztr.max(0) - Ztr.min(0)
    lins = [m for m in net.f if isinstance(m, nn.Linear)]
    col = lambda a: np.asarray(a, float).reshape(-1, 1)
    d = {"features": np.array(FEATURES, dtype=object).reshape(-1, 1), "x_mean": col(mu.numpy()),
         "x_std": col(sd.numpy()), "n_layers": float(len(lins)), "act": "tanh", "out_transform": "exp",
         "y_mean": col(ym.numpy()), "y_std": col(np.ones(11)),
         "p_lo": col(np.full(11, P_LO)), "p_hi": col(np.full(11, P_HI)),
         "env_lo": col(Ztr.min(0) - ENV_MARGIN * rngF), "env_hi": col(Ztr.max(0) + ENV_MARGIN * rngF),
         "from_interp": np.array(FROM_INTERP, float).reshape(1, -1)}
    for i, lin in enumerate(lins, 1):
        d[f"W{i}"] = lin.weight.detach().numpy()
        d[f"b{i}"] = col(lin.bias.detach().numpy())
    savemat(str(NET_OUT), d)
    torch.save(net.state_dict(), OUT / "param_nn_30s.pt")
    # ORIG print(f"\nExported {NET_OUT.name}  (SCHED_MODE = 'george_30s' in MATLAB)")
    print(f"\nExported {NET_OUT.name}  (SCHED_MODE = '{NET_NAME}' in MATLAB)")


if __name__ == "__main__":
    main()
