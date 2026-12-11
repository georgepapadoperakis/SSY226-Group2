"""
nn15sw: the 15-gamma network for the fixed COM (see ../README.md). Trained from scratch on 30-s windows (the NMPC
horizon) with 17 inputs, on the 27 runs in data_cache/ (18 rule-based WLTCHW/NEDC/US06 + 9 step-signal GSIG runs,
25 Nov plant, no closed-loop data). Windows in the NMPC's low-power region count 5x in the loss.

    python train_nn15sw.py [budget_min=60] [max_iters=4000] [batch=256]      (about 40 min on a laptop CPU)

Writes models/nn15sw/gamma15_fixed_com.pt and .mat (the .mat is what MATLAB's gamma_network.m reads),
and prints the 30-s horizon RMSE on the unseen WLTC runs at -1/-3/-8/-11 C. The model that is already in the
repo was made with exactly this script.
"""
import sys, time, math, torch
from gamma_freerun import *
from export_networks_to_matlab import export, test_windows

FEAT = F17                  # 17 of the 25 features: no SoC, no battery pump (= motor pump), no 30-s preview means
LOWPOWER_W = 5.0            # loss weight of windows in the NMPC's low-power region

if __name__ == "__main__":
    budget = float(sys.argv[1]) if len(sys.argv) > 1 else 60
    max_iters = int(sys.argv[2]) if len(sys.argv) > 2 else 4000
    batch = int(sys.argv[3]) if len(sys.argv) > 3 else 256
    t0 = time.time(); log = lambda *a: print(f"[{(time.time() - t0) / 60:5.1f} min]", *a, flush=True)
    torch.manual_seed(0)
    com_torch.set_fixes(True, **K_CAL)
    keys = list(dict.fromkeys(TRAIN_KEYS))
    # only the rule-based (18) and step-signal (9, GSIG*) runs: no closed-loop (C*) or other data
    assert len(keys) == 27 and all(isinstance(k, int) or k.split("_")[0] in ("NEDC", "US06") or k.startswith("GSIG")
                                   for k in keys), keys
    PB = load_profiles(list(dict.fromkeys(keys + list(TEST_KEYS))))
    fill_speed(PB, PB[0])
    log(f"training runs ({len(keys)}): {keys}")
    log(f"test runs: {TEST_KEYS}; inputs: {len(FEAT)} of {N_FEATURES} {FEAT}; state weights {STATE_W.tolist()}")

    # 30-s windows, one every 10 s plus one every 3 s in the first minute (compressor start-up)
    w30 = cat_windows([make_windows(PB[k], H=30, stride=10, startup_stride=3) for k in keys])
    z = features(w30)[:, FEAT]
    mu, sd = z.mean(0), z.std(0) + 1e-6
    norm = lambda z, mu=mu, sd=sd: (z[:, FEAT] - mu) / sd          # z-score with the training mean / std
    sc = loss_scale(w30)                                           # per-state error scale, p_out fixed at 3 bar
    um = w30["u"].mean(1)                                          # window means: compressor, ., pump, ., heater
    low = (um[:, 0] < 2000) & (um[:, 4] > 100) & (um[:, 4] < 1500) & (um[:, 2] < 700)
    w_win = torch.where(low, torch.tensor(LOWPOWER_W, dtype=DT), torch.tensor(1.0, dtype=DT))
    log(f"low-power windows: {int(low.sum())} of {len(low)}, loss weight {LOWPOWER_W}")
    log(f"{w30['x0'].shape[0]} windows of 30 s; loss scale {[round(float(s), 4) for s in sc]}")

    net = GammaNet15(GammaNet12(GammaNet(n_in=len(FEAT))))         # random hidden layers, all gamma start at 1 (gamma12 at 0.83)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    lr0, lr1 = 3e-3, 5e-5
    deadline = t0 + budget * 60
    hist, it = [], 0
    t_train = time.time()
    while it < max_iters and time.time() < deadline:
        frac = min(1.0, (time.time() - t_train) / max(1.0, deadline - t_train))      # cosine lr decay over the time budget
        for gp in opt.param_groups:
            gp["lr"] = lr1 + 0.5 * (lr0 - lr1) * (1 + math.cos(math.pi * frac))
        idx = torch.randperm(w30["x0"].shape[0])[:batch]
        sub = subset(w30, idx)
        per = (((simulate(sub, net(norm(features(sub)))) - sub["x_true"]) / sc).pow(2) * STATE_W).mean((1, 2))
        loss = (per * w_win[idx]).sum() / w_win[idx].sum()
        opt.zero_grad(); loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); hist.append(loss.item()); it += 1
        if it % 50 == 0 or it == 1:
            log(f"  iter {it:5d}  loss {sum(hist[-50:]) / len(hist[-50:]):.4f}  lr {opt.param_groups[0]['lr']:.1e}")
    log(f"training stopped after {it} iterations")
    path = MODELS / "gamma15_fixed_com.pt"
    torch.save(dict(state=net.state_dict(), mu=mu, sd=sd, n_gamma=15, feat_idx=list(FEAT), base="scratch",
                    com_fixes=K_CAL, front_g=com_torch.FRONT_G, train_keys=keys, hist=hist,
                    lowpower_w=LOWPOWER_W, recipe=f"30-s windows (stride 10 s, 3 s in first 60 s), batch {batch}, Adam cosine {lr0}->{lr1}, {it} it"),
               path)
    log(f"saved {path}")
    net.eval()
    export(net, mu, sd, path.with_suffix(".mat"), test_windows(), FEAT)      # .mat for MATLAB + self-test cases
    log(f"saved {path.with_suffix('.mat')}")

    # 30-s horizon RMSE on the unseen rule-based WLTC runs at -1/-3/-8/-11 C
    torch.set_grad_enabled(False)
    names = ["T_mot", "T_inv", "T_dcdc", "SoC", "T_b", "p_in", "p_out", "T_cint", "T_cair"]
    unit = torch.tensor([1, 1, 1, 1e-3, 1, 1e5, 1e5, 1, 1], dtype=DT)
    E = []
    for k in TEST_KEYS:
        W = make_windows(PB[k], H=30, stride=30)
        E.append((simulate(W, net(norm(features(W)))) - W["x_true"]) / unit)
    e = torch.cat(E).pow(2).mean((0, 1)).sqrt()
    log("  30-s RMSE nn15sw: " + "  ".join(f"{n} {float(e[i]):.3f}" for i, n in enumerate(names) if n != "SoC"))
    com_torch.set_fixes(False)
    torch.save(dict(test_keys=TEST_KEYS, rmse=e, names=names), RESULTS_PY / "test_30s_rmse.pt")
    log("done")
