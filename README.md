# nn15sw: gamma network for the NMPC's control-oriented model (COM)

Branch `abdirahmanV2`: only what is needed to **retrain** the neural network nn15sw and **run it in closed loop** on the
Simscape plant (HFM). The network computes the 15 tuning parameters gamma of the fixed COM (heat-pump BEV thermal
management, SSY226); the NMPC itself is unchanged. All other models (interpolation table, 11-gamma networks, earlier
15-gamma networks) are left out.

## What is in here

| Path | Content |
|---|---|
| `ElectricVehicleThermalManagementWithHeatPump.slx` + `...Example/Parameters/Scenario.m`, `...VehicleSpeed.mat` | The HFM (Simscape plant, 25 Nov version) |
| `Source Files/` | NMPC (`MPCController_*`), **fixed COM** (`dynamics_mexfreeNew.m`, `create_dynamics_nmpcNew.m`, `estimateParameters.m`), `gamma_network.m` (network in MATLAB), supervisor logic, training-data export |
| `init_nmpc.m`, `RunThermalComparison.m` | Set-up of the NMPC (model nn15sw) and the run script for the plant (`'rule'` or `'nmpc'`) |
| `start_nn15sw_all.m`, `run_nn15sw_all.m` | Closed loop at -6/-8/-11/-13 C in one go (self-test, 4 runs, resumable) |
| `Data/`, `casadi-3.7.1-windows64-matlab2018b/` | Loss maps, data the model loads, CasADi (Windows build) |
| `python/train_nn15sw.py` | Training of nn15sw (also writes the `.mat` for MATLAB) |
| `python/test_nn15sw.py` | 30-s horizon RMSE (open + closed loop) and cabin tracking, no MATLAB needed |
| `python/com_torch.py`, `gamma_net.py`, `gamma_freerun.py`, `fluid_props_*.py`, `export_networks_to_matlab.py` | The COM in PyTorch (same equations as `dynamics_mexfreeNew.m`), network, windows, loss, export |
| `python/data_cache/` | Preprocessed runs: 27 training runs, 4 unseen test runs, 4 closed-loop runs of nn15sw |
| `python/models/nn15sw/` | The trained network (`.pt` for Python, `.mat` for MATLAB), `python/results/nn15sw/` its training log and test output |

## Python: test and retrain

```
conda env create -f environment.yml      # once
conda activate ssy226
cd python
python test_nn15sw.py                    # about 1 min: reproduces the tables below from the included model and data
python train_nn15sw.py                   # about 40 min on a CPU: retrain from scratch, overwrites models/nn15sw/
```

`train_nn15sw.py [budget_min=60] [max_iters=4000] [batch=256]`. For a quick check that does not touch the included model, set the
environment variable `GAMMA_MODEL_SUBDIR=check` first (writes to `models/check/`) and run `python train_nn15sw.py 2 20`.

The network: 17 inputs (ambient temperature, 6 component/cabin temperatures, p_in, p_out, compressor speed, cabin air flow,
pump speed, heater power, fan speed, motor heat, inverter heat, battery current), z-score normalised, two hidden layers of
64 tanh units, 15 outputs gamma. Trained end to end through the PyTorch COM on **30-s windows** (the NMPC horizon), no gamma
labels. Training data: 18 rule-based runs (WLTC, NEDC, US06 at 0/-5/-10/-15/-20/-30 C) and 9 step-signal runs, all 25 Nov
plant, no closed-loop data. Windows in the NMPC's low-power region count 5x in the loss. Details: `python/train_nn15sw.py`.

## MATLAB: closed loop

Needs MATLAB with Simulink and Simscape (R2024b used) and a Python with CoolProp that MATLAB can find (`pyenv`;
`pip install CoolProp`). CasADi is bundled for Windows; `init_nmpc.m` uses MA97 if the private HSL copy next to the repo
exists and falls back to MUMPS otherwise.

```matlab
start_nn15sw_all                                              % self-test + WLTC at -6, -8, -11, -13 C (about 3 h)
RunThermalComparison('nmpc', -8, 'WLTCHW', false, 'nn15sw')   % or one run (about 45 min)
```

Runs go to `Results/run_<time>_WLTCHW_nmpc-nn15sw/`. Afterwards `python test_nn15sw.py` scores them (newer runs replace
the cached ones in `python/data_cache/CNN15SW_*`). `gamma_network()` at the MATLAB prompt compares the MATLAB network with
PyTorch and prints PASS. Rule-based runs: `RunThermalComparison('rule', -10, 'WLTCHW', false)`.

## Expected results (`python test_nn15sw.py`)

30-s horizon RMSE, K and bar. For comparison, the paper setup (original COM + interpolation table):

| | T_cair | T_cint | T_b | T_mot | T_inv | T_dcdc | p_in | p_out |
|---|---|---|---|---|---|---|---|---|
| Open loop, rule-based WLTC -1/-3/-8/-11 C, table | 0.640 | 0.438 | 0.079 | 0.200 | 0.320 | 0.425 | 0.036 | 2.63 |
| Open loop, **nn15sw** | 0.098 | 0.016 | 0.011 | 0.024 | 0.056 | 0.192 | 0.030 | 0.29 |
| Closed loop, NMPC runs -6/-8/-11/-13 C, table | 1.01 | 0.52 | 0.12 | 0.63 | 0.67 | 2.86 | 0.19 | 4.58 |
| Closed loop, **nn15sw** | 0.49 | 0.05 | 0.08 | 0.20 | 0.57 | 1.79 | 0.08 | 0.70 |

Cabin air tracking of the NMPC runs (setpoint 21 C):

| | -6 C | -8 C | -11 C | -13 C |
|---|---|---|---|---|
| Time to 21 C (s) | 851 | 3015 | never | never |
| Mean cabin 10-60 min (C) | 20.78 | 18.62 | 17.42 | 16.67 |
| RMSE to setpoint 10-60 min (K) | 0.50 | 3.20 | 3.85 | 4.51 |

nn15sw predicts better than the table everywhere, but with the unchanged NMPC cost the cabin settles below 21 C at -8 to
-13 C (the cost's comfort weight and integral correction were tuned with the table's biased model). That is the open point.
The copy of the test output for the included model is `python/results/nn15sw/test_nn15sw.txt`.
