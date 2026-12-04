# Training data (branch abdirxgeorgos)

The 27 MATLAB runs that the 15-γ network **nn15g** (`python/models/nn15g/`) is trained on: one hour each,
sampled every second, all with the 25 Nov plant (Prashant). No closed-loop NMPC runs are included.

## rule_based/ — 18 runs, rule-based controller (Abdirahman)

`training_data_rule_T<|T_amb|>_<CYCLE>.mat`, exported by `RunThermalComparison('rule', T, CYCLE)`.

| Cycle | Ambient temperatures (°C) |
|---|---|
| WLTCHW (WLTC + 130 km/h highway, the paper's cycle) | 0, −5, −10, −15, −20, −30 |
| NEDC | 0, −5, −10, −15, −20, −30 |
| US06 | 0, −5, −10, −15, −20, −30 |

Prashant's 25 Nov changes only touch the NMPC path of the model, so rule-based runs are identical on the old and the
new plant (checked on WLTC 0/−20 °C, NEDC −10 °C, US06 −5 °C: every state equal). US06 −10 … −30 °C are therefore
the 18 Nov runs; all others were recorded on 3 Dec in this branch.

## step_signals_giorgos/ — 9 runs, step signals (Giorgos, branch `jargos`)

`tuning_data_m<|T_amb|>_SIG<seed>_DriveCycle.mat`: WLTC, NMPC switched off, the six actuators (compressor speed,
cabin air flow, both pump speeds, heater power, radiator fan) driven by `make_signals(3600, seed)`: random levels
held 60–300 s after a 10-min heating warm-up, within the NMPC's bounds and rate limits; valves and mode from the
supervisor logic. Converted from his simlogs (`source` field in each file). Struct `resampled`: 1-s signals.

| Seed | Ambient temperatures (°C) |
|---|---|
| SIG1 | −5, −7, −10, −15 |
| SIG2 | −5, −7, −10, −15 |
| SIG3 | −7 |

## Test data (not training)

WLTC rule-based runs at −1, −3, −8, −11 °C (`python/data_cache/WLTCHW_minus<T>C.pt`), never used in training.

## Python

The preprocessed versions of these files are in `python/data_cache/` (`<CYCLE>_minus<T>C.pt`, `GSIG<seed>_minus<T>C.pt`).
Training: `python/run_nn15g_training.bat` (`GAMMA_DATA=rule+sig`).
