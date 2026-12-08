# SSY226 Group 2 - forced step-signal runs (NMPC-like training data)

Simscape runs of ElectricVehicleThermalManagementWithHeatPump in which the six actuator inputs were
**forced with random step signals** instead of being chosen by a controller. They were made to cover
the operating region of the NMPC (lower high-side pressure, higher blower flow than the rule-based
controller) and were used, together with the rule-based runs, to train the parameter networks.

## Contents

| Path | What |
|---|---|
| `data/tuning_data_<temp>_SIG<seed>_DriveCycle.mat` | one run each, 1 Hz, same format as `Data/tuning_data_*.mat` (m7 = -7 degC) |
| `runs.csv` | inventory: ambient temperature, seed, length, input and p_out range after the warm-up |
| `scan_summary_signal_runs.csv` | checks from the converter (complete, no NaN, drive cycle verified) |
| `scripts/` | the scripts that generated, ran and converted the data |

## How the runs were made

- Plant: Simscape model `ElectricVehicleThermalManagementWithHeatPump`, WLTC drive cycle (`DriveCycle`), 3600 s.
- The six inputs are played by the MPC block in "signal mode" (`signal_mode_step.m`, active when the base
  workspace variable `SIGNAL_U` exists; hook at the top of `MPCController_stepNew.m`). The NMPC is NOT solved.
- Valves and thermal mode come from the rule logic (`thermalLogicAndEstimation.m`): heat-pump mode, serial coolant loop.
- Signals: `make_signals(3600, seed)`:
  - warm-up 0-600 s: compressor 1500-2200 rpm, blower 0.10-0.15 kg/s, heater 2500-4000 W, pumps 800-1000 rpm
  - after 600 s: random levels held 60-300 s, smoothed (time constant 20 s), plus fast jitter every 5-20 s
    (compressor +-300 rpm, blower +-0.015 kg/s)
  - ranges: compressor 500-2500 rpm, blower 0.05-0.15 kg/s, motor pump = battery pump 400-1000 rpm,
    PTC heater 0-4000 W, radiator fan 0-3000 rpm
  - rate limits as the NMPC (compressor and pumps 500 rpm/s, blower 0.05 kg/s per s, heater 4000 W/s,
    fan 600 rpm/s), starting from the NMPC start values [3000 rpm, 0.08 kg/s, 800, 800 rpm, 4000 W, 1000 rpm]
  - safety: compressor set to 1500 rpm if p_out > 38 bar
- Runs: `run_signal_runs(temps, seeds, 'DriveCycle')`; seeds and temperatures are listed in `runs.csv`.
- Conversion: `convert_simlogs.py` reads the raw log, keeps the control-model signals, resamples to 1 Hz.
  Battery temperature and SOC = mean of the 4 packs; cabin interior temperature = heat-capacity-weighted
  mean of glass, doors and roof.

## File format (struct `resampled`, all at 1 Hz)

| Field | Unit | Meaning |
|---|---|---|
| `t_resampled` | s | time |
| `motTmeasC`, `invTmeasC`, `dcdcTmeasC`, `batTmeasC`, `cabAirTmeasC` | degC | motor, inverter, DC-DC, battery, cabin air temperature |
| `cabIntTInK` | K | cabin interior (walls) temperature |
| `batSocMeas` | - | state of charge (0-1) |
| `compPinMpa`, `compPoutMpa` | MPa | compressor inlet (low side) and outlet (high side) pressure |
| `compNrpm` | rpm | compressor speed (input) |
| `cabAirMfIn` | kg/s | blower air mass flow (input) |
| `motPumpNrpm`, `batPumpNrpm` | rpm | coolant pumps (inputs) |
| `heaterQ` | W | PTC heater power (input) |
| `radFanrpm` | rpm | radiator fan (input) |
| `motQmeas`, `invQmeas`, `dcdcQmeas` | W | heat from motor, inverter, DC-DC |
| `batImeas` | A | battery current |
| `ambTC` | degC | ambient temperature |
| `vehSpeedKmh` | km/h | vehicle speed |
| `clntHeaterTOut`, `clntInvTOutK` | degC, K | coolant temperature after heater / inverter |

Also in each file: `envTemp` (ambient, degC), `profile` (e.g. `SIG1_DriveCycle`), `source` (raw run folder).

Load in MATLAB:

```matlab
S = load('data/tuning_data_m7_SIG1_DriveCycle.mat');  r = S.resampled;
plot(r.t_resampled, 10*r.compPoutMpa)   % high-side pressure in bar
```

Load in Python:

```python
from scipy.io import loadmat
r = loadmat("data/tuning_data_m7_SIG1_DriveCycle.mat", squeeze_me=True)["resampled"]
p_out_bar = 10 * r["compPoutMpa"].item()
```

## How we used them

- Training together with the rule-based runs; the -7 degC runs were kept out as the test temperature.
- 30 s multi-step training (`train_30s/train_param_nn_30s.py`): start the control model at the measured
  state, apply the measured inputs for 30 s, compare with Simscape.

## Known limits

- After the warm-up the compressor never exceeds 2500 rpm and the blower never goes below 0.05 kg/s.
  The NMPC can go outside that (up to 6000 rpm, blower down to about 0.03 kg/s); the networks were not
  trained there.
- Only WLTC and four ambient temperatures (-5, -7, -10, -15 degC).
