function outZip = export_signal_runs(includeRaw)
% export_signal_runs  Pack ONLY the data from our forced step-signal runs (no rule-based runs) for the group.
%
%   export_signal_runs          % 1 Hz training files + inventory + scripts + README  (small)
%   export_signal_runs(true)    % also the raw Simscape logs of those runs (large, hundreds of MB)
%
% Put this file in the repo folder and run it from there. It writes
%   Export\SSY226_signal_runs_<date>\        (folder)
%   Export\SSY226_signal_runs_<date>.zip     (send this one)
% Nothing in Data\ or Results\ is changed.

if nargin < 1, includeRaw = false; end
root = fileparts(mfilename('fullpath'));
conv = fullfile(root, 'Data', 'converted');
files = dir(fullfile(conv, 'tuning_data_*_SIG*.mat'));
if isempty(files)
    error('No signal-run files (tuning_data_*_SIG*.mat) in %s. Run convert_simlogs.py first.', conv);
end
name   = ['SSY226_signal_runs_' datestr(now, 'yyyy_mm_dd')];
expDir = fullfile(root, 'Export');
outDir = fullfile(expDir, name);
if exist(outDir, 'dir'), rmdir(outDir, 's'); end
mkdir(fullfile(outDir, 'data'));
mkdir(fullfile(outDir, 'scripts'));
fprintf('Exporting %d signal runs to %s\n', numel(files), outDir);

% ---- 1) the 1 Hz training files + an inventory (runs.csv) ----
fid = fopen(fullfile(outDir, 'runs.csv'), 'w');
fprintf(fid, ['file,T_amb_C,seed,profile,duration_s,' ...
              'compN_min_rpm,compN_max_rpm,blower_min_kgs,blower_max_kgs,' ...
              'pout_min_bar,pout_max_bar,raw_source\n']);
sources = cell(numel(files), 1);
for k = 1:numel(files)
    f = fullfile(files(k).folder, files(k).name);
    copyfile(f, fullfile(outDir, 'data'));
    S = load(f);
    r = S.resampled;
    t = r.t_resampled(:);
    after = t >= 600;                                  % after the warm-up = the random-step part
    tok = regexp(files(k).name, 'SIG(\d+)', 'tokens', 'once');
    src = strrep(char(S.source), '\', '/');
    if strncmp(src, 'Results/', 8), src = src(9:end); end
    sources{k} = src;
    fprintf(fid, '%s,%g,%s,%s,%g,%.0f,%.0f,%.3f,%.3f,%.1f,%.1f,%s\n', files(k).name, S.envTemp, tok{1}, ...
        char(S.profile), t(end), min(r.compNrpm(after)), max(r.compNrpm(after)), ...
        min(r.cabAirMfIn(after)), max(r.cabAirMfIn(after)), ...
        10*min(r.compPoutMpa(after)), 10*max(r.compPoutMpa(after)), src);
    fprintf('  %-40s  %+4g degC  seed %s  %5.0f s\n', files(k).name, S.envTemp, tok{1}, t(end));
end
fclose(fid);

% ---- 2) the matching lines of the converter's scan summary ----
sumf = fullfile(conv, 'scan_summary.csv');
if exist(sumf, 'file') == 2
    L = regexp(fileread(sumf), '\r?\n', 'split');
    keep = [L(1), L(~cellfun(@isempty, regexp(L, 'SIG\d', 'once')))];
    fid = fopen(fullfile(outDir, 'scan_summary_signal_runs.csv'), 'w');
    fprintf(fid, '%s\n', keep{:});
    fclose(fid);
end

% ---- 3) the scripts that made the data ----
names = {'make_signals.m', 'run_signal_runs.m', 'signal_mode_step.m', 'MPCController_stepNew.m', ...
         'convert_simlogs.py', 'plot_training_signals.m'};
where = {root, fullfile(root, 'Source Files'), fullfile(root, 'train_30s')};
for k = 1:numel(names)
    found = false;
    for w = 1:numel(where)
        f = fullfile(where{w}, names{k});
        if exist(f, 'file') == 2
            copyfile(f, fullfile(outDir, 'scripts'));
            found = true;
            break
        end
    end
    if ~found, fprintf('  (script not found, skipped: %s)\n', names{k}); end
end

% ---- 4) optional: the raw Simscape logs of these runs ----
if includeRaw
    mkdir(fullfile(outDir, 'raw'));
    for k = 1:numel(sources)
        [runFolder, logName, ext] = fileparts(sources{k});
        srcDir = fullfile(root, 'Results', runFolder);
        dst = fullfile(outDir, 'raw', runFolder);
        if ~exist(dst, 'dir'), mkdir(dst); end
        if exist(fullfile(srcDir, [logName ext]), 'file') == 2
            copyfile(fullfile(srcDir, [logName ext]), dst);
        else
            fprintf('  (raw log not found: %s)\n', fullfile(srcDir, [logName ext]));
        end
        if exist(fullfile(srcDir, 'SIGNAL_RUN.txt'), 'file') == 2
            copyfile(fullfile(srcDir, 'SIGNAL_RUN.txt'), dst);
        end
    end
end

% ---- 5) README ----
write_readme(fullfile(outDir, 'README.md'), includeRaw);

% ---- 6) zip ----
outZip = fullfile(expDir, [name '.zip']);
if exist(outZip, 'file') == 2, delete(outZip); end
zip(outZip, name, expDir);
d = dir(outZip);
fprintf('\nDone: %s  (%.1f MB)\n', outZip, d.bytes / 1e6);
end


function write_readme(f, includeRaw)
L = {
'# SSY226 Group 2 - forced step-signal runs (NMPC-like training data)'
''
'Simscape runs of ElectricVehicleThermalManagementWithHeatPump in which the six actuator inputs were'
'**forced with random step signals** instead of being chosen by a controller. They were made to cover'
'the operating region of the NMPC (lower high-side pressure, higher blower flow than the rule-based'
'controller) and were used, together with the rule-based runs, to train the parameter networks.'
''
'## Contents'
''
'| Path | What |'
'|---|---|'
'| `data/tuning_data_<temp>_SIG<seed>_DriveCycle.mat` | one run each, 1 Hz, same format as `Data/tuning_data_*.mat` (m7 = -7 degC) |'
'| `runs.csv` | inventory: ambient temperature, seed, length, input and p_out range after the warm-up |'
'| `scan_summary_signal_runs.csv` | checks from the converter (complete, no NaN, drive cycle verified) |'
'| `scripts/` | the scripts that generated, ran and converted the data |'
};
if includeRaw
    L = [L; {'| `raw/<run folder>/` | the raw Simscape log (`simlog_nmpc_*.mat`) and `SIGNAL_RUN.txt` (seed, profile) |'}];
end
L = [L; {
''
'## How the runs were made'
''
'- Plant: Simscape model `ElectricVehicleThermalManagementWithHeatPump`, WLTC drive cycle (`DriveCycle`), 3600 s.'
'- The six inputs are played by the MPC block in "signal mode" (`signal_mode_step.m`, active when the base'
'  workspace variable `SIGNAL_U` exists; hook at the top of `MPCController_stepNew.m`). The NMPC is NOT solved.'
'- Valves and thermal mode come from the rule logic (`thermalLogicAndEstimation.m`): heat-pump mode, serial coolant loop.'
'- Signals: `make_signals(3600, seed)`:'
'  - warm-up 0-600 s: compressor 1500-2200 rpm, blower 0.10-0.15 kg/s, heater 2500-4000 W, pumps 800-1000 rpm'
'  - after 600 s: random levels held 60-300 s, smoothed (time constant 20 s), plus fast jitter every 5-20 s'
'    (compressor +-300 rpm, blower +-0.015 kg/s)'
'  - ranges: compressor 500-2500 rpm, blower 0.05-0.15 kg/s, motor pump = battery pump 400-1000 rpm,'
'    PTC heater 0-4000 W, radiator fan 0-3000 rpm'
'  - rate limits as the NMPC (compressor and pumps 500 rpm/s, blower 0.05 kg/s per s, heater 4000 W/s,'
'    fan 600 rpm/s), starting from the NMPC start values [3000 rpm, 0.08 kg/s, 800, 800 rpm, 4000 W, 1000 rpm]'
'  - safety: compressor set to 1500 rpm if p_out > 38 bar'
'- Runs: `run_signal_runs(temps, seeds, ''DriveCycle'')`; seeds and temperatures are listed in `runs.csv`.'
'- Conversion: `convert_simlogs.py` reads the raw log, keeps the control-model signals, resamples to 1 Hz.'
'  Battery temperature and SOC = mean of the 4 packs; cabin interior temperature = heat-capacity-weighted'
'  mean of glass, doors and roof.'
''
'## File format (struct `resampled`, all at 1 Hz)'
''
'| Field | Unit | Meaning |'
'|---|---|---|'
'| `t_resampled` | s | time |'
'| `motTmeasC`, `invTmeasC`, `dcdcTmeasC`, `batTmeasC`, `cabAirTmeasC` | degC | motor, inverter, DC-DC, battery, cabin air temperature |'
'| `cabIntTInK` | K | cabin interior (walls) temperature |'
'| `batSocMeas` | - | state of charge (0-1) |'
'| `compPinMpa`, `compPoutMpa` | MPa | compressor inlet (low side) and outlet (high side) pressure |'
'| `compNrpm` | rpm | compressor speed (input) |'
'| `cabAirMfIn` | kg/s | blower air mass flow (input) |'
'| `motPumpNrpm`, `batPumpNrpm` | rpm | coolant pumps (inputs) |'
'| `heaterQ` | W | PTC heater power (input) |'
'| `radFanrpm` | rpm | radiator fan (input) |'
'| `motQmeas`, `invQmeas`, `dcdcQmeas` | W | heat from motor, inverter, DC-DC |'
'| `batImeas` | A | battery current |'
'| `ambTC` | degC | ambient temperature |'
'| `vehSpeedKmh` | km/h | vehicle speed |'
'| `clntHeaterTOut`, `clntInvTOutK` | degC, K | coolant temperature after heater / inverter |'
''
'Also in each file: `envTemp` (ambient, degC), `profile` (e.g. `SIG1_DriveCycle`), `source` (raw run folder).'
''
'Load in MATLAB:'
''
'```matlab'
'S = load(''data/tuning_data_m7_SIG1_DriveCycle.mat'');  r = S.resampled;'
'plot(r.t_resampled, 10*r.compPoutMpa)   % high-side pressure in bar'
'```'
''
'Load in Python:'
''
'```python'
'from scipy.io import loadmat'
'r = loadmat("data/tuning_data_m7_SIG1_DriveCycle.mat", squeeze_me=True)["resampled"]'
'p_out_bar = 10 * r["compPoutMpa"].item()'
'```'
''
'## How we used them'
''
'- Training together with the rule-based runs; the -7 degC runs were kept out as the test temperature.'
'- 30 s multi-step training (`train_30s/train_param_nn_30s.py`): start the control model at the measured'
'  state, apply the measured inputs for 30 s, compare with Simscape.'
''
'## Known limits'
''
'- After the warm-up the compressor never exceeds 2500 rpm and the blower never goes below 0.05 kg/s.'
'  The NMPC can go outside that (up to 6000 rpm, blower down to about 0.03 kg/s); the networks were not'
'  trained there.'
'- Only WLTC and four ambient temperatures (-5, -7, -10, -15 degC).'
}];
fid = fopen(f, 'w');
fprintf(fid, '%s\n', L{:});
fclose(fid);
end
