function run_scenarios(priority, nn_modes, controllers)
% run_scenarios  Closed-loop scenario matrix (ambient temperature x drive cycle), run one after another.
%
%   run_scenarios(1)                                  % priority 1: WLTC at -15, -10, -5 degC
%   run_scenarios(2)                                  % priority 2: -7 degC on FTP75, HWFET, US06
%   run_scenarios(3)                                  % priority 3: -15 degC on FTP75 and US06
%   run_scenarios(1, {'george_30s_all'})              % + NMPC with this network (SCHED_MODE name)
%   run_scenarios(1, {'george','george_30s_all'})     % + two networks
%   run_scenarios(1, {}, {'rule'})                    % only the rule-based runs
%
% Default controllers: rule-based and NMPC with the lookup table ('interp'). Networks only when named.
% For every run:
%   - writes SCENARIO.txt into its Results\run_<date> folder (controller, network, temperature, cycle)
%   - appends one line to Results\scenarios.csv (also the share of steps where the network fell back to the table)
%   - skips the run if scenarios.csv already has it with status ok (so you can stop and restart)
%   - an error in one run is logged and the next run starts
% Put this file in the repo folder and run it from there.

if nargin < 2 || isempty(nn_modes), nn_modes = {}; end
if ischar(nn_modes), nn_modes = {nn_modes}; end
if nargin < 3 || isempty(controllers), controllers = [{'rule', 'interp'}, nn_modes(:)']; end

switch priority
    case 1, temps = [-15 -10 -5]; cycles = {'DriveCycle'};
    case 2, temps = -7;           cycles = {'FTP75', 'HWFET', 'US06'};
    case 3, temps = -15;          cycles = {'FTP75', 'US06'};
    otherwise, error('priority must be 1, 2 or 3');
end

root = pwd;
res = fullfile(root, 'Results');
if ~exist(res, 'dir'), mkdir(res); end
logf = fullfile(res, 'scenarios.csv');
if ~exist(logf, 'file')
    fid = fopen(logf, 'w');
    fprintf(fid, 'priority,controller,sched_mode,T_amb_C,cycle,folder,minutes,fallback_pct,status\n');
    fclose(fid);
end

% ---- solver setup (same lines as for the single runs) ----
setenv('OMP_NUM_THREADS', '1');
cas = fullfile(root, 'casadi-3.7.1-windows64-matlab2018b');
if ~contains(getenv('PATH'), cas), setenv('PATH', [cas ';' getenv('PATH')]); end
MODEL = 'ElectricVehicleThermalManagementWithHeatPump';
load_system(MODEL);
set_param(MODEL, 'StopTime', '3600');                     % in case a test run left it shorter

jobs = {};
for c = 1:numel(cycles)
    for T = temps
        for k = 1:numel(controllers)
            jobs(end+1, :) = {controllers{k}, T, cycles{c}}; %#ok<AGROW>
        end
    end
end
fprintf('\n[scenarios] priority %d: %d runs\n', priority, size(jobs, 1));

for j = 1:size(jobs, 1)
    [ctrl, T, cyc] = jobs{j, :};
    if strcmp(ctrl, 'rule'), mode = '-'; else, mode = ctrl; end
    if already_done(logf, ctrl, T, cyc)
        fprintf('[scenarios] %d/%d  %s  %+d degC  %s: already done, skipped\n', j, size(jobs, 1), ctrl, T, cyc);
        continue
    end
    fprintf('\n[scenarios] %d/%d  %s  %+d degC  %s  (started %s)\n', j, size(jobs, 1), ctrl, T, cyc, ...
            datestr(now, 'HH:MM'));
    before = dir(fullfile(res, 'run_*'));
    t0 = tic; status = 'ok'; fb = NaN;
    try
        evalin('base', 'clear SIGNAL_U gamma_log');
        if exist(fullfile(root, 'nmpc_warm_cache_v4.mat'), 'file'), delete(fullfile(root, 'nmpc_warm_cache_v4.mat')); end
        clear get_tuneS MPCController_stepNew MPCController_step_coreLQRNew thermalLogicAndEstimation estimateParameters
        if strcmp(ctrl, 'rule')
            RunThermalComparison_EXTENDED('rule', T, cyc);
        else
            assignin('base', 'SCHED_MODE', mode);
            RunThermalComparison_EXTENDED('nmpc', T, cyc);
            if ~strcmp(mode, 'interp') && evalin('base', 'exist(''gamma_log'',''var'')')
                gl = evalin('base', 'gamma_log');
                fb = 100 * mean(gl(:, 3));
            end
        end
    catch err
        status = ['error: ' regexprep(err.message, '[\r\n,]+', ' ')];
        fprintf(2, '[scenarios] run failed: %s\n', err.message);
    end
    mins = toc(t0) / 60;
    after = dir(fullfile(res, 'run_*'));
    newf = setdiff({after.name}, {before.name});
    if isempty(newf), folder = '-'; else, folder = newf{end}; end
    if ~strcmp(folder, '-')
        fid = fopen(fullfile(res, folder, 'SCENARIO.txt'), 'w');
        fprintf(fid, 'controller: %s\nsched_mode: %s\nT_amb_C: %d\ncycle: %s\nfallback_pct: %.1f\nstatus: %s\n', ...
                ctrl, mode, T, cyc, fb, status);
        fclose(fid);
    end
    fid = fopen(logf, 'a');
    fprintf(fid, '%d,%s,%s,%d,%s,%s,%.0f,%.1f,%s\n', priority, ctrl, mode, T, cyc, folder, mins, fb, status);
    fclose(fid);
    fprintf('[scenarios] done in %.0f min, folder %s, fallback %.1f %%, %s\n', mins, folder, fb, status);
end
fprintf('\n[scenarios] priority %d finished. Overview: %s\n', priority, logf);
end


function yes = already_done(logf, ctrl, T, cyc)
yes = false;
L = regexp(fileread(logf), '\r?\n', 'split');
for i = 2:numel(L)
    p = strsplit(L{i}, ',');
    if numel(p) >= 9 && strcmp(p{2}, ctrl) && str2double(p{4}) == T && strcmp(p{5}, cyc) && strcmp(p{9}, 'ok')
        yes = true;
        return
    end
end
end
