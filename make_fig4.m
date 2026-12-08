function make_fig4(T_amb, runDirs, labels, profile)
%MAKE_FIG4  Paper-style Figure 4 (state trajectories) + Table 2 (energy) from closed-loop runs.
%
%   make_fig4(-7, {'Results\run_2026_11_17_09_32_31', ...      % rule-based
%                  'Results\run_2026_11_24_17_55_41', ...      % NMPC, original parameters
%                  'Results\run_2026_11_24_20_46_14'}, ...     % NMPC, network parameters
%             {'Rule-based', 'NMPC (original param.)', 'NMPC (NN param.)'})
%
%   make_fig4(-20, {...}, {...}, 'US06')   % another speed profile (file simlog_*_T20_US06.mat)
%
%   Each run folder must contain simlog_<ctrl>_T<|T|>.mat (saved by RunThermalComparison[_EXTENDED]).
%   If the folder also has comparison_results.mat, the energy per component is taken from it.
%   The first run is drawn dashed (baseline), the others solid.
%
%   Output (Results\fig4_T<|T|>_<date>\):
%     fig4_T7.png / .fig   (a) cabin air, (b) battery, (c) motor, (d) inverter, (e) p_in, (f) p_out
%     table2_T7.txt        energy per component, total, saving vs the first run,
%                          cabin-air RMSE vs 21 degC, time to reach 20 degC

if nargin < 4 || isempty(profile) || strcmp(profile, 'DriveCycle'), profile = ''; end   % '' = WLTC
if isempty(profile), sfx = ''; else, sfx = ['_' profile]; end
SETPOINT_C = 21;          % cabin comfort setpoint
BAT_LO_C   = 15;          % preferred battery lower bound (xpref_lo in the NMPC)

root = fileparts(mfilename('fullpath'));
outDir = fullfile(root, 'Results', sprintf('fig4_T%d%s_%s', abs(T_amb), sfx, datestr(now, 'yyyy_mm_dd_HH_MM')));
if ~exist(outDir, 'dir'), mkdir(outDir); end

n = numel(runDirs);
R = cell(1, n);
for i = 1:n
    d = runDirs{i};
    if ~isfolder(d), d = fullfile(root, d); end
    f = dir(fullfile(d, sprintf('simlog_*_T%d%s.mat', abs(T_amb), sfx)));
    if isempty(f), error('make_fig4:noSimlog', 'No simlog_*_T%d%s.mat in %s', abs(T_amb), sfx, d); end
    fprintf('[%d/%d] %s: %s\n', i, n, labels{i}, fullfile(d, f(1).name));
    S = load(fullfile(d, f(1).name), 'simlog');
    R{i} = extract(S.simlog);
    R{i}.E = energy_from(d, f(1).name);
end

% ---------------------------------------------------------------- Figure 4
% ORIG cols = [0.40 0.40 0.40; 0.00 0.45 0.74; 0.85 0.33 0.10; 0.47 0.67 0.19; 0.49 0.18 0.56];
cols = [0.40 0.40 0.40; 0.00 0.45 0.74; 0.85 0.33 0.10; 0.47 0.67 0.19; 0.49 0.18 0.56; ...
        0.00 0.00 0.00; 0.30 0.75 0.93];   % NEW: 6th run black, 7th light blue (was: repeated purple)
panels = {'cab', 'Cabin air temperature', 'T_{cair} (°C)';
          'bat', 'Battery temperature',   'T_b (°C)';
          'mot', 'Motor temperature',     'T_{mot} (°C)';
          'inv', 'Inverter temperature',  'T_{inv} (°C)';
          'pin', 'Low-side pressure p_{in}',  'Pressure (bar)';
          'pout','High-side pressure p_{out}','Pressure (bar)'};
fig = figure('Color', 'w', 'Position', [100 100 1100 1000]);
tl = tiledlayout(fig, 3, 2, 'TileSpacing', 'compact', 'Padding', 'compact');
for p = 1:size(panels, 1)
    ax = nexttile(tl); hold(ax, 'on'); grid(ax, 'on'); box(ax, 'on');
    for i = 1:n
        if i == 1, ls = '--'; else, ls = '-'; end
        plot(ax, R{i}.t, R{i}.(panels{p, 1}), ls, 'Color', cols(min(i, end), :), 'LineWidth', 1.6, ...
             'DisplayName', labels{i});
    end
    if strcmp(panels{p, 1}, 'cab')
        yline(ax, SETPOINT_C, 'k:', 'LineWidth', 1.2, 'HandleVisibility', 'off');
    elseif strcmp(panels{p, 1}, 'bat')
        yline(ax, BAT_LO_C, 'k--', 'LineWidth', 1.0, 'HandleVisibility', 'off');
    end
    title(ax, sprintf('(%c) %s', 'a' + p - 1, panels{p, 2}));
    xlabel(ax, 'Time (s)'); ylabel(ax, panels{p, 3}); xlim(ax, [0 max(R{1}.t)]);
    if p == 1, legend(ax, 'Location', 'southeast'); end
end
if isempty(profile), cyc = 'WLTC'; else, cyc = profile; end
title(tl, sprintf('State trajectories at %d °C, %s', T_amb, cyc));
base = fullfile(outDir, sprintf('fig4_T%d%s', abs(T_amb), sfx));
savefig(fig, [base '.fig']);
exportgraphics(fig, [base '.png'], 'Resolution', 200);

% ---------------------------------------------------------------- Table 2
names = {'Compressor', 'Heater', 'Blower', 'Pumps', 'Fan', 'TOTAL'};
L = {};
L{end+1} = sprintf('Closed-loop results at %d degC (%s). Energy in Wh.', T_amb, cyc);
w = max([28, cellfun(@numel, labels(1:n))]);                       % NEW: column fits the longest label
% ORIG L{end+1} = sprintf('%-28s %9s %9s %9s %9s %9s %10s %10s %11s %11s', 'Controller', names{:}, ...
L{end+1} = sprintf(['%-' num2str(w) 's %9s %9s %9s %9s %9s %10s %10s %11s %11s'], 'Controller', names{:}, ...
                   'saving', 'cab RMSE', 't to 20C');
E1 = R{1}.E(end);
for i = 1:n
    E = R{i}.E;
    cab = R{i}.cab; t = R{i}.t;
    rmse_all = sqrt(mean((cab - SETPOINT_C).^2, 'omitnan'));
    k20 = find(cab >= SETPOINT_C - 1, 1);
    if isempty(k20), t20 = NaN; else, t20 = t(k20); end
    % ORIG L{end+1} = sprintf('%-28s %9.0f %9.0f %9.0f %9.0f %9.0f %10.0f %9.1f%% %9.2f C %9.0f s', labels{i}, E, ...
    L{end+1} = sprintf(['%-' num2str(w) 's %9.0f %9.0f %9.0f %9.0f %9.0f %10.0f %9.1f%% %9.2f C %9.0f s'], labels{i}, E, ...
                       100 * (E1 - E(end)) / E1, rmse_all, t20); %#ok<AGROW>
end
L{end+1} = '';
L{end+1} = 'saving   = energy saved vs the first row (positive = less energy)';
L{end+1} = 'cab RMSE = cabin-air RMSE vs the 21 degC setpoint over the whole run (includes warm-up)';
L{end+1} = 't to 20C = first time the cabin air reaches 20 degC';
L{end+1} = 'Paper, Table 2: rule-based 2280/2570/3020 Wh, NMPC 1820/1900/2180 Wh at -5/-7/-10 degC';
txt = strjoin(L, newline);
fprintf('\n%s\n', txt);
fid = fopen(fullfile(outDir, sprintf('table2_T%d%s.txt', abs(T_amb), sfx)), 'w'); fprintf(fid, '%s\n', txt); fclose(fid);
fprintf('\nSaved in %s\n', outDir);
end

% =========================================================================
function r = extract(simlog)
% Same signal paths as convert_simlogs.py. Resampled to 1 Hz.
[t, cabK] = sig(simlog, 'Cabin.Cabin_Air_Volume.T_I');
tt = (0:floor(t(end)))';
r.t   = tt;
r.cab = interp1(t, cabK, tt) - 273.15;
b = zeros(numel(tt), 4);
for k = 1:4
    [tb, v] = sig(simlog, sprintf('Battery.Pack_%d.Thermal_Model.Battery_Thermal_Mass.T', k));
    b(:, k) = interp1(tb, v, tt);
end
r.bat = mean(b, 2) - 273.15;
[tm, v] = sig(simlog, 'Motor.Motor.M.T');            r.mot  = interp1(tm, v, tt) - 273.15;
[ti, v] = sig(simlog, 'Inverter.Inverter.M.T');      r.inv  = interp1(ti, v, tt) - 273.15;
[tp, v] = sig(simlog, 'Compressor.Compressor.A.p');  r.pin  = interp1(tp, v, tt) * 10;   % MPa -> bar
[tq, v] = sig(simlog, 'Compressor.Compressor.B.p');  r.pout = interp1(tq, v, tt) * 10;
end

function [t, v] = sig(node, path)
parts = strsplit(path, '.');
for k = 1:numel(parts)
    node = node.(parts{k});
end
t = node.series.time;      % time/values are methods: call first, then reshape
v = node.series.values;
t = t(:); v = v(:);
[t, iu] = unique(t);
v = v(iu);
end

function E = energy_from(d, simlogName)
% [compressor heater blower pumps fan total] in Wh from comparison_results.mat, NaN if missing
E = NaN(1, 6);
f = fullfile(d, 'comparison_results.mat');
if ~isfile(f), return; end
C = load(f);
tok = regexp(simlogName, 'simlog_(\w+?)_T(\d+)', 'tokens', 'once');
% the results struct may be saved under any variable name: use the one that has the controller field
fn = fieldnames(C);
for k = 1:numel(fn)
    if isstruct(C.(fn{k})) && isfield(C.(fn{k}), tok{1}), C = C.(fn{k}); break; end
end
try
    s = C.(tok{1}).(['T' tok{2}]);
    E = [s.E_comp_Wh, s.E_heater_Wh, s.E_blower_Wh, s.E_pump_motor_Wh + s.E_pump_bat_Wh, s.E_fan_Wh, s.E_total_Wh];
catch
end
end
