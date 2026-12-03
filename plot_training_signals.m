function plot_training_signals(withRule)
%PLOT_TRAINING_SIGNALS  Inputs and resulting pressures/cabin of the signal runs used for training.
%
%   plot_training_signals          % all signal runs + the -7 degC rule-based run for comparison
%   plot_training_signals(false)   % signal runs only
%
%   Reads Data/converted/tuning_data_*SIG*.mat (what the plant really got, after the safety
%   limits) and, for comparison, tuning_data_m7_DriveCycle.mat (rule-based controller).
%   Figure 1: time series of the inputs and of p_out, p_in and cabin air.
%   Figure 2: how much time each run spends at which high-side pressure p_out.
%   Saved in Results/training_signals_<date>/.

if nargin < 1, withRule = true; end
root = pwd;
inDir = fullfile(root, 'Data', 'converted');
d = dir(fullfile(inDir, 'tuning_data_*SIG*.mat'));
if isempty(d), error('No signal runs in %s (run convert_simlogs.py first).', inDir); end
files = {d.name};
if withRule && isfile(fullfile(inDir, 'tuning_data_m7_DriveCycle.mat'))
    files{end+1} = 'tuning_data_m7_DriveCycle.mat';
end
outDir = fullfile(root, 'Results', ['training_signals_' datestr(now, 'yyyy_mm_dd_HH_MM')]);
if ~exist(outDir, 'dir'), mkdir(outDir); end

% panels: field, scale, label
P = {'compNrpm',     1,   'Compressor (rpm)';
     'cabAirMfIn',   1,   'Blower (kg/s)';
     'motPumpNrpm',  1,   'Pumps (rpm)';
     'heaterQ',      1,   'Heater (W)';
     'compPoutMpa',  10,  'p_{out} (bar)';
     'compPinMpa',   10,  'p_{in} (bar)';
     'cabAirTmeasC', 1,   'Cabin air (\circC)';
     'radFanrpm',    1,   'Radiator fan (rpm)'};
nSig = sum(contains(files, 'SIG'));
C = parula(max(nSig, 2) + 1);

f1 = figure('Color', 'w', 'Position', [60 60 1500 950]);
f2 = figure('Color', 'w', 'Position', [100 100 900 500]);
edges = 0:2:44;
leg = {};
iSig = 0;
for i = 1:numel(files)
    M = load(fullfile(inDir, files{i}));
    r = M.resampled;
    t = r.t_resampled(:);
    isRule = ~contains(files{i}, 'SIG');
    name = strrep(erase(files{i}, {'tuning_data_', '.mat'}), '_DriveCycle', '');
    name = strrep(strrep(name, 'm', '-'), '_', ' ');
    if isRule
        col = [0 0 0]; ls = '--'; lw = 1.6; name = [name ' rule-based'];
    else
        iSig = iSig + 1; col = C(iSig, :); ls = '-'; lw = 0.9;
    end
    leg{end+1} = sprintf('%s (%+g \\circC)', name, double(M.envTemp)); %#ok<AGROW>
    figure(f1);
    for k = 1:size(P, 1)
        subplot(4, 2, k); hold on;
        plot(t, r.(P{k, 1})(:) * P{k, 2}, ls, 'Color', col, 'LineWidth', lw);
    end
    figure(f2); hold on;
    pout = r.compPoutMpa(:) * 10;
    h = histcounts(pout(t > 60), edges, 'Normalization', 'probability');
    stairs(edges, [h h(end)] * 100, ls, 'Color', col, 'LineWidth', lw + 0.4);
end

figure(f1);
for k = 1:size(P, 1)
    subplot(4, 2, k); grid on; xlim([0 3600]); ylabel(P{k, 3});
    if k >= 7, xlabel('Time (s)'); end
    if k == 5, yline(12, ':'); yline(22, ':'); end          % NMPC region
end
subplot(4, 2, 1); legend(leg, 'Location', 'eastoutside', 'FontSize', 8);
sgtitle('Training data: signal runs (forced NMPC-like inputs) vs. rule-based');
exportgraphics(f1, fullfile(outDir, 'signals_time.png'), 'Resolution', 200);
savefig(f1, fullfile(outDir, 'signals_time.fig'));

figure(f2);
xline(12, ':'); xline(22, ':');
text(17, 0, 'NMPC region', 'HorizontalAlignment', 'center', 'VerticalAlignment', 'bottom');
grid on; xlabel('p_{out} (bar)'); ylabel('share of time (%)');
legend(leg, 'Location', 'northwest', 'FontSize', 8);
title('Where the runs spend their time: high-side pressure');
exportgraphics(f2, fullfile(outDir, 'pout_histogram.png'), 'Resolution', 200);
savefig(f2, fullfile(outDir, 'pout_histogram.fig'));
fprintf('Saved in %s\n', outDir);
end
