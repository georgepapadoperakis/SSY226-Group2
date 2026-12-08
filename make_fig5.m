function make_fig5(T_amb, runDirs, labels, profile)
%MAKE_FIG5  Paper-style Fig. 5: compressor speed (a) and blower mass flow (b) of several runs.
%
%   make_fig5(-7, {'Results\run_2026_11_17_09_32_31', 'Results\run_<orig>', 'Results\run_<nn>'}, ...
%             {'Rule-based', 'NMPC (original param.)', 'NMPC (NN param.)'})
%   make_fig5(-10, {...}, {...}, 'US06')     % other speed profile (simlog_*_T10_US06.mat)
%
%   Reads each run's simlog_*_T<|T|>[_profile].mat (rule or nmpc, also signal runs) and plots
%   Compressor.Compressor.omega and Blower.Blower.mdot_A, styled like Fig. 5 of the paper
%   (same axis ranges, first run dashed). Saves Results\fig5_T<|T|>[_profile]_<date>\.

if nargin < 1 || isempty(T_amb), T_amb = -7; end
if nargin < 2 || isempty(runDirs)
    % NEW: no runs given (e.g. the editor's Run button): the -7 degC rule-based run of 17 Nov and
    % the two NMPC runs of 30 Nov (the earlier one = network, the later one = original parameters)
    d = dir(fullfile('Results', 'run_2026_11_30_*')); d = d([d.isdir]); [~, o] = sort([d.datenum]); d = d(o);
    if numel(d) < 2, error('Give the run folders: make_fig5(-7, {...}, {...})'); end
    runDirs = {fullfile('Results', 'run_2026_11_17_09_32_31'), fullfile('Results', d(end).name), ...
               fullfile('Results', d(1).name)};
    labels = {'Rule-based', 'NMPC (original param.)', 'NMPC (NN param.)'};
end
if nargin < 4 || isempty(profile) || strcmpi(profile, 'DriveCycle'), sfx = ''; else, sfx = ['_' profile]; end
if ~exist('labels', 'var') || isempty(labels), labels = runDirs; end
cols = [0.61 0.11 0.19;    % first run (rule-based in the paper): dark red, dashed
        0.00 0.45 0.74;    % blue
        0.85 0.33 0.10;    % orange
        0.47 0.67 0.19;    % green
        0.49 0.18 0.56;    % purple
        0.00 0.00 0.00;    % NEW: 6th run black (was: dark red again, same as rule-based)
        0.30 0.75 0.93];   % NEW: 7th run light blue

fig = figure('Color', 'w', 'Position', [100 100 1150 430]);
ax1 = subplot(1, 2, 1); hold(ax1, 'on');
ax2 = subplot(1, 2, 2); hold(ax2, 'on');
fprintf('\nInputs at %d degC%s (mean / median over the run):\n', T_amb, strrep(sfx, '_', ' '));
fprintf('%-28s %18s %22s\n', 'Run', 'compressor (rpm)', 'blower (kg/s)');
h1 = gobjects(0); h2 = gobjects(0);
for i = 1:numel(runDirs)
    f = dir(fullfile(runDirs{i}, sprintf('simlog_*_T%d%s.mat', abs(T_amb), sfx)));
    if isempty(f), error('No simlog_*_T%d%s.mat in %s', abs(T_amb), sfx, runDirs{i}); end
    S = load(fullfile(f(1).folder, f(1).name));
    [tc, wc] = sig(S.simlog, 'Compressor.Compressor.omega');
    [tb, mb] = sig(S.simlog, 'Blower.Blower.mdot_A');
    if i == 1, ls = '--'; else, ls = '-'; end
    c = cols(1 + mod(i - 1, size(cols, 1)), :);
    h1(end+1) = plot(ax1, tc, wc, ls, 'Color', c, 'LineWidth', 2); %#ok<AGROW>
    h2(end+1) = plot(ax2, tb, mb, ls, 'Color', c, 'LineWidth', 2); %#ok<AGROW>
    fprintf('%-28s %8.0f / %7.0f %10.3f / %9.3f\n', labels{i}, mean(wc), median(wc), mean(mb), median(mb));
end
style(ax1, '\omega_{comp} (rpm)', [0 6000], 0:2000:6000, '(a) Compressor speed.');
style(ax2, 'm_{bl} (kg/s)', [0 0.3], 0:0.1:0.3, '(b) Blower mass flow rate.');
legend(ax1, h1, labels, 'Location', 'northeast', 'FontSize', 11);
legend(ax2, h2, labels, 'Location', 'southeast', 'FontSize', 11);

outDir = fullfile('Results', sprintf('fig5_T%d%s_%s', abs(T_amb), sfx, datestr(now, 'yyyy_mm_dd_HH_MM')));
if ~exist(outDir, 'dir'), mkdir(outDir); end
exportgraphics(fig, fullfile(outDir, sprintf('fig5_T%d%s.png', abs(T_amb), sfx)), 'Resolution', 300);
savefig(fig, fullfile(outDir, sprintf('fig5_T%d%s.fig', abs(T_amb), sfx)));
fprintf('Saved in %s\n', outDir);
end

function [t, v] = sig(simlog, path)
n = simlog;
for p = strsplit(path, '.'), n = n.(p{1}); end
t = n.series.time;      % time/values are methods: call first, then reshape
v = n.series.values;
t = t(:); v = v(:);
end

function style(ax, yl, ylims, yt, ttl)
set(ax, 'FontName', 'Times', 'FontSize', 13, 'TickDir', 'out', 'Box', 'off');
xlim(ax, [0 3600]); xticks(ax, 0:1000:3000); ylim(ax, ylims); yticks(ax, yt);
ax.XAxis.Exponent = 0; ax.YAxis.Exponent = 0;
xlabel(ax, 'Time (s)'); ylabel(ax, yl);
title(ax, ttl, 'FontWeight', 'normal', 'FontSize', 13);
end
