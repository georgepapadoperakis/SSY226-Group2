function run_signal_runs(temps, seeds, profile)
% run_signal_runs  Plant runs with forced input signals (no NMPC is solved).
%
%   run_signal_runs([-7 -10])            % seed 1, WLTC
%   run_signal_runs([-7 -10], 1:3)       % 3 different signal sets per temperature
%   run_signal_runs(-10, 2, 'US06')      % other speed profile
%
% One Results\run_... folder per temperature x seed. Each gets a SIGNAL_RUN.txt
% note so you can tell it apart from real NMPC runs (the simlog is still
% called simlog_nmpc_T<|T|>.mat). SIGNAL_U is always removed at the end,
% so a later real NMPC run is not affected.

if nargin < 1, temps = [-7 -10]; end
if nargin < 2, seeds = 1; end
if nargin < 3, profile = 'DriveCycle'; end

repo = fileparts(mfilename('fullpath'));
cd(repo);
cleanup = onCleanup(@() evalin('base', 'clear SIGNAL_U')); %#ok<NASGU>

summary = {};
for s = seeds
    for T = temps
        assignin('base', 'SIGNAL_U', make_signals(3600, s, false));
        clear MPCController_stepNew signal_mode_step thermalLogicAndEstimation
        fprintf('\n===== SIGNAL RUN: T = %d C, seed %d, %s =====\n', T, s, profile);
        try
            RunThermalComparison_EXTENDED('nmpc', T, profile);
        catch ME
            fprintf(2, '[signal run] FAILED at T = %d C, seed %d: %s\n', T, s, ME.message);
            for c = ME.cause', fprintf(2, '   %s\n', c{1}.message); end
            summary{end+1} = sprintf('T %4d  seed %d  FAILED: %s', T, s, ME.message); %#ok<AGROW>
            continue
        end

        % newest run folder = this run
        d = dir(fullfile(repo, 'Results', 'run_*'));
        [~, i] = max([d.datenum]);
        runDir = fullfile(d(i).folder, d(i).name);
        fid = fopen(fullfile(runDir, 'SIGNAL_RUN.txt'), 'w');
        fprintf(fid, 'Signal run (no NMPC): seed %d, T_amb %d C, profile %s\n', s, T, profile);
        fclose(fid);

        % which high-side pressures did the signals reach?
        f = dir(fullfile(runDir, 'simlog_nmpc_*.mat'));
        S = load(fullfile(runDir, f(1).name));
        p = S.simlog.Compressor.Compressor.B.p.series.values('MPa') * 10;
        msg = sprintf('T %4d  seed %d  %s  p_out min %.1f  median %.1f  max %.1f bar  | 12-22 bar: %.0f%% of time', ...
                       T, s, d(i).name, min(p), median(p), max(p), 100*mean(p > 12 & p < 22));
        fprintf('%s\n', msg);
        summary{end+1} = msg; %#ok<AGROW>
    end
end

fprintf('\n===== SIGNAL RUNS SUMMARY =====\n');
fprintf('%s\n', summary{:});
end
