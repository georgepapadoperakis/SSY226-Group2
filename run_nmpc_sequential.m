function run_nmpc_sequential(T_amb, models)
%RUN_NMPC_SEQUENTIAL  The three closed-loop NMPC runs one after another in this MATLAB (no rule-based run).
%
%   run_nmpc_sequential                 WLTCHW (original cycle) at -10 °C: table, nn11, nn15v1, nn15v2 (~2.5 h)
%   run_nmpc_sequential(-7)
%   run_nmpc_sequential(-10, {'nn15v2'})
%
%   Same settings as the report runs (RunAllComModels), minus the rule-based run. Results:
%   Results/run_<time>_WLTCHW_nmpc-<model>/. Progress also in Results/nmpc_sequential_status.txt.
    if nargin < 1 || isempty(T_amb),  T_amb  = -10; end
    if nargin < 2 || isempty(models), models = {'table', 'nn11', 'nn15v1', 'nn15v2'}; end
    repoRoot = fileparts(mfilename('fullpath'));
    cd(repoRoot);
    status = fullfile(repoRoot, 'Results', 'nmpc_sequential_status.txt');
    t0 = tic;
    for i = 1:numel(models)
        note(status, sprintf('%s: running %d/%d %s at %d °C (%.0f min so far)', datestr(now), i, numel(models), ...
             models{i}, T_amb, toc(t0) / 60));
        try
            RunThermalComparison('nmpc', T_amb, 'WLTCHW', false, models{i});
            note(status, sprintf('%s: DONE %s (%.0f min so far)', datestr(now), models{i}, toc(t0) / 60));
        catch ME
            note(status, sprintf('%s: FAILED %s: %s', datestr(now), models{i}, ME.message));
        end
    end
    note(status, sprintf('%s: ALL FINISHED in %.0f min', datestr(now), toc(t0) / 60));
end

function note(file, msg)
    fprintf('\n[run_nmpc_sequential] %s\n', msg);
    fid = fopen(file, 'a');
    if fid > 0, fprintf(fid, '%s\n', msg); fclose(fid); end
end
