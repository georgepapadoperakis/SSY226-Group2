function run_unseen_T_rule(temps)
%RUN_UNSEEN_T_RULE  Rule-based WLTC runs at ambient temperatures the gamma networks never saw (test data, COM).
%
%   run_unseen_T_rule                         -1 ... -14 °C except the training temperatures -5 and -10 (and the
%                                             existing -7 / -12 runs), about 5-10 min per run
%   run_unseen_T_rule([-3 -6])
%
%   Results: Results/run_<time>_WLTCHW_rule/training_data_rule_T<|T|>_WLTCHW.mat; then, in the python folder,
%   python test_horizon_unseen_T.py  and  python make_figures_horizon_unseen_T.py.
%   Progress: Results/unseen_T_status.txt
    if nargin < 1 || isempty(temps), temps = [-1 -2 -3 -4 -6 -8 -9 -11 -13 -14]; end
    repoRoot = fileparts(mfilename('fullpath'));
    cd(repoRoot);
    status = fullfile(repoRoot, 'Results', 'unseen_T_status.txt');
    note = @(msg) appendLine(status, sprintf('[%s] %s', datestr(now, 'yyyy-mm-dd HH:MM:SS'), msg));
    note(sprintf('start: %s', mat2str(temps)));
    for T = temps
        t0 = tic;
        try
            RunThermalComparison('rule', T, 'WLTCHW', false);
            note(sprintf('%d °C done (%.1f min)', T, toc(t0) / 60));
        catch err
            note(sprintf('%d °C FAILED: %s', T, err.message));
        end
    end
    note('all done');
end

function appendLine(file, line)
    fid = fopen(file, 'a'); fprintf(fid, '%s\n', line); fclose(fid);
    fprintf('%s\n', line);
end
