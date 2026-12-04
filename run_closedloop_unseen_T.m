function run_closedloop_unseen_T(temps, model)
%RUN_CLOSEDLOOP_UNSEEN_T  Closed-loop NMPC runs on WLTC at ambient temperatures the gamma network never saw,
%for the closed-loop prediction-error test (python/make_figures_closedloop_horizon.py).
%
%   run_closedloop_unseen_T                    network v3 at -1, -3, -8, -11 °C (unseen), ~40 min each, ~2.7 h
%   run_closedloop_unseen_T([-7 -3 -12 -1 -9 -14 -4 -6 -11 -2 -8 -13])   all 12 unseen temperatures, ~8 h
%   run_closedloop_unseen_T([-3 -7 -12])       selected temperatures
%   run_closedloop_unseen_T([], 'nn15v2')      another model
%
%   Every run starts clean (warm-start file deleted, NMPC and gamma network cleared), as in reproduce_nn15v2.
%   Results: Results/run_<time>_WLTCHW_nmpc-<model>/training_data_nmpc_T<|T|>_WLTCHW.mat
%   Progress: Results/closedloop_unseen_T_status.txt   (Ctrl+C stops after the current run is interrupted)
    if nargin < 1 || isempty(temps), temps = [-1 -3 -8 -11]; end
    if nargin < 2 || isempty(model), model = 'nn15v3'; end
    repoRoot = fileparts(mfilename('fullpath'));
    cd(repoRoot);
    status = fullfile(repoRoot, 'Results', 'closedloop_unseen_T_status.txt');
    cache  = fullfile(repoRoot, 'nmpc_warm_cache_v4.mat');
    note(status, sprintf('[%s] start: %s, %s', datestr(now, 'yyyy-mm-dd HH:MM:SS'), model, mat2str(temps)));
    for T = temps
        t0 = tic;
        if isfile(cache), delete(cache); end
        clear('MPCController_step_coreLQRNew', 'gamma_network');
        try
            RunThermalComparison('nmpc', T, 'WLTCHW', false, model);
            note(status, sprintf('[%s] %d °C done (%.0f min)', datestr(now, 'yyyy-mm-dd HH:MM:SS'), T, toc(t0) / 60));
        catch err
            note(status, sprintf('[%s] %d °C FAILED: %s', datestr(now, 'yyyy-mm-dd HH:MM:SS'), T, err.message));
        end
    end
    if isfile(cache), delete(cache); end
    note(status, sprintf('[%s] all done', datestr(now, 'yyyy-mm-dd HH:MM:SS')));
end

function note(file, line)
    fid = fopen(file, 'a'); if fid > 0, fprintf(fid, '%s\n', line); fclose(fid); end
    fprintf('\n[run_closedloop_unseen_T] %s\n', line);
end
