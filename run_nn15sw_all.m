function run_nn15sw_all()
%RUN_NN15SW_ALL  Closed-loop NMPC runs with the network nn15sw: self-test of the network in MATLAB, then WLTC at -6, -8, -11, -13 C.
%   1. gamma_network() self-test with COM_MODEL nn15sw (MATLAB inputs/outputs vs PyTorch, must print PASS)
%   2. NMPC runs on the Simscape plant (HFM), WLTC, nn15sw prediction model, about 40-50 min each
%   Then, in a terminal:  cd python  and  python test_nn15sw.py   (30-s RMSE and cabin tracking of these runs)
%
%   Start it with start_nn15sw_all (clean MATLAB path + log file). Safe to call again (resume): finished runs are
%   skipped; each missing run gets 2 attempts per call, a run with 3 FAILED lines in total is skipped.
%   Status: Results\nn15sw_status.txt   Errors: Results\nn15sw_error_m<T>.txt
    repoRoot = fileparts(mfilename('fullpath'));
    cd(repoRoot);
    addpath(repoRoot); addpath(fullfile(repoRoot, 'Source Files'));   % gamma_network etc. (restoredefaultpath removes them)
    status = fullfile(repoRoot, 'Results', 'nn15sw_status.txt');
    netFile = fullfile(repoRoot, 'python', 'models', 'nn15sw', 'gamma15_fixed_com.mat');
    note(status, sprintf('[%s] CALL run_nn15sw_all (MATLAB pid %d)', stamp(), feature('getpid')));

    % 1) the trained network (python\models\nn15sw\gamma15_fixed_com.mat is part of the repo; retrain: python\train_nn15sw.py)
    if ~isfile(netFile)
        note(status, sprintf('[%s] STOP: %s is missing - run python/train_nn15sw.py first', stamp(), 'python\models\nn15sw\gamma15_fixed_com.mat'));
        return
    end

    % 2) MATLAB vs PyTorch self-test of the network (17 inputs)
    assignin('base', 'COM_FIXES', true); assignin('base', 'GAMMA_MODEL_DIR', 'nn15sw');
    clear('gamma_network');
    txt = evalc('gamma_network();');
    note(status, sprintf('[%s] SELFTEST %s', stamp(), strtrim(regexprep(txt, '\s+', ' '))));
    if ~contains(txt, 'PASS')
        note(status, sprintf('[%s] STOP: self-test did not pass', stamp()));
        return
    end

    % 3) closed-loop runs
    temps = [-6 -8 -11 -13];
    for T = temps
        if is_done(repoRoot, T)
            note(status, sprintf('[%s] SKIP nn15sw %d °C: already done', stamp(), T)); continue
        end
        nFail = count_lines(status, sprintf('FAILED nn15sw %d °C', T));
        if nFail >= 3
            note(status, sprintf('[%s] SKIP nn15sw %d °C: failed %d times, giving up', stamp(), T, nFail)); continue
        end
        for attempt = 1:2
            t0 = tic;
            clean_state(repoRoot);
            note(status, sprintf('[%s] START nn15sw %d °C (attempt %d)', stamp(), T, attempt));
            try
                RunThermalComparison('nmpc', T, 'WLTCHW', false, 'nn15sw');
                if is_done(repoRoot, T)
                    note(status, sprintf('[%s] DONE nn15sw %d °C (%.0f min)', stamp(), T, toc(t0) / 60)); break
                end
                error('run_nn15sw_all:noOutput', 'RunThermalComparison returned but no training_data file was written');
            catch err
                msg = err.message;
                for c = err.cause', msg = [msg ' | ' c{1}.message]; end %#ok<AGROW>
                msg = strtrim(regexprep(regexprep(msg, '<[^>]*>', ''), '\s+', ' '));
                note(status, sprintf('[%s] FAILED nn15sw %d °C (attempt %d, %.0f min): %s', stamp(), T, attempt, ...
                     toc(t0) / 60, msg(1:min(end, 400))));
                fid = fopen(fullfile(repoRoot, 'Results', sprintf('nn15sw_error_m%d.txt', abs(T))), 'a');
                if fid > 0, fprintf(fid, '[%s] attempt %d\n%s\n\n', stamp(), attempt, getReport(err, 'extended', 'hyperlinks', 'off')); fclose(fid); end
            end
        end
    end
    clean_state(repoRoot);

    if all(arrayfun(@(T) is_done(repoRoot, T), temps))
        note(status, sprintf('[%s] ALL RUNS DONE - now run in a terminal:  cd python  and  python test_nn15sw.py', stamp()));
    else
        note(status, sprintf('[%s] END OF CALL - not all runs done (see FAILED/SKIP lines)', stamp()));
    end
end

function tf = is_done(repoRoot, T)
    d = dir(fullfile(repoRoot, 'Results', 'run_*_WLTCHW_nmpc-nn15sw'));
    tf = any(arrayfun(@(x) isfile(fullfile(x.folder, x.name, sprintf('training_data_nmpc_T%d_WLTCHW.mat', abs(T)))), d));
end

function clean_state(repoRoot)
    bdclose('all');
    for f = {fullfile(repoRoot, 'nmpc_warm_cache_v4.mat'), fullfile(repoRoot, 'nmpc_warm_cache.mat'), ...
             fullfile(pwd, 'nmpc_warm_cache_v4.mat')}
        if isfile(f{1}), delete(f{1}); end
    end
    clear('MPCController_step_coreLQRNew', 'MPCController_stepNew', 'gamma_network', 'thermalLogicAndEstimation');
    evalin('base', 'clear mpc_timing');
end

function n = count_lines(file, pat)
    n = 0;
    if ~isfile(file), return; end
    n = numel(strfind(fileread(file), pat));
end

function note(file, line)
    fid = fopen(file, 'a'); if fid > 0, fprintf(fid, '%s\n', line); fclose(fid); end
    fprintf('\n[run_nn15sw_all] %s\n', line);
end

function s = stamp()
    s = datestr(now, 'yyyy-mm-dd HH:MM:SS');
end

function v = ternary(c, a, b)
    if c, v = a; else, v = b; end
end
