function R = validate_com_signal(modes, runs)
%VALIDATE_COM_SIGNAL  Open-loop check of the COM on any converted run (e.g. the held-out signal run).
%
%   validate_com_signal                                              % defaults below
%   validate_com_signal({'interp','george_4inputs','george'}, {'tuning_data_m7_SIG3_DriveCycle'})
%
%   Same idea as validate_com_fig2: the physics COM (create_dynamics_nmpcNew) is simulated
%   OPEN LOOP for the whole run, driven by the inputs and disturbances that were applied to
%   Simscape, and its states are compared with Simscape. Only the source of p1..p11 differs:
%     'interp'  -> prepParaVec (original interpolation)
%     <name>    -> network nn_<name>.mat via get_tuneS (from_interp parameters stay original)
%   Difference to validate_com_fig2: the reference comes from Data/converted/<run>.mat
%   (made by convert_simlogs.py), so it also works for the SIGNAL runs, which have no
%   simlog_rule_*_export.mat.
%
%   Output: Results/com_signal_<date>/  table (RMSE/MAE per state), figure per run, .mat

root = pwd;
addpath(root, fullfile(root, 'Data'), fullfile(root, 'Source Files'));
if nargin < 1 || isempty(modes), modes = {'interp', 'george_4inputs', 'george'}; end
if nargin < 2 || isempty(runs), runs = {'tuning_data_m7_SIG3_DriveCycle'}; end
if ischar(modes) || isstring(modes), modes = cellstr(modes); end
if ischar(runs) || isstring(runs), runs = cellstr(runs); end

if ~evalin('base', 'exist(''Stuned'',''var'')'), init_nmpc(); end
Stuned = evalin('base', 'Stuned');
TV = Stuned.tunedVariables;
[F, ~, ~, packParams] = create_dynamics_nmpcNew();

outDir = fullfile(root, 'Results', ['com_signal_' datestr(now, 'yyyy_mm_dd_HH_MM')]);
if ~exist(outDir, 'dir'), mkdir(outDir); end
stateNames = {'T_mot', 'T_inv', 'T_dcdc', 'T_b', 'T_cair', 'p_in', 'p_out'};
stateIdx   = [1, 2, 3, 5, 9, 6, 7];
R = struct(); rows = {};

for r_ = 1:numel(runs)
    run = erase(runs{r_}, '.mat');
    D = load_converted(fullfile(root, 'Data', 'converted', [run '.mat']));
    fld_r = matlab.lang.makeValidName(run);
    fprintf('\n=== %s (%+g degC): %d s of reference data ===\n', run, D.Tamb_C(1), numel(D.t));
    for m = 1:numel(modes)
        mode = modes{m};
        fld = matlab.lang.makeValidName(mode);
        fprintf('[%s] simulating COM open loop ...\n', mode);
        try
            tic; [X, ood, nfail] = simulate_com(F, packParams, D, mode, TV); el = toc;
        catch ME
            fprintf(2, '[%s] FAILED: %s\n', mode, ME.message);
            X = NaN(9, numel(D.t)); ood = NaN(1, numel(D.t)); nfail = NaN; el = NaN;
        end
        err = X - D.xref;
        met = zeros(numel(stateIdx), 2);
        for s = 1:numel(stateIdx)
            e = err(stateIdx(s), :);
            if s >= 6, e = e / 1e5; end                         % pressures in bar
            ok = isfinite(e);
            met(s, :) = [sqrt(mean(e(ok).^2)), mean(abs(e(ok)))];
            rows(end+1, :) = {run, mode, stateNames{s}, met(s, 1), met(s, 2)}; %#ok<AGROW>
        end
        R.(fld_r).(fld).X = X; R.(fld_r).(fld).ood = ood; R.(fld_r).(fld).rmse_mae = met;
        fprintf('[%s] done in %.0f s (%d CoolProp fallbacks, OOD fallback on %.1f%% of steps)\n', ...
                mode, el, nfail, 100 * mean(ood));
    end
    R.(fld_r).ref = D;
    make_figure(R.(fld_r), D, modes, run, outDir);
    Tab = cell2table(rows, 'VariableNames', {'Run', 'Scheduler', 'State', 'RMSE', 'MAE'});
    writetable(Tab, fullfile(outDir, 'rmse_mae.csv'));
    save(fullfile(outDir, 'com_signal.mat'), 'R', 'Tab', 'modes', 'runs', '-v7.3');
end

% compact table: RMSE per state (rows) and scheduler (columns)
fprintf('\nRMSE of the COM vs. Simscape (temperatures K, pressures bar):\n');
for r_ = 1:numel(runs)
    run = erase(runs{r_}, '.mat');
    fprintf('\n%s\n%-8s', run, 'state');
    fprintf('%16s', modes{:}); fprintf('\n');
    for s = 1:numel(stateNames)
        fprintf('%-8s', stateNames{s});
        for m = 1:numel(modes)
            k = strcmp(Tab.Run, run) & strcmp(Tab.Scheduler, modes{m}) & strcmp(Tab.State, stateNames{s});
            fprintf('%16.3f', Tab.RMSE(k));
        end
        fprintf('\n');
    end
end
evalin('base', 'SCHED_MODE = ''interp'';');
fprintf('\nSaved figure, table and data in %s\n', outDir);
end

% =========================================================================
function D = load_converted(f)
% Reference run from Data/converted/<run>.mat (convert_simlogs.py), same signals as id_step2_precompute.
M = load(f);
r = M.resampled;
D.t = r.t_resampled(:)';
% states [motT invT dcdcT SOC batT p_in p_out cabIntT cabAirT] in K / Pa (COM order)
D.xref = [r.motTmeasC(:) + 273.15, r.invTmeasC(:) + 273.15, r.dcdcTmeasC(:) + 273.15, r.batSocMeas(:), ...
          r.batTmeasC(:) + 273.15, r.compPinMpa(:) * 1e6, r.compPoutMpa(:) * 1e6, r.cabIntTInK(:), ...
          r.cabAirTmeasC(:) + 273.15]';
% inputs [compNrpm cabAirMfIn motPumpNrpm batPumpNrpm heaterPwr radFanrpm] (COM order)
D.u = [r.compNrpm(:), r.cabAirMfIn(:), r.motPumpNrpm(:), r.batPumpNrpm(:), r.heaterQ(:), r.radFanrpm(:)]';
D.motQ = r.motQmeas(:)'; D.invQ = r.invQmeas(:)'; D.dcdcQ = r.dcdcQmeas(:)';
D.batI = r.batImeas(:)';
if isfield(r, 'ambTC'), D.Tamb_C = r.ambTC(:)'; else, D.Tamb_C = double(M.envTemp) * ones(size(D.t)); end
D.clntBatTin_K  = r.clntHeaterTOut(:)' + 273.15;           % logged in degC (as in id_step2_precompute)
D.clntInvTout_K = r.clntInvTOutK(:)';
D.speed = r.vehSpeedKmh(:)';
end

% =========================================================================
function [X, ood, nfail] = simulate_com(F, packParams, D, mode, TV)
% Same as in validate_com_fig2.
clear get_tuneS thermalLogicAndEstimation
assignin('base', 'SCHED_MODE', mode);
evalin('base', 'clear gamma_log');
N = numel(D.t); dt = 1;
X = NaN(9, N); x = D.xref(:, 1); X(:, 1) = x;
inputInit = struct('envT', D.Tamb_C(1) + 273.15, 'clntInvTout_K', D.clntInvTout_K(1), ...
                   'clntBatTin_K', D.clntBatTin_K(1), 'compN', D.u(1, 1), 'pumpN', D.u(3, 1), ...
                   'prevMode', 0, 'heaterPwr', D.u(5, 1));
est_last = []; nfail = 0;
for k = 1:N - 1
    u = D.u(:, k);
    xpk = pressure_guard(x);
    inputInit.envT = D.Tamb_C(k) + 273.15;
    inputInit.clntInvTout_K = D.clntInvTout_K(k);
    inputInit.clntBatTin_K  = D.clntBatTin_K(k);
    inputInit.compN = u(1); inputInit.pumpN = u(3); inputInit.heaterPwr = u(5);
    heat = struct('dcdcQ', D.dcdcQ(k), 'motQ', D.motQ(k), 'invQ', D.invQ(k), 'speed', D.speed(k), ...
                  'batImeas', D.batI(k), 'superHeat', 2);
    tuneS = get_tuneS(xpk, D.Tamb_C(k), D.batI(k), D.speed(k), TV);
    try
        [ctrl, est] = thermalLogicAndEstimation(xpk, inputInit, heat);
        est_last = est;
    catch
        nfail = nfail + 1;
        if isempty(est_last), error('validate:est', 'Property estimation failed at the first step.'); end
        est = est_last;
    end
    est.speed = D.speed(k); est.batImeas = D.batI(k);
    est.motQmeas = D.motQ(k); est.invQmeas = D.invQ(k); est.dcdcQmeas = D.dcdcQ(k);
    est.superheatK = 2; est.fanRpm_prev = u(6);
    if isfield(ctrl, 'thermalMode'), inputInit.prevMode = ctrl.thermalMode; end
    p = packParams(est, ctrl, tuneS);
    f = @(xx) full(F(xx, u, p));
    k1 = f(x); k2 = f(x + dt/2*k1); k3 = f(x + dt/2*k2); k4 = f(x + dt*k3);
    xn = x + dt/6 * (k1 + 2*k2 + 2*k3 + k4);                % RK4, one step per second (as in the MPC)
    if ~all(isfinite(xn))
        warning('validate:diverged', '[%s] COM diverged at t = %d s', mode, k); break;
    end
    x = xn; X(:, k + 1) = x;
    if mod(k, 600) == 0, fprintf('   t = %4d s\n', k); end
end
ood = zeros(1, N);
if evalin('base', 'exist(''gamma_log'',''var'')')
    gl = evalin('base', 'gamma_log'); ood(1:size(gl, 1)) = gl(:, 3)';
end
end

function xp = pressure_guard(x)
xp = x;
xp(6) = min(max(xp(6), 0.5e5), 20e5);
xp(7) = min(max(xp(7), 0.5e5), 50e5);
if xp(7) < 1.5 * xp(6)
    xp(6) = max(xp(6), 2.0e5);
    xp(7) = max(xp(7), max(xp(6) * 1.5, 6.0e5));
end
end

% =========================================================================
function make_figure(Rr, D, modes, run, outDir)
cols = [0 0.447 0.741; 0.85 0.325 0.098; 0.466 0.674 0.188; 0.494 0.184 0.556; 0.929 0.694 0.125];
spec = {9, 'Cabin air T (\circC)', -273.15, 1; 5, 'Battery T (\circC)', -273.15, 1; ...
        1, 'Motor T (\circC)', -273.15, 1;      2, 'Inverter T (\circC)', -273.15, 1; ...
        6, 'p_{in} (bar)', 0, 1e-5;             7, 'p_{out} (bar)', 0, 1e-5};
fig = figure('Visible', 'off', 'Position', [100 100 1100 900], 'Color', 'w');
for s = 1:6
    ax = subplot(3, 2, s); hold(ax, 'on'); grid(ax, 'on');
    i = spec{s, 1}; off = spec{s, 3}; sc = spec{s, 4};
    plot(D.t, (D.xref(i, :) + off) * sc, 'k--', 'LineWidth', 1.4, 'DisplayName', 'Simscape');
    for m = 1:numel(modes)
        X = Rr.(matlab.lang.makeValidName(modes{m})).X;
        plot(D.t, (X(i, :) + off) * sc, '-', 'Color', cols(1 + mod(m - 1, 5), :), 'LineWidth', 1.3, ...
             'DisplayName', modes{m});
    end
    xlim([0 D.t(end)]); xlabel('Time (s)'); ylabel(spec{s, 2});
    if s == 1, legend('Location', 'southeast', 'Interpreter', 'none'); end
end
sgtitle(sprintf('COM open loop vs. Simscape: %s', strrep(run, '_', '\_')));
exportgraphics(fig, fullfile(outDir, [run '.png']), 'Resolution', 200);
savefig(fig, fullfile(outDir, [run '.fig']));
close(fig);
end
