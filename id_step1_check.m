function R = id_step1_check(runFile, nSeconds)
%ID_STEP1_CHECK  Step 1 of the gamma identification: is the data correctly wired to the model?
%
%   id_step1_check                                       % -10 degC WLTC, first 600 s
%   id_step1_check('tuning_data_m10_NEDC.mat', 3600)     % other run, whole run
%
%   For every second of one converted run (Data/converted/, from convert_simlogs.py):
%     1. fluid properties and modes from thermalLogicAndEstimation at the MEASURED state
%        (exactly as validate_com_fig2 does),
%     2. the model's rate of change  xdot_model = F(x_meas, u_meas, p)  with ALL gammas = 1,
%     3. the measured rate of change xdot_meas from the Simscape data (central difference).
%   If everything is wired correctly, xdot_model and xdot_meas follow the same shape; their
%   ratio is roughly the gamma that the identification (step 2) will estimate.
%
%   Prints a table per state and saves a figure + data in Results/id_step1_<run>.*
%   Needs CasADi and CoolProp, like validate_com_fig2.

if nargin < 1 || isempty(runFile), runFile = 'tuning_data_m10_DriveCycle.mat'; end
if nargin < 2 || isempty(nSeconds), nSeconds = 600; end

root = pwd;
addpath(root, fullfile(root, 'Data'), fullfile(root, 'Source Files'));
casadiDir = dir(fullfile(root, 'casadi-*'));
if ~isempty(casadiDir), addpath(fullfile(root, casadiDir(1).name)); end

f = fullfile(root, 'Data', 'converted', runFile);
if ~isfile(f), error('id_step1:noFile', '%s not found (run convert_simlogs.py first).', f); end
M = load(f);
r = M.resampled;
T_amb_C = double(M.envTemp);
fprintf('Run %s: %+g degC, profile %s, %d s of data\n', runFile, T_amb_C, char(M.profile), numel(r.t_resampled));

% ---- measured states [motT invT dcdcT SOC batT p_in p_out cabIntT cabAirT] in K / Pa (COM order)
X = [r.motTmeasC(:) + 273.15, r.invTmeasC(:) + 273.15, r.dcdcTmeasC(:) + 273.15, r.batSocMeas(:), ...
     r.batTmeasC(:) + 273.15, r.compPinMpa(:) * 1e6, r.compPoutMpa(:) * 1e6, r.cabIntTInK(:), ...
     r.cabAirTmeasC(:) + 273.15]';
% ---- measured inputs [compNrpm cabAirMfIn motPumpNrpm batPumpNrpm heaterPwr radFanrpm] (COM order)
U = [r.compNrpm(:), r.cabAirMfIn(:), r.motPumpNrpm(:), r.batPumpNrpm(:), r.heaterQ(:), r.radFanrpm(:)]';
N = min(size(X, 2), nSeconds + 1);

% measured rate of change, central difference on the 1 s grid
Xd_meas = NaN(9, N);
Xd_meas(:, 2:N-1) = (X(:, 3:N) - X(:, 1:N-2)) / 2;

% ---- model
[F, ~, ~, packParams] = create_dynamics_nmpcNew();
tuneS = struct(); for i = 1:11, tuneS.(sprintf('p%d', i)) = 1; end      % all gammas = 1
clear thermalLogicAndEstimation                                         % reset its memory
inputInit = struct('envT', T_amb_C + 273.15, 'clntInvTout_K', r.clntInvTOutK(1), ...
                   'clntBatTin_K', r.clntHeaterTOut(1) + 273.15, 'compN', U(1, 1), ...
                   'pumpN', U(3, 1), 'prevMode', 0, 'heaterPwr', U(5, 1));
Xd_model = NaN(9, N); mode = NaN(1, N); est_last = []; nfail = 0;
tic;
for k = 1:N
    x = X(:, k); u = U(:, k);
    inputInit.envT = T_amb_C + 273.15;
    inputInit.clntInvTout_K = r.clntInvTOutK(k);
    inputInit.clntBatTin_K  = r.clntHeaterTOut(k) + 273.15;          % logged in degC
    inputInit.compN = u(1); inputInit.pumpN = u(3); inputInit.heaterPwr = u(5);
    heat = struct('dcdcQ', r.dcdcQmeas(k), 'motQ', r.motQmeas(k), 'invQ', r.invQmeas(k), ...
                  'speed', r.vehSpeedKmh(k), 'batImeas', r.batImeas(k), 'superHeat', 2);
    try
        [ctrl, est] = thermalLogicAndEstimation(pressure_guard(x), inputInit, heat);
        est_last = est;
    catch
        nfail = nfail + 1;                                % CoolProp failed at this point
        if isempty(est_last), continue; end
        est = est_last;
    end
    est.speed = r.vehSpeedKmh(k); est.batImeas = r.batImeas(k);
    est.motQmeas = r.motQmeas(k); est.invQmeas = r.invQmeas(k); est.dcdcQmeas = r.dcdcQmeas(k);
    est.superheatK = 2; est.fanRpm_prev = u(6);
    if isfield(ctrl, 'thermalMode'), inputInit.prevMode = ctrl.thermalMode; mode(k) = ctrl.thermalMode; end
    Xd_model(:, k) = full(F(x, u, packParams(est, ctrl, tuneS)));
    if mod(k, 300) == 0, fprintf('   t = %4d s  (%.1f s so far)\n', k - 1, toc); end
end
el = toc;
fprintf('Done: %d s of data in %.0f s (%.2f s per data second), %d CoolProp fallbacks\n', N, el, el / N, nfail);
fprintf('Estimated time for one full 3600 s run: %.0f min\n', el / N * 3601 / 60);

% ---- table: does the model follow the measurement?
names = {'motT', 'invT', 'dcdcT', 'SOC', 'batT', 'p_in', 'p_out', 'cabIntT', 'cabAirT'};
gam   = {'p5', 'p4', '(none)', '(none)', 'p3, p7', 'p11, p9', 'p10, p6', 'p1', 'p2, p8'};
fprintf('\n%-8s %-9s %8s %14s   %s\n', 'state', 'gamma', 'corr', 'ratio meas/mod', 'meaning');
ok = 2:N-1;
for i = 1:9
    a = Xd_meas(i, ok); b = Xd_model(i, ok); g = isfinite(a) & isfinite(b);
    c = corrcoef(a(g), b(g)); c = c(1, 2);
    rat = (b(g) * a(g)') / max(b(g) * b(g)', eps);      % least-squares ratio = rough gamma
    fprintf('%-8s %-9s %8.2f %14.3f   %s\n', names{i}, gam{i}, c, rat, verdict(c));
end
fprintf(['\ncorr  : similarity of the SHAPE of measured and model rate of change (1 = identical).\n', ...
         'ratio : how much the model rate must be scaled to match = rough gamma for that state.\n']);

% ---- figure
fig = figure('Visible', 'off', 'Position', [100 100 1300 800]);
t = 0:N-1;
for i = 1:9
    subplot(3, 3, i); hold on; grid on;
    plot(t, Xd_meas(i, :), 'k', 'LineWidth', 1.2, 'DisplayName', 'measured (Simscape)');
    plot(t, Xd_model(i, :), 'Color', [0 0.45 0.74], 'LineWidth', 1, 'DisplayName', 'model, \gamma = 1');
    title(sprintf('d%s/dt', names{i}), 'Interpreter', 'none'); xlabel('Time (s)');
    if i == 1, legend('Location', 'best'); end
end
[~, base] = fileparts(runFile);
outDir = fullfile(root, 'Results'); if ~exist(outDir, 'dir'), mkdir(outDir); end
exportgraphics(fig, fullfile(outDir, ['id_step1_' base '.png']), 'Resolution', 130); close(fig);
R = struct('X', X(:, 1:N), 'U', U(:, 1:N), 'Xd_meas', Xd_meas, 'Xd_model', Xd_model, 'mode', mode, ...
           'T_amb_C', T_amb_C, 'runFile', runFile, 'sec_per_step', el / N);
save(fullfile(outDir, ['id_step1_' base '.mat']), '-struct', 'R');
fprintf('Saved Results/id_step1_%s.png and .mat\n', base);
end

function s = verdict(c)
if c > 0.8, s = 'follows well';
elseif c > 0.5, s = 'follows roughly';
else, s = 'CHECK (shape differs)';
end
end

function xp = pressure_guard(x)
% same cold-start guard as the MPC / validate_com_fig2
xp = x;
xp(6) = min(max(xp(6), 0.5e5), 20e5);
xp(7) = min(max(xp(7), 0.5e5), 50e5);
if xp(7) < 1.5 * xp(6)
    xp(6) = max(xp(6), 2.0e5);
    xp(7) = max(xp(7), max(xp(6) * 1.5, 6.0e5));
end
end
