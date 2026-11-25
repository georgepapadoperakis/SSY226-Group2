function id_step2_precompute(Trange, onlyFiles)
%ID_STEP2_PRECOMPUTE  Step 2 of the gamma identification: the slow part, once for all runs.
%
%   id_step2_precompute                  % all converted runs with -30 <= T_amb <= 0 degC (81 runs)
%   id_step2_precompute([-30 0], {'tuning_data_m10_NEDC.mat'})   % only selected files
%
%   For every second of every run it computes the fluid properties and modes at the MEASURED
%   state (thermalLogicAndEstimation, CoolProp: the slow part, ~7 min per run) and evaluates the
%   real model F(x,u,p) for a few parameter settings. Because of how p1..p11 enter the model,
%   these few evaluations are enough to reconstruct the model's rate of change for ANY gamma
%   later, without MATLAB:
%       P0          all p = 1
%       p8 = 0      separates the two terms of the cabin-air balance   (p2*(A + p8*B))
%       p6 = 0      separates the two terms of the p_out balance       (p10*(C + p6*D))
%       p9 = 0      separates the two terms of the p_in balance        (p11*(p9*E + G))
%       p7 grid     battery heat-transfer factor (nonlinear), also acts on the coolant loop
%   The gamma fit itself (option A: gamma only; option B: gamma + correction terms) is then done
%   afterwards in minutes.
%
%   Output: Results/id_pre/<run>.mat, one per run. Already finished runs are SKIPPED, so the
%   script can be stopped (Ctrl+C) and started again at any time; it continues where it was.
%   Overview: Results/id_pre/progress.csv

if nargin < 1 || isempty(Trange), Trange = [-30 0]; end
if nargin < 2, onlyFiles = {}; end

root = pwd;
addpath(root, fullfile(root, 'Data'), fullfile(root, 'Source Files'));
cd_ = dir(fullfile(root, 'casadi-*')); if ~isempty(cd_), addpath(fullfile(root, cd_(1).name)); end
inDir = fullfile(root, 'Data', 'converted');
outDir = fullfile(root, 'Results', 'id_pre'); if ~exist(outDir, 'dir'), mkdir(outDir); end

% ---- parameter settings to evaluate (columns = p1..p11)
P7grid = [0.1 0.25 0.5 2 4 10];
Plist = ones(11, 1); Pname = {'P0'};
v = ones(11, 1); v(8) = 0; Plist(:, end+1) = v; Pname{end+1} = 'p8=0';
v = ones(11, 1); v(6) = 0; Plist(:, end+1) = v; Pname{end+1} = 'p6=0';
v = ones(11, 1); v(9) = 0; Plist(:, end+1) = v; Pname{end+1} = 'p9=0';
for g = P7grid, v = ones(11, 1); v(7) = g; Plist(:, end+1) = v; Pname{end+1} = sprintf('p7=%g', g); end %#ok<AGROW>
nP = size(Plist, 2);

% ---- runs
d = dir(fullfile(inDir, 'tuning_data_*.mat'));
files = {d.name};
if ~isempty(onlyFiles), files = intersect(files, cellstr(onlyFiles), 'stable'); end
keep = false(size(files)); Tamb = NaN(size(files));
for i = 1:numel(files)
    m = load(fullfile(inDir, files{i}), 'envTemp');
    Tamb(i) = double(m.envTemp);
    keep(i) = Tamb(i) >= Trange(1) && Tamb(i) <= Trange(2);
end
files = files(keep); Tamb = Tamb(keep);
fprintf('%d runs with %g <= T_amb <= %g degC. Output: %s\n', numel(files), Trange(1), Trange(2), outDir);

[F, ~, ~, packParams] = create_dynamics_nmpcNew();
tune = cell(1, nP);
for j = 1:nP
    s = struct(); for i = 1:11, s.(sprintf('p%d', i)) = Plist(i, j); end
    tune{j} = s;
end

logf = fullfile(outDir, 'progress.csv');
if ~isfile(logf)
    fid = fopen(logf, 'w'); fprintf(fid, 'run,T_amb_C,result,minutes,coolprop_fallbacks,message\n'); fclose(fid);
end
tAll = tic; nDone = 0;
for r_ = 1:numel(files)
    [~, base] = fileparts(files{r_});
    outF = fullfile(outDir, [base '.mat']);
    if isfile(outF)
        fprintf('[%d/%d] %s: already done, skipped\n', r_, numel(files), base); continue
    end
    fprintf('[%d/%d] %s (%+g degC) ...\n', r_, numel(files), base, Tamb(r_));
    t0 = tic;
    try
        [R, nfail] = one_run(fullfile(inDir, files{r_}), F, packParams, tune);
        R.Plist = Plist; R.Pname = Pname; R.P7grid = P7grid;
        save(outF, '-struct', 'R');
        mins = toc(t0) / 60; nDone = nDone + 1;
        fid = fopen(logf, 'a'); fprintf(fid, '%s,%g,ok,%.1f,%d,\n', base, Tamb(r_), mins, nfail); fclose(fid);
        left = numel(files) - r_;
        fprintf('    done in %.1f min. Remaining runs: %d, estimated %.1f h\n', mins, left, ...
                toc(tAll) / 3600 / nDone * left);
    catch ME
        fid = fopen(logf, 'a'); fprintf(fid, '%s,%g,FAILED,%.1f,,"%s"\n', base, Tamb(r_), toc(t0) / 60, ...
                                        strrep(ME.message, '"', '''')); fclose(fid);
        fprintf(2, '    FAILED: %s\n', ME.message);
    end
end
fprintf('\nAll done. Overview: %s\n', logf);
end

% =========================================================================
function [R, nfail] = one_run(f, F, packParams, tune)
M = load(f);
r = M.resampled;
T_amb_C = double(M.envTemp);
X = [r.motTmeasC(:) + 273.15, r.invTmeasC(:) + 273.15, r.dcdcTmeasC(:) + 273.15, r.batSocMeas(:), ...
     r.batTmeasC(:) + 273.15, r.compPinMpa(:) * 1e6, r.compPoutMpa(:) * 1e6, r.cabIntTInK(:), ...
     r.cabAirTmeasC(:) + 273.15]';
U = [r.compNrpm(:), r.cabAirMfIn(:), r.motPumpNrpm(:), r.batPumpNrpm(:), r.heaterQ(:), r.radFanrpm(:)]';
N = size(X, 2);
nP = numel(tune);
XD = NaN(9, N, nP, 'single');                     % model rate of change per parameter setting
mode = NaN(1, N); par = NaN(1, N);
clear thermalLogicAndEstimation
inputInit = struct('envT', T_amb_C + 273.15, 'clntInvTout_K', r.clntInvTOutK(1), ...
                   'clntBatTin_K', r.clntHeaterTOut(1) + 273.15, 'compN', U(1, 1), ...
                   'pumpN', U(3, 1), 'prevMode', 0, 'heaterPwr', U(5, 1));
est_last = []; nfail = 0;
for k = 1:N
    x = X(:, k); u = U(:, k);
    inputInit.clntInvTout_K = r.clntInvTOutK(k);
    inputInit.clntBatTin_K  = r.clntHeaterTOut(k) + 273.15;        % logged in degC
    inputInit.compN = u(1); inputInit.pumpN = u(3); inputInit.heaterPwr = u(5);
    heat = struct('dcdcQ', r.dcdcQmeas(k), 'motQ', r.motQmeas(k), 'invQ', r.invQmeas(k), ...
                  'speed', r.vehSpeedKmh(k), 'batImeas', r.batImeas(k), 'superHeat', 2);
    try
        [ctrl, est] = thermalLogicAndEstimation(pressure_guard(x), inputInit, heat);
        est_last = est;
    catch
        nfail = nfail + 1;
        if isempty(est_last), continue; end
        est = est_last;
    end
    est.speed = r.vehSpeedKmh(k); est.batImeas = r.batImeas(k);
    est.motQmeas = r.motQmeas(k); est.invQmeas = r.invQmeas(k); est.dcdcQmeas = r.dcdcQmeas(k);
    est.superheatK = 2; est.fanRpm_prev = u(6);
    if isfield(ctrl, 'thermalMode'), inputInit.prevMode = ctrl.thermalMode; mode(k) = ctrl.thermalMode; end
    if isfield(ctrl, 'cmdParallelSerial'), par(k) = ctrl.cmdParallelSerial; end
    for j = 1:nP
        XD(:, k, j) = full(F(x, u, packParams(est, ctrl, tune{j})));
    end
    if mod(k, 900) == 0, fprintf('    t = %4d s\n', k - 1); end
end
Xd_meas = NaN(9, N);
Xd_meas(:, 2:N-1) = (X(:, 3:N) - X(:, 1:N-2)) / 2;  % measured rate of change, central difference
R = struct('X', X, 'U', U, 'Xd_meas', Xd_meas, 'XD', XD, 'mode', mode, 'parallelSerial', par, ...
           'T_amb_C', T_amb_C, 'profile', char(M.profile), 'source', char(M.source), ...
           'batImeas', r.batImeas(:)', 'vehSpeedKmh', r.vehSpeedKmh(:)', 'coolprop_fallbacks', nfail);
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
