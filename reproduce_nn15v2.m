function reproduce_nn15v2()
%REPRODUCE_NN15V2  Reproduce the main closed-loop result of the SSY226 project (29 Nov 2026).
%
%   NMPC with the main prediction model ('nn15v2', see init_nmpc.m) on WLTCHW at -10 °C, 1 h, ~40 min.
%   Reference (29 Nov 2026, MATLAB R2024b, IPOPT with MA97):
%       NMPC nn15v2  1834 Wh  (-39.2 % vs rule-based 3019 Wh), heater 465 Wh, cabin 21 °C after 11 min
%   Results: Results/run_<time>_WLTCHW_nmpc-nn15v2/. Figures (python folder): python make_figures_nmpc.py
%
%   The NMPC keeps a warm-start file of its first solve (nmpc_warm_cache_v4.mat, not in git). It is removed
%   here so every run starts the same way as on a fresh checkout.
    repoRoot = fileparts(mfilename('fullpath'));
    cd(repoRoot);
    cache = fullfile(repoRoot, 'nmpc_warm_cache_v4.mat');
    if isfile(cache), delete(cache); end
    clear('MPCController_step_coreLQRNew', 'gamma_network')   % fresh NMPC build (persistent variables)
    RunThermalComparison('nmpc', -10, 'WLTCHW', false, 'nn15v2');

    runs = dir(fullfile(repoRoot, 'Results', 'run_*_WLTCHW_nmpc-nn15v2'));
    [~, i] = max([runs.datenum]);
    r = load(fullfile(runs(i).folder, runs(i).name, 'comparison_results.mat'));
    E = r.results.nmpc.T10;
    fprintf('\n[reproduce_nn15v2] %s\n  total %.0f Wh (%.1f %% vs rule-based 3019 Wh), compressor %.0f Wh, heater %.0f Wh\n', ...
            runs(i).name, E.E_total_Wh, 100 * (E.E_total_Wh / 3019 - 1), E.E_comp_Wh, E.E_heater_Wh);
    fprintf('  reference: 1834 Wh (-39.2 %%), compressor 1353 Wh, heater 465 Wh\n');
end
