function make_nmpc_figures(varargin)
%MAKE_NMPC_FIGURES  Remake the closed-loop NMPC figures and table (python/make_figures_nmpc.py) from MATLAB.
%
%   make_nmpc_figures                       WLTCHW, -10 °C, newest rule / table / nn15v1 / nn15v2 runs in Results/
%   make_nmpc_figures('--temp', '-7')       any arguments of make_figures_nmpc.py
%
%   Uses the conda environment "ssy226" (same Python as the notebooks). Output: python/figures/nmpc/.
    repoRoot = fileparts(mfilename('fullpath'));
    py = fullfile(getenv('USERPROFILE'), 'anaconda3', 'envs', 'ssy226', 'python.exe');
    if ~isfile(py), error('make_nmpc_figures:noPython', 'Python of the conda env ssy226 not found: %s', py); end
    pyDir = fullfile(repoRoot, 'python');
    cmd = sprintf('cd /d "%s" && "%s" make_figures_nmpc.py %s', pyDir, py, strjoin(varargin, ' '));
    status = system(cmd);
    if status ~= 0, error('make_nmpc_figures:failed', 'make_figures_nmpc.py failed (status %d).', status); end
end
