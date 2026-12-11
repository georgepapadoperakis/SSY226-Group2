%START_NN15SW_ALL  Clean start + log + run_nn15sw_all (type start_nn15sw_all at the MATLAB prompt).
bdclose all; restoredefaultpath; rehash toolboxcache;
cd(fileparts(mfilename('fullpath')));
diary(fullfile(pwd, 'Results', 'nn15sw_log.txt')); diary on;
fprintf('[start_nn15sw_all] %s, folder %s\n', datestr(now), pwd);
run_nn15sw_all;
diary off;
