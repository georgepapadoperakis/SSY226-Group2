function start_detached(file, args)
%START_DETACHED  Start a .bat file through Windows (WMI), independent of this MATLAB.
%
%   start_detached('run_nmpc.bat')                       path relative to the repo root, or absolute
%
%   Programs started with system() are closed when this MATLAB exits; started this way they keep running.
%   start_detached('run_nmpc.bat', '3')                  with arguments for the .bat
%   The path must not contain spaces.
    if nargin < 2, args = ''; end
    repoRoot = fileparts(mfilename('fullpath'));
    if isfile(fullfile(repoRoot, file)), file = fullfile(repoRoot, file); end   % relative to the repo root
    if ~isfile(file), error('start_detached:notFound', 'File not found: %s', file); end
    file = char(java.io.File(file).getCanonicalPath());                       % always an absolute path for Windows
    if any(isspace(file)), error('start_detached:spaces', 'The path must not contain spaces: %s', file); end
    cmd = sprintf(['powershell -NoProfile -Command "Invoke-CimMethod -ClassName Win32_Process -MethodName Create ' ...
                   '-Arguments @{CommandLine=''cmd /c %s %s''}"'], file, char(args));
    [status, out] = system(cmd);
    disp(out);
    if status == 0 && ~isempty(regexp(out, '\d+\s+0\s', 'once'))    % table row: <ProcessId> <ReturnValue = 0>
        fprintf('[start_detached] Started %s\n', file);
    else
        fprintf(2, '[start_detached] Could not start %s (status %d).\n', file, status);
    end
end
