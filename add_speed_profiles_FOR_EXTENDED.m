function add_speed_profiles_FOR_EXTENDED(profiles, duration)
%ADD_SPEED_PROFILES_FOR_EXTENDED  Adds speed scenarios to ElectricVehicleThermalManagementWithHeatPumpVehicleSpeed.mat
%
%   The 'Vehicle Speed [km//hr]' block in Scenario reads its scenarios from that file
%   (today: DriveCycle = WLTC, ZeroSpeed). This adds more, in exactly the same format,
%   so RunThermalComparison can select them by name:
%
%     add_speed_profiles_FOR_EXTENDED            % standard set (see below), run once
%     add_speed_profiles_FOR_EXTENDED({'NEDC','CONST50'})                    % or your own list
%     RunThermalComparison_EXTENDED('rule', [-5 -10 -15 -20 -30], 'NEDC')
%
%   Without arguments the standard set is added: NEDC, FTP75, HWFET, US06, and CLTC once all
%   three CLTC-P part files are in DriveCycles/.
%   RunThermalComparison_EXTENDED calls this by itself the first time if NEDC is missing.
%
%   profiles  'NEDC'      Europe (older), New European Driving Cycle, 1180 s (built in code)
%             'FTP75'     US EPA city cycle, 1874 s          (DriveCycles/FTP75.csv)
%             'HWFET'     US EPA highway cycle, 765 s        (DriveCycles/HWFET.csv)
%             'US06'      US EPA aggressive cycle, 600 s     (DriveCycles/US06.csv)
%             'CLTC'      China CLTC-P, 1800 s, joined from DriveCycles/CLTC-P-PartI/II/III.csv
%             'CONST<v>'  constant v km/h, e.g. 'CONST50' (30 s ramp from standstill)
%             any other name: DriveCycles/<name>.csv with columns time_s, speed_kmh
%             Sources and checks: DriveCycles/SOURCES.txt
%   duration  length of every scenario in s (default 3600). Cycles shorter than that are
%             repeated back to back, never stretched.
%
%   Before the first change the original file is copied to
%   ElectricVehicleThermalManagementWithHeatPumpVehicleSpeed_original.mat.
%   DriveCycle and ZeroSpeed are never changed. Adding a profile again overwrites only that one.
%   Afterwards the model is closed (without saving) so it re-reads the file, but only if it
%   has no unsaved changes; otherwise you are asked to close it yourself.

root = fileparts(mfilename('fullpath'));
if nargin < 2, duration = 3600; end
if nargin < 1 || isempty(profiles)
    profiles = {'NEDC', 'FTP75', 'HWFET', 'US06'};
    if all(cellfun(@(p) isfile(fullfile(root, 'DriveCycles', ['CLTC-P-Part' p '.csv'])), {'I', 'II', 'III'}))
        profiles{end + 1} = 'CLTC';
    else
        fprintf(['CLTC not added: DriveCycles/CLTC-P-PartII.csv and -PartIII.csv are missing ', ...
                 '(see DriveCycles/SOURCES.txt).\n']);
    end
    fprintf('No list given: adding the standard set %s\n', strjoin(profiles, ', '));
end
if ischar(profiles) || isstring(profiles), profiles = cellstr(profiles); end
profiles = upper(profiles);
f = fullfile(root, 'ElectricVehicleThermalManagementWithHeatPumpVehicleSpeed.mat');
backup = strrep(f, '.mat', '_original.mat');
if ~isfile(backup)
    copyfile(f, backup);
    fprintf('Backup of the original: %s\n', backup);
end

V = load(f);
template = V.DriveCycle;                         % Dataset with one timeseries 'speed' [km/h]
S = struct();
for i = 1:numel(profiles)
    name = profiles{i};
    if any(strcmp(name, {'DRIVECYCLE', 'ZEROSPEED'}))
        error('add_speed_profiles:reserved', '%s is an original scenario and is not changed.', name);
    end
    [t, v] = make_profile(name, duration, root);
    ts = timeseries(v(:), t(:), 'Name', template{1}.Name);
    ts.DataInfo.Units = template{1}.DataInfo.Units;
    S.(name) = template.setElement(1, ts);
    fprintf('  %-9s %5.0f s, %5.1f km, max %5.1f km/h\n', name, t(end), trapz(t, v) / 3600, max(v));
end
save(f, '-struct', 'S', '-append');
fprintf('Scenarios now in %s:\n  %s\n', f, strjoin(who('-file', f), ', '));

% the speed block reads the file when the model is loaded: close the model so it re-reads it
MODEL = 'ElectricVehicleThermalManagementWithHeatPump';
if bdIsLoaded(MODEL)
    if strcmp(get_param(MODEL, 'Dirty'), 'on')
        warning('add_speed_profiles:dirty', ['The model is open with unsaved changes, so it was ', ...
                'not closed. To use the new profiles, close it without saving:\n  close_system(''%s'', 0)'], MODEL);
    else
        close_system(MODEL, 0);
        fprintf('Model closed, so it loads the new profiles next time.\n');
    end
end
end


function [t, v] = make_profile(name, DUR, root)
% One period on a 1 s grid, repeated back to back up to DUR.
if strcmp(name, 'NEDC')
    % Piecewise-linear NEDC (UNECE R83/R101): 4 x ECE-15 (195 s) + EUDC (400 s) = 1180 s.
    % Gear-shift pauses inside accelerations are smoothed into straight ramps, so the
    % distance is 10.89 km instead of 11.01 km (ECE-15 part exact: 0.994 km).
    ece  = [0 0; 11 0; 15 15; 23 15; 28 0; 49 0; 61 32; 85 32; 96 0; 117 0; ...
            143 50; 155 50; 163 35; 176 35; 188 0; 195 0];
    eudc = [0 0; 20 0; 61 70; 111 70; 119 50; 188 50; 201 70; 251 70; 286 100; ...
            316 100; 336 120; 346 120; 362 80; 370 50; 380 0; 400 0];
    pts = ece;
    for r = 1:3, pts = [pts; ece(2:end, 1) + 195 * r, ece(2:end, 2)]; end %#ok<AGROW>
    pts = [pts; eudc(2:end, 1) + 780, eudc(2:end, 2)];
    t1 = (0:1180)';
    v1 = interp1(pts(:, 1), pts(:, 2), t1);
elseif strcmp(name, 'CLTC')
    % China CLTC-P: three parts (low / medium / high speed) joined back to back
    v1 = [];
    for part = {'I', 'II', 'III'}
        f = fullfile(root, 'DriveCycles', ['CLTC-P-Part' part{1} '.csv']);
        if ~isfile(f)
            error('add_speed_profiles:cltc', '%s not found (see DriveCycles/SOURCES.txt).', f);
        end
        M = readmatrix(f);
        M = M(all(isfinite(M(:, 1:2)), 2), 1:2);
        v1 = [v1; M(:, 2)]; %#ok<AGROW>
    end
    t1 = (0:numel(v1) - 1)';
    km = trapz(t1, v1) / 3600;
    if abs(t1(end) - 1800) > 2 || abs(km - 14.48) > 0.15
        error('add_speed_profiles:cltc', ['CLTC-P check failed: %.0f s and %.2f km, official is ', ...
              '1800 s and 14.48 km. Check the three part files.'], t1(end), km);
    end
elseif startsWith(name, 'CONST')
    vc = str2double(extractAfter(name, 'CONST'));
    if ~isfinite(vc) || vc < 0
        error('add_speed_profiles:const', 'Use CONST<speed in km/h>, e.g. CONST50 (got %s).', name);
    end
    t1 = (0:DUR)';
    v1 = min(vc, vc * t1 / 30);                  % 30 s ramp from standstill, then constant
else
    % any other cycle: DriveCycles/<name>.csv with columns time_s, speed_kmh
    f = fullfile(root, 'DriveCycles', [name '.csv']);
    if ~isfile(f)
        error('add_speed_profiles:profile', ['Unknown profile %s: no file %s ', ...
              '(built in: NEDC, CLTC, CONST<v>).'], name, f);
    end
    M = readmatrix(f);
    M = M(all(isfinite(M(:, 1:2)), 2), 1:2);
    t1 = (0:floor(M(end, 1)))';
    v1 = interp1(M(:, 1), M(:, 2), t1, 'linear', 0);
end
v1 = max(v1(:), 0);
nrep = ceil((DUR + 1) / numel(v1));
t = (0:DUR)';
v = repmat(v1, nrep, 1);
v = v(1:numel(t));
end
