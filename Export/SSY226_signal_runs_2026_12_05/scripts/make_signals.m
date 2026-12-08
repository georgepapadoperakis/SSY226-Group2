function U = make_signals(T_end, seed, plotit)
% make_signals  NMPC-like input signals for the plant, with no controller in the loop.
%
%   SIGNAL_U = make_signals(3600, 1);     % 3600 s, random seed 1
%
% U columns: t [s], compN [rpm], cabAirMf [kg/s], motPump [rpm], batPump [rpm],
%            heaterPwr [W], radFan [rpm]
% Phase 1 (warm-up): heat hard, like the NMPC does at a cold start.
% Phase 2: random steps held 60-300 s, smoothed (the NMPC moves smoothly).
% The compressor range reaches lower speeds than the rule-based controller,
% so the high-side pressure covers the NMPC region too.
% Like the real NMPC: starts from the NMPC start values (u_last), changes no
% faster than the NMPC rate limits, and both pumps run at the same speed
% (serial coolant loop in heat-pump mode; different speeds empty the motor tank).

if nargin < 1, T_end  = 3600; end
if nargin < 2, seed   = 1;    end
if nargin < 3, plotit = true; end
rng(seed);

% ---- ranges [min max] (change here if needed) ----
R.compN    = [500 2500];      % rpm   (paper Fig. 5: NMPC ~500-2400, rule-based ~1700-2000)
R.cabAirMf = [0.05 0.15];     % kg/s  (paper Fig. 5: NMPC 0.1-0.2, rule ~0.08; our NMPC max is 0.15)
R.motPump  = [400 1000];      % rpm
R.batPump  = [400 1000];      % rpm (overwritten: = motPump)
R.heater   = [0 4000];        % W
R.radFan   = [0 3000];        % rpm
W.compN = [1500 2200]; W.cabAirMf = [0.10 0.15]; W.heater = [2500 4000];   % warm-up levels
W.motPump = [800 1000];       % warm-up: pumps at least at the NMPC start speed
T_warm  = 600;                % s, warm-up length
hold_s  = [60 300];           % s, how long each random level is held
tau     = 20;                 % s, smoothing time constant
J.compN = 300; J.cabAirMf = 0.015;   % fast extra variation (+-), held 5-20 s, like the NMPC's fast moves

t = (0:T_end)';
names = fieldnames(R);
Y = zeros(numel(t), numel(names));
for j = 1:numel(names)
    r = R.(names{j});
    y = zeros(size(t));
    k = 1;
    while k <= numel(t)
        L = randi(hold_s);
        if t(k) < T_warm && isfield(W, names{j})
            lev = W.(names{j})(1) + rand*diff(W.(names{j}));
            L = min(L, T_warm - t(k));
        else
            lev = r(1) + rand*diff(r);
        end
        y(k:min(k+L-1, end)) = lev;
        k = k + L;
    end
    % first-order smoothing, 1 s step
    a = exp(-1/tau);
    for i = 2:numel(y), y(i) = a*y(i-1) + (1-a)*y(i); end
    if isfield(J, names{j})                       % fast extra variation
        jit = zeros(size(t));  k = 1;
        while k <= numel(t)
            L = randi([5 20]);
            jit(k:min(k+L-1, end)) = (2*rand - 1) * J.(names{j});
            k = k + L;
        end
        y = y + jit;
    end
    Y(:, j) = min(max(y, r(1)), r(2));
end
% ---- like the NMPC: same start values, same rate limits, equal pumps ----
u0   = [3000 0.08 800 800 4000 1000];   % NMPC start values u_last
dmax = [500  0.05 500 500 4000  600];   % NMPC rate limits per second
Y(:, 4) = Y(:, 3);                      % battery pump = motor pump (serial loop)
prev = u0;
for i = 1:numel(t)
    Y(i, :) = prev + max(-dmax, min(dmax, Y(i, :) - prev));
    prev = Y(i, :);
end
U = [t Y];

if plotit
    figure('Name', sprintf('make_signals seed %d', seed));
    lab = {'compN [rpm]', 'cabAirMf [kg/s]', 'motPump [rpm]', 'batPump [rpm]', 'heater [W]', 'radFan [rpm]'};
    for j = 1:6
        subplot(3, 2, j); plot(t, Y(:, j), 'LineWidth', 1.2); grid on;
        ylabel(lab{j}); xlabel('t [s]');
    end
end
end
