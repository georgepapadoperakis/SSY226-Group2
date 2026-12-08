function out = signal_mode_step(x, Tamb_C, clntInvTout_K, clntBatTin_K, ...
                                dcdcQ, motQ, invQ, speed, batImeas, Ts)
% signal_mode_step  Plays forced input signals instead of solving the NMPC.
% Called by MPCController_stepNew when SIGNAL_U exists in the base workspace.
%
%   - The 6 actuator signals come from SIGNAL_U (made by make_signals):
%     columns t [s], compN, cabAirMf, motPump, batPump, heaterPwr, radFan.
%   - Mode and valves come from thermalLogicAndEstimation, the same logic the
%     NMPC uses (rule-identical valve commands, Prashant 25 Nov 2026).
%   - Serial coolant loop -> both pumps at the same speed (the NMPC enforces
%     motPump = batPump in serial mode; different speeds empty the motor tank).
%   - Same 30-element output as MPCController_step_coreLQRNew:
%     [u(6); x_pred(9); success; iter; obj; valves(12)]
% x is in K / Pa (states_measured of MPCController_stepNew).

persistent U k prevMode cv_last
if isempty(k)
    U = evalin('base', 'SIGNAL_U');
    k = 0;  prevMode = 0;  cv_last = zeros(12,1);
    fprintf('[SIGNAL MODE v2] NMPC is OFF. Playing SIGNAL_U (%.0f s).\n', U(end,1));
end
t = min(k*Ts, U(end,1));  k = k + 1;

% ---- actuator signals ----
u = interp1(U(:,1), U(:,2:7), t, 'previous')';
umin = [10; 0; 300; 300; 0; 0];  umax = [6000; 0.15; 1000; 1000; 4000; 3000];
u = min(umax, max(umin, u));
if x(7) > 38e5, u(1) = 1500; end          % safety: high pressure above 38 bar -> slow compressor

% ---- mode and valves (same logic as the NMPC) ----
xp = x;                                     % same cold-start guard as the NMPC
if xp(7) < 1.5*xp(6)
    xp(6) = max(xp(6), 2.0e5);
    xp(7) = max(xp(7), max(1.5*xp(6), 6.0e5));
end
inp.envT = Tamb_C + 273.15;  inp.clntInvTout_K = clntInvTout_K;  inp.clntBatTin_K = clntBatTin_K;
inp.compN = u(1);  inp.pumpN = u(3);  inp.heaterPwr = u(5);  inp.prevMode = prevMode;
heat.dcdcQ = dcdcQ(:);  heat.motQ = motQ(:);  heat.invQ = invQ(:);  heat.speed = speed(:);
heat.batImeas = max(batImeas(:), 1e-3);  heat.superHeat = 2;
fields = {'setpoint','thermalMode','plantRefrigBypass','plantBlendAir', ...
          'plantRadBypass','plantExvChiller','plantExvEvap','plantParallelSerial', ...
          'clntBatTinFiltered','plantExvHeatpump','cmdHeater','prev_ctrlmode'};
try
    ctrl = thermalLogicAndEstimation(xp, inp, heat);
    cv = zeros(12,1);
    for i = 1:12
        if isfield(ctrl, fields{i}), cv(i) = double(ctrl.(fields{i})); end
    end
    prevMode = ctrl.thermalMode;  cv_last = cv;
catch ME
    cv = cv_last;
    fprintf('[SIGNAL MODE] valve logic failed at t=%.0f s (%s), keeping last valves\n', t, ME.message);
end

% ---- serial coolant loop: both pumps at the same speed ----
if cv(8) > 0.5, u(4) = u(3); end

% ---- test option: force the parallel/serial valve (0 = parallel, 1 = serial) ----
if evalin('base', 'exist(''SIGNAL_FORCE_PS'',''var'')')
    cv(8) = evalin('base', 'SIGNAL_FORCE_PS');
end

% ---- first 10 steps: show exactly what goes to the plant ----
if k <= 10
    fprintf('[SIGNAL MODE v2] t=%2.0f s  comp=%4.0f  cabAir=%.3f  motPump=%4.0f  batPump=%4.0f  heater=%4.0f  fan=%4.0f | mode=%g  PS=%g  radByp=%g  exvHP=%.4f\n', ...
            t, u(1), u(2), u(3), u(4), u(5), u(6), cv(2), cv(8), cv(5), cv(10));
end

if mod(k, 100) == 0
    fprintf('[SIGNAL MODE] t=%5.0f s  comp=%4.0f  cabAir=%.3f  pump=%4.0f  heater=%4.0f W  p_out=%.1f bar  cabin=%.1f C\n', ...
            t, u(1), u(2), u(3), u(5), x(7)/1e5, x(9)-273.15);
end
out = [u; x; 1; 0; 0; cv];
end
