"""
Physics COM (v3): the fixed COM with a physics-based refrigerant side, fitted to the HFM.

Changes against the fixed COM (com_torch with set_fixes(True)):
  1. Compressor mass flow   m_comp = eta_v(PR) * rho_suction(p_in) * V_disp * N / 60
       rho_suction = R134a vapour density at p_in, 2 K superheat (CoolProp table)
       eta_v = 1.024 - 0.0264 PR       (fit on 18 training runs: 2.6 % mass-flow error; was a fixed density)
  2. Compressor power       P = m_comp (h_out_s - h_in) / 0.625   (HFM: constant overall efficiency, 0.5 % error)
       split eta_is = 0.694, eta_mech = 0.9 (discharge enthalpy uses eta_is)
  3. Expansion valve        m_exv = K(T_amb) sqrt(rho_liq(p_out) (p_out - p_in))   (orifice law; K from the HFM's
       ambient-scheduled EXV opening, constant within a run to 0.5-4 %)
  4. High-side pressure     C_hs dp_out/dt = m_comp - m_exv     (refrigerant mass balance, C_hs = 4.5e-8 kg/Pa)
       replaces the energy balance that needed γ10 ≈ 1-8 at start-up and ≈ 0.01-0.1 later.
  γ meaning in v3: γ10 multiplies the p_out mass-balance rate (nominal 1), γ12 multiplies the compressor mass flow
  (nominal 1). All other γ as in the fixed COM.

Usage:  import com_v3; com_v3.install()      (after com_torch.set_fixes(True, **K_CAL))
"""
import json, math
from pathlib import Path
import numpy as np
import torch
import com_torch as C

HERE = Path(__file__).absolute().parent
DT = torch.float64
_T = np.load(HERE / "ref_tables.npz")
LP = torch.tensor(_T["lp"], dtype=DT); RHO_L = torch.tensor(_T["rl"], dtype=DT); RHO_G = torch.tensor(_T["rg"], dtype=DT)
_K = json.load(open(HERE / "kexv_table.json"))
K_T = torch.tensor(sorted(float(k) for k in _K), dtype=DT)
K_V = torch.tensor([_K[k] for k in sorted(_K, key=float)], dtype=DT)

V_DISP = 80e-6
ETA_V = (1.02398, -0.02643)
ETA_IS, ETA_MECH = 0.625 / 0.9, 0.9
C_HS = 4.5e-8


def interp(x, xp, fp):
    """Linear interpolation (torch, differentiable in x), constant outside the grid."""
    x = x.clamp(xp[0], xp[-1])
    i = torch.searchsorted(xp, x.detach()).clamp(1, len(xp) - 1)
    x0, x1 = xp[i - 1], xp[i]
    w = (x - x0) / (x1 - x0)
    return fp[i - 1] * (1 - w) + fp[i] * w


def softplus_floor(v, floor, k=50.0):
    z = k * (v - floor)
    return floor + torch.logaddexp(torch.zeros_like(z), z) / k


def compressorMdl(s, uu, e, c, cmp, P=None):
    p_in = softplus_floor(s.compPinPa, 0.3e5, k=1e-3)
    PR = s.compPoutPa / p_in
    eta_v = softplus_floor(ETA_V[0] + ETA_V[1] * PR, 0.01)
    rho = interp(torch.log(p_in), LP, RHO_G)
    refMf = eta_v * rho * V_DISP * (uu.compNrpm / 60.0) + 1e-5
    if P is not None and P[12] is not None:
        refMf = refMf * torch.where(P[12] > 0, P[12], torch.ones_like(P[12]))   # 11-column γ: P[12] = 0 -> 1
    h_in, h_outS = e.compHin, e.compHoutS
    h_out = h_in + (h_outS - h_in) / ETA_IS
    compToutK = e.refTsatHighPK + 2 * ((h_outS - h_in) / (e.refCpVapHighP + 1e-6))
    powerW = refMf * (h_out - h_in) / ETA_MECH
    cmp.compressor = C._S(refMf=refMf, compToutK=compToutK, h_out=h_out, h_in=h_in, powerW=powerW)


def exv_flow(s, e):
    K = interp(e.envT - 273.15, K_T, K_V)
    dp = s.compPoutPa - s.compPinPa
    dp_pos = 0.5 * (dp + torch.sqrt(dp * dp + 1e8))          # smooth max(dp, 0), width ~0.1 bar
    rho_l = interp(torch.log(s.compPoutPa.clamp(3e4, 4.0e6)), LP, RHO_L)
    return K * torch.sqrt(rho_l * dp_pos + 1e-12)


_orig_pressure = C.pressureStateCalcMdl


C_IN = 500.0 / 6.0        # evaporator pressure capacitance factor (fixed COM: 500 with γ11 scaled by 6)


def smin(a, b, w):
    return 0.5 * (a + b - torch.sqrt((a - b) ** 2 + w * w))


def pressureStateCalcMdl(s, uu, e, c, cmp, P):
    """p_in: evaporator energy balance with the condenser outlet enthalpy from the condenser's own energy balance,
    h3 = h2 - q_cond / m (the fixed COM assumed subcooled liquid, so the evaporator had to absorb the full latent
    heat and γ9 sat at 10). p_out: high-side refrigerant mass balance."""
    m = cmp.compressor.refMf
    h1, h2 = cmp.compressor.h_in, cmp.compressor.h_out
    h_liq = e.refHsatLiqHighP
    q_cond = smin(cmp.innerCond.qActualW, m * (h2 - h_liq), 20.0)  # cannot condense more than the flow carries
    h3 = h2 - q_cond / m
    q_evap = cmp.htx.qActualW + cmp.condEvap.qActualW
    ye, Ve, Mwe = e.evapVoidFrac, e.evapVol_m3, e.evapWallThermalMass_J_K
    D11 = Ve * ((1 - ye) * e.d_rhoh_l_dp1 + ye * e.d_rhoh_g_dp1 - 1 + (Mwe / Ve) * e.dTesat_dp1)
    f1 = P[9] * q_evap + m * (h3 - h1)
    gate = 1 / (1 + torch.exp(-100 * (torch.abs(D11) - 1e-4)))
    m_exv = exv_flow(s, e)
    cmp.exv = C._S(refMf=m_exv, h3=h3, q_cond=q_cond)
    cmp.pressure = C._S(compPin_dt=P[11] * f1 / (C_IN * D11 + 1e-6) * gate,
                        compPout_dt=P[10] * (m - m_exv) / C_HS)


ORIG = {}


def install():
    """Switch com_torch to the v3 refrigerant side (fixes must be on)."""
    if ORIG:
        return
    ORIG.update(compressorMdl=C.compressorMdl, pressureStateCalcMdl=C.pressureStateCalcMdl,
                GAMMA_SCALE=dict(C.GAMMA_SCALE), GAMMA_POWER=dict(C.GAMMA_POWER))
    C.compressorMdl = compressorMdl
    C.pressureStateCalcMdl = pressureStateCalcMdl
    for k in (9, 10, 11):
        C.GAMMA_SCALE.pop(k, None)
    C.GAMMA_POWER.clear()


def uninstall():
    if not ORIG:
        return
    C.compressorMdl = ORIG["compressorMdl"]; C.pressureStateCalcMdl = ORIG["pressureStateCalcMdl"]
    C.GAMMA_SCALE.clear(); C.GAMMA_SCALE.update(ORIG["GAMMA_SCALE"])
    C.GAMMA_POWER.clear(); C.GAMMA_POWER.update(ORIG["GAMMA_POWER"])
    ORIG.clear()
