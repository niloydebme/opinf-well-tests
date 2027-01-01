"""
Classical interpretation of gas tests (Sec. 5.1). The tests are simulated with the gas simulator
(real gas, storage, non-Darcy skin and, in two cases, stress sensitivity) and fitted on the whole
record with the pseudo-pressure solution with storage and skin (Agarwal et al., 1970). Each rate
period has its own skin S + D q_j, storage is taken at p_i and the fit starts at the true values.
Time is real time or the pseudo-time of Agarwal computed from the observed BHP.
Writes data/results/gas_classical.json.
"""
import json, time
import numpy as np
from scipy.optimize import least_squares
import fom
from gaspvt import GasPVT
from gasfom import GasModel
from analytic import pwD
from progress import Progress

PHI, H, RW, L_RES = 0.15, 50.0, 0.35, 20000.0
from paths import RESULTS
OUT = RESULTS / "gas_classical.json"

CASES = {
    # name: (gg, T_F, p_i, k, S, D, gamma, Vw_ft3, rates Mscf/d, change times hr, t_end)
    'MR-ND':   (0.65, 200.0, 5000.0, 5.0, 2.0, 2e-4, 0.0, 50.0, [2000.0, 4000.0, 6000.0, 0.0], [24.0, 48.0, 72.0], 200.0),
    'BU-big':  (0.65, 200.0, 3000.0, 1.0, 2.0, 1e-4, 0.0, 50.0, [3000.0, 0.0], [48.0], 150.0),
    'GP-SS':   (0.70, 282.0, 11600.0, 20.0, 2.0, 5e-5, 5e-5, 200.0, [18000.0, 0.0], [72.0], 150.0),
    'GP-SS2':  (0.70, 282.0, 11600.0, 20.0, 2.0, 5e-5, 1e-4, 200.0, [18000.0, 0.0], [72.0], 150.0),
}


def make(c, pvt, k=None):
    gg, T, pi, k0, S, D, gam, Vw, rates, tch, tend = c
    e = fom.refined_axis(L_RES, L_RES / 2, d_min=2.0, growth=1.25, d_max=500.0)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, k0 if k is None else k, PHI, 1.0, 1.0, pi)
    well = fom.Well(g.cell_at(L_RES / 2, L_RES / 2), RW, S, 0.0, 1.0)
    return GasModel(res, well, pvt, pi, gamma=gam, D=D, Vw_ft3=Vw)


def classical_dpsi(t, k, S, D, C, rates, tch, pvt, pi, T_F, t_eff=None):
    mu, cg = pvt.at('mu', pi), pvt.at('cg', pi)
    Tr = T_F + 459.67
    te = t if t_eff is None else t_eff
    CD = 0.8936 * C / (PHI * cg * H * RW ** 2)
    a = 0.0002637 * k / (PHI * mu * cg * RW ** 2)
    t0 = [0.0] + list(tch)
    out = np.zeros_like(t)
    for j, q in enumerate(rates):
        if q == 0:
            continue
        Sj = S + D * q
        for sgn, ts in [(1, t0[j]), (-1, t0[j + 1] if j + 1 < len(t0) else None)]:
            if ts is None:
                continue
            tts = te - (np.interp(ts, t, te) if t_eff is not None else ts)
            m = tts > 0
            f = np.zeros_like(t)
            f[m] = pwD(a * tts[m], CD, Sj)
            out += sgn * q * f
    return 1422.0 * Tr / (k * H) * out


def pseudo_time(t, pw, pvt, pi):
    mu_ct_i = pvt.at('mu', pi) * pvt.at('cg', pi)
    f = mu_ct_i / (pvt.at('mu', pw) * pvt.at('cg', pw))
    return np.r_[0, np.cumsum(0.5 * (f[1:] + f[:-1]) * np.diff(t))] + t[0] * f[0]


def main():
    res_all = {}
    bar = Progress("classical gas fits", len(CASES))
    for name, c in CASES.items():
        gg, T, pi, k, S, D, gam, Vw, rates, tch, tend = c
        pvt = GasPVT(gg, T, p_max=15000)
        t = fom.times_with_changes(fom.log_times(1e-3, tend, 200), tch, n_after=100, dt_min=1e-3)
        m = make(c, pvt)
        t0 = time.time()
        r = m.simulate(t, fom.schedule(rates, tch))
        pw = r['p_w']
        # observed pseudo-pressure change, with the classical potential (gamma = 0)
        psi_i = pvt.at('psi', pi)
        dpsi_obs = psi_i - pvt.at('psi', pw)
        C_true = Vw / 5.614583 * pvt.at('cg', pi)
        out = dict(dp_max=float(pi - pw.min()), fom_sec=time.time() - t0, true=dict(k=k, S=S, D=D, C=C_true, gamma=gam))
        ta = pseudo_time(t, pw, pvt, pi)
        for tn, te in [('real', None), ('pseudo', ta)]:
            def resid(x):
                kk, SS, DD, CC = np.exp(x[0]), x[1], x[2] * 1e-4, np.exp(x[3])
                return (classical_dpsi(t, kk, SS, DD, CC, rates, tch, pvt, pi, T, te) - dpsi_obs) / dpsi_obs.max()
            x0 = [np.log(k), S, D * 1e4, np.log(C_true)]
            sol = least_squares(resid, x0, x_scale=[0.1, 0.5, 0.5, 0.1], max_nfev=400)
            kk, SS, DD, CC = np.exp(sol.x[0]), sol.x[1], sol.x[2] * 1e-4, np.exp(sol.x[3])
            out[tn] = dict(k_err=float(kk / k - 1), S_err=float(SS - S), D=float(DD), C_err=float(CC / C_true - 1),
                           rms=float(np.sqrt(np.mean(sol.fun ** 2))))
        res_all[name] = out
        print(name, json.dumps(out))
        json.dump(res_all, open(OUT, 'w'), indent=1)
        bar.step()


if __name__ == "__main__":
    main()
