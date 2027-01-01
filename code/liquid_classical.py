"""
Classical interpretation of the liquid tests (Sec. 5.1). The tests are simulated with the
pressure-form model and fitted for (k, S, C, gamma) with the zero-order solution of Pedrosa (1986)
applied to the superposed linear response with storage and skin, and for (k, S, C) with the linear
response alone. The fits start at the true values, which favours the classical method. The control
with gamma = 0 gives the error floor of the comparison.
Writes data/results/liquid_classical.json and liquid_classical_control.json.
"""
import time, json
import numpy as np
from scipy.optimize import least_squares
import fom
from fom import simulate, schedule, times_with_changes, log_times
from analytic import dp_drawdown
from paths import RESULTS

PHI, CT, MU, B, H, RW, P_INIT = 0.18, 12e-6, 1.2, 1.15, 150.0, 0.35, 4500.0
S_TRUE, C_TRUE = 2.0, 0.003
L_RES = 20000.0
CASES = [(20, 2e-4), (20, 5e-4), (20, 1e-3), (100, 5e-4), (100, 1e-3), (100, 2e-3)]
TESTS = {
    'DD': ([800.0], []),
    'DD-BU': ([800.0, 0.0], [100.0]),
    'MR-BU': ([800.0, 400.0, 1200.0, 0.0], [50.0, 100.0, 150.0]),
}
T_END = {'DD': 200.0, 'DD-BU': 200.0, 'MR-BU': 250.0}


def make_case(k, gamma):
    e = fom.refined_axis(L_RES, L_RES / 2, d_min=2.0, growth=1.25, d_max=500.0)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, k, PHI, CT, MU, P_INIT, gamma)
    well = fom.Well(g.cell_at(L_RES / 2, L_RES / 2), RW, S_TRUE, C_TRUE, B)
    return res, well


def test_times(name):
    rates, tch = TESTS[name]
    return times_with_changes(log_times(1e-3, T_END[name], 250), tch, n_after=120, dt_min=1e-3)


def dp_unit(t, k, S, C):
    """Linear drawdown per unit surface rate (psi per STB/d), infinite acting."""
    t = np.asarray(t, float)
    out = np.zeros_like(t)
    m = t > 0
    out[m] = dp_drawdown(t[m], k, S, PHI, MU, CT, RW, H, 1.0, B, C)
    return out


def classical(t, k, S, C, gamma, rates, tch):
    """Pedrosa transform of the superposed linear response."""
    q = [0.0] + list(rates); t0 = [0.0] + list(tch)
    dp_lin = sum((q[j + 1] - q[j]) * dp_unit(t - t0[j], k, S, C) for j in range(len(rates)))
    if gamma <= 0:
        return dp_lin
    arg = np.clip(1.0 - gamma * dp_lin, 1e-12, None)
    return -np.log(arg) / gamma


def fit_classical(t, dp_obs, rates, tch, x0, with_gamma=True):
    def unpack(x):
        k, S, C = np.exp(x[0]), x[1], np.exp(x[2])
        g = np.exp(x[3]) if with_gamma else 0.0
        return k, S, C, g

    def resid(x):
        return (classical(t, *unpack(x), rates, tch) - dp_obs) / np.max(np.abs(dp_obs))
    best = None
    for dk in [0.0, -0.3, 0.3]:
        xs = np.array(x0, float).copy(); xs[0] += dk
        if not with_gamma:
            xs = xs[:3]
        r = least_squares(resid, xs, method='lm', max_nfev=4000)
        if best is None or r.cost < best.cost:
            best = r
    return unpack(best.x), np.sqrt(2 * best.cost / len(t))


if __name__ == "__main__":
    rows_c = []
    for k in [20, 100]:
        res, well = make_case(k, 0.0)
        for name, (rates, tch) in TESTS.items():
            t = test_times(name)
            dp = P_INIT - simulate(res, well, t, schedule(rates, tch))['p_w']
            (kl, Sl, Cl, _), rms_l = fit_classical(t, dp, rates, tch, [np.log(k), S_TRUE, np.log(C_TRUE), np.log(1e-4)], with_gamma=False)
            (kp, Sp, Cp, gp), rms_p = fit_classical(t, dp, rates, tch, [np.log(k), S_TRUE, np.log(C_TRUE), np.log(1e-5)], with_gamma=True)
            rows_c.append(dict(k=k, test=name, k_lin=kl, S_lin=Sl, k_ped=kp, S_ped=Sp, g_ped=gp))
            print(f"  gamma = 0, k={k:3d} {name:6s} | linear fit: k err {100*(kl-k)/k:+5.1f}%  S err {Sl-S_TRUE:+5.2f} | "
                  f"Pedrosa fit: k err {100*(kp-k)/k:+5.1f}%  S err {Sp-S_TRUE:+5.2f}  gamma {gp:.1e}", flush=True)
    json.dump(rows_c, open(RESULTS / "liquid_classical_control.json", "w"), indent=1)

    rows = []
    for k, gam in CASES:
        res, well = make_case(k, gam)
        for name, (rates, tch) in TESTS.items():
            t = test_times(name)
            t0 = time.time()
            dp = P_INIT - simulate(res, well, t, schedule(rates, tch))['p_w']
            wall = time.time() - t0
            x0 = [np.log(k), S_TRUE, np.log(C_TRUE), np.log(gam)]
            (kp, Sp, Cp, gp), rms_p = fit_classical(t, dp, rates, tch, x0, with_gamma=True)
            (kl, Sl, Cl, _), rms_l = fit_classical(t, dp, rates, tch, x0, with_gamma=False)
            rows.append(dict(k=k, gamma=gam, test=name, gdp=gam * np.max(dp),
                             k_ped=kp, S_ped=Sp, C_ped=Cp, g_ped=gp, rms_ped=rms_p,
                             k_lin=kl, S_lin=Sl, rms_lin=rms_l, wall=wall))
            print(f"  k={k:3d} gamma={gam:.0e} {name:6s} gamma*dp_max={gam*np.max(dp):4.2f} | "
                  f"Pedrosa: k err {100*(kp-k)/k:+6.1f}%  S err {Sp-S_TRUE:+5.2f}  gamma err {100*(gp-gam)/gam:+6.1f}% | "
                  f"linear: k err {100*(kl-k)/k:+6.1f}%  S err {Sl-S_TRUE:+5.2f}   [{wall:.0f} s]", flush=True)
    json.dump(rows, open(RESULTS / "liquid_classical.json", "w"), indent=1)
