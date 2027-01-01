"""
Classical interpretation with the first-order perturbation solution of Kikani and Pedrosa (1991)
and with their zero-order solution (Sec. 5.1), each fitted for (k, S, gamma) on the data after the
storage period of every flow period of the 18 reference tests. The window and the starting point
use the true parameters, which favours the classical method.
Writes data/results/liquid_first_order.json.
"""
import json, glob
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares
from analytic import kp_first_order_dp, dp_drawdown
from liquid_runs import TESTS, PHI, CT, MU, B, H, RW, P_INIT
from progress import Progress
from paths import RUNS as DAT, RESULTS

S_TRUE, C_TRUE = 2.0, 0.003

def t_storage_end(k, S, C):
    """Time after which the derivative with storage and skin stays within 2% of radial flow."""
    t = np.logspace(-4, 3, 400)
    dp = dp_drawdown(t, k, S, PHI, MU, CT, RW, H, 1.0, B, C)
    d = np.gradient(dp, np.log(t)) / (70.6 * B * MU / (k * H))
    bad = np.where(np.abs(d - 1) > 0.02)[0]
    return t[bad[-1] + 1] if len(bad) else t[0]

def model(x, t, rates, tch, order):
    k, S, g = np.exp(x[0]), x[1], np.exp(x[2])
    if order == 0:
        return kp_first_order_dp(t, rates, tch, k, S, 1e-30, PHI, MU, CT, RW, H, B) if g < 1e-29 else \
            _zero(t, rates, tch, k, S, g)
    return kp_first_order_dp(t, rates, tch, k, S, g, PHI, MU, CT, RW, H, B)

def _zero(t, rates, tch, k, S, g):
    from analytic import kp_eta
    q0 = rates[0]; m = 141.2 * q0 * B * MU / (k * H); gD = g * m
    tc = np.r_[0.0, tch]; dq = np.diff(np.r_[0.0, rates]) / q0
    eta = np.zeros_like(t)
    for ti, di in zip(tc, dq):
        on = t > ti
        tD = 0.0002637 * k * (t[on] - ti) / (PHI * MU * CT * RW ** 2)
        eta[on] += di * kp_eta(tD)[0]
    qn = np.array([rates[int(np.sum(tt > tc[1:]))] for tt in t]) / q0
    eta += S * qn
    arg = 1 - gD * eta
    return m * np.where(arg > 0, -np.log(np.maximum(arg, 1e-300)) / gD, np.nan)

files = sorted(glob.glob(str(DAT / "te_*.npz")))
bar = Progress('first-order classical fits', len(files))
rows = []
for f in files:
    d = np.load(f); k, g = float(d['k']), float(d['gamma']); name = Path(f).stem.split('_')[1]
    rates, tch, _ = TESTS[name]
    ts = t_storage_end(k, S_TRUE, C_TRUE)
    t = d['t']; dp = P_INIT - d['p_w']
    edges = np.r_[0.0, tch, np.inf]
    mask = np.zeros(len(t), bool)
    for a, b in zip(edges[:-1], edges[1:]):
        mask |= (t > a + ts) & (t <= b)
    out = dict(k=k, gamma=g, test=name, t_window_start=ts, n_points=int(mask.sum()))
    for order in (0, 1):
        def res(x):
            r = model(x, t[mask], rates, tch, order) - dp[mask]
            return np.where(np.isfinite(r), r, 1e4)
        best = None
        for dk in (0.0, -0.3, 0.3):
            sol = least_squares(res, [np.log(k) + dk, S_TRUE, np.log(g)], method='lm', xtol=1e-12, ftol=1e-12, max_nfev=2000)
            if best is None or sol.cost < best.cost: best = sol
        kh, Sh, gh = np.exp(best.x[0]), best.x[1], np.exp(best.x[2])
        out[f'order{order}'] = dict(k=kh, S=Sh, gamma=gh, rms=float(np.sqrt(2 * best.cost / mask.sum())))
    o0, o1 = out['order0'], out['order1']
    print(f"  k={k:3.0f} g={g:.0e} {name:6s} window t > {ts:.2f} hr after each change | "
          f"zero order: k {100*(o0['k']-k)/k:+6.1f}%  S {o0['S']-S_TRUE:+5.2f}  gamma {100*(o0['gamma']-g)/g:+6.1f}% | "
          f"first order: k {100*(o1['k']-k)/k:+6.1f}%  S {o1['S']-S_TRUE:+5.2f}  gamma {100*(o1['gamma']-g)/g:+6.1f}%  rms {o1['rms']:.2f} psi", flush=True)
    rows.append(out); bar.step(note=f"k={k:.0f} g={g:.0e} {name}")
json.dump(rows, open(RESULTS / "liquid_first_order.json", "w"), indent=1, default=float)
