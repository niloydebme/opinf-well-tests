"""
Verification of the liquid simulator (Sec. 4.4) on a 4921 ft square with a grid refined at the well.
Drawdown against the solution with storage and skin of Agarwal et al. (1970) for three (k, S),
buildup against superposition, and stress sensitivity against the zero-order solution of
Pedrosa (1986), each before the boundary is felt. Writes data/results/liquid_verify.json.
"""
import json
import numpy as np
import fom
from fom import simulate, log_times, schedule, times_with_changes
from analytic import dp_drawdown, pedrosa_dp
from paths import RESULTS

PHI, CT, MU, B, H, RW, C, P_INIT = 0.18, 12e-6, 1.2, 1.15, 150.0, 0.35, 0.003, 4500.0
L = 50 * 98.4252
Q = 800.0
T = log_times(1e-4, 5000.0, 400)


def make_case(k, S, gamma=0.0):
    e = fom.refined_axis(L, L / 2, d_min=2.0, growth=1.25, d_max=98.4252)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, k, PHI, CT, MU, P_INIT, gamma)
    return res, fom.Well(g.cell_at(L / 2, L / 2), RW, S, C, B)


def analytic(k, S, t):
    return dp_drawdown(t, k, S, PHI, MU, CT, RW, H, Q, B, C)


def t_boundary(k):
    """End of infinite-acting flow, t_DA = 0.05."""
    return 0.05 * PHI * MU * CT * L ** 2 / (0.0002637 * k)


out = dict(cells=make_case(50, 2)[0].grid.n, drawdown=[], pedrosa=[])
for k, S in [(10, 8), (50, 2), (300, 0)]:
    res, well = make_case(k, S)
    dp = P_INIT - simulate(res, well, T, schedule([Q]))['p_w']
    dpa = analytic(k, S, T)
    m = (T < t_boundary(k)) & (T >= 1e-3)
    err = float(np.max(np.abs(dp[m] - dpa[m]) / dpa[m]))
    out['drawdown'].append(dict(k=k, S=S, t_end=t_boundary(k), max_rel_err=err))
    print(f"  drawdown k={k:3d} S={S}: max relative error {100*err:.2f}%", flush=True)

k, S, tp = 50, 2, 100.0
Tb = times_with_changes(log_times(1e-4, 300.0, 300), [tp], n_after=150, dt_min=1e-4)
res, well = make_case(k, S)
dp = P_INIT - simulate(res, well, Tb, schedule([Q, 0.0], [tp]))['p_w']


def an0(t):
    o = np.zeros_like(t); m = t > 0
    o[m] = analytic(k, S, t[m])
    return o


dpa = an0(Tb) - an0(Tb - tp)
mb = (Tb > tp + 1e-3) & (Tb < t_boundary(k))
out['buildup_err'] = float(np.max(np.abs(dp[mb] - dpa[mb])) / np.max(np.abs(dpa)))
print(f"  buildup after {tp:.0f} hr: max error / max dp {100*out['buildup_err']:.2f}%", flush=True)

res0, well0 = make_case(k, S)
dp_lin = P_INIT - simulate(res0, well0, T, schedule([Q]))['p_w']
res1, well1 = make_case(k, S, gamma=1e-9)
dp_tiny = P_INIT - simulate(res1, well1, T, schedule([Q]))['p_w']
out['gamma_to_zero_psi'] = float(np.max(np.abs(dp_tiny - dp_lin)))
print(f"  gamma = 1e-9 against gamma = 0: {out['gamma_to_zero_psi']:.1e} psi", flush=True)
for gam in [1e-4, 5e-4, 1e-3]:
    res, well = make_case(k, S, gamma=gam)
    dp = P_INIT - simulate(res, well, T, schedule([Q]))['p_w']
    dp_ped = pedrosa_dp(dp_lin, gam, k, H, Q, B, MU)
    err = float(np.max(np.abs(dp - dp_ped) / dp))
    out['pedrosa'].append(dict(gamma=gam, max_rel_diff=err))
    print(f"  gamma = {gam:.0e}: max relative difference from Pedrosa {100*err:.2f}%", flush=True)
json.dump(out, open(RESULTS / "liquid_verify.json", "w"), indent=1)
