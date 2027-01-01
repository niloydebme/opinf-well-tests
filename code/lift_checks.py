"""
Checks of the two lifts (Secs. 4.2 and 4.4). Writes data/results/lift_checks.json.
1. Relative error of the cubic fit of Phi(y) on [y_lo, 0] for the three gases, with gamma = 0 and
   |y_lo| = 0.05 and 0.6.
2. Scaled-time collapse of the liquid model: two runs of the pressure-form FOM with equal
   gamma q / k_0 give the same z_w as a function of k_0 t.
"""
import json
import numpy as np
import fom
from fom import simulate, schedule, log_times
from gaslift import LiftedGas, poly_y
from paths import RESULTS
import gas_param as GP

out = dict(cubic_fit={}, collapse={})
for y_lo in (-0.05, -0.6):
    out['cubic_fit'][f'{-y_lo:g}'] = {}
    for g in GP.GASES:
        gm, _ = GP.build(dict(gas=g, k=10.0, S=2.0, nd=0.0, Vw=50.0, gamma=0.0, u=1.0))
        out['cubic_fit'][f'{-y_lo:g}'][g] = poly_y(LiftedGas(gm), y_lo)[1]

L_RES, P_INIT, S, C = 20000.0, 4500.0, 2.0, 0.003
PHI, CT, MU, B, H, RW = 0.18, 12e-6, 1.2, 1.15, 150.0, 0.35
e = fom.refined_axis(L_RES, L_RES / 2, d_min=2.0, growth=1.25, d_max=500.0)
grid = fom.Grid(e, e, H)
def case(k, gamma):
    res = fom.Reservoir(grid, k, PHI, CT, MU, P_INIT, gamma)
    return res, fom.Well(grid.cell_at(L_RES / 2, L_RES / 2), RW, S, C, B)
tA = log_times(1e-3, 200.0, 250)
uA = np.exp(-1e-3 * (P_INIT - simulate(*case(20.0, 1e-3), tA, schedule([800.0]))['p_w']))
uB = np.exp(-5e-3 * (P_INIT - simulate(*case(100.0, 5e-3), tA * 20 / 100, schedule([800.0]))['p_w']))
out['collapse'] = dict(cases='(k0, gamma) = (20 mD, 1e-3/psi) and (100 mD, 5e-3/psi), 800 STB/d drawdown',
                       max_abs_diff_zw=float(np.max(np.abs(uA - uB))))
json.dump(out, open(RESULTS / "lift_checks.json", "w"), indent=1)
print(json.dumps(out, indent=1))
