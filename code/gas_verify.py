"""
Verification of the gas simulator (Sec. 4.4): small and large drawdowns against the pseudo-pressure
solution with storage and skin, the non-Darcy skin, gamma -> 0 and the well-block size.
Writes data/results/gas_verify.json.
"""
import json, time
import numpy as np
import fom
from gaspvt import GasPVT
from gasfom import GasModel
from analytic import pwD
from paths import RESULTS

PHI, H, RW, T_F, GG, P_I = 0.18, 50.0, 0.35, 200.0, 0.65, 5000.0
K, S = 10.0, 2.0
pvt = GasPVT(GG, T_F, p_max=15000)

def case(k=K, S=S, gamma=0.0, D=0.0, Vw=50.0, dmin=2.0, L=20000.0, growth=1.25):
    e = fom.refined_axis(L, L / 2, d_min=dmin, growth=growth, d_max=500.0)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, k, PHI, 1.0, 1.0, P_I)
    well = fom.Well(g.cell_at(L / 2, L / 2), RW, S, 0.0, 1.0)
    return GasModel(res, well, pvt, P_I, gamma=gamma, D=D, Vw_ft3=Vw)

def analytic_dpsi(t, q, k=K, S=S, Vw=50.0):
    mu, cg, Tr = pvt.at('mu', P_I), pvt.at('cg', P_I), T_F + 459.67
    tD = 0.0002637 * k * t / (PHI * mu * cg * RW ** 2)
    C = Vw / 5.614583 * cg                        # bbl/psi
    CD = 0.8936 * C / (PHI * cg * H * RW ** 2)
    return 1422.0 * q * Tr / (k * H) * pwD(tD, CD, S)

out = {}
t = fom.log_times(1e-3, 100.0, 120)
# 1. small drawdown against the pseudo-pressure solution
m = case(); t0 = time.time()
r = m.simulate(t, lambda tt: 200.0)
dpsi = m.Phi(np.full(1, P_I))[0] - m.Phi(r['p_w'])
ref = analytic_dpsi(t, 200.0)
mask = t >= 1e-2
out['small_dd'] = dict(q=200.0, dp_max=float(P_I - r['p_w'].min()), max_rel_err=float(np.max(np.abs(dpsi[mask] / ref[mask] - 1))),
                       err_by_decade={f'{a:g}-{b:g}': float(np.max(np.abs(dpsi[(t >= a) & (t < b)] / ref[(t >= a) & (t < b)] - 1)))
                                      for a, b in [(1e-3, 1e-2), (1e-2, 1e-1), (1e-1, 1), (1, 10), (10, 101)]},
                       sec=time.time() - t0, cells=m.res.grid.n)
print('small drawdown', out['small_dd'])
# 2. large drawdown, where mu c_g changes along the test
r2 = case().simulate(t, lambda tt: 3000.0)
d2 = case().Phi(np.full(1, P_I))[0] - case().Phi(r2['p_w'])
ref2 = analytic_dpsi(t, 3000.0)
out['large_dd'] = dict(q=3000.0, dp_max=float(P_I - r2['p_w'].min()), max_rel_err_psi=float(np.max(np.abs(d2[mask] / ref2[mask] - 1))))
print('large drawdown', out['large_dd'])
# 3. non-Darcy flow, where the radial-flow offset equals D q in skin units
for D in [0.0, 1e-4]:
    rr = case(D=D).simulate(t, lambda tt: 3000.0)
    out[f'nd_{D:g}'] = rr['p_w'].tolist()
dS = (case().Phi(np.array(out['nd_0']))[-1] - case().Phi(np.array(out['nd_0.0001']))[-1]) / (1422.0 * 3000.0 * (T_F + 459.67) / (K * H))
out['non_darcy'] = dict(D=1e-4, q=3000.0, skin_offset=float(dS), expected=1e-4 * 3000.0)
print('non-Darcy skin offset', out['non_darcy'])
# 4. gamma -> 0
rg = case(gamma=1e-9).simulate(t, lambda tt: 3000.0)
out['gamma0_max_psi'] = float(np.max(np.abs(rg['p_w'] - np.array(out['nd_0']))))
print('gamma->0', out['gamma0_max_psi'])
# 5. grid convergence at the small drawdown
for dmin in [8.0, 4.0, 1.0]:
    rr = case(dmin=dmin).simulate(t, lambda tt: 200.0)
    dd = case(dmin=dmin).Phi(np.full(1, P_I))[0] - case(dmin=dmin).Phi(rr['p_w'])
    out[f'grid_{dmin:g}'] = float(np.max(np.abs(dd[mask] / ref[mask] - 1)))
    print('grid', dmin, out[f'grid_{dmin:g}'])
for k_ in ['nd_0', 'nd_0.0001']: out.pop(k_)
json.dump(out, open(RESULTS / "gas_verify.json", "w"), indent=1)
