"""
Curves for the figures that the studies store only as numbers: the simulator against the
pseudo-pressure solution and the non-Darcy offset (Fig. 4), the FOM and the parametric ROM on two
held-out tests (Fig. 12), the observed BHP with the ROM and classical fits (Fig. 13), and the FOM at
the two field estimates (Fig. 14). Writes data/results/gas_figdata.npz.
"""
import json
import numpy as np
import fom
from gaspvt import GasPVT
from gasfom import GasModel
from gaslift import LiftedGas
from analytic import pwD
import gas_param as GP
import gas_inversion as GI
from gas_classical import classical_dpsi
import field_buildup as F
from progress import Progress

from paths import RESULTS
out = {}
bar = Progress("figure data", 5)

# verification, as in gas_verify.py
PHI, H, RW, T_F, GG, P_I, K, S = 0.18, 50.0, 0.35, 200.0, 0.65, 5000.0, 10.0, 2.0
pvt = GasPVT(GG, T_F, p_max=15000)


def vcase(D=0.0):
    e = fom.refined_axis(20000.0, 10000.0, d_min=2.0, growth=1.25, d_max=500.0)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, K, PHI, 1.0, 1.0, P_I)
    well = fom.Well(g.cell_at(10000.0, 10000.0), RW, S, 0.0, 1.0)
    return GasModel(res, well, pvt, P_I, D=D, Vw_ft3=50.0)


t = fom.log_times(1e-3, 100.0, 120)
mu, cg, Tr = pvt.at('mu', P_I), pvt.at('cg', P_I), T_F + 459.67
CD = 0.8936 * (50.0 / 5.614583 * cg) / (PHI * cg * H * RW ** 2)
pd = pwD(0.0002637 * K * t / (PHI * mu * cg * RW ** 2), CD, S)
out['v_t'] = t
for q in (200.0, 3000.0):
    m = vcase(); r = m.simulate(t, lambda tt: q)
    out[f'v_fom_{q:g}'] = m.Phi(np.full(1, P_I))[0] - m.Phi(r['p_w'])
    out[f'v_ana_{q:g}'] = 1422.0 * q * Tr / (K * H) * pd
    out[f'v_pw_{q:g}'] = r['p_w']
m = vcase(1e-4); out['v_pw_nd'] = m.simulate(t, lambda tt: 3000.0)['p_w']
bar.step()

# held-out tests and inversion example with the parametric ROM
prom, r_, best = GI.fit_rom()
gp = json.load(open(RESULTS / "gas_param.json"))
rng = np.random.default_rng(11)
_ = [GP.sample(rng, g) for g in GP.GASES for _ in range(4)]
_ = [GP.sample(rng, g) for g in GP.GASES]
test = [GP.sample(rng, g) for g in GP.GASES for _ in range(4)]
for name, i, sn in (('conv', 0, 'MR-BU'), ('geo', 4, 'SD')):
    c = test[i]
    gm, tt, qf, r = GP.run(c, sn, False, f"test{i}_{sn}")
    s = prom.at(LiftedGas(gm), c['k']).simulate(tt, qf)
    out[f'test_{name}_t'], out[f'test_{name}_fom'], out[f'test_{name}_rom'] = tt, r['p_w'], s['p_w']
    out[f'test_{name}_q'] = np.array([qf(x) for x in tt])
bar.step()
inv = json.load(open(RESULTS / "gas_inversion.json"))
tc = GI.TRUTH['geo']
gm, tt, qf, r = GP.run(tc, 'MR-BU', False, "inv_geo_MR-BU")
obs = r['p_w'] + GI.SIGMA * np.random.default_rng(99).standard_normal(len(tt))
e = inv['cases']['geo_MR-BU_noisy']['rom']['est']
_, Q = GP.build(tc)
ce = dict(gas='geo', k=e['k'], S=e['S'], nd=e['nd'], Vw=e['Vw'], gamma=e['gamma'], u=Q / (GP.GASES['geo'][3] * e['k']))
gr, _ = GP.build(ce)
out['inv_t'], out['inv_obs'], out['inv_true'] = tt, obs, r['p_w']
out['inv_rom'] = prom.at(LiftedGas(gr), ce['k']).simulate(tt, qf)['p_w']
cl = inv['cases']['geo_MR-BU_noisy']['classical']
pv = GP.PVT['geo']; pi = GP.GASES['geo'][2]
C_true = tc['Vw'] / 5.614583 * pv.at('cg', pi)
rel, tch, _ = GP.SCHED['MR-BU']
dpsi = classical_dpsi(tt, tc['k'] * (1 + cl['rel_k']), tc['S'] + cl['dS'], (tc['nd'] + cl['dnd']) / Q,
                      C_true * (1 + cl['rel_C']), [Q * x for x in rel], tch, pv, pi, GP.GASES['geo'][1])
out['inv_classical'] = np.interp(pv.at('psi', pi) - dpsi, pv.psi, pv.p)
out['inv_q'] = np.array([qf(x) for x in tt])
bar.step()

# field, FOM at the full-record and late-time estimates
fl = json.load(open(RESULTS / "field_buildup.json"))
fb = min(fl['fits'], key=lambda f: f['rms'])['est']
la = json.load(open(RESULTS / "field_late_fit.json"))
lb = min(la['fits'], key=lambda f: f['rms'])['est']
out['f_t'] = F.T_SIM
for name, est in (('full', fb), ('late', lb), ('late_g0', la['profile'][0]['est'])):
    out[f'f_{name}'] = F.build(est).simulate(F.T_SIM, F.QF)['p_w']
    bar.step(note=name)
np.savez(RESULTS / "gas_figdata.npz", **out)
