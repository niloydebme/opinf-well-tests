"""
Two checks of Sec. 5.2. Writes data/results/reprojection_checks.json.
1. Re-projected OpInf at the fixed (S, C) = (2, 0.003), with and without the perturbed queries:
   relative deviation of the learned [A H] from the POD-Galerkin operators, and the validation error.
2. The multi-rate test at k0 = 20 mD and gamma = 1e-3 1/psi: implicit Euler in z (lifted FOM)
   against implicit Euler in p (the test truth), as a fraction of the maximum drawdown, beside the
   error of the parametric ROM on that test.
"""
import json
import numpy as np
from liquid_runs import TRAIN, K_REF, G_REF, B, P_INIT, C, TESTS, make_case, nodes
from fom import schedule
from lifted import lifted_K, lifted_rhs, simulate_lifted, w_input
from opinf import pod_basis, reduce, fit, galerkin

from paths import RUNS as DAT, RESULTS
n = int(np.load(DAT / "geometry.npz")['n'])
base = [np.load(DAT / f"{k}.npz") for k in TRAIN]
va = np.load(DAT / "va_mr.npz")
res, well = make_case(K_REF, G_REF); K, _ = lifted_K(res, well)
R, EPS = [6, 10, 14, 18, 24], 0.1


def bhp_err(rom, d):
    Zh = rom.simulate(d['t'], lambda s: d['w'][min(np.searchsorted(d['t'], s - 1e-12), len(d['t']) - 1)])
    if Zh is None: return None
    pw = P_INIT + np.log1p(np.clip(Zh[-1], -0.999, None)) / G_REF
    pt = P_INIT + np.log1p(d['Z'][-1]) / G_REF
    return float(np.max(np.abs(pw - pt)) / np.max(P_INIT - pt))


def queries(V, perturb, rng):
    r = V.shape[1]
    Vb = np.zeros((n + 1, r + 1)); Vb[:n, :r] = V; Vb[n, r] = 1.0
    Zh = [reduce(x['Z'], V) for x in base]
    sd = np.std(np.hstack(Zh), axis=1, keepdims=True)
    Zs, dZ, ts, ws = [], [], [], []
    for x, z in zip(base, Zh):
        for zz in ((z, z + EPS * sd * rng.standard_normal(z.shape)) if perturb else (z,)):
            Zs.append(zz); dZ.append(Vb.T @ lifted_rhs(K, Vb @ zz, x['w'])); ts.append(x['t']); ws.append(x['w'])
    return Zs, dZ, ts, ws


out = dict(check1={}, check2={})
Zb = [x['Z'] for x in base]
for r in R:
    V, _ = pod_basis(Zb, r, n)
    g = galerkin(K, V); Og = np.hstack([g.A, g.H])
    row = dict(galerkin_valid=bhp_err(g, va))
    for perturb in (False, True):
        Zs, dZ, ts, ws = queries(V, perturb, np.random.default_rng(0))
        rom = fit(Zs, ts, ws, 1e-14, 1e-14, 0.0, dZ_list=dZ)
        O = np.hstack([rom.A, rom.H])
        key = 'perturbed' if perturb else 'trajectory_only'
        row[key] = dict(op_dev=float(np.linalg.norm(O - Og) / np.linalg.norm(Og)), valid=bhp_err(rom, va))
    out['check1'][r] = row
    print(f"r={r:2d}  Galerkin {row['galerkin_valid']:.2e}  |  trajectory only: dev {row['trajectory_only']['op_dev']:.1e}, "
          f"valid {row['trajectory_only']['valid']}  |  perturbed: dev {row['perturbed']['op_dev']:.1e}, valid {row['perturbed']['valid']:.2e}", flush=True)

rates, tch, t_end = TESTS['MR-BU']
d = np.load(DAT / "te_MR-BU_k20_g1e-03.npz"); t = d['t']; qf = schedule(rates, tch)
assert np.allclose(t, nodes(tch, t_end))
o = simulate_lifted(K, t, lambda s: w_input(qf(s), G_REF, B, C), keep_states=False)
pz = P_INIT + np.log1p(o['z_w']) / G_REF
dp = np.max(P_INIT - d['p_w'])
ps = json.load(open(RESULTS / "liquid_param_study.json"))
rom_e = [x['param'] for x in ps['tests'] if x['case'] == 'te_MR-BU_k20_g1e-03'][0]
out['check2'] = dict(euler_z_vs_p=float(np.max(np.abs(pz - d['p_w'])) / dp), euler_z_vs_p_psi=float(np.max(np.abs(pz - d['p_w']))),
                     rom_param=float(rom_e), max_drawdown_psi=float(dp))
print("MR-BU k20 g1e-3:", out['check2'])
json.dump(out, open(RESULTS / "reprojection_checks.json", "w"), indent=1)
