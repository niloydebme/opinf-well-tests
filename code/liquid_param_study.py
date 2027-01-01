"""
Liquid ROMs (Sec. 5.2), with k and gamma entering through the scaling and the input.
1. Fixed (S, C) = (2, 0.003): snapshot OpInf on backward differences with the best regularisation,
   re-projected OpInf and POD-Galerkin, validated on the validation run.
2. Parametric re-projected OpInf on all design points, validated on a run at (S, C) = (8, 0.002).
3. Tests against the pressure-form model: the 18 reference tests and the 6 off-design tests.
Writes data/results/liquid_param_study.json.
"""
import time, json, itertools, glob
from pathlib import Path
import numpy as np
from liquid_runs import TRAIN, VALID, K_REF, G_REF, B, P_INIT, nodes
from liquid_param_runs import make_case_sc
from fom import schedule
from lifted import lifted_K, simulate_lifted, w_input, lifted_rhs
from opinf import pod_basis, reduce, fit, fit_param, galerkin
from progress import Progress
from paths import RUNS as DAT, RESULTS

n = int(np.load(DAT / "geometry.npz")['n'])
WI = lambda S: make_case_sc(K_REF, G_REF, S, 0.003)[1].WI0(make_case_sc(K_REF, G_REF, S, 0.003)[0])
WI_CACHE = {}
def theta(S, C):
    if S not in WI_CACHE: WI_CACHE[S] = WI(S)
    return np.array([WI_CACHE[S], WI_CACHE[S] / C])

# validation run of the parametric ROM
VA_SC = (8.0, 0.002)
fva = DAT / "pv_S8_C0.002_va_mr.npz"
if not fva.exists():
    rates, tch, t_end = VALID['va_mr']; t = nodes(tch, t_end); qf = schedule(rates, tch)
    res, well = make_case_sc(K_REF, G_REF, *VA_SC); K, _ = lifted_K(res, well)
    o = simulate_lifted(K, t, lambda s: w_input(qf(s), G_REF, B, VA_SC[1]))
    np.savez(fva, t=t, Z=o['Z'], w=np.array([w_input(qf(s), G_REF, B, VA_SC[1]) for s in t]))

def bhp_err_lifted(rom, d):
    Zh = rom.simulate(d['t'], lambda s: d['w'][min(np.searchsorted(d['t'], s - 1e-12), len(d['t']) - 1)])
    if Zh is None: return np.inf
    pw = P_INIT + np.log1p(np.clip(Zh[-1], -0.999, None)) / G_REF
    pt = P_INIT + np.log1p(d['Z'][-1]) / G_REF
    return np.max(np.abs(pw - pt)) / np.max(P_INIT - pt)

def bhp_err_test(rom, d, C):
    k, g = float(d['k']), float(d['gamma'])
    t_ref = d['t'] * k / K_REF
    w_ref = g * d['q'] * B / C * K_REF / k
    Zh = rom.simulate(t_ref, lambda s: w_ref[min(np.searchsorted(t_ref, s - 1e-12), len(t_ref) - 1)])
    if Zh is None: return np.inf, None
    pw = P_INIT + np.log1p(np.clip(Zh[-1], -0.999, None)) / g
    return np.max(np.abs(pw - d['p_w'])) / np.max(P_INIT - d['p_w']), pw

base = [np.load(DAT / f"{k}.npz") for k in TRAIN]
va = np.load(DAT / "va_mr.npz")
design = [(np.load(f), float(np.load(f)['S']), float(np.load(f)['C'])) for f in sorted(glob.glob(str(DAT / "pd_*.npz")))]
pv = np.load(fva)
ref_tests = sorted(glob.glob(str(DAT / "te_*.npz")))
off_tests = sorted(glob.glob(str(DAT / "pt_*.npz")))

R = [6, 10, 14, 18, 24]
LAM = [1e-10, 1e-8, 1e-6, 1e-4]
EPS = 0.1
rng = np.random.default_rng(0)
KC = {}
def K_of(S, C):
    if (S, C) not in KC:
        res, well = make_case_sc(K_REF, G_REF, S, C); KC[(S, C)] = lifted_K(res, well)[0]
    return KC[(S, C)]

def reprojected_data(runs, V):
    """Projected and perturbed query states with the right-hand side of the lifted model there."""
    r = V.shape[1]
    Vb = np.zeros((n + 1, r + 1)); Vb[:n, :r] = V; Vb[n, r] = 1.0
    Zh = [reduce(x['Z'], V) for x, _, _ in runs]
    sd = np.std(np.hstack(Zh), axis=1, keepdims=True)
    Zs, dZ, ts, ws, th = [], [], [], [], []
    for (x, S, C), z in zip(runs, Zh):
        for zz in (z, z + EPS * sd * rng.standard_normal(z.shape)):
            Zs.append(zz); dZ.append(Vb.T @ lifted_rhs(K_of(S, C), Vb @ zz, x['w']))
            ts.append(x['t']); ws.append(x['w']); th.append(theta(S, C))
    return Zs, dZ, ts, ws, th

bar = Progress('liquid parametric study', len(R) * (len(LAM) ** 2 + 3) + 2 * (len(ref_tests) + len(off_tests)))
out = dict(fixed={}, param={})
base_runs = [(x, 2.0, 0.003) for x in base]

# 1. fixed (S, C)
Zb = [x['Z'] for x in base]
_, sv = pod_basis(Zb, 1, n); en = np.cumsum(sv ** 2) / np.sum(sv ** 2)
print("  POD energy missed, r = 6 10 14 18 24:", " ".join(f"{1 - en[r - 1]:.1e}" for r in R))
fixed_roms = {}
for r in R:
    V, _ = pod_basis(Zb, r, n); Zh = [reduce(x['Z'], V) for x in base]
    bf = np.inf
    for la, lh in itertools.product(LAM, LAM):
        rom = fit(Zh, [x['t'] for x in base], [x['w'] for x in base], la, lh, 0.0)
        bf = min(bf, bhp_err_lifted(rom, va)); bar.step(note=f"fixed r={r} plain")
    Zs, dZ, ts, ws, _ = reprojected_data(base_runs, V)
    rom = fit(Zs, ts, ws, 1e-14, 1e-14, 0.0, dZ_list=dZ); er = bhp_err_lifted(rom, va); bar.step(note=f"fixed r={r} reproj")
    eg = bhp_err_lifted(galerkin(K_of(2.0, 0.003), V), va); bar.step(note=f"fixed r={r} Galerkin")
    fixed_roms[r] = rom
    out['fixed'][r] = dict(plain=bf, reprojected=er, galerkin=eg)
    print(f"  fixed r={r:2d}: plain OpInf {bf:.2e}   re-projected OpInf {er:.2e}   Galerkin {eg:.2e}", flush=True)

# 2. parametric
alltr = base_runs + design
Za = [x['Z'] for x, _, _ in alltr]
th_ref = theta(2.0, 0.003)
param_roms = {}
for r in R:
    V, _ = pod_basis(Za, r, n)
    Zs, dZ, ts, ws, th = reprojected_data(alltr, V)
    prom = fit_param(Zs, ts, ws, th, th_ref, 1e-14, 1e-14, 0.0, dZ_list=dZ)
    e = bhp_err_lifted(prom.at(theta(*VA_SC)), pv); bar.step(note=f"param r={r}")
    param_roms[r] = prom
    out['param'][r] = dict(valid=e)
    print(f"  param r={r:2d}: valid at held-out (S, C) = (8, 0.002): {e:.2e}", flush=True)

# 3. tests, with the smallest r whose validation error is below 1e-4 (else the best)
def pick(d, key):
    ok = [r for r in R if d[r][key] < 1e-4]
    return ok[0] if ok else min(R, key=lambda r: d[r][key])
rf, rp = pick(out['fixed'], 'reprojected'), pick(out['param'], 'valid')
fx, prom = fixed_roms[rf], param_roms[rp]
rows = []
print(f"\n  tests against the pressure-form FOM (max BHP error / max dp); fixed ROM r={rf}, parametric ROM r={rp}")
for f in ref_tests:
    d = np.load(f)
    t0 = time.time(); ef, _ = bhp_err_test(fx, d, 0.003); tf = time.time() - t0; bar.step()
    ep, _ = bhp_err_test(prom.at(theta(2.0, 0.003)), d, 0.003); bar.step()
    rows.append(dict(case=Path(f).stem, fixed=ef, param=ep, rom_seconds=tf))
    print(f"  {Path(f).stem:24s} fixed {100*ef:6.3f} %   parametric {100*ep:6.3f} %   [ROM {tf:.2f} s]", flush=True)
for f in off_tests:
    d = np.load(f); S, C = float(d['S']), float(d['C'])
    bar.step()
    ep, _ = bhp_err_test(prom.at(theta(S, C)), d, C); bar.step()
    rows.append(dict(case=Path(f).stem, param=ep))
    print(f"  {Path(f).stem:24s} off-design S={S:g} C={C:g}:  parametric {100*ep:6.3f} %", flush=True)
out['tests'] = rows
json.dump(out, open(RESULTS / "liquid_param_study.json", "w"), indent=1, default=float)
