"""
Wall-clock time of the parametric liquid ROM (r = 14) on the 24 tests of Sec. 4.1 (Fig. 7 and Table 1).
Each test is run three times and the median is kept. The BHP error is compared with
liquid_param_study.json as a check. Writes data/results/liquid_rom_timing.json.
"""
import time, json, glob
from pathlib import Path
import numpy as np
from liquid_runs import TRAIN, K_REF, G_REF, B, P_INIT
from liquid_param_runs import make_case_sc
from lifted import lifted_K, lifted_rhs
from opinf import pod_basis, reduce, fit_param
from paths import RUNS as DAT, RESULTS

n = int(np.load(DAT / "geometry.npz")['n'])
R, EPS = 14, 0.1
rng = np.random.default_rng(0)
WIC, KC = {}, {}
def theta(S, C):
    if S not in WIC:
        res, well = make_case_sc(K_REF, G_REF, S, 0.003); WIC[S] = well.WI0(res)
    return np.array([WIC[S], WIC[S] / C])
def K_of(S, C):
    if (S, C) not in KC:
        res, well = make_case_sc(K_REF, G_REF, S, C); KC[(S, C)] = lifted_K(res, well)[0]
    return KC[(S, C)]

runs = [(np.load(DAT / f"{k}.npz"), 2.0, 0.003) for k in TRAIN]
runs += [(np.load(f), float(np.load(f)['S']), float(np.load(f)['C'])) for f in sorted(glob.glob(str(DAT / "pd_*.npz")))]
V, _ = pod_basis([x['Z'] for x, _, _ in runs], R, n)
Vb = np.zeros((n + 1, R + 1)); Vb[:n, :R] = V; Vb[n, R] = 1.0
Zh = [reduce(x['Z'], V) for x, _, _ in runs]
sd = np.std(np.hstack(Zh), axis=1, keepdims=True)
Zs, dZ, ts, ws, th = [], [], [], [], []
for (x, S, C), z in zip(runs, Zh):
    for zz in (z, z + EPS * sd * rng.standard_normal(z.shape)):
        Zs.append(zz); dZ.append(Vb.T @ lifted_rhs(K_of(S, C), Vb @ zz, x['w']))
        ts.append(x['t']); ws.append(x['w']); th.append(theta(S, C))
prom = fit_param(Zs, ts, ws, th, theta(2.0, 0.003), 1e-14, 1e-14, 0.0, dZ_list=dZ)

def run(d, S, C):
    rom = prom.at(theta(S, C))
    k, g = float(d['k']), float(d['gamma'])
    t_ref = d['t'] * k / K_REF
    w_ref = g * d['q'] * B / C * K_REF / k
    Zr = rom.simulate(t_ref, lambda s: w_ref[min(np.searchsorted(t_ref, s - 1e-12), len(t_ref) - 1)])
    pw = P_INIT + np.log1p(np.clip(Zr[-1], -0.999, None)) / g
    return np.max(np.abs(pw - d['p_w'])) / np.max(P_INIT - d['p_w'])

ref = {x['case']: x['param'] for x in json.load(open(RESULTS / "liquid_param_study.json"))['tests']}
files = sorted(glob.glob(str(DAT / "te_*.npz"))) + sorted(glob.glob(str(DAT / "pt_*.npz")))
rows = []
for f in files:
    d = np.load(f); name = Path(f).stem
    S, C = (float(d['S']), float(d['C'])) if name.startswith('pt_') else (2.0, 0.003)
    secs = []
    for _ in range(3):
        t0 = time.perf_counter(); e = run(d, S, C); secs.append(time.perf_counter() - t0)
    rows.append(dict(case=name, sec=float(np.median(secs)), err=float(e), err_param_study=ref.get(name)))
    print(f"  {name:24s} {rows[-1]['sec']:.3f} s   error {100*e:.4f} %  (study {100*ref.get(name, np.nan):.4f} %)", flush=True)
s = np.array([r['sec'] for r in rows])
json.dump(dict(r=R, min=s.min(), median=float(np.median(s)), max=s.max(), runs=rows), open(RESULTS / "liquid_rom_timing.json", "w"), indent=1)
print(f"done: {s.min():.3f}-{s.max():.3f} s, median {np.median(s):.3f} s")
