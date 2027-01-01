"""
Offline cost of the two parametric models at r = 14 (Sec. 5.3), with the training runs of the full model,
POD, right-hand-side queries and the regression. The 14 liquid training runs are run again and
timed. For the gas the FOM times of the 24 training runs are read from the runs of gas_param.py, and
the other steps are timed here. Writes data/results/offline_timing.json.
"""
import time, json, glob
from pathlib import Path
import numpy as np
from liquid_runs import TRAIN, K_REF, G_REF, B, nodes
from liquid_param_runs import make_case_sc
from fom import schedule
from lifted import lifted_K, simulate_lifted, w_input, lifted_rhs
from opinf import pod_basis, reduce, fit_param

from paths import RUNS as DAT, RESULTS
R = 14
out = dict(r=R)

# liquid
n = int(np.load(DAT / "geometry.npz")['n'])
runs = [(name, 2.0, 0.003) for name in TRAIN]
for f in sorted(glob.glob(str(DAT / "pd_*.npz"))):
    z = np.load(f)
    runs.append((Path(f).stem.split('_', 3)[3], float(z['S']), float(z['C'])))
fom_sec, Zs, data = [], [], []
for name, S, C in runs:
    rates, tch, t_end = TRAIN[name]
    if (S, C) != (2.0, 0.003):
        rates = [q * min(1.0, 9.0 / (7.0 + S)) for q in rates]
    t = nodes(tch, t_end); qf = schedule(rates, tch)
    res, well = make_case_sc(K_REF, G_REF, S, C)
    t0 = time.time()
    K, _ = lifted_K(res, well)
    o = simulate_lifted(K, t, lambda s: w_input(qf(s), G_REF, B, C))
    fom_sec.append(time.time() - t0)
    w = np.array([w_input(qf(s), G_REF, B, C) for s in t])
    Zs.append(o['Z']); data.append((K, t, w, well.WI0(res), C))
    print(f"  liquid {name} S={S:g} C={C:g}: {fom_sec[-1]:.1f} s", flush=True)
t0 = time.time(); V, _ = pod_basis(Zs, R, n); t_pod = time.time() - t0
rng = np.random.default_rng(0)
t0 = time.time()
Vb = np.zeros((n + 1, R + 1)); Vb[:n, :R] = V; Vb[n, R] = 1.0
Zh = [reduce(Z, V) for Z in Zs]
sd = np.std(np.hstack(Zh), axis=1, keepdims=True)
Q, dZ, ts, ws, th = [], [], [], [], []
for (K, t, w, WI, C), z in zip(data, Zh):
    for zz in (z, z + 0.1 * sd * rng.standard_normal(z.shape)):
        Q.append(zz); dZ.append(Vb.T @ lifted_rhs(K, Vb @ zz, w)); ts.append(t); ws.append(w); th.append(np.array([WI, WI / C]))
t_query = time.time() - t0
th_ref = np.array([data[0][3], data[0][3] / 0.003])   # first run is at (S, C) = (2, 0.003)
t0 = time.time(); fit_param(Q, ts, ws, th, th_ref, 1e-14, 1e-14, 0.0, dZ_list=dZ); t_fit = time.time() - t0
out['liquid'] = dict(runs=len(runs), fom_sec=float(sum(fom_sec)), fom_sec_each=[float(x) for x in fom_sec],
                     snapshots=int(sum(Z.shape[1] for Z in Zs)), queries=int(sum(q.shape[1] for q in Q)),
                     pod_sec=t_pod, query_sec=t_query, fit_sec=t_fit)

# gas
import gas_param as G
from gaslift import LiftedGas, poly_y, param_fit
rng = np.random.default_rng(11)
train = [G.sample(rng, g) for g in G.GASES for _ in range(4)]
sec, tr = 0.0, []
t_lift = 0.0
for i, c in enumerate(train):
    for sn in ('DD-BU', 'MR'):
        gm, t, qf, r = G.run(c, sn, True, f"train{i}_{sn}")
        sec += r['sec']
        t0 = time.time(); lg = LiftedGas(gm); Y, _ = lg.lift(r['p']); t_lift += time.time() - t0
        tr.append(dict(c=c, lg=lg, Y=Y))
y_lo = 1.15 * min(x['Y'].min() for x in tr)
t0 = time.time(); U = np.linalg.svd(np.hstack([x['Y'] for x in tr]), full_matrices=False)[0]; V = U[:, :R]; t_pod = time.time() - t0
qrng = np.random.default_rng(1)
t0 = time.time()
blocks = []
for x in tr:
    lg, k = x['lg'], x['c']['k']
    s = (k / G.K_REF) / lg.a_i
    c3, _ = poly_y(lg, y_lo, 3)
    Yh = V.T @ x['Y']; sc = np.abs(Yh).max(axis=1, keepdims=True)
    for amp in (0.0, 0.05):
        Qy = Yh + (amp * sc * qrng.standard_normal(Yh.shape) if amp else 0)
        blocks.append((Qy, V.T @ lg.interior_rhs(V @ Qy), s, c3))
t_query = time.time() - t0
t0 = time.time(); param_fit(V, blocks, G.K_REF, y_lo, 3, G.LAMS[0]); t_fit = time.time() - t0
out['gas'] = dict(runs=len(tr), fom_sec=float(sec), lift_sec=t_lift, snapshots=int(sum(x['Y'].shape[1] for x in tr)),
                  queries=int(sum(b[0].shape[1] for b in blocks)), pod_sec=t_pod, query_sec=t_query, fit_sec=t_fit)

# break-even against the median online saving of the held-out tests
lt = json.load(open(RESULTS / "liquid_fom_timing.json")); lr = json.load(open(RESULTS / "liquid_rom_timing.json"))
gp_tests = json.load(open(RESULTS / "gas_param.json"))['r'][str(R)]['test']['opinf_l0']
gas_save = float(np.median([x['fom_sec'] - x['sec'] for x in gp_tests]))
liq_save = float(lt['median']) - float(lr.get('median', 0.1))
for key, save in (('liquid', liq_save), ('gas', gas_save)):
    d = out[key]
    d['offline_sec'] = d['fom_sec'] + d['pod_sec'] + d['query_sec'] + d['fit_sec'] + d.get('lift_sec', 0.0)
    d['median_saving_sec'] = save
    d['break_even_runs'] = d['offline_sec'] / save
    print(key, json.dumps({k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items() if k != 'fom_sec_each'}), flush=True)
json.dump(out, open(RESULTS / "offline_timing.json", "w"), indent=1)
