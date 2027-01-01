"""
Parametric gas ROM (Secs. 4.2 and 5.3). One set of geometric operators (A1, H2, G3) on one POD basis
covers k, S, D, the wellbore volume, gamma and the gas (gravity, temperature, initial pressure). k and
the gas enter through s = (k/k_ref)/a_i and the coefficients c_j of the potential, and S, D and the
storage through the exact well term.

Three gases: conventional (0.65, 200 F, 5000 psia), geopressured (0.70, 282 F, 11,600 psia) and low
pressure (0.60, 150 F, 2500 psia). Training on 12 cases x 2 schedules, validation on 3 cases and
tests on 12 held-out cases x 2 schedules, all drawn at random in the box. FOM runs are kept in
data/runs/gas_param_cache. Writes data/results/gas_param.json.
"""
import json, time
import numpy as np
import fom
from gaspvt import GasPVT
from gasfom import GasModel
from gaslift import LiftedGas, poly_y, param_fit, param_galerkin
from progress import Progress

from paths import RUNS as DATA, RESULTS
CACHE = DATA / "gas_param_cache"; CACHE.mkdir(exist_ok=True)
PHI, H, RW, L_RES, K_REF = 0.15, 50.0, 0.35, 20000.0, 10.0
GASES = {'conv': (0.65, 200.0, 5000.0, 700.0), 'geo': (0.70, 282.0, 11600.0, 900.0), 'low': (0.60, 150.0, 2500.0, 200.0)}
SCHED = {  # relative rates, change times (hr), end (hr)
    'DD-BU': ([1.0, 0.0], [50.0], 200.0),
    'MR':    ([0.5, 1.0, 0.25, 0.0], [20.0, 40.0, 80.0], 200.0),
    'MR-BU': ([1 / 3, 2 / 3, 1.0, 0.0], [24.0, 48.0, 72.0], 200.0),
    'SD':    ([1.0, 0.4, 0.0], [10.0, 60.0], 150.0),
}
RS = [8, 10, 12, 14, 16]
LAMS = [(1e-10, 1e-8, 1e-6), (1e-9, 1e-7, 1e-5), (1e-8, 1e-6, 1e-4), (1e-7, 1e-5, 1e-3)]
PVT = {g: GasPVT(v[0], v[1], p_max=15000) for g, v in GASES.items()}
GRID = None


def sample(rng, gas):
    k = float(np.exp(rng.uniform(np.log(1.0), np.log(50.0))))
    return dict(gas=gas, k=k, S=float(rng.uniform(0.0, 8.0)), nd=float(rng.uniform(0.0, 3.0)),
                Vw=float(np.exp(rng.uniform(np.log(20.0), np.log(300.0)))), gamma=float(rng.uniform(0.0, 1e-4)),
                u=float(rng.uniform(0.6, 1.4)))


def build(c):
    global GRID
    if GRID is None:
        e = fom.refined_axis(L_RES, L_RES / 2, d_min=2.0, growth=1.25, d_max=500.0)
        GRID = fom.Grid(e, e, H)
    gg, T, pi, f = GASES[c['gas']]
    res = fom.Reservoir(GRID, c['k'], PHI, 1.0, 1.0, pi)
    well = fom.Well(GRID.cell_at(L_RES / 2, L_RES / 2), RW, c['S'], 0.0, 1.0)
    Q = f * c['k'] * c['u']
    gm = GasModel(res, well, PVT[c['gas']], pi, gamma=c['gamma'], D=c['nd'] / Q, Vw_ft3=c['Vw'])
    return gm, Q


def run(c, sname, keep, tag):
    fn = CACHE / f"{tag}.npz"
    gm, Q = build(c)
    rel, tch, tend = SCHED[sname]
    t = fom.times_with_changes(fom.log_times(1e-3, tend, 150), tch, n_after=80, dt_min=1e-3)
    qf = fom.schedule([Q * x for x in rel], tch)
    if fn.exists():
        z = np.load(fn)
        r = dict(p_w=z['p_w'].astype(float), sec=float(z['sec']))
        if keep:
            r['p'] = z['p'].astype(float)
    else:
        t0 = time.time()
        r = gm.simulate(t, qf, keep_states=keep)
        r['sec'] = time.time() - t0
        np.savez(fn, p_w=r['p_w'], sec=r['sec'], **({'p': r['p'].astype(np.float32)} if keep else {}))
    return gm, t, qf, r


def err(pw, ref, pi):
    return float(100 * np.max(np.abs(pw - ref)) / np.max(pi - ref))


def main():
    rng = np.random.default_rng(11)
    train = [sample(rng, g) for g in GASES for _ in range(4)]
    val = [sample(rng, g) for g in GASES]
    test = [sample(rng, g) for g in GASES for _ in range(4)]
    bar = Progress("parametric gas ROM", 2 * len(train) + len(val) + 2 * len(test) + len(RS))
    tr = []
    for i, c in enumerate(train):
        for sn in ('DD-BU', 'MR'):
            gm, t, qf, r = run(c, sn, True, f"train{i}_{sn}")
            lg = LiftedGas(gm)
            Y, yw = lg.lift(r['p'])
            tr.append(dict(c=c, lg=lg, Y=Y, t=t))
            bar.step()
    ev = {}
    for setname, cases, scheds in (('val', val, ('MR-BU',)), ('test', test, ('MR-BU', 'SD'))):
        ev[setname] = []
        for i, c in enumerate(cases):
            for sn in scheds:
                gm, t, qf, r = run(c, sn, False, f"{setname}{i}_{sn}")
                ev[setname].append(dict(c=c, s=sn, lg=LiftedGas(gm), t=t, qf=qf, pw=r['p_w'], sec=r['sec'],
                                        pi=GASES[c['gas']][2]))
                bar.step()
    y_min = min(x['Y'].min() for x in tr)
    y_lo = 1.15 * y_min
    out = dict(train=train, val=val, test=test, y_min_train=float(y_min), y_lo=float(y_lo), poly_err={}, r={})
    for g in GASES:
        lgg = [x['lg'] for x in tr if x['c']['gas'] == g]
        out['poly_err'][g] = max(poly_y(l, y_lo)[1] for l in lgg)
    Yall = np.hstack([x['Y'] for x in tr])
    U, sv, _ = np.linalg.svd(Yall, full_matrices=False)
    out['sv'] = (sv[:40] / sv[0]).tolist()
    del Yall
    qrng = np.random.default_rng(1)
    for r_ in RS:
        V = U[:, :r_]
        blocks = []
        for x in tr:
            lg, k = x['lg'], x['c']['k']
            s = (k / K_REF) / lg.a_i
            c3, _ = poly_y(lg, y_lo, 3)
            Yh = V.T @ x['Y']
            sc = np.abs(Yh).max(axis=1, keepdims=True)
            for amp in (0.0, 0.05):
                Qy = Yh + (amp * sc * qrng.standard_normal(Yh.shape) if amp else 0)
                blocks.append((Qy, V.T @ lg.interior_rhs(V @ Qy), s, c3))
        res_r = dict(val={}, test={})
        roms = {f'opinf_l{j}': param_fit(V, blocks, K_REF, y_lo, 3, lam) for j, lam in enumerate(LAMS)}
        roms['opinf_quad'] = param_fit(V, [(a, b, s, c[:2]) for a, b, s, c in blocks], K_REF, y_lo, 2, LAMS[0][:2])
        roms['galerkin'] = param_galerkin(tr[0]['lg'], tr[0]['c']['k'], V, K_REF, y_lo)
        for setname in ('val', 'test'):
            for x in ev[setname]:
                for rn, prom in roms.items():
                    if setname == 'test' and rn.startswith('opinf_l') and rn != res_r.get('best'):
                        continue
                    rom = prom.at(x['lg'], x['c']['k'])
                    t0 = time.time(); s_ = rom.simulate(x['t'], x['qf']); sec = time.time() - t0
                    e = err(s_['p_w'], x['pw'], x['pi']) if s_ is not None else None
                    res_r[setname].setdefault(rn, []).append(dict(err=e, sec=sec, fom_sec=x['sec'], gas=x['c']['gas'], sched=x['s'],
                                                                  dp=float(x['pi'] - x['pw'].min())))
            if setname == 'val':
                score = {rn: max((v['err'] if v['err'] is not None else 1e9) for v in L) for rn, L in res_r['val'].items() if rn.startswith('opinf_l')}
                res_r['best'] = min(score, key=score.get)
        out['r'][r_] = res_r
        summ = {rn: (max((v['err'] if v['err'] is not None else np.inf) for v in L)) for rn, L in res_r['test'].items()}
        print(r_, res_r['best'], json.dumps({k: round(v, 4) for k, v in summ.items()}), flush=True)
        json.dump(out, open(RESULTS / "gas_param.json", 'w'), indent=1, default=float)
        bar.step()
    if r_ == RS[-1]:
        np.savez(DATA / 'gas_param_basis.npz', U=U[:, :max(RS)].astype(np.float32), sv=sv)


if __name__ == "__main__":
    main()
