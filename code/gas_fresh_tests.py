"""
Second test set of the parametric gas ROM (Sec. 5.3). The dimension r = 14 and the ridge parameters
were fixed by the validation rule after the first test set had been seen. Here 24 new tests are
drawn from the same box with a new seed, four cases per gas with a multi-rate buildup and a step-down
schedule, and the frozen model is evaluated on them. Writes data/results/gas_fresh_tests.json.
"""
import json, time
import numpy as np
import gas_param as G
from gaslift import LiftedGas, poly_y, param_fit
from progress import Progress
from paths import RESULTS

R, LAM = 14, G.LAMS[0]
SEED = 2026


def main():
    rng = np.random.default_rng(11)          # training cases as in gas_param.py
    train = [G.sample(rng, g) for g in G.GASES for _ in range(4)]
    fresh_rng = np.random.default_rng(SEED)
    fresh = [G.sample(fresh_rng, g) for g in G.GASES for _ in range(4)]
    bar = Progress("gas fresh tests", 2 * len(train) + 2 * len(fresh))
    tr = []
    for i, c in enumerate(train):
        for sn in ('DD-BU', 'MR'):
            gm, t, qf, r = G.run(c, sn, True, f"train{i}_{sn}")
            lg = LiftedGas(gm); Y, _ = lg.lift(r['p'])
            tr.append(dict(c=c, lg=lg, Y=Y)); bar.step()
    y_lo = 1.15 * min(x['Y'].min() for x in tr)
    V = np.linalg.svd(np.hstack([x['Y'] for x in tr]), full_matrices=False)[0][:, :R]
    qrng = np.random.default_rng(1)
    blocks = []
    for x in tr:
        lg, k = x['lg'], x['c']['k']
        s = (k / G.K_REF) / lg.a_i
        c3, _ = poly_y(lg, y_lo, 3)
        Yh = V.T @ x['Y']; sc = np.abs(Yh).max(axis=1, keepdims=True)
        for amp in (0.0, 0.05):
            Qy = Yh + (amp * sc * qrng.standard_normal(Yh.shape) if amp else 0)
            blocks.append((Qy, V.T @ lg.interior_rhs(V @ Qy), s, c3))
    prom = param_fit(V, blocks, G.K_REF, y_lo, 3, LAM)
    out = dict(r=R, lam=list(LAM), seed=SEED, y_lo=float(y_lo), cases=fresh, tests=[])
    for i, c in enumerate(fresh):
        for sn in ('MR-BU', 'SD'):
            gm, t, qf, r = G.run(c, sn, True, f"fresh{i}_{sn}")
            lg = LiftedGas(gm)
            ymin = float(lg.lift(r['p'])[0].min())
            pi = G.GASES[c['gas']][2]
            t0 = time.time(); s_ = prom.at(lg, c['k']).simulate(t, qf); sec = time.time() - t0
            e = G.err(s_['p_w'], r['p_w'], pi) if s_ is not None else None
            ea = float(np.max(np.abs(s_['p_w'] - r['p_w']))) if s_ is not None else None
            out['tests'].append(dict(gas=c['gas'], sched=sn, err=e, err_psi=ea, dp=float(pi - r['p_w'].min()),
                                     y_min=ymin, inside=bool(ymin >= y_lo), sec=sec, fom_sec=r['sec']))
            print(i, sn, c['gas'], f"err {e:.4f}%  {ea:.3f} psi  y_min {ymin:.4f}", flush=True)
            bar.step()
    e = np.array([x['err'] for x in out['tests']], float)
    out['summary'] = dict(median=float(np.median(e)), max=float(e.max()),
                          max_psi=float(max(x['err_psi'] for x in out['tests'])),
                          all_inside=bool(all(x['inside'] for x in out['tests'])))
    print('summary', out['summary'], flush=True)
    json.dump(out, open(RESULTS / "gas_fresh_tests.json", 'w'), indent=1, default=float)


if __name__ == "__main__":
    main()
