"""
Gas ROMs on one gas and one parameter set (Sec. 5.3): the conventional gas with k = 5 mD, S = 2,
D = 2e-4 d/Mscf, V_w = 50 ft^3 and gamma = 0, trained on three schedules and tested on two others.
The ROMs share the POD basis of the lifted cell states:
  galerkin   Galerkin projection of the model with the cubic potential
  reproj     operator inference on re-projected and perturbed queries
  snapshot   operator inference on backward differences of the snapshots
  lin_p      linear operator inference in pressure, dp/dt = A p + B q
The error is max |p_w - p_w FOM| / max drawdown in percent.
Writes data/results/gas_single_case.json and gas_single_case_curves.npz.
"""
import json, time
import numpy as np
import fom
from gaspvt import GasPVT
from gasfom import GasModel
from gaslift import LiftedGas, galerkin, opinf_fit
from opinf import _ridge
from progress import Progress

from paths import RESULTS
PHI, H, RW, L_RES = 0.15, 50.0, 0.35, 20000.0
GG, T_F, P_I, K, S, D, VW = 0.65, 200.0, 5000.0, 5.0, 2.0, 2e-4, 50.0
TRAIN = [([6000.0], [], 150.0), ([4000.0, 0.0], [30.0], 150.0), ([3000.0, 7000.0], [20.0], 120.0)]
TEST = {'MR-BU': ([2000.0, 4000.0, 6000.0, 0.0], [24.0, 48.0, 72.0], 200.0),
        'DD-BU': ([5000.0, 1000.0, 0.0], [10.0, 60.0], 150.0)}
RS = [4, 6, 8, 10, 12, 14]


def model():
    pvt = GasPVT(GG, T_F, p_max=15000)
    e = fom.refined_axis(L_RES, L_RES / 2, d_min=2.0, growth=1.25, d_max=500.0)
    g = fom.Grid(e, e, H)
    res = fom.Reservoir(g, K, PHI, 1.0, 1.0, P_I)
    well = fom.Well(g.cell_at(L_RES / 2, L_RES / 2), RW, S, 0.0, 1.0)
    return GasModel(res, well, pvt, P_I, D=D, Vw_ft3=VW)


def times(tch, tend):
    return fom.times_with_changes(fom.log_times(1e-3, tend, 150), tch, n_after=80, dt_min=1e-3)


def err(pw, ref):
    return float(100 * np.max(np.abs(pw - ref)) / np.max(P_I - ref))


def main():
    gm = model(); lg = LiftedGas(gm)
    bar = Progress("gas ROM, one case", len(TRAIN) + len(TEST) + len(RS))
    tr = []
    for rates, tch, tend in TRAIN:
        t = times(tch, tend); qf = fom.schedule(rates, tch)
        r = gm.simulate(t, qf, keep_states=True)
        Y, yw = lg.lift(r['p'])
        tr.append(dict(t=t, q=np.array([qf(x) for x in t]), Y=Y, yw=yw, P=r['p']))
        bar.step()
    te = {}
    for name, (rates, tch, tend) in TEST.items():
        t = times(tch, tend); t0 = time.time()
        r = gm.simulate(t, fom.schedule(rates, tch))
        te[name] = dict(t=t, qf=fom.schedule(rates, tch), pw=r['p_w'], sec=time.time() - t0)
        bar.step()
    p_lo = min(x['P'].min() for x in tr) - 100
    out = dict(cells=gm.res.grid.n, p_lo=float(p_lo), fom_sec={k: v['sec'] for k, v in te.items()}, poly={}, r={})
    for deg in (2, 3):
        c, e = lg.poly(p_lo, deg)
        out['poly'][deg] = dict(coef=c.tolist(), max_rel_err=e)
    coef3 = np.array(out['poly'][3]['coef'])
    Yall = np.hstack([x['Y'] for x in tr])
    U, sv, _ = np.linalg.svd(Yall, full_matrices=False)
    out['sv'] = (sv[:30] / sv[0]).tolist()
    rng = np.random.default_rng(0)
    curves = {}
    for r_ in RS:
        V = U[:, :r_]
        res_r = {}
        roms = {'galerkin': galerkin(lg, V, coef3)}
        # known well term in reduced coordinates, per sample
        def known(x, Yh):
            qs = x['q']; Wg = lg.W * np.array([gm.g(v) for v in qs])
            qsf = Wg * (lg.Phi_c(x['Y'][lg.c]) - lg.Phi_w(x['yw']))
            return -np.outer(V[lg.c] / (lg.mc * lg.a_i), qsf)
        # re-projection: queries at the projected and perturbed projected states
        Yq, Dq = [], []
        for x in tr:
            Yh = V.T @ x['Y']
            sc = np.abs(Yh).max(axis=1, keepdims=True)
            for amp in (0.0, 0.05, 0.05):
                Q = Yh + (amp * sc * rng.standard_normal(Yh.shape) if amp else 0)
                Yq.append(Q); Dq.append(V.T @ lg.interior_rhs(V @ Q))
        for deg in (2, 3):
            roms[f'reproj{deg}'] = opinf_fit(lg, V, Yq, Dq, deg=deg)
        # snapshot OpInf: backward differences, the known well term moved to the left
        Ys, Ds = [], []
        for x in tr:
            Yh = V.T @ x['Y']; dt = np.diff(x['t']) / 24.0
            dY = (Yh[:, 1:] - Yh[:, :-1]) / dt - known(x, Yh)[:, 1:]
            Ys.append(Yh[:, 1:]); Ds.append(dY)
        roms['snapshot3'] = opinf_fit(lg, V, Ys, Ds, deg=3)
        for name, x in te.items():
            for rn, rom in roms.items():
                t0 = time.time(); s = rom.simulate(x['t'], x['qf']); sec = time.time() - t0
                res_r.setdefault(rn, {})[name] = (err(s['p_w'], x['pw']) if s is not None else None, sec)
                if r_ == 10 and s is not None:
                    curves[f'{rn}_{name}'] = s['p_w']
        # linear OpInf in pressure: x = [V_p^T (p - p_i); p_w - p_i], dx/dt = A x + B q
        Pall = np.hstack([x['P'][:-1] - P_I for x in tr])
        Vp = np.linalg.svd(Pall, full_matrices=False)[0][:, :r_]
        Xs, Ds_, Qs = [], [], []
        for x in tr:
            X = np.vstack([Vp.T @ (x['P'][:-1] - P_I), x['P'][-1] - P_I]); dt = np.diff(x['t']) / 24.0
            Xs.append(X[:, 1:]); Ds_.append((X[:, 1:] - X[:, :-1]) / dt); Qs.append(x['q'][1:])
        F = np.vstack([np.hstack(Xs), np.hstack(Qs)[None]]).T
        scl = np.linalg.norm(F, axis=0)
        O = _ridge(F / scl, np.hstack(Ds_).T, np.full(F.shape[1], 1e-8)) / scl
        A, B = O[:, :-1], O[:, -1]
        for name, x in te.items():
            z = np.zeros(r_ + 1); tp = 0.0; pw = []
            Iz = np.eye(r_ + 1)
            for tt in x['t']:
                dt = (tt - tp) / 24.0; z = np.linalg.solve(Iz - dt * A, z + dt * B * x['qf'](tt)); tp = tt
                pw.append(P_I + z[-1])
            pw = np.array(pw)
            ok = np.all(np.isfinite(pw))
            res_r.setdefault('lin_p', {})[name] = (err(pw, x['pw']) if ok else None, 0.0)
            if r_ == 10:
                curves[f'lin_p_{name}'] = pw
        out['r'][r_] = res_r
        print(r_, json.dumps({k: {n: (None if v[0] is None else round(v[0], 3)) for n, v in d.items()} for k, d in res_r.items()}), flush=True)
        json.dump(out, open(RESULTS / "gas_single_case.json", 'w'), indent=1)
        bar.step()
    np.savez(RESULTS / "gas_single_case_curves.npz", **{f't_{k}': v['t'] for k, v in te.items()},
             **{f'fom_{k}': v['pw'] for k, v in te.items()}, **curves)


if __name__ == "__main__":
    main()
