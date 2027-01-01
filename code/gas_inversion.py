"""
Inversion of gas tests with the parametric gas ROM (Sec. 5.3). One case per gas (conventional,
geopressured with stress sensitivity, low pressure), each with a drawdown and buildup and a
multi-rate test with buildup. The unknowns k, S, the non-Darcy D, the wellbore volume and gamma are
fitted to the BHP by least squares (TRF) from an uninformed start, without noise and with 1 psi
noise. The classical fit of gas_classical.py, started at the truth and without gamma, is the
reference. The parametric ROM is refitted from the runs of gas_param.py at the r and regularisation
selected there. Writes data/results/gas_inversion.json.
"""
import json, time
import numpy as np
from scipy.optimize import least_squares
import gas_param as GP
from gas_param import GASES, PVT, K_REF, build, run
from gaslift import LiftedGas, poly_y, param_fit
from gas_classical import classical_dpsi
from progress import Progress

from paths import RESULTS
TRUTH = {
    'conv': dict(gas='conv', k=5.0, S=3.0, nd=1.5, Vw=80.0, gamma=0.0, u=1.0),
    'geo':  dict(gas='geo', k=20.0, S=2.0, nd=1.0, Vw=150.0, gamma=6e-5, u=1.0),
    'low':  dict(gas='low', k=2.0, S=4.0, nd=2.0, Vw=40.0, gamma=3e-5, u=1.0),
}
X0 = dict(k=10.0, S=2.0, nd=1.0, Vw=100.0, gamma=5e-5)
SIGMA = 1.0


def fit_rom():
    gp = json.load(open(RESULTS / "gas_param.json"))
    # smallest r whose validation error is below 0.01% of the drawdown
    vmax = {int(r): max(v['err'] for v in gp['r'][r]['val'][gp['r'][r]['best']]) for r in gp['r']}
    r_ = min(r for r, e in vmax.items() if e < 0.01); best = gp['r'][str(r_)]['best']; lam = GP.LAMS[int(best.split('_l')[1])]
    y_lo = gp['y_lo']
    tr = []
    for i, c in enumerate(gp['train']):
        for sn in ('DD-BU', 'MR'):
            gm, t, qf, r = run(c, sn, True, f"train{i}_{sn}")
            lg = LiftedGas(gm)
            tr.append((c, lg, lg.lift(r['p'])[0]))
    U = np.linalg.svd(np.hstack([Y for _, _, Y in tr]), full_matrices=False)[0]
    V = U[:, :r_]
    rng = np.random.default_rng(1)
    blocks = []
    for c, lg, Y in tr:
        s = (c['k'] / K_REF) / lg.a_i
        c3, _ = poly_y(lg, y_lo, 3)
        Yh = V.T @ Y
        sc = np.abs(Yh).max(axis=1, keepdims=True)
        for amp in (0.0, 0.05):
            Q = Yh + (amp * sc * rng.standard_normal(Yh.shape) if amp else 0)
            blocks.append((Q, V.T @ lg.interior_rhs(V @ Q), s, c3))
    return param_fit(V, blocks, K_REF, y_lo, 3, lam), r_, best


def main():
    prom, r_, best = fit_rom()
    print('ROM r', r_, best, flush=True)
    bar = Progress("gas inversion", len(TRUTH) * 2 * 2)
    out = dict(r=r_, lam=best, sigma=SIGMA, x0=X0, truth=TRUTH, cases={})
    rng = np.random.default_rng(5)
    names = ['k', 'S', 'nd', 'Vw', 'gamma']
    for gname, tc in TRUTH.items():
        for sn in ('DD-BU', 'MR-BU'):
            gm, t, qf, r = run(tc, sn, False, f"inv_{gname}_{sn}")
            pw_true = r['p_w']
            _, Q = build(tc)
            rel, tch, _ = GP.SCHED[sn]
            rates = [Q * x for x in rel]
            pi = GASES[gname][2]
            for noisy in (False, True):
                obs = pw_true + (SIGMA * rng.standard_normal(len(t)) if noisy else 0)

                def unpack(x):
                    # the rate Q is known, so u is set to give f k u = Q and D = nd/Q keeps its meaning
                    k = float(np.exp(x[0]))
                    return dict(gas=gname, k=k, S=x[1], nd=x[2], Vw=float(np.exp(x[3])), gamma=x[4] * 1e-4, u=Q / (GASES[gname][3] * k))

                def resid(x):
                    c = unpack(x)
                    gm2, _ = build(c)
                    s = prom.at(LiftedGas(gm2), c['k']).simulate(t, qf)
                    if s is None:
                        return np.full(len(t), 1e3)
                    return (s['p_w'] - obs) / SIGMA

                x0 = [np.log(X0['k']), X0['S'], X0['nd'], np.log(X0['Vw']), X0['gamma'] * 1e4]
                t0 = time.time()
                sol = least_squares(resid, x0, bounds=([np.log(0.5), 0.0, 0.0, np.log(5), 0.0], [np.log(100), 12, 6, np.log(1000), 3]),
                                    diff_step=1e-4, x_scale=[0.2, 1, 1, 0.2, 0.3], max_nfev=200)
                est = unpack(sol.x)
                J = sol.jac
                try:
                    cov = np.linalg.inv(J.T @ J)
                    sd = np.sqrt(np.diag(cov))
                except np.linalg.LinAlgError:
                    sd = np.full(5, np.nan)
                rom = dict(est={n: est[n] for n in names}, rel_k=est['k'] / tc['k'] - 1, dS=est['S'] - tc['S'],
                           dnd=est['nd'] - tc['nd'], rel_Vw=est['Vw'] / tc['Vw'] - 1, dgamma=est['gamma'] - tc['gamma'],
                           sd_lnk=float(sd[0]), sd_S=float(sd[1]), sd_gamma=float(sd[4] * 1e-4),
                           rms_psi=float(np.sqrt(np.mean(sol.fun ** 2))) * SIGMA, nfev=int(sol.nfev), sec=time.time() - t0)
                # classical, started at the truth
                pvt = PVT[gname]
                dpsi = pvt.at('psi', pi) - pvt.at('psi', obs)
                C_true = tc['Vw'] / 5.614583 * pvt.at('cg', pi)
                D_true = tc['nd'] / Q

                def rc(x):
                    return (classical_dpsi(t, np.exp(x[0]), x[1], x[2] * 1e-4, np.exp(x[3]), rates, tch, pvt, pi, GASES[gname][1]) - dpsi) / dpsi.max()
                sc_ = least_squares(rc, [np.log(tc['k']), tc['S'], D_true * 1e4, np.log(C_true)], x_scale=[0.1, 0.5, 0.5, 0.1], max_nfev=400)
                cl = dict(rel_k=float(np.exp(sc_.x[0]) / tc['k'] - 1), dS=float(sc_.x[1] - tc['S']),
                          dnd=float(sc_.x[2] * 1e-4 * Q - tc['nd']), rel_C=float(np.exp(sc_.x[3]) / C_true - 1))
                key = f"{gname}_{sn}_{'noisy' if noisy else 'clean'}"
                out['cases'][key] = dict(rom=rom, classical=cl, dp_max=float(pi - pw_true.min()))
                print(key, json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rom.items() if k != 'est'}),
                      'classical', json.dumps({k: round(v, 4) for k, v in cl.items()}), flush=True)
                json.dump(out, open(RESULTS / "gas_inversion.json", 'w'), indent=1, default=float)
                bar.step()


if __name__ == "__main__":
    main()
