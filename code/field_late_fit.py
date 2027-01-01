"""
Field buildup fitted after the storage period (Sec. 6). The misfit of field_buildup.py sits in the
first 0.01 hr, the four points of the storage period, and after 0.1 hr the model is within 0.5 psi.
The same field ROM, rebuilt from the runs of field_buildup.py with its r and regularisation, is
fitted to dt >= 0.012 hr for k, S', V_w, gamma and p*, with a profile in gamma.
Writes data/results/field_late_fit.json.
"""
import json
import numpy as np
from scipy.optimize import least_squares
import field_buildup as F
from gaslift import LiftedGas, param_fit
from progress import Progress
from paths import RESULTS

DT_MIN = 0.012


def main():
    full = json.load(open(RESULTS / "field_buildup.json"))
    rng = np.random.default_rng(21)
    train = [F.sample(rng) for _ in range(14)]
    tr = []
    for i, c in enumerate(train):
        r = F.fom_run(c, f"train{i}", True)
        lg = LiftedGas(F.build(c))
        tr.append((c, lg, lg.lift(r['p'])[0]))
    U = np.linalg.svd(np.hstack([Y for _, _, Y in tr]), full_matrices=False)[0]
    V = U[:, :full['r']]
    prom = param_fit(V, F.blocks_for(V, tr, F.Y_LO, np.random.default_rng(1)), F.K_REF, F.Y_LO, 3, F.LAMS[full['lam']])
    mask = (F.T_OBS - F.TP) >= DT_MIN
    bar = Progress("field late-time fit", 12)

    def unpack(x):
        return dict(k=float(np.exp(x[0])), S=x[1], Vw=float(np.exp(x[2])), gamma=x[3] * 1e-4, pstar=x[4])

    def bhp(c):
        s = prom.at(LiftedGas(F.build(c)), c['k']).simulate(F.T_SIM, F.QF)
        return None if s is None else s['p_w'][F.IOBS]

    def resid(x, g=None):
        c = unpack(x if g is None else np.r_[x[:3], g * 1e4, x[3]])
        p = bhp(c)
        return np.full(mask.sum(), 1e3) if p is None else (p - F.P_OBS)[mask]

    lo = [np.log(F.BOX['k'][0]), F.BOX['S'][0], np.log(F.BOX['Vw'][0]), 0.0, F.BOX['pstar'][0]]
    hi = [np.log(F.BOX['k'][1]), F.BOX['S'][1], np.log(F.BOX['Vw'][1]), F.BOX['gamma'][1] * 1e4, F.BOX['pstar'][1]]
    fits = []
    for x0 in ([np.log(78.0), 10.0, np.log(200.0), 2.0, 11650.0], [np.log(40.0), 30.0, np.log(50.0), 8.0, 11700.0],
               [np.log(150.0), 60.0, np.log(800.0), 0.5, 11630.0]):
        sol = least_squares(resid, x0, bounds=(lo, hi), diff_step=1e-4, x_scale=[0.2, 2, 0.3, 0.3, 10], max_nfev=300)
        fits.append(dict(est=unpack(sol.x), rms=float(np.sqrt(np.mean(sol.fun ** 2)))))
        print('fit', json.dumps(fits[-1], default=float), flush=True)
        bar.step()
    fb = min(fits, key=lambda f: f['rms'])
    xb = [np.log(fb['est']['k']), fb['est']['S'], np.log(fb['est']['Vw']), fb['est']['pstar']]
    prof = []
    for g in [0.0, 1e-4, 2e-4, 4e-4, 6e-4, 8e-4, 1e-3, 1.25e-3, 1.5e-3]:
        sol = least_squares(lambda x: resid(x, g), xb, bounds=([lo[0], lo[1], lo[2], lo[4]], [hi[0], hi[1], hi[2], hi[4]]),
                            diff_step=1e-4, x_scale=[0.2, 2, 0.3, 10], max_nfev=200)
        est = unpack(np.r_[sol.x[:3], g * 1e4, sol.x[3]])
        prof.append(dict(gamma=g, est=est, rms=float(np.sqrt(np.mean(sol.fun ** 2)))))
        print('profile', g, round(prof[-1]['rms'], 3), {k: round(v, 4) for k, v in est.items()}, flush=True)
        bar.step()
    json.dump(dict(dt_min=DT_MIN, n_points=int(mask.sum()), fits=fits, profile=prof), open(RESULTS / "field_late_fit.json", 'w'),
              indent=1, default=float)


if __name__ == "__main__":
    main()
